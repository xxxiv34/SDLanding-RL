"""Extend all three transfer-v1 runs by exactly 500k steps, then paired evaluation.
Place in the existing Python directory; no modifications to the old experiment.
"""
import argparse
import csv
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import experiment_runner as r
import run_transfer_experiments as t

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
EVAL_SEEDS = (2001, 2002, 2003)
COUNT = 100
EXTRA = 500000


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def check_final(path, seed, total, parent=None):
    c = r.checkpoint_meta(path)
    cfg = c['config']
    need(c['seed'] == seed and c['total_steps'] == total, f'Seed/step mismatch: {path}')
    need(cfg.get('source_ankle_steps') == 130000, f'Ankle lineage mismatch: {path}')
    need(cfg.get('unity_config') == r.config(seed, tilt=15, standing=1), f'Unity config mismatch: {path}')
    for key, value in dict(rollout=10240, epochs=5, minibatch=128, initial_std=.15,
                           standing_time=1, max_episode_time=8, no_graphics=True, time_scale=20.).items():
        need(cfg.get(key) == value, f'{key} mismatch: {path}')
    if parent is not None:
        need(cfg.get('steps') == EXTRA, f'Additional step count mismatch: {path}')
        need(Path(cfg['resume']).resolve() == parent.resolve(), f'Parent checkpoint mismatch: {path}')
    return c


def read_completed(folder):
    rec = r.read_json(folder/'complete.json')
    path = (folder/rec['checkpoint']).resolve()
    need(path.is_relative_to(folder.resolve()) and r.sha(path) == rec['sha256'], f'Checkpoint changed: {folder}')
    return path


def inputs(args):
    old = r.read_json(args.source/'protocol.json')
    need(old['version'] == 'transfer-v1' and old['training_seeds'] == list(SEEDS), 'Wrong source protocol')
    need(old['time_scale'] == 20. and old['graphics'] is False, 'Unexpected source runtime options')
    need((old['python'], old['torch'], old['numpy']) == (sys.version, str(torch.__version__), np.__version__), 'Software versions changed')
    code = {name: r.sha(HERE/name) for name in old['code_sha256']}
    for name, digest in code.items():
        need(digest == old['code_sha256'][name], f'Original script changed: {name}')
    build = t.stable_build_hash(args.env)
    need(build == old['build_sha256'], 'Stable Unity build hash changed (timer excluded)')
    need(r.sha(args.legacy) == old['legacy_sha256'], 'Legacy checkpoint changed')
    r.checkpoint_meta(args.legacy)
    previous = t.model_paths(SimpleNamespace(root=args.source, legacy=args.legacy))
    for seed in SEEDS:
        path = previous[f'PPO-{seed}']
        check_final(path, seed, 370000)
        for es in old['test_seeds']:
            folder = args.source/'test'/f'PPO-{seed}'/f'seed{es}'
            record = r.read_json(folder/'complete.json')
            need(record['checkpoint_sha256'] == r.sha(path) and record['csv_sha256'] == r.sha(folder/'episodes.csv'), f'Old test changed: {folder}')
    protocol = dict(version='transfer-extension-v1', parent_protocol_sha256=r.sha(args.source/'protocol.json'),
                    parent_models={name:r.sha(path) for name,path in previous.items()},
                    training_seeds=list(SEEDS), additional_steps_per_run=EXTRA,
                    total_steps_before=500000, total_steps_after=1000000,
                    symmetric_steps_before=370000, symmetric_steps_after=870000,
                    train_tilt=15, train_standing=1, train_height=.3, train_head_percent=20,
                    rollout=10240, epochs=5, minibatch=128, time_scale=20., graphics=False,
                    eval_seeds=list(EVAL_SEEDS), episodes_per_batch=COUNT,
                    eval_tilt=15, eval_standing=5, eval_height=.3, eval_head_percent=20,
                    evaluation='deterministic; paired before/after; legacy reference only; no model selection',
                    seed42_used_for_development=True,
                    restart_note='resume optimizer and weights; RNG reseeded as in transfer-v1; no RNG state restoration',
                    build_sha256=build, excluded_path=t.TIMER_PATH, code_sha256=code,
                    extension_script_sha256=r.sha(Path(__file__)), python=sys.version, torch=str(torch.__version__), numpy=np.__version__)
    args.root.mkdir(parents=True,exist_ok=True)
    manifest=args.root/'protocol.json'
    if manifest.exists():
        need(r.read_json(manifest)==protocol, 'Extension protocol changed; use a new root, not mixed results')
    else:
        r.write_json(manifest,protocol)
    return previous


def train_all(args, previous):
    for seed in SEEDS:
        source=previous[f'PPO-{seed}']
        folder=args.root/'training'/f'seed{seed}'/'symmetric870k'
        need(t.stable_build_hash(args.env)==r.read_json(args.root/'protocol.json')['build_sha256'], 'Build changed during run')
        result=r.train_batch(args,folder,r.config(seed,tilt=15,standing=1),EXTRA,resume=source)
        check_final(result,seed,870000,source)
        r.verify_applied(folder/'applied.json',r.config(seed,tilt=15,standing=1))
        print(f'PASS: seed {seed}: 130000 ankle + 870000 symmetric = 1000000 total steps',flush=True)


def models(args, previous):
    out={'Legacy':previous['Legacy']}
    for seed in SEEDS:
        parent=previous[f'PPO-{seed}']
        folder=args.root/'training'/f'seed{seed}'/'symmetric870k'
        final=read_completed(folder)
        check_final(final,seed,870000,parent)
        r.verify_applied(folder/'applied.json',r.config(seed,tilt=15,standing=1))
        out[f'PPO-{seed}-500k']=parent
        out[f'PPO-{seed}-1000k']=final
    return out


def test_all(args, previous):
    all_models=models(args,previous)  # all three must finish before any new evaluation
    for es in EVAL_SEEDS:
        folders=[]
        for name,path in all_models.items():
            folder=args.root/'test'/name/f'seed{es}'
            cfg=r.config(es,tilt=15,standing=5)
            r.eval_batch(args,folder,cfg,COUNT,'ppo',path)
            r.verify_applied(folder/'applied.json',cfg)
            folders.append(folder)
        r.assert_tilts(folders)


def summarize(args, previous):
    all_models=models(args,previous)
    rows=[]; outcomes={}
    for name,path in all_models.items():
        items=[]; records=[]
        for es in EVAL_SEEDS:
            folder=args.root/'test'/name/f'seed{es}'
            rec=r.read_json(folder/'complete.json')
            need(rec['checkpoint_sha256']==r.sha(path) and rec['csv_sha256']==r.sha(folder/'episodes.csv'),f'Evaluation hash changed: {folder}')
            with (folder/'episodes.csv').open(encoding='utf-8-sig',newline='') as f:
                data=list(csv.DictReader(f))
            need(len(data)==COUNT and rec['episodes']==COUNT and all(int(x['seed'])==es for x in data),f'Wrong episode count/seed: {folder}')
            need(sum(int(x['success']) for x in data)==rec['successes'],f'Success count mismatch: {folder}')
            items.extend(int(x['success']) for x in data); records.append(rec)
        outcomes[name]=np.array(items)
        n=len(items); k=sum(items); lo,hi=r.wilson(k,n)
        rows.append(dict(model=name,episodes=n,successes=k,success_rate=k/n,ci_low=lo,ci_high=hi,
                         mean_reward=sum(x['mean_reward'] for x in records)/len(records),
                         mean_max_standing_time=sum(x['mean_max_standing_time'] for x in records)/len(records),
                         falls=sum(x['falls'] for x in records),timeouts=sum(x['timeouts'] for x in records)))
    for es in EVAL_SEEDS:
        r.assert_tilts([args.root/'test'/name/f'seed{es}' for name in all_models])
    with (args.root/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    pairs=[]
    for seed in SEEDS:
        a=outcomes[f'PPO-{seed}-500k']; b=outcomes[f'PPO-{seed}-1000k']
        pairs.append(dict(seed=seed,before_rate=float(a.mean()),after_rate=float(b.mean()),
                          delta_pp=float((b.mean()-a.mean())*100),
                          improved_episodes=int(((a==0)&(b==1)).sum()),regressed_episodes=int(((a==1)&(b==0)).sum())))
    before=np.array([p['before_rate'] for p in pairs]); after=np.array([p['after_rate'] for p in pairs]); delta=after-before
    summary=dict(n_runs=3,paired_seeds=list(EVAL_SEEDS),per_training_seed=pairs,
                 before_mean=float(before.mean()),before_sample_sd=float(before.std(ddof=1)),
                 after_mean=float(after.mean()),after_sample_sd=float(after.std(ddof=1)),
                 mean_delta_pp=float(delta.mean()*100),sample_sd_delta_pp=float(delta.std(ddof=1)*100))
    r.write_json(args.root/'training_seed_summary.json',summary)
    for p in pairs:
        print(f"Seed {p['seed']}: {p['before_rate']:.1%} -> {p['after_rate']:.1%} ({p['delta_pp']:+.1f} pp)")
    print(f'500k: {before.mean():.1%} +/- {before.std(ddof=1)*100:.2f} pp')
    print(f'1M:   {after.mean():.1%} +/- {after.std(ddof=1)*100:.2f} pp')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env',type=Path,required=True)
    p.add_argument('--source',type=Path,default=HERE.parent/'experiments_transfer_v1')
    p.add_argument('--root',type=Path,default=HERE.parent/'experiments_extension_v1')
    p.add_argument('--legacy',type=Path,default=r.LEGACY)
    p.add_argument('--stage',choices=('check','train','test','summary','all'),default='check')
    args=p.parse_args()
    for key in ('env','source','root','legacy'): setattr(args,key,getattr(args,key).resolve())
    args.time_scale=20.; args.graphics=False
    if not args.env.is_file() or not args.legacy.is_file(): p.error('Missing training exe or legacy checkpoint')
    if args.root==args.source or args.root.is_relative_to(args.source) or args.source.is_relative_to(args.root): p.error('Keep old and new experiments separate')
    previous=inputs(args)
    if args.stage=='check':
        r.set_seed(9003); r.ppo.self_test()
        print('PASS: extension protocol, build, source checkpoints and original scripts verified.',flush=True)
        return
    if args.stage in ('train','all'): train_all(args,previous)
    if args.stage in ('test','all'): test_all(args,previous)
    if args.stage in ('test','summary','all'): summarize(args,previous)
    print('DONE:',args.stage,args.root,flush=True)

if __name__=='__main__': main()
