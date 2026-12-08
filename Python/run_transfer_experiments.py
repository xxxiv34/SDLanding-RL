"""Frozen 500k ankle-to-symmetric protocol; reuse the completed seed42 pilot.
Place beside experiment_runner.py and run_ankle_pilot.py. No Unity changes.
"""
import argparse
import hashlib
import math
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import experiment_runner as r
import run_ankle_pilot as pilot
import train_ppo_symmetric_50hz as ppo

HERE = Path(__file__).resolve().parent
PHASES = ('ankle30k', 'ankle130k', 'symmetric100k', 'symmetric370k')
STEPS = (30000, 130000, 100000, 370000)
TILTS = (5, 5, 10, 15)
CODE = ('run_ankle_pilot.py', 'train_ppo_ankle_50hz.py', 'train_ppo_symmetric_50hz.py', 'experiment_runner.py', 'environment.py', 'networks.py')


# The one mutable ML-Agents profiling output observed in the Windows build.
# Do not exclude arbitrary JSON, DLL, or other build files.
TIMER_PATH = 'SDLandingTraining_Data/ML-Agents/Timers/TrainingScene_timers.json'


def stable_build_hash(exe):
    root = exe.parent
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob('*') if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel == TIMER_PATH:
            continue
        h.update(rel.encode('utf-8'))
        h.update(r.sha(path).encode('ascii'))
    return h.hexdigest()


def build_audit(args, old, stable):
    manifest = args.root/'protocol.json'
    if manifest.exists():
        saved = r.read_json(manifest)
        audit = saved.get('pilot_build_audit')
        if (not audit or saved.get('build_sha256') != stable
                or audit.get('original_pilot_sha256') != old['build_sha256']
                or audit.get('excluded_path') != TIMER_PATH):
            raise RuntimeError('Frozen build inputs changed or previous protocol is incompatible.')
        return audit
    raw = r.build_hash(args.env)
    if old['build_sha256'] in (raw, stable):
        evidence = 'original hash matched full or timer-excluded build'
    else:
        # Old manifest has only an aggregate hash. A previous timer version
        # cannot be reconstructed. Explicitly record this limited migration.
        cutoff = (args.pilot/'protocol.json').stat().st_mtime_ns
        changed = [p.relative_to(args.env.parent).as_posix()
                   for p in sorted(args.env.parent.rglob('*'))
                   if p.is_file() and p.stat().st_mtime_ns > cutoff]
        if changed != [TIMER_PATH]:
            raise RuntimeError(f'Unexpected post-pilot modified files: {changed!r}. Do not mix runs.')
        if not args.accept_pilot_timer_change or args.stage != 'check':
            raise RuntimeError('Only the timer file has a newer mtime. Run --stage check --accept-pilot-timer-change to record the migration.')
        evidence = 'user accepted timer-only mtime evidence; original non-timer hashes unavailable'
        print('NOTE: original full build hash cannot be reconstructed; timer-only mtime evidence recorded.', flush=True)
    return dict(original_pilot_sha256=old['build_sha256'],
                full_sha256_at_check=raw, stable_sha256_at_check=stable,
                excluded_path=TIMER_PATH, evidence=evidence)


def checked_phase(folder, seed, index, previous=None):
    record = r.read_json(folder/'complete.json')
    path = (folder/record['checkpoint']).resolve()
    if not path.is_relative_to(folder.resolve()) or r.sha(path) != record['sha256']:
        raise RuntimeError(f'Checkpoint path/hash mismatch: {folder}')
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    expected = dict(algorithm='PPO', obs_size=29, policy_action_size=1 if index < 2 else 3,
                    env_action_size=6, action_mapping='ankle_only' if index < 2 else 'symmetric',
                    total_steps=STEPS[index], seed=seed)
    for key,value in expected.items():
        if ckpt.get(key) != value:
            raise RuntimeError(f'{folder}: unexpected {key}: {ckpt.get(key)}')
    cfg = ckpt['config']
    actual = r.config(seed, tilt=TILTS[index], standing=1)
    if cfg['unity_config'] != actual or cfg['rollout'] != (2048 if index < 2 else 10240):
        raise RuntimeError(f'{folder}: curriculum configuration mismatch')
    for key,value in dict(epochs=5,minibatch=128,initial_std=.15,standing_time=1,max_episode_time=8).items():
        if cfg[key] != value: raise RuntimeError(f'{folder}: {key} mismatch')
    r.verify_applied(folder/'applied.json',actual)
    if index >= 2 and cfg.get('source_ankle_steps') != 130000:
        raise RuntimeError(f'{folder}: ankle lineage missing')
    if index==2 and cfg.get('new_std') != .08:
        raise RuntimeError(f'{folder}: transfer std mismatch')
    if index==0 and cfg.get('resume') is not None:
        raise RuntimeError(f'{folder}: not fresh training')
    if previous is not None:
        key = 'init_ankle' if index==2 else 'resume'
        source = Path(cfg[key])
        # Original pilot paths are absolute; subsequent copied folders retain original provenance.
        if source.is_file() and r.sha(source) != r.sha(previous):
            raise RuntimeError(f'{folder}: parent checkpoint mismatch')
        if not source.is_file() and source.name != previous.name:
            raise RuntimeError(f'{folder}: parent checkpoint path mismatch')
    return path


def transfer_batch(args, folder, seed, source):
    if (folder/'complete.json').exists():
        return checked_phase(folder,seed,2,source)
    r.start_batch(folder)
    cfg = r.config(seed,tilt=10,standing=1)
    r.set_seed(seed)
    model = ppo.make_model(.15)
    source_steps = ppo.load_ankle(source,model,.08)
    if source_steps != 130000: raise RuntimeError('Expected own 130k ankle checkpoint')
    optimizer = torch.optim.Adam(model.parameters(),lr=ppo.LR)
    opts = SimpleNamespace(seed=seed,steps=100000,resume=None,init_ankle=source,
        initial_std=.15,new_std=.08,rollout=10240,epochs=5,minibatch=128,snapshot_every=10,
        standing_time=1,max_episode_time=8,env=str(args.env),time_scale=args.time_scale,
        no_graphics=not args.graphics,unity_config=cfg,unity_applied_file='applied.json',
        source_ankle_steps=source_steps,source_ankle_checkpoint=str(source))
    start=time.perf_counter()
    with r.connected(args,folder,cfg) as env:
        result=ppo.train(opts,env,root=folder,restored=(model,optimizer,0,0))
    if not result.is_file(): raise RuntimeError('Transfer incomplete; preserve folder before retry')
    r.write_json(folder/'complete.json',dict(checkpoint=result.relative_to(folder).as_posix(),
        sha256=r.sha(result),total_steps=100000,elapsed_seconds=time.perf_counter()-start))
    return checked_phase(folder,seed,2,source)


def seed42_paths(args):
    prev=None; paths=[]
    for i,name in enumerate(PHASES):
        prev=checked_phase(args.pilot/name,42,i,prev); paths.append(prev)
    return paths


def import_seed42(args,paths):
    dest=args.root/'training'/'seed42'
    prev=None
    for i,name in enumerate(PHASES):
        target=dest/name
        if not target.exists(): shutil.copytree(args.pilot/name,target)
        prev=checked_phase(target,42,i,prev)
        if r.sha(prev)!=r.sha(paths[i]): raise RuntimeError('Copied seed42 differs from pilot')
    print('PASS: seed42 pilot reused (500000 total steps); no retraining.',flush=True)


def model_paths(args):
    models={'Legacy':args.legacy}
    for seed in r.TRAIN_SEEDS:
        prev=None
        for i,name in enumerate(PHASES):
            prev=checked_phase(args.root/'training'/f'seed{seed}'/name,seed,i,prev)
        models[f'PPO-{seed}']=prev
    return models


def train_all(args):
    for seed in (43,44):
        root=args.root/'training'/f'seed{seed}'
        cfg=r.config(seed,tilt=5,standing=1)
        print(f'\n=== Independent training seed {seed} ===',flush=True)
        a=pilot.ankle_batch(args,root/'ankle30k',cfg,30000)
        a=checked_phase(root/'ankle30k',seed,0)
        b=pilot.ankle_batch(args,root/'ankle130k',cfg,100000,resume=a)
        b=checked_phase(root/'ankle130k',seed,1,a)
        c=transfer_batch(args,root/'symmetric100k',seed,b)
        r.train_batch(args,root/'symmetric370k',r.config(seed,tilt=15,standing=1),270000,resume=c)
        checked_phase(root/'symmetric370k',seed,3,c)
    model_paths(args)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env',type=Path,required=True)
    p.add_argument('--pilot',type=Path,default=HERE.parent/'diagnostics'/'ankle_pilot_v1')
    p.add_argument('--root',type=Path,default=HERE.parent/'experiments_transfer_v1')
    p.add_argument('--legacy',type=Path,default=r.LEGACY)
    p.add_argument('--stage',choices=('check','all','summary')+r.STAGES,default='check')
    p.add_argument('--time-scale',type=float,default=20.)
    p.add_argument('--graphics',action='store_true')
    p.add_argument('--accept-pilot-timer-change', action='store_true', help='Record one-time migration when only the known timer file has a newer timestamp; use with --stage check.')
    args=p.parse_args()
    for key in ('env','pilot','root','legacy'): setattr(args,key,getattr(args,key).resolve())
    if not args.env.is_file() or not args.legacy.is_file(): p.error('Missing exe or legacy checkpoint')
    if not math.isfinite(args.time_scale) or args.time_scale<=0: p.error('Invalid time scale')
    if args.root==args.pilot or args.root.is_relative_to(args.pilot) or args.pilot.is_relative_to(args.root): p.error('Keep pilot and final root separate')
    old=r.read_json(args.pilot/'protocol.json')
    build=stable_build_hash(args.env)
    code={n:r.sha(HERE/n) for n in CODE}
    if old['code_sha256']!=code or old['time_scale']!=args.time_scale or old['graphics']!=args.graphics:
        raise RuntimeError('Pilot code/runtime options changed. Do not mix runs.')
    audit=build_audit(args,old,build)
    if old['python']!=sys.version or old['torch']!=str(torch.__version__) or old['numpy']!=np.__version__:
        raise RuntimeError('Pilot software environment changed')
    paths=seed42_paths(args)
    r.checkpoint_meta(args.legacy)
    if r.sha(args.legacy)!='85ac0c01aefde0f9108388a25568dd8ec9c8665d24e6b12dd961548b4fdb2596':
        raise RuntimeError('Legacy checkpoint differs from diagnostic result')
    protocol=dict(version='transfer-v1',training_seeds=[42,43,44],seed42_used_for_development=True,
        phases=[dict(name=n,additional_steps=s,tilt=t,rollout=ro) for n,s,t,ro in zip(PHASES,(30000,100000,100000,270000),TILTS,(2048,2048,10240,10240))],
        training_standing_time=1,initial_std=.15,transfer_new_std=.08,validation_seed=123,test_seeds=list(r.TEST_SEEDS),episodes_per_batch=100,
        evaluation_standing_time=5,baseline_modes=['zero','random','feedback'],robustness_heights=[.3,.5,.8],robustness_head_percents=[10,20,30],robustness_tilt=10,
        build_sha256=build,pilot_build_audit=audit,legacy_sha256=r.sha(args.legacy),pilot_checkpoint_hashes=[r.sha(x) for x in paths],
        time_scale=args.time_scale,graphics=args.graphics,code_sha256={**code,'evaluate_feedback.py':r.sha(HERE/'evaluate_feedback.py'),Path(__file__).name:r.sha(Path(__file__))},
        python=sys.version,torch=str(torch.__version__),numpy=np.__version__)
    args.root.mkdir(parents=True,exist_ok=True)
    manifest=args.root/'protocol.json'
    if manifest.exists() and r.read_json(manifest)!=protocol: raise RuntimeError('Frozen protocol changed')
    if not manifest.exists(): r.write_json(manifest,protocol)
    import_seed42(args,paths)
    # Reuse the original evaluation/selection/statistics functions, changing only
    # their model resolver to the four-phase (130k + 370k) checkpoint layout.
    r.model_paths=model_paths
    if args.stage=='check':
        r.set_seed(9003);pilot.ankle.self_test();ppo.self_test()
        print('PASS: frozen transfer protocol and seed42 verified.',flush=True);return
    actions=dict(train=train_all,validation=r.validate_all,test=r.test_all,baselines=r.baselines_all,robustness=r.robustness_all)
    for stage in r.STAGES if args.stage=='all' else (() if args.stage=='summary' else (args.stage,)):
        actions[stage](args);r.summarize(args)
    r.summarize(args)
    print('DONE:',args.stage,args.root,flush=True)

if __name__=='__main__': main()
