"""Resume extension-v1 evaluation without changing training or original script hashes.
Only correct the near-threshold standing-time classification; preserve all completed batches.
Place this file beside run_extension_experiments.py.
"""
import argparse
import csv
import json
import math
import shutil
import time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import experiment_runner as runner
import run_extension_experiments as ext
from experiment_runner import (sha, read_json, write_json, start_batch, set_seed,
                               load_policy, connected, terminal_reason, ppo)


def classify_terminal(reward, terminated, truncated, fraction):
    # Actual Unity outcome is given by the terminal reward constant (+1/-1/-0.5).
    # Standing time accumulates float32 0.02: 250 ticks = 4.999996, not 5.
    if not terminated or truncated or not math.isfinite(reward) or not math.isfinite(fraction):
        raise RuntimeError(f'Unexpected terminal transition: {reward}, {fraction}, {terminated}, {truncated}')
    success = int(reward > .5)
    reason = terminal_reason(reward, success, truncated)
    # Preserve consistency checks. Only admit a negative terminal reward when
    # standing is below 1, even if the old .9999 threshold classified it as success.
    if (success and fraction < .9999) or (not success and fraction >= 1.0) or fraction < 0:
        raise RuntimeError(f'Unexpected terminal fraction: reward={reward}, fraction={fraction}, reason={reason}')
    return success, reason


def self_test():
    x = np.float32(0)
    for _ in range(250):
        x += np.float32(.02)
    frac = float(x/np.float32(5))
    assert .9999 <= frac < 1
    assert classify_terminal(-.4972410202026367, True, False, frac) == (0, 'Timeout')
    assert classify_terminal(-1., True, False, frac) == (0, 'Fall')
    assert classify_terminal(1.002, True, False, 1.003999) == (1, 'Success')
    assert classify_terminal(-.5, True, False, .5) == (0, 'Timeout')
    for args in [(1.,True,False,.5),(-.5,True,False,1.01),(-.7,True,False,.5),(-.5,False,True,.5)]:
        try:
            classify_terminal(*args)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f'Invalid terminal accepted: {args}')
    print('PASS: terminal-boundary regression tests', flush=True)


def eval_batch_fixed(args, folder, cfg, count, mode, checkpoint=None):
    path = folder/'episodes.csv'
    if (folder/'complete.json').exists():
        r = read_json(folder/'complete.json')
        if sha(path) != r['csv_sha256'] or r['checkpoint_sha256'] != (sha(checkpoint) if checkpoint else None):
            raise RuntimeError(f'Completed evaluation changed: {folder}')
        return r
    start_batch(folder)
    set_seed(cfg['seed'])
    policy = load_policy(checkpoint) if checkpoint else None
    if mode == 'feedback':
        from evaluate_feedback import FeedbackController
        feedback = FeedbackController(kp=1., kd=.35, sign=-1, angle_limit=20.)
    action_seed = 100000 + cfg['seed']
    rng = np.random.default_rng(action_seed)
    rows = []
    start = time.perf_counter()
    model_hash = sha(checkpoint) if checkpoint else None
    print(f'\nEVAL {folder} | {mode} | {count} episodes | {cfg}', flush=True)
    with connected(args, folder, cfg) as env, path.open('w', newline='', encoding='utf-8') as f:
        writer = None
        for episode in range(1, count+1):
            state = env.reset()
            tilt = ppo.initial_tilt(state)
            total = max_standing = 0.0
            length = 0
            while True:
                if mode == 'ppo':
                    a, _, _, _ = policy.act(torch.as_tensor(state).unsqueeze(0), deterministic=True)
                    action = ppo.expand_action(a[0].numpy())
                elif mode == 'zero':
                    action = np.zeros(6, dtype=np.float32)
                elif mode == 'random':
                    action = ppo.expand_action(rng.uniform(-1,1,3).astype(np.float32))
                elif mode == 'feedback':
                    action, _ = feedback.act(state)
                else:
                    raise ValueError(mode)
                state, reward, terminated, truncated, _ = env.step(action)
                total += reward
                length += 1
                max_standing = max(max_standing, float(state[27])*cfg['standing_time'])
                if terminated or truncated:
                    break
            duration = float(state[28]*cfg['max_episode_time'])
            fraction = float(state[27])
            success, reason = classify_terminal(reward, terminated, truncated, fraction)
            if not success and fraction >= .9999:
                event = dict(episode=episode, terminal_fraction=fraction,
                             terminal_standing_time=fraction*cfg['standing_time'],
                             duration=duration, terminal_reward=reward, reason=reason)
                with (folder/'terminal_boundary_audit.jsonl').open('a', encoding='utf-8') as audit:
                    audit.write(json.dumps(event, allow_nan=False)+'\n')
                print('BOUNDARY:', event, flush=True)
            if max_standing > duration + .12 or abs(duration-length*.02) > .12:
                raise RuntimeError('Episode timing mismatch')
            row = dict(episode=episode, mode=mode, seed=cfg['seed'], action_seed=action_seed if mode=='random' else '',
                       height=cfg['height'], head_percent=cfg['head_percent'], tilt_limit=cfg['tilt'],
                       initial_observed_tilt=tilt, reward=total, length=length, duration=duration,
                       target_standing_time=cfg['standing_time'], max_standing_time=max_standing,
                       success=success, reason=reason, terminal_reward=reward, checkpoint_sha256=model_hash or '')
            if writer is None:
                writer=csv.DictWriter(f, fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); f.flush(); rows.append(row)
            if episode % 10 == 0 or episode == count:
                print(f'{episode}/{count} | success {sum(r["success"] for r in rows)/episode:.1%}', flush=True)
    successes = sum(r['success'] for r in rows)
    summary = dict(episodes=count, successes=successes, success_rate=successes/count,
                   mean_reward=float(np.mean([r['reward'] for r in rows])),
                   mean_max_standing_time=float(np.mean([r['max_standing_time'] for r in rows])),
                   falls=sum(r['reason']=='Fall' for r in rows), timeouts=sum(r['reason']=='Timeout' for r in rows),
                   elapsed_seconds=time.perf_counter()-start, checkpoint_sha256=model_hash, csv_sha256=sha(path))
    write_json(folder/'complete.json', summary)
    return summary



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--env', type=Path, required=True)
    p.add_argument('--source', type=Path, default=ext.HERE.parent/'experiments_transfer_v1')
    p.add_argument('--root', type=Path, default=ext.HERE.parent/'experiments_extension_v1')
    p.add_argument('--legacy', type=Path, default=runner.LEGACY)
    args = p.parse_args()
    for key in ('env','source','root','legacy'):
        setattr(args,key,getattr(args,key).resolve())
    args.time_scale=20.; args.graphics=False
    if not args.env.is_file() or not args.legacy.is_file() or not (args.root/'protocol.json').is_file():
        p.error('Existing extension protocol, training exe and legacy checkpoint are required.')
    if args.root==args.source or args.root.is_relative_to(args.source) or args.source.is_relative_to(args.root):
        p.error('Keep source and extension roots separate.')
    self_test()
    previous = ext.inputs(args)  # original frozen protocol and code hashes unchanged
    models = ext.models(args, previous)  # verifies all 3 completed checkpoints and Unity applied settings
    print('PASS: all three 1M training models verified; no training will be run.', flush=True)
    archive = args.root.parent/'extension_eval_recovery'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    incomplete=[]; complete=[]
    for es in ext.EVAL_SEEDS:
        for name, model in models.items():
            folder=args.root/'test'/name/f'seed{es}'
            if (folder/'complete.json').exists():
                record=runner.read_json(folder/'complete.json')
                if (record['checkpoint_sha256'] != runner.sha(model) or
                    record['csv_sha256'] != runner.sha(folder/'episodes.csv') or
                    record['episodes'] != ext.COUNT):
                    raise RuntimeError(f'Completed evaluation changed: {folder}')
                runner.verify_applied(folder/'applied.json',runner.config(es,tilt=15,standing=5))
                complete.append(folder.relative_to(args.root).as_posix())
            elif folder.exists():
                incomplete.append(folder)
    archive.mkdir(parents=True,exist_ok=False)
    record=dict(protocol_sha256=runner.sha(args.root/'protocol.json'),
                recovery_script_sha256=runner.sha(Path(__file__)),
                classification='Unity terminal reward constants, retain standing consistency checks; near-threshold negative terminal is failure if standing fraction < 1',
                completed_batches_reused=complete,
                incomplete_batches_archived=[f.relative_to(args.root).as_posix() for f in incomplete])
    runner.write_json(archive/'recovery.json', record)
    # Also retain provenance in the experiment package, without modifying protocol.json.
    audits=args.root/'evaluation_recovery'; audits.mkdir(exist_ok=True)
    runner.write_json(audits/(archive.name+'.json'),record)
    for folder in incomplete:
        target=archive/folder.relative_to(args.root)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.move(str(folder),str(target))
        print(f'Archived incomplete evaluation: {target}',flush=True)
    print(f'Reusing {len(complete)} completed batches; running remaining {len(models)*len(ext.EVAL_SEEDS)-len(complete)} batches.',flush=True)
    runner.eval_batch=eval_batch_fixed
    ext.test_all(args,previous)
    ext.summarize(args,previous)
    print('DONE: evaluation and summary only',args.root,flush=True)

if __name__=='__main__':
    main()
