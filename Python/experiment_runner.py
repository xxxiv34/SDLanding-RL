"""Fixed experiment protocol for SD Landing. Run from the existing sdrl environment.
Training uses the original PPO trainer; Unity is launched once per batch.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import train_ppo_symmetric_50hz as ppo

HERE = Path(__file__).resolve().parent
TRAIN_SEEDS = (42, 43, 44)
TEST_SEEDS = (1001, 1002, 1003)
MODELS = ('Legacy', 'PPO-42', 'PPO-43', 'PPO-44')
LEGACY = HERE / 'checkpoints/ppo_symmetric_resume322880_seed42_20261203_200517_764547/ppo_final.pt'
STAGES = ('train', 'validation', 'test', 'baselines', 'robustness')


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, default=str), encoding='utf-8')
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def build_hash(exe):
    # Hash build inputs, not just the launcher. Logs are written outside this directory.
    h = hashlib.sha256()
    for path in sorted(p for p in exe.parent.rglob('*') if p.is_file()):
        h.update(path.relative_to(exe.parent).as_posix().encode('utf-8'))
        h.update(sha(path).encode('ascii'))
    return h.hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)


def config(seed, tilt=15, height=.3, head=20, standing=5):
    return dict(protocol='sdlanding-v2', seed=seed, tilt=tilt, height=height,
                head_percent=head, standing_time=standing, max_episode_time=8)


def verify_applied(path, cfg):
    if not path.is_file():
        raise RuntimeError(f'Unity did not acknowledge the settings: {path}. Read unity.log; check the new build.')
    a = read_json(path)
    for k, v in cfg.items():
        actual = a['applied'][k]
        if isinstance(v, str):
            if actual != v:
                raise RuntimeError(f'Applied {k}: {actual!r} != {v!r}')
        else:
            np.testing.assert_allclose(actual, v, rtol=0, atol=1e-5, err_msg=k)
    for k, v in dict(fixed_dt=.02, head_mass=cfg['head_percent']/10,
                     torso_mass=5.6-cfg['head_percent']/10, total_mass=10,
                     decision_period=1, max_step=0, default_solver_iterations=20).items():
        np.testing.assert_allclose(a[k], v, atol=1e-5, rtol=0, err_msg=k)
    np.testing.assert_allclose(a['first_reset_height'], cfg['height'], atol=.002, rtol=0, err_msg='actual reset height')
    if abs(a['first_reset_tilt']) > cfg['tilt'] + .001:
        raise RuntimeError('Unity reset tilt outside configured range')
    if a['scene'] != 'TrainingScene' or not a['reward_v2']:
        raise RuntimeError('Wrong scene or reward configuration')
    np.testing.assert_allclose(a['solver_iterations'], [20]*8, atol=0, rtol=0, err_msg='Rigidbody solver iterations')
    np.testing.assert_allclose(a['spring'], [45,37.5,45]*2, atol=.02, rtol=0, err_msg='joint spring')
    np.testing.assert_allclose(a['damper'], [3.67,3.06,2.45]*2, atol=.02, rtol=0, err_msg='joint damper')
    np.testing.assert_allclose(a['min_limit'], [-45,-100,-35]*2, atol=.001, rtol=0)
    np.testing.assert_allclose(a['max_limit'], [45,5,35]*2, atol=.001, rtol=0)
    np.testing.assert_allclose(a['stability'], [12,.85,.25,.5], atol=1e-5, rtol=0)
    np.testing.assert_allclose(a['reward_parameters'], [15,.35,.75,.10,.03], atol=1e-5, rtol=0)
    return a


class CheckedEnv:
    def __init__(self, args, folder, cfg):
        from environment import SDLandingEnv
        self.folder, self.cfg = folder, cfg
        self.verified = False
        req = folder / 'requested.json'
        write_json(req, cfg)
        self.env = SDLandingEnv(file_name=str(args.env), seed=cfg['seed'],
            time_scale=args.time_scale, no_graphics=not args.graphics,
            additional_args=['--sd-experiment-config', str(req), '-logFile', str(folder/'unity.log')])

    def reset(self):
        obs = self.env.reset()
        if not self.verified:
            verify_applied(self.folder/'applied.json', self.cfg)
            self.verified = True
            print('PASS: Unity applied settings verified.', flush=True)
        tilt = ppo.initial_tilt(obs)
        if abs(tilt) > self.cfg['tilt'] + .01:
            raise RuntimeError(f'Initial observed tilt outside requested range: {tilt}')
        if abs(float(obs[27])) > 1e-5 or abs(float(obs[28])) > 1e-5:
            raise RuntimeError('Initial episode observation is not reset')
        return obs

    def step(self, action):
        return self.env.step(action)

    def close(self):
        self.env.close()


@contextmanager
def connected(args, folder, cfg):
    env = CheckedEnv(args, folder, cfg)
    try:
        yield env
    finally:
        env.close()


def start_batch(folder):
    if folder.exists():
        raise RuntimeError(f'Incomplete batch exists: {folder}. Preserve it by moving it outside the run folder before retrying this batch.')
    folder.mkdir(parents=True)


def checkpoint_meta(path):
    c = torch.load(path, map_location='cpu', weights_only=True)
    expected = dict(algorithm='PPO', obs_size=29, policy_action_size=3,
                    env_action_size=6, action_mapping='symmetric')
    for k, v in expected.items():
        if c.get(k) != v:
            raise RuntimeError(f'Invalid checkpoint {path}: {k}={c.get(k)!r}')
    return c


def train_batch(args, folder, cfg, steps, resume=None):
    done = folder/'complete.json'
    if done.exists():
        record = read_json(done)
        result = folder/record['checkpoint']
        if sha(result) != record['sha256']:
            raise RuntimeError(f'Checkpoint changed: {result}')
        return result
    start_batch(folder)
    set_seed(cfg['seed'])
    opts = SimpleNamespace(seed=cfg['seed'], steps=steps, resume=resume, init_ankle=None,
        initial_std=.15, new_std=.08, rollout=10240, epochs=5, minibatch=128,
        snapshot_every=10, standing_time=cfg['standing_time'], max_episode_time=8,
        env=str(args.env), no_graphics=not args.graphics, time_scale=args.time_scale,
        unity_config=cfg, unity_applied_file='applied.json')
    start = time.perf_counter()
    print(f'\nTRAIN {folder} | {steps} steps | {cfg}', flush=True)
    with connected(args, folder, cfg) as env:
        set_seed(cfg['seed'])
        result = ppo.train(opts, env, root=folder)
    if not result.is_file():
        raise RuntimeError('Training stopped before final checkpoint. No completion marker written.')
    c = checkpoint_meta(result)
    target = steps + (int(checkpoint_meta(resume)['total_steps']) if resume else 0)
    if c['total_steps'] != target or c['seed'] != cfg['seed']:
        raise RuntimeError('Checkpoint step/seed mismatch')
    write_json(done, dict(checkpoint=result.relative_to(folder).as_posix(), sha256=sha(result),
                          total_steps=target, elapsed_seconds=time.perf_counter()-start))
    return result


def load_policy(checkpoint):
    c = checkpoint_meta(checkpoint)
    model = ppo.make_model(.15)
    model.load_state_dict(c['model_state_dict'], strict=True)
    model.eval()
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError('Nonfinite policy parameters')
    return model


def terminal_reason(reward, success, truncated):
    # At 50 Hz shaping contributes at most .003 per physics step.
    # Validate the terminal reward against the actual C# terminal constants.
    if truncated:
        raise RuntimeError('Unexpected interrupted episode (Max Step must be 0)')
    candidates = {'Success': 1.0, 'Fall': -1.0, 'Timeout': -.5}
    reason = min(candidates, key=lambda k: abs(reward-candidates[k]))
    if abs(reward-candidates[reason]) > .02 or (reason == 'Success') != bool(success):
        raise RuntimeError(f'Terminal reward/standing mismatch: reward={reward}, success={success}')
    return reason


def eval_batch(args, folder, cfg, count, mode, checkpoint=None):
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
            success = int(terminated and state[27] >= .9999)
            reason = terminal_reason(reward, success, truncated)
            duration = float(state[28]*cfg['max_episode_time'])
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


def assert_tilts(folders):
    first = None
    for folder in folders:
        with (folder/'episodes.csv').open(encoding='utf-8') as f:
            tilts = np.array([float(r['initial_observed_tilt']) for r in csv.DictReader(f)])
        if first is None:
            first = tilts
        else:
            np.testing.assert_allclose(tilts, first, rtol=0, atol=.001,
                err_msg=f'Initial tilt sequence does not match: {folder}')
    return first


def model_paths(args):
    models = {'Legacy': args.legacy}
    for seed in TRAIN_SEEDS:
        folder = args.root/'training'/f'seed{seed}'/'phase2'
        r = read_json(folder/'complete.json')
        p = folder/r['checkpoint']
        if sha(p) != r['sha256']:
            raise RuntimeError(f'Model hash mismatch: {p}')
        c = checkpoint_meta(p)
        if c['seed'] != seed or c['total_steps'] != 500000:
            raise RuntimeError('Unexpected training seed/steps')
        models[f'PPO-{seed}'] = p
    return models


def train_all(args):
    for seed in TRAIN_SEEDS:
        folder = args.root/'training'/f'seed{seed}'
        p = train_batch(args, folder/'phase1', config(seed, tilt=10, standing=1), 100000)
        train_batch(args, folder/'phase2', config(seed, tilt=15, standing=1), 400000, resume=p)


def validate_all(args):
    models = model_paths(args)
    results = []
    for name, checkpoint in models.items():
        r = eval_batch(args, args.root/'validation'/name, config(123), 100, 'ppo', checkpoint)
        c = checkpoint_meta(checkpoint)
        steps = int(c['total_steps']) + int(c.get('config', {}).get('source_ankle_steps',0))
        results.append(dict(model=name, steps=steps, **r))
    assert_tilts([args.root/'validation'/m for m in models])
    ranked = sorted(results, key=lambda x:(-x['successes'], -x['mean_reward'], x['steps'], x['model']))
    winner = ranked[0]
    record = dict(selected=winner['model'], sha256=winner['checkpoint_sha256'], validation=ranked,
                  rule='success count descending; mean reward descending; steps ascending; model ID ascending')
    path = args.root/'selection.json'
    if path.exists():
        if read_json(path) != record:
            raise RuntimeError('Selection already locked and differs from new results')
    else:
        write_json(path, record)
    print('LOCKED SELECTION:', winner['model'], flush=True)


def selected_model(args, models):
    record = read_json(args.root/'selection.json')
    name = record['selected']
    checkpoint = models[name]
    if sha(checkpoint) != record['sha256']:
        raise RuntimeError('Selected checkpoint hash mismatch')
    return name, checkpoint


def test_all(args):
    models = model_paths(args)
    selected_model(args, models)
    for seed in TEST_SEEDS:
        folders=[]
        for name, checkpoint in models.items():
            folder=args.root/'test'/name/f'seed{seed}'
            eval_batch(args, folder, config(seed), 100, 'ppo', checkpoint)
            folders.append(folder)
        assert_tilts(folders)


def baselines_all(args):
    name, _ = selected_model(args, model_paths(args))
    for seed in TEST_SEEDS:
        folders=[args.root/'test'/name/f'seed{seed}']
        for mode in ('zero','random','feedback'):
            folder=args.root/'baselines'/mode/f'seed{seed}'
            eval_batch(args, folder, config(seed), 100, mode)
            folders.append(folder)
        assert_tilts(folders)


def robustness_all(args):
    _, checkpoint = selected_model(args, model_paths(args))
    for seed in TEST_SEEDS:
        folders=[]
        for head in (10,20,30):
            for height in (.3,.5,.8):
                folder=args.root/'robustness'/f'head{head}_{height:.1f}m'/f'seed{seed}'
                eval_batch(args, folder, config(seed, tilt=10, height=height, head=head), 100, 'ppo', checkpoint)
                folders.append(folder)
        assert_tilts(folders)


def wilson(k,n):
    z=1.959963984540054
    p=k/n; denom=1+z*z/n
    center=(p+z*z/(2*n))/denom
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denom
    return max(0,center-half), min(1,center+half)


def summarize(args):
    rows=[]
    for stage in ('validation','test','baselines','robustness'):
        parent=args.root/stage
        for group in sorted(parent.iterdir()) if parent.exists() else []:
            paths=sorted(group.rglob('complete.json'))
            if not paths: continue
            records=[read_json(p) for p in paths]
            n=sum(r['episodes'] for r in records); k=sum(r['successes'] for r in records)
            lo,hi=wilson(k,n)
            rows.append(dict(stage=stage,group=group.name,batches=len(records),episodes=n,successes=k,
                             success_rate=k/n,ci_low=lo,ci_high=hi,
                             mean_reward=sum(r['mean_reward']*r['episodes'] for r in records)/n,
                             mean_max_standing_time=sum(r['mean_max_standing_time']*r['episodes'] for r in records)/n,
                             falls=sum(r['falls'] for r in records),timeouts=sum(r['timeouts'] for r in records)))
    if rows:
        with (args.root/'summary.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    rates=[r['success_rate'] for r in rows if r['stage']=='test' and r['group']!='Legacy' and r['episodes']==300]
    if len(rates)==3:
        write_json(args.root/'training_seed_summary.json', dict(n_independent_runs=3,
            success_rates=rates, mean=float(np.mean(rates)), sample_sd=float(np.std(rates,ddof=1))))


def smoke(args):
    # Not included in reported experiments. Test the settings, RNG, resume and eval paths.
    root=args.root.parent/('experiment_v2_smoke_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    root.mkdir(parents=True)
    ppo.self_test()
    cfg=config(9003, tilt=10, standing=1)
    p=train_batch(args, root/'train1', cfg, 512)
    train_batch(args, root/'train2', config(9003, standing=1), 256, resume=p)
    a=root/'seed9001_a'; b=root/'seed9001_b'; c=root/'seed9002'; d=root/'hard_mass'
    eval_batch(args,a,config(9001),3,'zero')
    eval_batch(args,b,config(9001),3,'ppo',args.legacy)
    eval_batch(args,c,config(9002),3,'random')
    eval_batch(args,d,config(9001,tilt=15,height=.8,head=30),3,'feedback')
    first=assert_tilts([a,b,d])
    other=assert_tilts([c])
    if np.allclose(first,other,atol=.001,rtol=0):
        raise RuntimeError('Different Unity seeds produced identical tilt samples')
    print(f'PASS: smoke test, settings, distinct/paired tilts, training and resume.\n{root}',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env',type=Path,required=True)
    parser.add_argument('--root',type=Path,default=HERE.parent/'experiments_v2')
    parser.add_argument('--legacy',type=Path,default=LEGACY)
    parser.add_argument('--stage',choices=('smoke','all','summary')+STAGES,default='smoke')
    parser.add_argument('--time-scale',type=float,default=20.)
    parser.add_argument('--graphics',action='store_true')
    args=parser.parse_args()
    args.env=args.env.resolve();args.root=args.root.resolve();args.legacy=args.legacy.resolve()
    if not args.env.is_file() or not args.legacy.is_file():
        parser.error('Training exe and legacy checkpoint must exist')
    if not math.isfinite(args.time_scale) or args.time_scale<=0:
        parser.error('Invalid time-scale')
    checkpoint_meta(args.legacy)
    if args.stage=='smoke':
        smoke(args);return
    args.root.mkdir(parents=True,exist_ok=True)
    protocol=dict(version='sdlanding-v2', training_seeds=list(TRAIN_SEEDS), phase_steps=[100000,400000],
                  phase_tilt=[10,15], training_standing_time=1, validation_seed=123, test_seeds=list(TEST_SEEDS),
                  episodes_per_batch=100, evaluation_standing_time=5, baseline_modes=['zero','random','feedback'],
                  robustness_heights=[.3,.5,.8], robustness_head_percents=[10,20,30], robustness_tilt=10,
                  build_sha256=build_hash(args.env), legacy_sha256=sha(args.legacy), time_scale=args.time_scale,
                  graphics=args.graphics, code_sha256={n:sha(HERE/n) for n in ('experiment_runner.py','environment.py','train_ppo_symmetric_50hz.py','networks.py','evaluate_feedback.py')},
                  python=sys.version, torch=str(torch.__version__), numpy=np.__version__)
    path=args.root/'protocol.json'
    if path.exists():
        if read_json(path)!=protocol:
            raise RuntimeError('Protocol/build/code/environment changed. Use a separate root; do not mix results.')
    else:
        write_json(path,protocol)
    actions=dict(train=train_all,validation=validate_all,test=test_all,baselines=baselines_all,robustness=robustness_all)
    if args.stage=='all':
        for stage in STAGES:
            actions[stage](args);summarize(args)
    elif args.stage=='summary':
        summarize(args)
    else:
        actions[args.stage](args);summarize(args)
    print('DONE:',args.stage,args.root,flush=True)


if __name__=='__main__':
    main()
