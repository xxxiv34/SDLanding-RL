"""Standalone PPO trainer for the existing SDLandingEnv and ActorCritic.
No ML-Agents trainer, no expert demonstrations. CPU PyTorch.
"""
import argparse
import csv
import json
import math
import random
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from networks import ActorCritic

OBS_SIZE = 29
POLICY_ACTION_SIZE = 6
ENV_ACTION_SIZE = 6
GAMMA = 0.99799195
GAE_LAMBDA = 0.98979378
CLIP = 0.2
LR = 3e-4
VALUE_COEF = 0.5
ENTROPY_COEF = 0.001
MAX_GRAD_NORM = 0.5
JOINTS = ("hip_l", "knee_l", "ankle_l", "hip_r", "knee_r", "ankle_r")


def expand_action(action):
    a = np.asarray(action, dtype=np.float32)
    if a.shape != (6,) or not np.isfinite(a).all() or np.any(np.abs(a) > 1):
        raise ValueError(f'Invalid independent action: {a}')
    return a.copy()


@torch.no_grad()
def calculate_gae(rewards, values, next_values, terminated, done,
                  gamma=GAMMA, lam=GAE_LAMBDA):
    """Bootstrap on truncation, never propagate advantage across resets."""
    advantages = torch.zeros_like(rewards)
    running = torch.zeros((), dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (1 - terminated[t]) * next_values[t] - values[t]
        running = delta + gamma * lam * (1 - done[t]) * running
        advantages[t] = running
    return advantages, advantages + values


def clipped_policy_loss(log_probs, old_log_probs, advantages):
    ratio = (log_probs - old_log_probs).exp()
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - CLIP, 1 + CLIP) * advantages
    return -torch.minimum(unclipped, clipped).mean(), ratio


def grad_norm(parameters):
    return math.sqrt(sum(float(p.grad.detach().square().sum())
                         for p in parameters if p.grad is not None))


def update_policy(model, optimizer, batch, epochs, minibatch):
    states, raw, old_logp, old_values, rewards, next_values, terminated, done = batch
    adv, returns = calculate_gae(rewards, old_values, next_values, terminated, done)
    adv_std = float(adv.std(unbiased=False))
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    with torch.no_grad():
        recomputed, _, _ = model.evaluate_actions(states, raw)
        logp_error = float((recomputed - old_logp).abs().max())
        if logp_error > 1e-4:
            raise RuntimeError(f'Old policy log probability mismatch: {logp_error}')
    stats = []
    for _ in range(epochs):
        for idx in torch.randperm(len(states)).split(minibatch):
            logp, entropy, values = model.evaluate_actions(states[idx], raw[idx])
            actor_loss, ratio = clipped_policy_loss(logp, old_logp[idx], adv[idx])
            critic_loss = F.mse_loss(values, returns[idx])
            loss = actor_loss + VALUE_COEF * critic_loss - ENTROPY_COEF * entropy.mean()
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite PPO loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            actor_grad = grad_norm(model.actor.parameters())
            critic_grad = grad_norm(model.critic.parameters())
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM,
                                           error_if_nonfinite=True)
            optimizer.step()
            stats.append([actor_loss.item(), critic_loss.item(), actor_grad, critic_grad])
    with torch.no_grad():
        logp, entropy, values = model.evaluate_actions(states, raw)
        logratio = logp - old_logp
        ratio = logratio.exp()
        approx_kl = float(((ratio - 1) - logratio).mean())
        clip_fraction = float(((ratio - 1).abs() > CLIP).float().mean())
        if not torch.isfinite(ratio).all():
            raise RuntimeError('Non-finite PPO ratio')
        var = returns.var(unbiased=False)
        ev = float(1 - (returns - values).var(unbiased=False) / var) if var > 1e-8 else float('nan')
        mean_actions = torch.tanh(model.actor(states)).abs().mean(dim=0)
        mean_abs = float(mean_actions.mean())
        means = torch.tanh(model.actor(states))
        lr_diff = (means[:, :3] - means[:, 3:]).abs().mean(dim=0)
    mean_stats = np.mean(stats, axis=0)
    return dict(actor_loss=float(mean_stats[0]), critic_loss=float(mean_stats[1]),
                actor_grad_norm_preclip=float(mean_stats[2]),
                critic_grad_norm_preclip=float(mean_stats[3]),
                entropy=float(entropy.mean()), approx_kl=approx_kl,
                clip_fraction=clip_fraction, advantage_std=adv_std,
                explained_variance=ev, old_logp_error=logp_error,
                **{f"{joint}_std": float(model.log_std.detach().clamp(-3, .5).exp()[i]) for i,joint in enumerate(JOINTS)},
                **{f"{joint}_mean_abs_action": float(mean_actions[i]) for i,joint in enumerate(JOINTS)},
                mean_abs_policy_mean_action=mean_abs,
                **{f"{joint}_mean_abs_lr_difference": float(lr_diff[i]) for i,joint in enumerate(("hip","knee","ankle"))},
                mean_abs_sampled_action=float(raw.tanh().abs().mean()),
                optimizer_steps=len(stats))


def check_step_time(state, next_state, args):
    dt = float(next_state[28] - state[28]) * args.max_episode_time
    if abs(dt - .02) > .005:
        raise RuntimeError(f"Expected 50 Hz (0.02s), observed {dt:.4f}s. Check Decision Period, Fixed Timestep and max episode time.")


def initial_tilt(state):
    return float(np.degrees(np.arctan2(state[2], state[3])))


def make_model(std):
    model = ActorCritic(obs_size=OBS_SIZE, action_size=6, hidden_size=128)
    with torch.no_grad():
        model.log_std.fill_(math.log(std))
    return model


def save_checkpoint(path, model, optimizer, args, steps, updates):
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(dict(model_state_dict=model.state_dict(),
                    optimizer_state_dict=optimizer.state_dict(),
                    algorithm='PPO', obs_size=OBS_SIZE, policy_action_size=6,
                    env_action_size=6, action_mapping='independent',
                    seed=args.seed, initial_std=args.initial_std,
                    total_steps=steps, update_count=updates,
                    config={k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()}), temporary)
    temporary.replace(path)


def load_symmetric(path, model):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    expected = dict(algorithm='PPO', obs_size=29, policy_action_size=3,
                    env_action_size=6, action_mapping='symmetric')
    for key, value in expected.items():
        if ckpt.get(key) != value:
            raise ValueError(f'Invalid symmetric checkpoint: {key}={ckpt.get(key)!r}')
    old = ActorCritic(obs_size=29, action_size=3, hidden_size=128)
    old.load_state_dict(ckpt['model_state_dict'], strict=True)
    with torch.no_grad():
        model.actor[:-1].load_state_dict(old.actor[:-1].state_dict())
        model.critic.load_state_dict(old.critic.state_dict())
        model.actor[-1].weight.copy_(old.actor[-1].weight.repeat(2, 1))
        model.actor[-1].bias.copy_(old.actor[-1].bias.repeat(2))
        model.log_std.copy_(old.log_std.repeat(2))
        probe = torch.randn(64, OBS_SIZE)
        a, _, _, v = old.act(probe, deterministic=True)
        b, _, _, w = model.act(probe, deterministic=True)
        torch.testing.assert_close(a.repeat(1, 2), b, atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(v,w)
        torch.testing.assert_close(old.log_std.repeat(2), model.log_std)
    return int(ckpt['total_steps'])


def restore_training(args, model, optimizer):
    if args.resume is None:
        return 0, 0
    ckpt = torch.load(args.resume, map_location='cpu', weights_only=True)
    expected = dict(algorithm='PPO', obs_size=OBS_SIZE,
                    policy_action_size=POLICY_ACTION_SIZE,
                    env_action_size=ENV_ACTION_SIZE, action_mapping='independent')
    for key, value in expected.items():
        if ckpt.get(key) != value:
            raise ValueError(f'Incompatible checkpoint: {key}={ckpt.get(key)!r}; expected {value!r}')
    model.load_state_dict(ckpt['model_state_dict'], strict=True)
    optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    for key in ('source_symmetric_steps', 'source_symmetric_checkpoint'):
        if key in ckpt.get('config', {}):
            setattr(args, key, ckpt['config'][key])
    steps, updates = int(ckpt['total_steps']), int(ckpt['update_count'])
    if steps < 0 or updates < 0:
        raise ValueError('Invalid checkpoint counters')
    return steps, updates


def train(args, env, root=Path('.'), restored=None):
    if restored is None:
        model = make_model(args.initial_std)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        start_steps, start_updates = restore_training(args, model, optimizer)
    else:
        model, optimizer, start_steps, start_updates = restored
    target_steps = start_steps + args.steps
    tag = f'resume{start_steps}' if args.resume else 'transfer' if args.init_symmetric else 'fresh'
    name = datetime.now().strftime(f'ppo_independent_50hz_{tag}_seed{args.seed}_%Y%m%d_%H%M%S_%f')
    result_dir = root / 'results' / name
    checkpoint_dir = root / 'checkpoints' / name
    result_dir.mkdir(parents=True)
    checkpoint_dir.mkdir(parents=True)
    with (result_dir / 'config.json').open('w', encoding='utf-8') as f:
        json.dump(dict(vars(args), start_steps=start_steps, target_steps=target_steps,
                       start_updates=start_updates, restored_std=model.log_std.detach().clamp(-3,.5).exp().tolist(),
                       gamma=GAMMA, gae_lambda=GAE_LAMBDA,
                       clip_epsilon=CLIP, learning_rate=LR,
                       value_coef=VALUE_COEF, entropy_coef=ENTROPY_COEF,
                       max_grad_norm=MAX_GRAD_NORM,
                       unity_settings_note='Manually set Inspector; not verified by Python; reset sequence restarts on resume'), f, indent=2, default=str)
    recent_rewards, recent_success, recent_length, recent_standing = (deque(maxlen=100) for _ in range(4))
    steps, updates, episode = start_steps, start_updates, 0
    print(f"Start step {steps} | Target step {target_steps} | Start update {updates} | Std {model.log_std.detach().clamp(-3,.5).exp().tolist()}", flush=True)
    save_checkpoint(checkpoint_dir / 'ppo_latest.pt', model, optimizer, args, steps, updates)
    if args.init_symmetric:
        save_checkpoint(checkpoint_dir / 'ppo_initial.pt', model, optimizer, args, steps, updates)
    ep_reward = max_standing = 0.0
    ep_length = 0
    start = time.perf_counter()
    try:
        state = env.reset()
        tilt = initial_tilt(state)
        with (result_dir / 'episodes.csv').open('w', newline='', encoding='utf-8') as ef, \
             (result_dir / 'updates.csv').open('w', newline='', encoding='utf-8') as uf:
            ew = csv.writer(ef)
            ew.writerow(['episode','total_steps','reward','length','success',
                         'initial_observed_tilt','max_standing_fraction','final_elapsed_fraction'])
            uw = None
            while steps < target_steps:
                buffer = [[] for _ in range(8)]
                for _ in range(min(args.rollout, target_steps - steps)):
                    with torch.no_grad():
                        action, raw, logp, value = model.act(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
                    ns, reward, terminated, truncated, _ = env.step(expand_action(action[0].numpy()))
                    done = terminated or truncated
                    if not done:
                        check_step_time(state, ns, args)
                    with torch.no_grad():
                        next_value = model.get_value(torch.as_tensor(ns, dtype=torch.float32).unsqueeze(0)).item()
                    transition = (state.copy(), raw[0].numpy().copy(), logp.item(), value.item(),
                                  reward, next_value, float(terminated), float(done))
                    for b, v in zip(buffer, transition):
                        b.append(v)
                    steps += 1
                    ep_length += 1
                    ep_reward += reward
                    max_standing = max(max_standing, float(ns[27]))
                    state = ns
                    if done:
                        episode += 1
                        success = int(terminated and ns[27] >= .9999)
                        if max_standing * args.standing_time > float(ns[28]) * args.max_episode_time + .05:
                            raise RuntimeError("Standing time exceeds episode duration; verify Inspector settings.")
                        recent_rewards.append(ep_reward)
                        recent_success.append(success)
                        recent_length.append(ep_length)
                        recent_standing.append(max_standing)
                        ew.writerow([episode, steps, ep_reward, ep_length, success, tilt, max_standing, float(ns[28])])
                        ep_reward = max_standing = 0.0
                        ep_length = 0
                        if steps < target_steps:
                            state = env.reset()
                            tilt = initial_tilt(state)
                batch = [torch.as_tensor(np.asarray(x), dtype=torch.float32) for x in buffer]
                metrics = update_policy(model, optimizer, batch, args.epochs, args.minibatch)
                updates += 1
                row = dict(update=updates,total_steps=steps,
                           mean_reward=float(np.mean(recent_rewards)) if recent_rewards else float('nan'),
                           mean_length=float(np.mean(recent_length)) if recent_length else float('nan'),
                           success_rate=float(np.mean(recent_success)) if recent_success else float('nan'),
                           mean_max_standing_fraction=float(np.mean(recent_standing)) if recent_standing else float('nan'),
                           sps=(steps-start_steps)/max(time.perf_counter()-start, 1e-6), **metrics)
                if uw is None:
                    uw = csv.DictWriter(uf, fieldnames=list(row))
                    uw.writeheader()
                uw.writerow(row)
                ef.flush(); uf.flush()
                print(f'Update {updates:03d} | Step {steps}/{target_steps} | Reward {row["mean_reward"]:+.3f} | '
                      f'Success {row["success_rate"]:.1%} | LR diff H/K/A {metrics["hip_mean_abs_lr_difference"]:.4f}/{metrics["knee_mean_abs_lr_difference"]:.4f}/{metrics["ankle_mean_abs_lr_difference"]:.4f} | '
                      f'KL {metrics["approx_kl"]:.4f} | Clip {metrics["clip_fraction"]:.1%} | '
                      f'SPS {row["sps"]:.1f}', flush=True)
                save_checkpoint(checkpoint_dir / 'ppo_latest.pt', model, optimizer, args, steps, updates)
                if (updates - start_updates) % args.snapshot_every == 0:
                    save_checkpoint(checkpoint_dir / f'ppo_step{steps}.pt', model, optimizer, args, steps, updates)
        save_checkpoint(checkpoint_dir / 'ppo_final.pt', model, optimizer, args, steps, updates)
        print('Training completed. Episodes:', episode, flush=True)
    except KeyboardInterrupt:
        print('Interrupted. Resume from ppo_latest.pt (last completed update), or original source if no update saved.', flush=True)
        raise
    finally:
        print('Results:', result_dir, '\nCheckpoints:', checkpoint_dir, flush=True)
    return checkpoint_dir / 'ppo_final.pt'


def evaluate(args, env, root=Path('.')):
    checkpoint = torch.load(args.evaluate, map_location='cpu', weights_only=True)
    if checkpoint.get('algorithm') != 'PPO' or checkpoint.get('policy_action_size') != 6 or checkpoint.get('action_mapping') != 'independent':
        raise ValueError('Expected independent PPO checkpoint')
    model = make_model(args.initial_std)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    mode = 'stochastic' if args.stochastic else 'deterministic'
    directory = root / 'results' / 'ppo_independent_50hz_evaluation'
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / datetime.now().strftime(f'{mode}_%Y%m%d_%H%M%S_%f.csv')
    rows = []
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = None
        for episode in range(1, args.episodes + 1):
            state = env.reset()
            tilt = initial_tilt(state)
            reward_sum = max_standing = 0.0
            length = 0
            lr_sum = np.zeros(3, dtype=np.float64)
            while True:
                action, _, _, _ = model.act(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0),
                                             deterministic=not args.stochastic)
                a = expand_action(action[0].numpy())
                lr_sum += np.abs(a[:3] - a[3:])
                ns, reward, terminated, truncated, _ = env.step(a)
                if not (terminated or truncated):
                    check_step_time(state, ns, args)
                state = ns
                reward_sum += reward
                length += 1
                max_standing = max(max_standing, float(state[27]))
                if terminated or truncated:
                    break
            row = dict(episode=episode, mode=mode, seed=args.seed, checkpoint=str(args.evaluate),
                       initial_observed_tilt=tilt, reward=reward_sum, length=length,
                       duration=float(state[28]*args.max_episode_time),
                       target_standing_time=args.standing_time,
                       max_standing_fraction=max_standing, max_standing_time=max_standing*args.standing_time,
                       success=int(terminated and state[27]>=.9999),
                       **{f'{joint}_mean_abs_lr_difference': float(lr_sum[i]/length) for i,joint in enumerate(('hip','knee','ankle'))})
            if row['max_standing_time'] > row['duration'] + .12 or (row['success'] and row['duration'] + .12 < args.standing_time):
                raise RuntimeError('Standing time exceeds episode duration. Check Unity Inspector against --standing-time and --max-episode-time.')
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row)); writer.writeheader()
            writer.writerow(row); f.flush(); rows.append(row)
            print(f'Episode {episode:3d} | Reward {reward_sum:+.3f} | Standing {max_standing*args.standing_time:.2f}s | Success {row["success"]}', flush=True)
    print(f'Success rate: {np.mean([r["success"] for r in rows]):.1%}\nResults: {path}', flush=True)


def self_test():
    # Hand-computed cases: terminal, timeout/truncation, rollout boundary.
    t = lambda x: torch.tensor(x, dtype=torch.float32)
    a, ret = calculate_gae(t([1,2,3,4]),t([.5,.5,.5,.5]),t([.5,99,2,3]),
                           t([0,1,0,0]),t([0,1,1,0]),gamma=.9,lam=.8)
    torch.testing.assert_close(a,t([.95+.72*1.5,1.5,4.3,6.2]))
    torch.testing.assert_close(ret,a+.5)
    loss,_ = clipped_policy_loss(t([math.log(1.5),math.log(.5)]),t([0,0]),t([1,-1]))
    torch.testing.assert_close(loss,t(-.2))
    np.testing.assert_allclose(expand_action([.1,-.2,.3,-.4,.5,-.6]),[.1,-.2,.3,-.4,.5,-.6])
    model=make_model(.15); opt=torch.optim.Adam(model.parameters(),lr=LR)
    states=torch.randn(64,OBS_SIZE)
    action,raw,logp,values=model.act(states)
    reward=-(action[:,0]+.4*torch.sign(states[:,2])).square()
    before=model.actor[-1].weight.detach().clone()
    metrics=update_policy(model,opt,[states,raw,logp,values,reward,torch.zeros(64),
                                    torch.ones(64),torch.ones(64)],2,16)
    assert metrics['old_logp_error'] < 1e-4
    assert torch.isfinite(model.actor[-1].weight).all()
    assert not torch.equal(before,model.actor[-1].weight)
    assert metrics['optimizer_steps']==8
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'symmetric.pt'
        old = ActorCritic(obs_size=29, action_size=3, hidden_size=128)
        with torch.no_grad():
            old.log_std.copy_(torch.tensor([.08,.09,.12]).log())
        torch.save(dict(algorithm='PPO', obs_size=29, policy_action_size=3,
                        env_action_size=6, action_mapping='symmetric', total_steps=702880,
                        model_state_dict=old.state_dict()), path)
        transferred = make_model(.15)
        assert load_symmetric(path, transferred) == 702880
        torch.testing.assert_close(transferred.log_std.detach().exp(),torch.tensor([.08,.09,.12,.08,.09,.12]))
        sample, raw, lp, val = transferred.act(states)
        assert not torch.allclose(sample[:,:3], sample[:,3:])
        # Train on deliberately asymmetric toy rewards to verify output rows can diverge.
        opt = torch.optim.Adam(transferred.parameters(), lr=LR)
        reward = sample[:,0] - sample[:,3]
        update_policy(transferred,opt,[states,raw,lp,val,reward,torch.zeros(64),
                      torch.ones(64),torch.ones(64)],2,16)
        assert not torch.equal(transferred.actor[-1].weight[:3],transferred.actor[-1].weight[3:])
    print('PASS: symmetric transfer, identical initial deterministic outputs and critic, independent samples and updates.')
    print('PASS: GAE (terminal/truncation/boundary), PPO clipping, action mapping, old logp, optimizer update.', flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=100000,help='Additional environment steps for this run')
    p.add_argument('--init-symmetric',type=Path,default=None,help='Transfer 3-action PPO into independent 6-action policy; reset Adam')
    p.add_argument('--resume',type=Path,default=None,help='Restore PPO model and Adam optimizer from checkpoint')
    p.add_argument('--standing-time',type=float,default=5.0,help='Match Unity Inspector target standing time; logging only')
    p.add_argument('--max-episode-time',type=float,default=8.0,help='Match Unity Inspector max episode time; logging only')
    p.add_argument('--snapshot-every',type=int,default=5,help='Save numbered checkpoint every N new rollout updates')
    p.add_argument('--initial-std',type=float,default=.15)
    p.add_argument('--rollout',type=int,default=10240)
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--minibatch',type=int,default=128)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--time-scale',type=float,default=10)
    p.add_argument('--env',type=Path,default=None,help='Unity executable path; omit for Editor')
    p.add_argument('--no-graphics',action='store_true')
    p.add_argument('--timeout-wait',type=int,default=300)
    p.add_argument('--evaluate',type=Path,default=None,help='Explicit PPO checkpoint path')
    p.add_argument('--episodes',type=int,default=100)
    p.add_argument('--stochastic',action='store_true')
    p.add_argument('--self-test',action='store_true')
    args=p.parse_args()
    if min(args.steps,args.rollout,args.epochs,args.minibatch,args.episodes,args.snapshot_every)<1:
        p.error('Steps, rollout, epochs, minibatch and episodes must be positive')
    if not math.exp(-3)<=args.initial_std<=math.exp(.5):
        p.error('Initial std outside networks.py clamp range')
    if not math.isfinite(args.time_scale) or args.time_scale<=0:
        p.error('time-scale must be positive and finite')
    if not all(math.isfinite(x) and x > 0 for x in (args.standing_time,args.max_episode_time)):
        p.error('Standing time and episode time must be positive and finite')
    if sum(x is not None for x in (args.resume,args.evaluate,args.init_symmetric)) > 1:
        p.error('--resume, --evaluate and --init-symmetric are mutually exclusive')
    if args.init_symmetric and not args.init_symmetric.is_file():
        p.error(f'Symmetric checkpoint not found: {args.init_symmetric}')
    if args.resume and not args.resume.is_file():
        p.error(f'Resume checkpoint not found: {args.resume}')
    if args.evaluate and not args.evaluate.is_file():
        p.error(f'Checkpoint not found: {args.evaluate}')
    if args.stochastic and not args.evaluate:
        p.error('--stochastic is only for evaluation')
    if args.no_graphics and args.env is None:
        p.error('--no-graphics requires --env executable')
    if args.env and not args.env.is_file():
        p.error(f'Unity executable not found: {args.env}')
    if args.timeout_wait < 1:
        p.error('timeout-wait must be positive')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if args.self_test:
        self_test(); return
    # Restore before connecting, so incompatible checkpoints fail immediately.
    restored = None
    if args.resume:
        model = make_model(args.initial_std)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        start_steps, start_updates = restore_training(args, model, optimizer)
        restored = (model, optimizer, start_steps, start_updates)
        print(f'Resumed checkpoint: {args.resume} | Step {start_steps} -> {start_steps + args.steps} | Restored std {model.log_std.detach().clamp(-3,.5).exp().tolist()}', flush=True)
    if args.init_symmetric:
        model = make_model(args.initial_std)
        args.source_symmetric_steps = load_symmetric(args.init_symmetric, model)
        args.source_symmetric_checkpoint = str(args.init_symmetric)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        restored = (model, optimizer, 0, 0)
        print(f'Transferred symmetric checkpoint: {args.init_symmetric} | Source steps {args.source_symmetric_steps} | New independent steps start at 0 | Std [H_L,K_L,A_L,H_R,K_R,A_R] {model.log_std.detach().clamp(-3,.5).exp().tolist()}', flush=True)
    # Avoid requiring ML-Agents for --help or --self-test.
    print(f'PPO independent 50Hz | steps={args.steps} | std={args.initial_std} | seed={args.seed}',flush=True)
    from environment_independent_50hz import SDLandingEnv
    env=SDLandingEnv(file_name=str(args.env.resolve()) if args.env else None, seed=args.seed,time_scale=args.time_scale, no_graphics=args.no_graphics,timeout_wait=args.timeout_wait)
    try:
        if args.evaluate:
            evaluate(args,env)
        else:
            train(args,env,restored=restored)
    finally:
        env.close()


if __name__ == '__main__':
    main()
