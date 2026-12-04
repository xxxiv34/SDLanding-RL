import argparse
import math
import csv
import time
import random

from pathlib import Path
from collections import deque
from datetime import datetime

import numpy as np

import torch
import torch.nn.functional as F

from environment import SDLandingEnv
from networks import ActorCritic


# ==========================
# Hyperparameters
# ==========================

SEED = 42

TOTAL_STEPS = 30_000
ROLLOUT_STEPS = 128

LEARNING_RATE = 3e-4

GAMMA = 0.99

VALUE_COEF = 0.5
ENTROPY_COEF = 0.001

MAX_GRAD_NORM = 0.5

DEVICE = torch.device("cpu")

OBS_SIZE = 29
POLICY_ACTION_SIZE = 1
ENV_ACTION_SIZE = 6

# ==========================
# Return Calculation
# ==========================

def calculate_returns(
    rewards,
    next_values,
    terminated,
    done
):

    returns = torch.zeros_like(rewards)

    running_return = torch.zeros(
        (),
        device=rewards.device
    )

    for t in reversed(range(len(rewards))):

        if terminated[t]:

            # True terminal state:
            # no future reward.
            running_return = rewards[t]

        elif done[t] or t == len(rewards) - 1:

            # Interrupted episode or rollout boundary:
            # bootstrap using the next state value.
            running_return = (
                rewards[t]
                + GAMMA * next_values[t]
            )

        else:

            running_return = (
                rewards[t]
                + GAMMA * running_return
            )

        returns[t] = running_return

    return returns


# ==========================
# Training
# ==========================

def main():
    global SEED, TOTAL_STEPS
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=TOTAL_STEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--initial-std", type=float, default=0.35)
    parser.add_argument("--time-scale", type=float, default=20.0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("--steps must be positive")
    if not math.exp(-3.0) <= args.initial_std <= math.exp(0.5):
        parser.error("--initial-std must be inside the networks.py clamp range")
    if not math.isfinite(args.time_scale) or args.time_scale <= 0:
        parser.error("--time-scale must be positive and finite")
    SEED = args.seed
    TOTAL_STEPS = args.steps

    # Reproducibility
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    torch.set_num_threads(2)

    # Output directories
    run_name = datetime.now().strftime(
        f"a2c_ankle_std{args.initial_std:g}_seed{SEED}_%Y%m%d_%H%M%S_%f"
    )

    checkpoint_dir = Path("checkpoints") / run_name
    result_dir = Path("results") / run_name

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    result_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Unity environment
    env = SDLandingEnv(
        seed=SEED,
        time_scale=args.time_scale
    )

    # Actor-Critic
    model = ActorCritic(
        obs_size=OBS_SIZE,
        action_size=POLICY_ACTION_SIZE,
        hidden_size=128
    ).to(DEVICE)

    with torch.no_grad():
        model.log_std.fill_(math.log(args.initial_std))

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    def save_checkpoint(filename):

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "total_steps": total_steps,
                "update_count": update_count,
                "seed": SEED,
                "obs_size": OBS_SIZE,
                "policy_action_size": POLICY_ACTION_SIZE,
                "env_action_size": ENV_ACTION_SIZE,
                "action_mapping": "ankle_only",
                "initial_std": args.initial_std,
                "time_scale": args.time_scale
            },
            checkpoint_dir / filename
        )

    total_steps = 0
    update_count = 0

    episode_count = 0
    episode_reward = 0.0
    episode_length = 0
    max_standing_fraction = 0.0

    recent_rewards = deque(maxlen=100)
    recent_lengths = deque(maxlen=100)
    recent_success = deque(maxlen=100)

    try:

        state = env.reset()
        initial_observed_tilt = observed_tilt(state)

        start_time = time.perf_counter()

        with open(
            result_dir / "episodes.csv",
            "w",
            newline=""
        ) as episode_file, open(
            result_dir / "updates.csv",
            "w",
            newline=""
        ) as update_file:

            episode_writer = csv.writer(episode_file)
            update_writer = csv.writer(update_file)

            episode_writer.writerow([
                "episode",
                "total_steps",
                "reward",
                "length",
                "success",
                "initial_observed_tilt",
                "max_standing_fraction",
                "final_elapsed_fraction"
            ])

            update_writer.writerow([
                "update",
                "total_steps",
                "mean_reward",
                "mean_length",
                "success_rate",
                "actor_loss",
                "critic_loss",
                "entropy",
                "sps",
                "actor_grad_norm_preclip",
                "critic_grad_norm_preclip",
                "log_std_grad_norm_preclip",
                "ankle_std_postupdate",
                "mean_abs_policy_mean_action",
                "mean_abs_sampled_action",
                "advantage_std",
                "actor_parameter_delta"
            ])

            while total_steps < TOTAL_STEPS:

                # ======================
                # 1. Collect rollout
                # ======================

                states = []
                raw_actions = []
                rewards = []
                next_states = []
                terminated_flags = []
                done_flags = []

                rollout_size = min(
                    ROLLOUT_STEPS,
                    TOTAL_STEPS - total_steps
                )

                for _ in range(rollout_size):

                    state_tensor = torch.as_tensor(
                        state,
                        dtype=torch.float32,
                        device=DEVICE
                    ).unsqueeze(0)

                    
                    action, raw_action, _, _ = model.act(
                        state_tensor
                    )

                    # Policy output: 1 dimension
                    policy_action = (
                        action.squeeze(0)
                        .cpu()
                        .numpy()
                    )

                    # Environment input: 6 dimensions
                    env_action = expand_ankle_action(
                        policy_action
                    )

                    next_state, reward, terminated, truncated, info = (
                        env.step(env_action)
                    )


                    done = terminated or truncated

                    # Store transition
                    states.append(state.copy())

                    raw_actions.append(
                        raw_action.squeeze(0)
                        .cpu()
                        .numpy()
                    )

                    rewards.append(reward)
                    next_states.append(next_state.copy())
                    terminated_flags.append(terminated)
                    done_flags.append(done)

                    total_steps += 1

                    episode_reward += reward
                    episode_length += 1
                    max_standing_fraction = max(
                        max_standing_fraction, float(next_state[27])
                    )

                    state = next_state

                    # Episode finished
                    if done:

                        episode_count += 1

                        # Observation 27:
                        # standingTime / targetStandingTime
                        success = int(
                            terminated
                            and next_state[27] >= 0.9999
                        )

                        recent_rewards.append(
                            episode_reward
                        )

                        recent_lengths.append(
                            episode_length
                        )

                        recent_success.append(success)

                        episode_writer.writerow([
                            episode_count,
                            total_steps,
                            episode_reward,
                            episode_length,
                            success,
                            initial_observed_tilt,
                            max_standing_fraction,
                            float(next_state[28])
                        ])

                        episode_reward = 0.0
                        episode_length = 0
                        max_standing_fraction = 0.0

                        state = env.reset()
                        initial_observed_tilt = observed_tilt(state)

                # ======================
                # 2. Convert to tensors
                # ======================

                states = torch.as_tensor(
                    np.asarray(states),
                    dtype=torch.float32,
                    device=DEVICE
                )

                raw_actions = torch.as_tensor(
                    np.asarray(raw_actions),
                    dtype=torch.float32,
                    device=DEVICE
                )

                rewards = torch.as_tensor(
                    rewards,
                    dtype=torch.float32,
                    device=DEVICE
                )

                next_states = torch.as_tensor(
                    np.asarray(next_states),
                    dtype=torch.float32,
                    device=DEVICE
                )

                # ======================
                # 3. Calculate returns
                # ======================

                with torch.no_grad():

                    next_values = model.get_value(
                        next_states
                    )

                    returns = calculate_returns(
                        rewards,
                        next_values,
                        terminated_flags,
                        done_flags
                    )

                # ======================
                # 4. Evaluate actions
                # ======================

                log_probs, entropy, values = (
                    model.evaluate_actions(
                        states,
                        raw_actions
                    )
                )

                advantages = (
                    returns - values.detach()
                )

                # ======================
                # 5. Calculate losses
                # ======================

                actor_loss = -(
                    log_probs * advantages
                ).mean()

                critic_loss = F.mse_loss(
                    values,
                    returns
                )

                entropy_bonus = entropy.mean()

                loss = (
                    actor_loss
                    + VALUE_COEF * critic_loss
                    - ENTROPY_COEF * entropy_bonus
                )

                if not torch.isfinite(loss).item():

                    raise RuntimeError(
                        "NaN or Infinity in training loss"
                    )

                # ======================
                # 6. Update parameters
                # ======================

                optimizer.zero_grad()

                loss.backward()

                actor_grad = grad_norm(model.actor.parameters())
                critic_grad = grad_norm(model.critic.parameters())
                std_grad = grad_norm([model.log_std])

                with torch.no_grad():
                    actor_before = torch.cat([
                        p.detach().flatten().clone()
                        for p in model.actor.parameters()
                    ])
                    mean_abs_action = torch.tanh(
                        model.actor(states)
                    ).abs().mean().item()
                    sampled_abs_action = torch.tanh(
                        raw_actions
                    ).abs().mean().item()
                    advantage_std = advantages.std(unbiased=False).item()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    MAX_GRAD_NORM,
                    error_if_nonfinite=True
                )

                optimizer.step()

                with torch.no_grad():
                    actor_after = torch.cat([
                        p.detach().flatten()
                        for p in model.actor.parameters()
                    ])
                    actor_delta = (actor_after - actor_before).norm().item()
                    ankle_std = model.log_std.clamp(-3.0, 0.5).exp().item()

                update_count += 1

                # ======================
                # 7. Logging
                # ======================

                elapsed = (
                    time.perf_counter() - start_time
                )

                sps = total_steps / elapsed

                mean_reward = (
                    float(np.mean(recent_rewards))
                    if recent_rewards else float("nan")
                )

                mean_length = (
                    float(np.mean(recent_lengths))
                    if recent_lengths else float("nan")
                )

                success_rate = (
                    float(np.mean(recent_success))
                    if recent_success else float("nan")
                )

                update_writer.writerow([
                    update_count,
                    total_steps,
                    mean_reward,
                    mean_length,
                    success_rate,
                    actor_loss.item(),
                    critic_loss.item(),
                    entropy_bonus.item(),
                    sps,
                    actor_grad,
                    critic_grad,
                    std_grad,
                    ankle_std,
                    mean_abs_action,
                    sampled_abs_action,
                    advantage_std,
                    actor_delta
                ])

                episode_file.flush()
                update_file.flush()

                print(
                    f"Update: {update_count:04d} | "
                    f"Step: {total_steps:06d}/{TOTAL_STEPS} | "
                    f"Reward: {mean_reward:+.3f} | "
                    f"Length: {mean_length:.1f} | "
                    f"Success: {success_rate:.1%} | "
                    f"SPS: {sps:.1f} | Std: {ankle_std:.3f} | "
                    f"ActorGrad: {actor_grad:.4f}"
                )

                # ======================
                # 8. Save checkpoint
                # ======================

                if update_count % 20 == 0:

                    save_checkpoint("a2c_latest.pt")

        save_checkpoint("a2c_final.pt")

        print("\nTraining completed!")
        print("Total episodes:", episode_count)
        print("Checkpoint:", checkpoint_dir)
        print("Results:", result_dir)

    except KeyboardInterrupt:

        save_checkpoint("a2c_interrupted.pt")

        print("\nTraining interrupted.")
        print("Checkpoint saved.")

    finally:

        env.close()

def observed_tilt(state):
    return float(np.degrees(np.arctan2(state[2], state[3])))


def grad_norm(parameters):
    squared = sum(
        p.grad.detach().square().sum().item()
        for p in parameters if p.grad is not None
    )
    return math.sqrt(squared)


def expand_ankle_action(action):
    action = np.asarray(action, dtype=np.float32)
    if action.shape != (1,) or not np.isfinite(action).all():
        raise ValueError(f"Invalid ankle action: {action}")
    ankle = float(action[0])
    return np.array([0.0, 0.0, ankle, 0.0, 0.0, ankle],
                    dtype=np.float32)


if __name__ == "__main__":
    main()
