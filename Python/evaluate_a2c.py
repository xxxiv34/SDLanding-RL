
import argparse
import csv

from pathlib import Path
from datetime import datetime

import numpy as np
import torch

from environment import SDLandingEnv
from networks import ActorCritic


def main():

    # ==========================
    # Evaluation Settings
    # ==========================

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=[
            "deterministic",
            "stochastic",
            "random",
            "zero",
            "probe"
        ],
        default="deterministic"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=5
    )

    parser.add_argument(
        "--time-scale",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=123
    )

    parser.add_argument(
        "--probe-std",
        type=float,
        default=0.35
    )

    args = parser.parse_args()

    if args.episodes <= 0 or args.time_scale <= 0:
        raise ValueError(
            "Episodes and time scale must be positive"
        )

    rng = np.random.default_rng(args.seed)

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)

    device = torch.device("cpu")

    # ==========================
    # Load Trained Model
    # ==========================

    model = None
    checkpoint_path = None

    if args.mode in ["deterministic", "stochastic"]:

        if args.checkpoint is not None:

            checkpoint_path = Path(args.checkpoint)

        else:

            checkpoints = list(
                Path("checkpoints").rglob("a2c_final.pt")
            )

            if not checkpoints:
                raise FileNotFoundError(
                    "a2c_final.pt not found"
                )

            checkpoint_path = max(
                checkpoints,
                key=lambda p: p.stat().st_mtime
            )

        model = ActorCritic(
            obs_size=29,
            action_size=6
        ).to(device)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        policy_action_size = checkpoint.get(
            "policy_action_size", 6
        )

        model = ActorCritic(
            obs_size=29,
            action_size=policy_action_size,
            hidden_size=128
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.eval()

        print("Model:", checkpoint_path)

        print(
            "Training Steps:",
            checkpoint["total_steps"]
        )

        print(
            "Learned Std:",
            model.log_std.detach()
            .clamp(-3.0, 0.5)
            .exp()
            .cpu()
            .numpy()
        )

    # ==========================
    # Connect to Unity
    # ==========================

    print("Evaluation Mode:", args.mode)

    env = SDLandingEnv(
        seed=args.seed,
        time_scale=args.time_scale
    )

    episode_rewards = []
    episode_lengths = []
    episode_successes = []
    episode_durations = []
    episode_standing_times = []

    # ==========================
    # Evaluation
    # ==========================

    try:

        for episode in range(1, args.episodes + 1):

            state = env.reset()

            episode_reward = 0.0
            episode_length = 0
            max_standing_time = 0.0

            done = False

            while not done:

                # Select action
                if args.mode == "zero":

                    action = np.zeros(
                        env.action_size,
                        dtype=np.float32
                    )

                elif args.mode == "random":

                    action = rng.uniform(
                        -1.0,
                        1.0,
                        size=env.action_size
                    ).astype(np.float32)

                elif args.mode == "probe":

                    raw_action = rng.normal(
                        loc=0.0,
                        scale=args.probe_std,
                        size=env.action_size
                    )

                    action = np.tanh(
                        raw_action
                    ).astype(np.float32)

                else:

                    state_tensor = torch.as_tensor(
                        state,
                        dtype=torch.float32,
                        device=device
                    ).unsqueeze(0)

                    action_tensor, _, _, _ = model.act(
                        state_tensor,
                        deterministic=(
                            args.mode == "deterministic"
                        )
                    )

                    action = (
                        action_tensor.squeeze(0)
                        .cpu()
                        .numpy()
                    )

                    if policy_action_size == 3:
                        action = np.tile(action, 2)
                    elif policy_action_size == 1:
                        ankle = float(action[0])

                        action = np.array([
                            0.0, 0.0, ankle,
                            0.0, 0.0, ankle
                        ], dtype=np.float32)

                # Unity simulation
                (
                    next_state,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(action)

                done = terminated or truncated

                episode_reward += reward
                episode_length += 1

                # Joint stability debugging
                if episode == 1:

                    tilt = np.degrees(
                        np.arctan2(next_state[2], next_state[3])
                    )

                    hip_l = next_state[7] * 180
                    knee_l = next_state[10] * 180
                    ankle_l = next_state[13] * 180

                    hip_r = next_state[16] * 180
                    knee_r = next_state[19] * 180
                    ankle_r = next_state[22] * 180

                    elapsed = next_state[28] * 8.0

                    print(
                        f"Time: {elapsed:.2f}s | "
                        f"Tilt: {tilt:+.2f} | "
                        f"Hip L/R: {hip_l:+.2f}/{hip_r:+.2f} | "
                        f"Knee L/R: {knee_l:+.2f}/{knee_r:+.2f} | "
                        f"Ankle L/R: {ankle_l:+.2f}/{ankle_r:+.2f}"
                    )

                # Observation 27:
                # standingTime / targetStandingTime
                standing_time = float(
                    next_state[27] * 5.0
                )

                max_standing_time = max(
                    max_standing_time,
                    standing_time
                )

                state = next_state

            # ======================
            # Episode Result
            # ======================

            success = int(
                terminated
                and state[27] >= 0.9999
            )

            # Observation 28:
            # elapsedTime / maxEpisodeTime
            duration = float(state[28] * 8.0)

            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)
            episode_successes.append(success)
            episode_durations.append(duration)
            episode_standing_times.append(
                max_standing_time
            )

            print(
                f"Episode: {episode:03d} | "
                f"Reward: {episode_reward:+.4f} | "
                f"Length: {episode_length} | "
                f"Duration: {duration:.2f}s | "
                f"Standing: {max_standing_time:.2f}s | "
                f"Success: {bool(success)}"
            )

        # ==========================
        # Summary
        # ==========================

        print("\n========== Evaluation ==========")

        print("Mode:", args.mode)
        print("Episodes:", args.episodes)

        print(
            f"Mean Reward: "
            f"{np.mean(episode_rewards):.4f}"
        )

        print(
            f"Best Reward: "
            f"{np.max(episode_rewards):.4f}"
        )

        print(
            f"Mean Episode Length: "
            f"{np.mean(episode_lengths):.2f}"
        )

        print(
            f"Mean Duration: "
            f"{np.mean(episode_durations):.2f}s"
        )

        print(
            f"Mean Max Standing Time: "
            f"{np.mean(episode_standing_times):.2f}s"
        )

        print(
            f"Best Standing Time: "
            f"{np.max(episode_standing_times):.2f}s"
        )

        print(
            f"Success Rate: "
            f"{np.mean(episode_successes):.1%}"
        )

        if args.mode == "probe":
            print("Probe Std:", args.probe_std)

        # ==========================
        # Save Results
        # ==========================

        result_dir = Path("results") / "evaluation"

        result_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        result_path = result_dir / (
            f"{args.mode}_{timestamp}.csv"
        )

        with open(
            result_path,
            "w",
            newline=""
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "episode",
                "mode",
                "seed",
                "checkpoint",
                "reward",
                "length",
                "duration",
                "max_standing_time",
                "success"
            ])

            for i in range(args.episodes):

                writer.writerow([
                    i + 1,
                    args.mode,
                    args.seed,
                    str(checkpoint_path or ""),
                    episode_rewards[i],
                    episode_lengths[i],
                    episode_durations[i],
                    episode_standing_times[i],
                    episode_successes[i]
                ])

        print("\nResults saved:", result_path)
        print("Evaluation completed!")

    finally:

        env.close()


if __name__ == "__main__":
    main()
