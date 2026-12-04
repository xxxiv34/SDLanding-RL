
import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from environment import SDLandingEnv


def get_body_state(state):
    # Forward tilt is positive.
    tilt = np.degrees(
        np.arctan2(state[2], state[3])
    )

    # Convert Unity angular velocity to
    # signed tilt velocity in degrees/sec.
    tilt_velocity = -np.degrees(
        state[6] * 10.0
    )

    grounded = (
        state[25] > 0.5 or
        state[26] > 0.5
    )

    return tilt, tilt_velocity, grounded


class FeedbackController:

    def __init__(
        self,
        kp=2.0,
        kd=0.25,
        sign=-1,
        angle_limit=20.0
    ):
        self.kp = kp
        self.kd = kd
        self.sign = sign
        self.angle_limit = angle_limit

    def act(self, state):
        action = np.zeros(6, dtype=np.float32)

        tilt, tilt_velocity, grounded = (
            get_body_state(state)
        )

        # Maintain the default pose while airborne.
        if not grounded:
            return action, 0.0

        # Outer PD balance controller.
        ankle_target = self.sign * (
            self.kp * tilt +
            self.kd * tilt_velocity
        )

        ankle_target = float(np.clip(
            ankle_target,
            -self.angle_limit,
            self.angle_limit
        ))

        # Ankle limits: -35 to +35 degrees.
        ankle_action = ankle_target / 35.0

        # Action order:
        # Hip L, Knee L, Ankle L,
        # Hip R, Knee R, Ankle R

        action[2] = ankle_action
        action[5] = ankle_action

        return action, ankle_target


def save_csv(path, rows):
    if not rows:
        return

    with open(
        path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=list(rows[0].keys())
        )

        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--episodes", type=int, default=5
    )

    parser.add_argument(
        "--time-scale", type=float, default=1.0
    )

    parser.add_argument(
        "--seed", type=int, default=123
    )

    parser.add_argument(
        "--kp", type=float, default=2.0
    )

    parser.add_argument(
        "--kd", type=float, default=0.25
    )

    parser.add_argument(
        "--sign", type=int,
        choices=[-1, 1], default=-1
    )

    parser.add_argument(
        "--angle-limit", type=float, default=20.0
    )

    args = parser.parse_args()

    if args.episodes < 1:
        parser.error("episodes must be positive")

    if not 0 < args.angle_limit <= 35:
        parser.error("angle-limit must be in (0, 35]")

    controller = FeedbackController(
        kp=args.kp,
        kd=args.kd,
        sign=args.sign,
        angle_limit=args.angle_limit
    )

    print("=" * 50)
    print("PD Feedback Controller Evaluation")
    print("Kp:", args.kp)
    print("Kd:", args.kd)
    print("Sign:", args.sign)
    print("Angle Limit:", args.angle_limit)
    print("=" * 50)

    env = SDLandingEnv(
        seed=args.seed,
        time_scale=args.time_scale
    )

    episode_rows = []
    trace_rows = []

    try:
        for episode in range(1, args.episodes + 1):

            state = env.reset()

            episode_reward = 0.0
            episode_length = 0
            max_standing_time = 0.0
            max_tilt = 0.0

            done = False

            while not done:

                action, ankle_target = (
                    controller.act(state)
                )

                tilt, tilt_velocity, grounded = (
                    get_body_state(state)
                )

                (
                    next_state,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = env.step(action)

                done = terminated or truncated

                next_tilt, _, _ = (
                    get_body_state(next_state)
                )

                episode_reward += reward
                episode_length += 1

                standing_time = float(
                    next_state[27] * 5.0
                )

                duration = float(
                    next_state[28] * 8.0
                )

                max_standing_time = max(
                    max_standing_time,
                    standing_time
                )

                max_tilt = max(
                    max_tilt,
                    abs(tilt),
                    abs(next_tilt)
                )

                # Detailed trace for the first episode.
                if episode == 1:

                    trace_rows.append({
                        "step": episode_length,
                        "time": float(state[28] * 8),
                        "tilt": float(tilt),
                        "tilt_velocity": float(
                            tilt_velocity
                        ),
                        "grounded": int(grounded),
                        "ankle_target": ankle_target,
                        "ankle_action": float(action[2]),
                        "ankle_L": float(state[13] * 180),
                        "ankle_R": float(state[22] * 180),
                        "next_tilt": float(next_tilt),
                        "next_ankle_L": float(
                            next_state[13] * 180
                        ),
                        "next_ankle_R": float(
                            next_state[22] * 180
                        ),
                        "standing_time": standing_time,
                        "reward": reward,
                        "done": int(done)
                    })

                    print(
                        f"t={duration:.2f}s | "
                        f"Tilt={tilt:+.2f} deg | "
                        f"TiltVel={tilt_velocity:+.2f} | "
                        f"Target={ankle_target:+.2f} deg | "
                        f"NextTilt={next_tilt:+.2f} deg | "
                        f"Standing={standing_time:.2f}s"
                    )

                state = next_state

            success = int(
                terminated and state[27] >= 0.9999
            )

            episode_rows.append({
                "episode": episode,
                "mode": "feedback",
                "seed": args.seed,
                "kp": args.kp,
                "kd": args.kd,
                "sign": args.sign,
                "angle_limit": args.angle_limit,
                "reward": episode_reward,
                "length": episode_length,
                "duration": duration,
                "max_standing_time": max_standing_time,
                "max_tilt": max_tilt,
                "success": success
            })

            print(
                f"Episode {episode:3d} | "
                f"Reward={episode_reward:+.4f} | "
                f"Duration={duration:.2f}s | "
                f"Standing={max_standing_time:.2f}s | "
                f"Success={success}"
            )

    finally:
        env.close()

    # Save evaluation results.
    output_dir = Path("results/feedback")
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    run_name = (
        f"feedback_kp{args.kp}"
        f"_kd{args.kd}"
        f"_sign{args.sign}"
        f"_{timestamp}"
    )

    result_path = output_dir / f"{run_name}.csv"
    trace_path = output_dir / f"{run_name}_trace.csv"

    save_csv(result_path, episode_rows)
    save_csv(trace_path, trace_rows)

    print("\n" + "=" * 50)
    print("Evaluation Summary")
    print("=" * 50)

    for key in [
        "reward",
        "length",
        "duration",
        "max_standing_time",
        "max_tilt"
    ]:
        values = [r[key] for r in episode_rows]

        print(f"Mean {key}: {np.mean(values):.4f}")

    success_rate = np.mean([
        r["success"] for r in episode_rows
    ])

    print(f"Success Rate: {success_rate * 100:.1f}%")
    print("Results:", result_path)
    print("Trace:", trace_path)


if __name__ == "__main__":
    main()
