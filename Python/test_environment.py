
import time
import numpy as np

from environment import SDLandingEnv


SEED = 42
TEST_STEPS = 500


def main():

    rng = np.random.default_rng(SEED)

    env = SDLandingEnv(
        seed=SEED,
        time_scale=20.0
    )

    try:

        state = env.reset()

        print("\nInitial State Shape:", state.shape)
        print("Initial State:", state)

        episode_count = 0
        episode_reward = 0.0
        episode_length = 0

        episode_rewards = []
        episode_lengths = []

        start_time = time.perf_counter()

        for step in range(1, TEST_STEPS + 1):

            # Random action
            action = rng.uniform(
                -1.0,
                1.0,
                size=env.action_size
            ).astype(np.float32)

            # Interact with Unity
            next_state, reward, terminated, truncated, info = (
                env.step(action)
            )

            done = terminated or truncated

            episode_reward += reward
            episode_length += 1

            # Update current state
            state = next_state

            # Episode finished
            if done:

                episode_count += 1

                episode_rewards.append(
                    episode_reward
                )

                episode_lengths.append(
                    episode_length
                )

                print(
                    f"Episode {episode_count:03d} | "
                    f"Reward: {episode_reward:.4f} | "
                    f"Length: {episode_length} | "
                    f"Terminated: {terminated} | "
                    f"Truncated: {truncated}"
                )

                episode_reward = 0.0
                episode_length = 0

                if step < TEST_STEPS:
                    state = env.reset()

            if step % 100 == 0:

                elapsed = (
                    time.perf_counter() - start_time
                )

                sps = step / elapsed

                print(
                    f"\nStep: {step}/{TEST_STEPS} | "
                    f"SPS: {sps:.1f}\n"
                )

        elapsed = time.perf_counter() - start_time

        print("\n========== Test Result ==========")
        print("Total Steps:", TEST_STEPS)
        print("Finished Episodes:", episode_count)
        print(f"Elapsed Time: {elapsed:.2f}s")
        print(f"Steps per Second: {TEST_STEPS / elapsed:.2f}")

        if episode_rewards:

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

        print("\nEnvironment test completed!")

    finally:

        env.close()


if __name__ == "__main__":
    main()
