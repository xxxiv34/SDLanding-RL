
import numpy as np

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import (
    EngineConfigurationChannel
)

OBS_SIZE = 29
ACTION_SIZE = 6
TEST_STEPS = 500
SEED = 42

def main():

    rng = np.random.default_rng(SEED)

    # Connect to Unity Editor
    print("Waiting for Unity...")

    engine_channel = EngineConfigurationChannel()

    engine_channel.set_configuration_parameters(
        time_scale=20.0,
        quality_level=0,
        target_frame_rate=-1
    )

    env = UnityEnvironment(
        file_name=None,
        seed=SEED,
        timeout_wait=120,
        side_channels=[engine_channel]
    )

    try:
        # Initialize environment
        env.reset()

        behavior_name = next(iter(env.behavior_specs))
        spec = env.behavior_specs[behavior_name]

        print("\nConnected to Unity!")
        print("Behavior:", behavior_name)
        print("Observation:", spec.observation_specs[0].shape)
        print("Action:", spec.action_spec.continuous_size)

        # Validate observation and action dimensions
        assert spec.observation_specs[0].shape == (OBS_SIZE,)
        assert spec.action_spec.continuous_size == ACTION_SIZE

        episode_count = 0
        episode_rewards = {}

        # Interaction loop
        for step in range(TEST_STEPS + 1):

            decision_steps, terminal_steps = env.get_steps(
                behavior_name
            )

            # Check for NaN and Infinity
            assert np.isfinite(decision_steps.obs[0]).all()
            assert np.isfinite(decision_steps.reward).all()

            assert np.isfinite(terminal_steps.obs[0]).all()
            assert np.isfinite(terminal_steps.reward).all()

            # Process completed episodes
            for i, agent_id in enumerate(
                terminal_steps.agent_id
            ):
                reward = float(terminal_steps.reward[i])

                total_reward = (
                    episode_rewards.pop(agent_id, 0.0)
                    + reward
                )

                episode_count += 1

                print(
                    f"Episode {episode_count:03d} | "
                    f"Reward: {total_reward:.4f}"
                )

            # Process active agents
            for i, agent_id in enumerate(
                decision_steps.agent_id
            ):
                reward = float(decision_steps.reward[i])

                episode_rewards[agent_id] = (
                    episode_rewards.get(agent_id, 0.0)
                    + reward
                )

            if step == TEST_STEPS:
                break

            if len(decision_steps) > 0:

                observations = decision_steps.obs[0]

                # Generate random continuous actions
                actions = rng.uniform(
                    -1.0,
                    1.0,
                    size=(len(decision_steps), ACTION_SIZE)
                ).astype(np.float32)

                # Send actions to Unity
                env.set_actions(
                    behavior_name,
                    ActionTuple(continuous=actions)
                )

                # Debug output
                if step % 10 == 0:
                    print(
                        f"\nStep {step:05d} | "
                        f"Obs: {observations.shape} | "
                        f"Action: {actions.shape}"
                    )

                    print("State:", observations[0])
                    print("Action:", actions[0])

            # Advance simulation
            env.step()

        print("\nConnection test completed!")
        print("Finished episodes:", episode_count)

    finally:
        env.close()


if __name__ == "__main__":
    main()
