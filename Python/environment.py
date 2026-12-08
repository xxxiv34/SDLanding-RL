
import numpy as np

from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from mlagents_envs.side_channel.engine_configuration_channel import (
    EngineConfigurationChannel
)


class SDLandingEnv:

    def __init__(
        self,
        file_name=None,
        seed=42,
        time_scale=20.0,
        no_graphics=False,
        additional_args=None
    ):
        self.obs_size = 29
        self.action_size = 6

        self.behavior_name = None
        self.agent_id = None
        self.needs_reset = True
        self.started = False

        # Engine configuration
        self.engine_channel = EngineConfigurationChannel()

        self.engine_channel.set_configuration_parameters(
            time_scale=time_scale,
            quality_level=0,
            target_frame_rate=-1
        )

        # Connect to Unity
        print("Waiting for Unity...")

        self.env = UnityEnvironment(
            file_name=file_name,
            seed=seed,
            no_graphics=no_graphics,
            timeout_wait=300,
            side_channels=[self.engine_channel],
            additional_args=additional_args
        )

    def _initialize_behavior(self):

        behaviors = list(self.env.behavior_specs)

        if len(behaviors) != 1:
            raise RuntimeError(
                f"Expected one behavior: {behaviors}"
            )

        self.behavior_name = behaviors[0]

        spec = self.env.behavior_specs[
            self.behavior_name
        ]

        if (
            len(spec.observation_specs) != 1
            or spec.observation_specs[0].shape
            != (self.obs_size,)
        ):
            raise ValueError("Invalid observation size")

        if (
            spec.action_spec.continuous_size
            != self.action_size
            or spec.action_spec.discrete_size != 0
        ):
            raise ValueError("Invalid action size")

        print("Connected to Unity!")
        print("Behavior:", self.behavior_name)
        print("Observation Size:", self.obs_size)
        print("Action Size:", self.action_size)

    def _get_observation(self, steps):

        observation = np.asarray(
            steps.obs[0][0],
            dtype=np.float32
        ).copy()

        if observation.shape != (self.obs_size,):
            raise ValueError("Invalid observation shape")

        if not np.isfinite(observation).all():
            raise ValueError(
                "Observation contains NaN or Infinity"
            )

        return observation

    def _get_reward(self, steps):

        reward = float(steps.reward[0])

        if not np.isfinite(reward):
            raise ValueError("Invalid reward")

        return reward

    def _get_steps(self):

        decision_steps, terminal_steps = (
            self.env.get_steps(self.behavior_name)
        )

        if (
            len(decision_steps) > 1
            or len(terminal_steps) > 1
        ):
            raise RuntimeError(
                "This wrapper supports one agent only"
            )

        return decision_steps, terminal_steps

    def reset(self):

        # Reset the Unity environment only on first use.
        if not self.started:

            self.env.reset()
            self._initialize_behavior()

            self.started = True

        elif not self.needs_reset:

            raise RuntimeError(
                "The current episode is still active"
            )

        # Unity automatically starts the next episode.
        # Wait until the agent requests a new action.
        for _ in range(1000):

            decision_steps, _ = self._get_steps()

            if len(decision_steps) > 0:

                self.agent_id = int(
                    decision_steps.agent_id[0]
                )

                self.needs_reset = False

                return self._get_observation(
                    decision_steps
                )

            self.env.step()

        raise RuntimeError("No initial decision received")

    def step(self, action):

        if self.needs_reset:
            raise RuntimeError(
                "Call reset() before step()"
            )

        action = np.asarray(
            action,
            dtype=np.float32
        )

        # Validate action
        if action.shape != (self.action_size,):
            raise ValueError(
                f"Invalid action shape: {action.shape}"
            )

        if not np.isfinite(action).all():
            raise ValueError(
                "Action contains NaN or Infinity"
            )

        if np.any(action < -1.0) or np.any(action > 1.0):
            raise ValueError("Action must be in [-1, 1]")

        # Convert (6,) to (1, 6)
        action = action.reshape(1, self.action_size)

        # Send action to Unity
        self.env.set_actions(
            self.behavior_name,
            ActionTuple(continuous=action)
        )

        for _ in range(1000):

            self.env.step()

            decision_steps, terminal_steps = (
                self._get_steps()
            )

            # 1. Episode finished
            if len(terminal_steps) > 0:

                if self.agent_id != int(
                    terminal_steps.agent_id[0]
                ):
                    raise RuntimeError("Agent ID mismatch")

                observation = self._get_observation(
                    terminal_steps
                )

                reward = self._get_reward(
                    terminal_steps
                )

                truncated = bool(
                    terminal_steps.interrupted[0]
                )

                terminated = not truncated

                info = {
                    "agent_id": self.agent_id,
                    "interrupted": truncated
                }

                self.needs_reset = True

                return (
                    observation,
                    reward,
                    terminated,
                    truncated,
                    info
                )

            # 2. Episode is still running
            if len(decision_steps) > 0:

                if self.agent_id != int(
                    decision_steps.agent_id[0]
                ):
                    raise RuntimeError("Agent ID mismatch")

                observation = self._get_observation(
                    decision_steps
                )

                reward = self._get_reward(
                    decision_steps
                )

                info = {
                    "agent_id": self.agent_id
                }

                return (
                    observation,
                    reward,
                    False,
                    False,
                    info
                )

        raise RuntimeError("No agent response received")

    def close(self):

        self.env.close()

        print("Unity environment closed.")
