
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Normal


class ActorCritic(nn.Module):

    def __init__(
        self,
        obs_size=29,
        action_size=6,
        hidden_size=128
    ):
        super().__init__()

        # Actor Network
        self.actor = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.Tanh(),

            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),

            nn.Linear(hidden_size, action_size)
        )

        # Learnable log standard deviation
        self.log_std = nn.Parameter(
            torch.full(
                (action_size,),
                math.log(0.35)
            )
        )

        # Critic Network
        self.critic = nn.Sequential(
            nn.Linear(obs_size, hidden_size),
            nn.Tanh(),

            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),

            nn.Linear(hidden_size, 1)
        )

        self._initialize_weights()

    def _initialize_weights(self):

        for module in self.modules():

            if isinstance(module, nn.Linear):

                nn.init.orthogonal_(
                    module.weight,
                    gain=math.sqrt(2)
                )

                nn.init.zeros_(module.bias)

        # Small initial Actor output
        nn.init.orthogonal_(
            self.actor[-1].weight,
            gain=0.01
        )

        nn.init.orthogonal_(
            self.critic[-1].weight,
            gain=1.0
        )

    def get_distribution(self, state):

        mean = self.actor(state)

        log_std = self.log_std.clamp(
            min=-3.0,
            max=0.5
        )

        std = log_std.exp().expand_as(mean)

        return Normal(mean, std)

    def get_value(self, state):

        return self.critic(state).squeeze(-1)

    def get_log_prob(self, distribution, raw_action):

        # Gaussian log probability
        log_prob = distribution.log_prob(
            raw_action
        )

        # Stable correction for tanh transformation
        correction = 2.0 * (
            math.log(2.0)
            - raw_action
            - F.softplus(-2.0 * raw_action)
        )

        return (
            log_prob - correction
        ).sum(dim=-1)

    @torch.no_grad()
    def act(self, state, deterministic=False):

        distribution = self.get_distribution(state)

        if deterministic:
            raw_action = distribution.mean
        else:
            raw_action = distribution.sample()

        action = torch.tanh(raw_action)

        log_prob = self.get_log_prob(
            distribution,
            raw_action
        )

        value = self.get_value(state)

        return action, raw_action, log_prob, value

    def evaluate_actions(self, states, raw_actions):

        distribution = self.get_distribution(states)

        log_probs = self.get_log_prob(
            distribution,
            raw_actions
        )

        # Entropy of the underlying Gaussian
        entropy = distribution.entropy().sum(dim=-1)

        values = self.get_value(states)

        return log_probs, entropy, values
