"""Shared feature extractors and PPO head configuration."""

import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from fastkan import FastKAN


class FastKANFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim: int, num_grids: int = 16):
        super().__init__(observation_space, features_dim)
        in_dim = int(np.prod(observation_space.shape))
        self.net = nn.Sequential(
            FastKAN([in_dim, 128, features_dim], grid_min=-10.0, grid_max=10.0, num_grids=num_grids),
            nn.ReLU(),
        )

    def forward(self, obs: th.Tensor) -> th.Tensor:
        return self.net(obs)


def parameter_matched_mlp_width(input_dim, features_dim=128, kan_width=128, num_grids=16):
    kan_params = (
        (num_grids + 1) * kan_width * (input_dim + features_dim)
        + 2 * (input_dim + kan_width) + kan_width + features_dim
    )
    return round((kan_params - features_dim) / (input_dim + features_dim + 1))


class MLPFeatureExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, features_dim, hidden_dim=128):
        super().__init__(observation_space, features_dim)
        in_dim = int(np.prod(observation_space.shape))
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, features_dim),
            nn.ReLU(),
        )

    def forward(self, obs):
        return self.net(obs)


def fastkan_policy_kwargs() -> dict:
    return dict(
        features_extractor_class=FastKANFeatureExtractor,
        features_extractor_kwargs=dict(features_dim=128, num_grids=16),
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
        activation_fn=nn.ReLU,
    )
