"""LSTM Q-network used by the Stable-Baselines3 DQN agents."""

import torch.nn as nn
from stable_baselines3.dqn.policies import DQNPolicy


class LSTMFeatureExtractor(nn.Module):
    """
    Custom LSTM feature extractor matching the original keras-rl model architecture.
    """

    def __init__(self, observation_space, features_dim=512):
        super(LSTMFeatureExtractor, self).__init__()
        # observation_space.shape is (51, 10, 2)
        # Reshape to (51, 20) for LSTM input
        if len(observation_space.shape) == 3:
            input_size = observation_space.shape[1] * observation_space.shape[2]
        else:
            # Fallback if shape is different
            input_size = (
                observation_space.shape[-1]
                if len(observation_space.shape) > 1
                else observation_space.shape[0]
            )
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=features_dim,
            batch_first=True,
        )
        self.features_dim = features_dim

    def forward(self, observations):
        # observations shape: (batch, 51, 10, 2) or (batch, time_steps, features)
        batch_size = observations.shape[0]
        # Handle different input shapes
        if len(observations.shape) == 4:
            # (batch, time, height, width) -> (batch, time, height*width)
            obs_reshaped = observations.view(
                batch_size,
                observations.shape[1],
                observations.shape[2] * observations.shape[3],
            )
        elif len(observations.shape) == 3:
            # Already in (batch, time, features) format
            obs_reshaped = observations
        else:
            # Flatten if needed
            obs_reshaped = observations.view(batch_size, 1, -1)

        # LSTM forward
        lstm_out, _ = self.lstm(obs_reshaped)
        # Take the last output
        return lstm_out[:, -1, :]  # (batch, features_dim)


class CustomDQNPolicy(DQNPolicy):
    """
    Custom DQN Policy with LSTM feature extractor.
    """

    def __init__(self, *args, **kwargs):
        super(CustomDQNPolicy, self).__init__(
            *args,
            **kwargs,
            features_extractor_class=LSTMFeatureExtractor,
            features_extractor_kwargs={"features_dim": 512},
        )
