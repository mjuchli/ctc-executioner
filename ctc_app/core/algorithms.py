"""Learning algorithms the agent can be trained with.

DQN:        Stable-Baselines3 DQN (the original agent).
Double DQN: DQN whose training target picks the next action with the online
            network and rates it with the target network, instead of taking
            the maximum of the target network. That removes DQN's tendency to
            overestimate actions whose few observed outcomes were lucky.
QR-DQN:     Quantile regression DQN (sb3-contrib): learns the distribution of
            outcomes (n quantiles) instead of only their mean; often more
            robust with noisy rewards.
All three use the same LSTM feature extractor and settings.
"""

import numpy as np
import torch as th
import torch.nn.functional as F
from sb3_contrib import QRDQN
from sb3_contrib.qrdqn.policies import QRDQNPolicy
from stable_baselines3 import DQN
from stable_baselines3.dqn.policies import DQNPolicy


class DoubleDQN(DQN):
    """DQN with the Double DQN target (van Hasselt et al., 2016). `train` is
    stable_baselines3 DQN.train (2.9) with the target from `next_q_values`."""

    def next_q_values(self, next_observations):
        """Value of the next state for the training target, shape (batch, 1):
        the online network chooses the action, the target network rates it."""
        next_actions = self.q_net(next_observations).argmax(dim=1, keepdim=True)
        return th.gather(self.q_net_target(next_observations), dim=1, index=next_actions)

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)

        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma

            with th.no_grad():
                next_q_values = self.next_q_values(replay_data.next_observations)
                target_q_values = replay_data.rewards + (1 - replay_data.dones) * discounts * next_q_values

            current_q_values = self.q_net(replay_data.observations)
            current_q_values = th.gather(current_q_values, dim=1, index=replay_data.actions.long())
            loss = F.smooth_l1_loss(current_q_values, target_q_values)
            losses.append(loss.item())

            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()

        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))


# name: (model class, policy class)
ALGORITHMS = {
    "DQN": (DQN, DQNPolicy),
    "Double DQN": (DoubleDQN, DQNPolicy),
    "QR-DQN": (QRDQN, QRDQNPolicy),
}
