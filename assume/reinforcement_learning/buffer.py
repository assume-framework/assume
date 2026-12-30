# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
import warnings
from collections.abc import Generator
from typing import NamedTuple

import numpy as np
import torch as th

from assume.common.utils import convert_to_tensors

try:
    # Check memory used by replay buffer when possible
    import psutil
except ImportError:
    psutil = None


logger = logging.getLogger(__name__)


class ReplayBufferSamples(NamedTuple):
    """Container for replay buffer samples.


    Attributes:
        observations: States/observations the agent saw.
        actions: Actions the agent took.
        next_observations: States/observations the agent saw after taking the action.
        rewards: Rewards the agent received for taking the action.
    """

    observations: th.Tensor
    actions: th.Tensor
    next_observations: th.Tensor
    rewards: th.Tensor


class ReplayBuffer:
    def __init__(
        self,
        buffer_size: int,
        obs_dim: int,
        act_dim: int,
        n_rl_units: int,
        device: str,
        float_type,
    ):
        """Initialize the replay buffer.

        A class that represents a replay buffer for storing observations, actions, and rewards.
        The replay buffer is implemented as a circular buffer, where the oldest experiences are discarded when the buffer is full.

        Args:
            buffer_size (int): The maximum size of the buffer.
            obs_dim (int): The dimension of the observation space.
            act_dim (int): The dimension of the action space.
            n_rl_units (int): The number of reinforcement learning units.
            device (str): The device to use for storing the data (e.g., 'cpu' or 'cuda').
            float_type (torch.dtype): The data type to use for the stored data.
            observations (numpy.ndarray): The stored observations.
            actions (numpy.ndarray): The stored actions.
            rewards (numpy.ndarray): The stored rewards.
        """

        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.act_dim = act_dim

        self.pos = 0
        self.full = False

        self.device = device

        # future: use float16 for GPU
        self.np_float_type = np.float16 if float_type == th.float16 else np.float32
        self.th_float_type = float_type

        self.n_rl_units = n_rl_units

        self.observations = np.zeros(
            (self.buffer_size, self.n_rl_units, self.obs_dim), dtype=self.np_float_type
        )
        self.actions = np.zeros(
            (self.buffer_size, self.n_rl_units, self.act_dim), dtype=self.np_float_type
        )
        self.rewards = np.zeros(
            (self.buffer_size, self.n_rl_units), dtype=self.np_float_type
        )

        # Check that the replay buffer can fit into the memory
        if psutil is not None:
            mem_available = psutil.virtual_memory().available

            total_memory_usage = (
                self.observations.nbytes + self.actions.nbytes + self.rewards.nbytes
            )

            if total_memory_usage > mem_available:
                # Convert to GB
                total_memory_usage /= 1e9
                mem_available /= 1e9
                warnings.warn(
                    "This system apparently does not have enough memory to store the complete "
                    f"replay buffer {total_memory_usage:.2f}GB > {mem_available:.2f}GB"
                )

    def size(self):
        """
        Return the current size of the buffer (i.e. number of transitions
        stored in the buffer).

        Returns:
            buffer_size(int): The current size of the buffer

        """
        return self.buffer_size if self.full else self.pos

    def add(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        reward: np.ndarray,
    ):
        """Add an observation, action, and reward of all agents to the replay buffer.

        Args:
            obs (numpy.ndarray): The observation to add.
            actions (numpy.ndarray): The actions to add.
            reward (numpy.ndarray): The reward to add.
        """
        # copying all to avoid modification
        len_obs = obs.shape[0]
        if len_obs > self.buffer_size:
            raise ValueError("Batch size exceeds replay buffer capacity")

        rewards = np.squeeze(reward, axis=-1)
        first = min(len_obs, self.buffer_size - self.pos)
        remaining = len_obs - first

        self.observations[self.pos : self.pos + first] = obs[:first].copy()
        self.actions[self.pos : self.pos + first] = actions[:first].copy()
        self.rewards[self.pos : self.pos + first] = rewards[:first].copy()
        if remaining:
            self.observations[:remaining] = obs[first:].copy()
            self.actions[:remaining] = actions[first:].copy()
            self.rewards[:remaining] = rewards[first:].copy()

        end = self.pos + len_obs
        self.full = self.full or end >= self.buffer_size
        self.pos = end % self.buffer_size

    def sample(self, batch_size: int) -> ReplayBufferSamples:
        """Sample a random batch of experiences from the replay buffer.

        Args:
            batch_size (int): The number of experiences to sample.

        Returns:
            ReplayBufferSamples: A named tuple containing the sampled observations, actions, and rewards.

        Raises:
            Exception: If there are less than two entries in the buffer.
        """

        upper_bound = self.buffer_size if self.full else self.pos
        if upper_bound < 2:
            raise Exception("at least two entries needed to sample")
        batch_inds = np.random.randint(0, upper_bound - 1, size=batch_size)

        data = (
            self.observations[batch_inds, :, :],
            self.actions[batch_inds, :, :],
            self.observations[batch_inds + 1, :, :],
            self.rewards[batch_inds],
        )

        return ReplayBufferSamples(
            *tuple(
                convert_to_tensors(
                    array=x, dtype=self.th_float_type, device=self.device
                )
                for x in data
            )
        )


class RolloutBufferSamples(NamedTuple):
    """Container for rollout buffer samples.

    It holds one batch of training samples from PPO's rollout buffer.

    Attributes:
        observations: States/observations the agent saw.
        actions: Actions the agent took.
        old_values: Critic's value estimates.
        old_log_probs: Log_probability of taking each action.
        advantages: Generalized advantage estimates.
        returns: Expected returns.
        latent_actions: Gaussian samples before tanh squashing.
    """

    observations: th.Tensor  # states/observations the agent saw
    actions: th.Tensor  # actions the agent took
    old_values: th.Tensor  # critic's value estimates
    old_log_probs: th.Tensor  # log_probability of taking each action
    advantages: th.Tensor  # generalized advantage estimates
    returns: th.Tensor  # expected returns
    latent_actions: th.Tensor | None = None


class RolloutBuffer:
    """Rollout buffer used in on-policy algorithms like PPO.

    It corresponds to the transitions collected using the current policy.
    This experience is discarded after the policy is updated.
    In order to use PPO, the current observations are needed to be stored.
    The observations include actions, rewards, values, log probabilities and done for each action.
    """

    def __init__(
        self,
        buffer_size: int,
        obs_dim: int,
        act_dim: int,
        n_rl_units: int,
        device: str | th.device,
        float_type: th.dtype,
        seed: int | None = None,
        gamma: float = 0.99,
        gae_lambda: float = 0.98,
    ):
        """Initialize the rollout buffer.

        Args:
            buffer_size: Max number of elements allowed in the buffer.
            obs_dim: Dimension of the observation space.
            act_dim: Dimension of the action space.
            n_rl_units: Number of RL agents.
            device: PyTorch device config.
            float_type: Data type for floating point numbers.
            gamma: Discount factor.
            gae_lambda: bias-variance trade-off factor for Generalized Advantage Estimator.
        """
        self.buffer_size = buffer_size
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.n_rl_units = n_rl_units
        self.device = device
        self.float_type = float_type
        self.np_float_type = np.float16 if float_type == th.float16 else np.float32
        self.rng = np.random.default_rng(seed)
        self.gamma = gamma
        self.gae_lambda = gae_lambda

        # Current position and full flag
        self.pos = 0
        self.full = False
        self.generator_ready = False

        # Allocate buffers
        self.reset()

    def reset(self) -> None:
        """Reset the rollout buffer.

        Clearing the buffer and allocating new storage.
        """
        self.observations = np.zeros(
            (self.buffer_size, self.n_rl_units, self.obs_dim),
            dtype=self.np_float_type,
        )
        self.actions = np.zeros(
            (self.buffer_size, self.n_rl_units, self.act_dim),
            dtype=self.np_float_type,
        )
        self.latent_actions = np.zeros_like(self.actions)
        self.rewards = np.zeros(
            (self.buffer_size, self.n_rl_units), dtype=self.np_float_type
        )
        self.values = np.zeros(
            (self.buffer_size, self.n_rl_units), dtype=self.np_float_type
        )
        self.log_probs = np.zeros(
            (self.buffer_size, self.n_rl_units), dtype=self.np_float_type
        )

        # Computed after rollout
        self.advantages = np.zeros(
            (self.buffer_size, self.n_rl_units), dtype=self.np_float_type
        )
        self.returns = np.zeros(
            (self.buffer_size, self.n_rl_units), dtype=self.np_float_type
        )

        self.pos = 0
        self.full = False
        self.generator_ready = False

    def retain_transition_at(self, index: int) -> None:
        """Keeping one stored transition and discard the rest of the rollout."""
        carried = {
            "observations": self.observations[index].copy(),
            "actions": self.actions[index].copy(),
            "latent_actions": self.latent_actions[index].copy(),
            "rewards": self.rewards[index].copy(),
            "values": self.values[index].copy(),
            "log_probs": self.log_probs[index].copy(),
        }
        self.reset()
        self.observations[0] = carried["observations"]
        self.actions[0] = carried["actions"]
        self.latent_actions[0] = carried["latent_actions"]
        self.rewards[0] = carried["rewards"]
        self.values[0] = carried["values"]
        self.log_probs[0] = carried["log_probs"]
        self.pos = 1

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: np.ndarray,
        value: np.ndarray,
        log_prob: np.ndarray,
        latent_action: np.ndarray | None = None,
    ) -> None:
        """Add a transition to the buffer.

        Args:
            obs: Observation of the agents.
            action: Action taken by the agents.
            reward: Reward obtained.
            value: Value estimate from the critic.
            log_prob: Log probability of the action.
            latent_action: Original Gaussian sample. Required for exact ratios at saturated actions.

        Raises:
            OverflowError: If the buffer is already full.  The buffer must be either
                resized or cleared before adding another transition.
        """
        if self.pos >= self.buffer_size:
            self.full = True
            logger.error(
                "RolloutBuffer is full (size=%d). Refusing to silently drop a "
                "transition. Increase buffer_size or call reset() before adding "
                "more data.",
                self.buffer_size,
            )
            raise OverflowError(
                f"RolloutBuffer of size {self.buffer_size} is full; cannot add "
                "another transition without losing data."
            )

        self.observations[self.pos] = np.array(obs).copy()
        self.actions[self.pos] = np.array(action).copy()
        if latent_action is None:
            epsilon = np.finfo(self.np_float_type).eps
            latent_action = np.arctanh(
                np.clip(self.actions[self.pos], -1 + epsilon, 1 - epsilon)
            )
        self.latent_actions[self.pos] = np.array(latent_action).copy()
        self.rewards[self.pos] = np.array(reward).flatten().copy()
        self.values[self.pos] = np.array(value).flatten().copy()
        self.log_probs[self.pos] = np.array(log_prob).flatten().copy()
        # flattening rewards, values and log_probs to (n_units,) size

        self.pos += 1
        if self.pos >= self.buffer_size:
            self.full = True

    def ensure_capacity(self, required_size: int) -> None:
        """Grow the buffer without losing transitions already collected."""
        if required_size <= self.buffer_size:
            return

        new_size = max(required_size, self.buffer_size * 2)
        array_names = (
            "observations",
            "actions",
            "latent_actions",
            "rewards",
            "values",
            "log_probs",
            "advantages",
            "returns",
        )
        for name in array_names:
            current = getattr(self, name)
            expanded = np.zeros((new_size, *current.shape[1:]), dtype=current.dtype)
            expanded[: self.pos] = current[: self.pos]
            setattr(self, name, expanded)

        self.buffer_size = new_size
        self.full = False
        self.generator_ready = False

    def compute_returns_and_advantages(self, last_values: np.ndarray) -> None:
        """Use Generalized Advantage Estimation to compute the advantage.

        To obtain the lambda-return, the advantage is added to the value estimate.

        Args:
            last_values: Value estimation for the last step.
        """
        # taking the final value estimates and making them flat
        last_values = np.asarray(last_values, dtype=self.np_float_type).flatten()

        # GAE computation
        # starting with running total of zero for each agent.
        last_gae_lam = np.zeros(self.n_rl_units, dtype=self.np_float_type)
        buffer_size = self.pos if not self.full else self.buffer_size

        # backward loop
        for step in reversed(range(buffer_size)):
            if step == buffer_size - 1:
                # if at the last step, use the last_vlaues given as input
                next_values = last_values
            else:
                # for all the other steps, get the next value
                next_values = self.values[step + 1]

            # TD error
            delta = self.rewards[step] + self.gamma * next_values - self.values[step]

            # GAE advantage
            last_gae_lam = delta + self.gamma * self.gae_lambda * last_gae_lam
            self.advantages[step] = last_gae_lam

        # Returns = advantages + values
        self.returns = self.advantages + self.values
        self.generator_ready = True

    def get(
        self, batch_size: int | None = None
    ) -> Generator[RolloutBufferSamples, None, None]:
        """Generate batches of transition samples for training.

        Args:
            batch_size: Number of samples to be accessed per batch.

        Yields:
            A generator yielding RolloutBufferSamples.
        """
        if not self.generator_ready:
            raise ValueError(
                "Must call compute_returns_and_advantages before sampling."
            )

        buffer_size = self.pos if not self.full else self.buffer_size
        indices = self.rng.permutation(buffer_size)

        if batch_size is None:
            batch_size = buffer_size

        start_idx = 0
        while start_idx < buffer_size:
            batch_indices = indices[start_idx : start_idx + batch_size]
            yield self.sample(batch_indices)
            start_idx += batch_size

    def sample(self, indices: np.ndarray) -> RolloutBufferSamples:
        """Sample data from the buffer for given indices.

        Converts numpy arrays to torch tensors for given indices.

        Args:
            indices: Indices of the samples to retrieve.

        Returns:
            The batch of samples converted to PyTorch tensors.
        """
        data = (
            self.observations[indices],
            self.actions[indices],
            self.values[indices],
            self.log_probs[indices],
            self.advantages[indices],
            self.returns[indices],
            self.latent_actions[indices],
        )

        return RolloutBufferSamples(
            *(
                convert_to_tensors(array=x, dtype=self.float_type, device=self.device)
                for x in data
            )
        )

    def size(self) -> int:
        """Return the current number of stored transitions.

        Returns:
            The size of the buffer.
        """
        return self.buffer_size if self.full else self.pos
