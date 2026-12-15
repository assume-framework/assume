# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT


import torch as th
from torch import nn
from torch.nn import functional as F

from assume.reinforcement_learning.learning_utils import (
    activation_function_limit,
    xavier_init_weights,
)


class Critic(nn.Module):
    """Base Critic class handling architecture generation and initialization.

    Args:
        n_agents (int): Number of agents
        obs_dim (int): Dimension of observation per agent
        act_dim: Dimension of action per agent
        float_type: Data type for parameters
        unique_obs_dim: Dimension of agent-specific observations
    """

    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        act_dim: int,
        float_type,
        unique_obs_dim: int,
    ):
        super().__init__()

        # Calculate total (centralized) dimensions
        self.obs_dim = obs_dim + unique_obs_dim * (n_agents - 1)
        self.act_dim = act_dim * n_agents

        self.float_type = float_type

        # Select proper architecture based on `n_agents`
        if n_agents <= 20:
            hidden_sizes = [256, 128]  # Shallow network for small `n_agents`
        elif n_agents <= 50:
            hidden_sizes = [512, 256, 128]  # Medium network
        else:
            hidden_sizes = [1024, 512, 256, 128]  # Deeper network for large `n_agents`
        self.hidden_sizes = hidden_sizes

    def _build_q_network(self) -> nn.ModuleList:
        """Dynamically create a Q-network given the chosen hidden layer sizes."""
        layers = nn.ModuleList()
        input_dim = (
            self.obs_dim + self.act_dim
        )  # Input includes all observations and actions

        for h in self.hidden_sizes:
            layers.append(nn.Linear(input_dim, h, dtype=self.float_type))
            layers.append(nn.ReLU())
            input_dim = h
        layers.append(nn.Linear(input_dim, 1, dtype=self.float_type))  # Output Q-value

        return layers

    def _init_weights(self):
        """Apply Xavier uniform initialisation to all Linear layers."""
        self.apply(xavier_init_weights)


class CriticTD3(Critic):
    """Initialize parameters and build model.

    Args:
        n_agents: Number of agents.
        obs_dim: Dimension of each state.
        act_dim: Dimension of each action.
        float_type: Data type for parameters.
        unique_obs_dim: Dimension of agent-specific observations.
    """

    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        act_dim: int,
        float_type,
        unique_obs_dim: int,
    ):
        super().__init__(n_agents, obs_dim, act_dim, float_type, unique_obs_dim)

        # First Q-network (Q1)
        self.q1_layers = self._build_q_network()

        # Second Q-network (Q2) for double Q-learning
        self.q2_layers = self._build_q_network()

        # Initialize weights properly
        self._init_weights()

    def forward(
        self, obs: th.Tensor, actions: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor]:
        """Forward pass through both Q-networks."""
        xu = th.cat([obs, actions], dim=1)  # Concatenate obs & actions

        # Compute Q1
        x1 = xu
        for layer in self.q1_layers:
            x1 = layer(x1)

        x2 = xu
        for layer in self.q2_layers:
            x2 = layer(x2)

        return x1, x2

    def q1_forward(self, obs: th.Tensor, actions: th.Tensor) -> th.Tensor:
        """Compute only Q1 (used during actor updates)."""
        x = th.cat([obs, actions], dim=1)

        for layer in self.q1_layers:
            x = layer(x)

        return x


class CriticDDPG(Critic):
    """Initialize parameters and build model.

    Args:
        n_agents (int): Number of agents
        obs_dim (int): Dimension of observation per agent
        act_dim: Dimension of action per agent
        float_type: Data type for parameters
        unique_obs_dim: Dimension of agent-specific observations
    """

    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        act_dim: int,
        float_type: th.dtype,
        unique_obs_dim: int,
    ):
        super().__init__(
            n_agents,
            obs_dim,
            act_dim,
            float_type,
            unique_obs_dim,
        )

        # Q-network
        self.q_layers = self._build_q_network()

        # Initialize weights properly
        self._init_weights()

    def forward(self, obs: th.Tensor, actions: th.Tensor) -> th.Tensor:
        """Returns Q value."""
        xu = th.cat([obs, actions], dim=1)  # Concatenate obs & actions

        # Compute Q
        for layer in self.q_layers:
            xu = layer(xu)

        return xu


class Actor(nn.Module):
    """Parent class for actor networks."""

    def __init__(self):
        super().__init__()

        self.activation = "softsign"  # or "tanh", "sigmoid", "relu"

        if self.activation not in activation_function_limit:
            raise ValueError(
                f"Activation '{self.activation}' not supported! Supported: {list(activation_function_limit.keys())}"
            )

        self.min_output = activation_function_limit[self.activation]["min"]
        self.max_output = activation_function_limit[self.activation]["max"]
        self.activation_function = activation_function_limit[self.activation]["func"]


class MLPActor(Actor):
    """The neural network for the MLP actor."""

    def __init__(self, obs_dim: int, act_dim: int, float_type, *args, **kwargs):
        super().__init__()

        self.FC1 = nn.Linear(obs_dim, 256, dtype=float_type)
        self.FC2 = nn.Linear(256, 128, dtype=float_type)
        self.FC3 = nn.Linear(128, act_dim, dtype=float_type)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Apply Xavier uniform initialisation to all Linear layers."""
        self.apply(xavier_init_weights)

    def forward(self, obs):
        """Forward pass for action prediction."""
        x = F.relu(self.FC1(obs))
        x = F.relu(self.FC2(x))
        x = self.activation_function(self.FC3(x))

        return x


class LSTMActor(Actor):
    """The LSTM recurrent neural network for the actor.

    Based on "Multi-Period and Multi-Spatial Equilibrium Analysis in Imperfect Electricity Markets"
    by Ye at al. (2019)

    Note:
        The original source code was not available, therefore this implementation was derived from the published paper.
        Adjustments to resemble final layers from MLPActor:
        - dense layer 2 was omitted
        - single output layer with softsign activation function to output actions directly instead of two output layers for mean and stddev
    """

    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        float_type,
        unique_obs_dim: int,
        num_timeseries_obs_dim: int,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.float_type = float_type
        self.unique_obs_dim = unique_obs_dim
        self.num_timeseries_obs_dim = num_timeseries_obs_dim

        try:
            self.timeseries_len = int(
                (obs_dim - unique_obs_dim) / num_timeseries_obs_dim
            )
        except Exception as e:
            raise ValueError(
                f"Using LSTM but not providing correctly shaped timeseries: Expected integer as unique timeseries length, got {(obs_dim - unique_obs_dim) / num_timeseries_obs_dim} instead."
            ) from e

        self.LSTM1 = nn.LSTMCell(num_timeseries_obs_dim, 8, dtype=float_type)
        self.LSTM2 = nn.LSTMCell(8, 16, dtype=float_type)

        # Concatenating all recurrent outputs with the agent-specific observations.
        self.FC1 = nn.Linear(
            self.timeseries_len * 16 + unique_obs_dim, 128, dtype=float_type
        )
        self.FC2 = nn.Linear(128, act_dim, dtype=float_type)

    def forward(self, obs):
        if obs.dim() not in (1, 2):
            raise ValueError(
                f"LSTMCell: Expected input to be 1D or 2D, got {obs.dim()}D instead"
            )

        is_batched = obs.dim() == 2
        if not is_batched:
            obs = obs.unsqueeze(0)

        x1, x2 = obs.split(
            [obs.shape[1] - self.unique_obs_dim, self.unique_obs_dim], dim=1
        )
        x1 = x1.reshape(-1, self.num_timeseries_obs_dim, self.timeseries_len)

        h_t = th.zeros(x1.size(0), 8, dtype=self.float_type, device=obs.device)
        c_t = th.zeros(x1.size(0), 8, dtype=self.float_type, device=obs.device)

        h_t2 = th.zeros(x1.size(0), 16, dtype=self.float_type, device=obs.device)
        c_t2 = th.zeros(x1.size(0), 16, dtype=self.float_type, device=obs.device)

        outputs = []

        for time_step in x1.split(1, dim=2):
            time_step = time_step.reshape(-1, self.num_timeseries_obs_dim)
            h_t, c_t = self.LSTM1(time_step, (h_t, c_t))
            h_t2, c_t2 = self.LSTM2(h_t, (h_t2, c_t2))
            outputs += [h_t2]

        outputs = th.cat(outputs, dim=1)
        x = th.cat((outputs, x2), dim=1)

        x = F.relu(self.FC1(x))
        x = self.activation_function(self.FC2(x))

        if not is_batched:
            x = x.squeeze(0)

        return x
