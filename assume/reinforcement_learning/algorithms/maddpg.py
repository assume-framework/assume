# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging

import torch as th
from torch.nn import functional as F

from assume.common.base import LearningStrategy
from assume.reinforcement_learning.algorithms.base_algorithm import ActorCriticAlgorithm
from assume.reinforcement_learning.buffer import ReplayBuffer
from assume.reinforcement_learning.learning_utils import (
    NormalActionNoise,
    linear_schedule_func,
    polyak_update,
    transform_buffer_data,
)
from assume.reinforcement_learning.neural_network_architecture import (
    CriticDDPG,
    LSTMActor,
    MLPActor,
)

logger = logging.getLogger(__name__)


class DDPG(ActorCriticAlgorithm):
    """Deep Deterministic Policy Gradient (DDPG) Algorithm.

    An off-policy actor-critic algorithm that uses deterministic policy gradients
    for continuous action spaces. DDPG combines Q-learning with policy gradients,
    using:

    - A single critic network to estimate Q-values
    - Deterministic actor networks that map states to actions
    - Target networks updated via Polyak averaging for stability
    - Replay buffer for sample efficiency and decorrelation

    Attributes:
        n_updates: Counter for gradient updates performed.
        grad_clip_norm: Maximum gradient norm for clipping.
        critic_architecture_class: Critic network architecture (CriticDDPG).

    Example:
        >>> ddpg = DDPG(learning_role)
        >>> ddpg.update_policy()  # Performs one training iteration
    """

    # Deterministic actors, inherited by TD3
    actor_architectures = {"mlp": MLPActor, "lstm": LSTMActor}

    def __init__(self, learning_role) -> None:
        """Initialize the DDPG algorithm.

        Sets up the algorithm with gradient counters, clipping parameters,
        and critic architecture.

        Args:
            learning_role: Learning role object managing agents and replay buffer.
                Must have off-policy configuration.
        """
        super().__init__(learning_role)

        # Gradient step counter
        self.n_updates = 0

        # Gradient clipping threshold
        self.grad_clip_norm = 1.0

        # Define the critic architecture class for DDPG (single critic)
        self.critic_architecture_class = CriticDDPG

        # Episodes of random actions before learning starts
        self.episodes_collecting_initial_experience = (
            self.algorithm_config.episodes_collecting_initial_experience
        )

    def create_buffer(self, time_step) -> ReplayBuffer:
        """Create the replay buffer this off-policy algorithm samples from.

        Args:
            time_step: Not used for this algorithm, but included for interface consistency.
        """
        return ReplayBuffer(
            buffer_size=self.algorithm_config.replay_buffer_size,
            obs_dim=self.obs_dim,
            act_dim=self.act_dim,
            n_rl_units=len(self.learning_role.rl_strats),
            device=self.device,
            float_type=self.float_type,
        )

    def store_experience(self, cache: dict, device) -> None:
        """Append the cached data to the replay buffer in one go.

        The replay buffer stores transitions batched over time, so the cache can
        be transformed and added as a single block. Rewriting the dicts gives
        ``obs.shape == (n_timesteps, n_rl_units, obs_dim)``, ordered by the
        unit_id names.
        """
        unit_id_order = list(self.learning_role.rl_strats.keys())

        self.buffer.add(
            obs=transform_buffer_data(
                cache["obs"], device, unit_id_order, self.float_type
            ),
            actions=transform_buffer_data(
                cache["actions"], device, unit_id_order, self.float_type
            ),
            reward=transform_buffer_data(
                cache["rewards"], device, unit_id_order, self.float_type
            ),
        )

    def setup_action_noise_schedule(self) -> None:
        """Set up the decay schedule of the exploration noise.

        The noise decay factor is applied to the action noise of every
        strategy at each policy update.
        """
        off_policy_config = self.algorithm_config

        if off_policy_config.action_noise_schedule == "linear":
            self.calc_noise_from_progress = linear_schedule_func(
                off_policy_config.noise_dt
            )
        else:
            self.calc_noise_from_progress = lambda x: off_policy_config.noise_dt

    def setup_strategy_noise(self, strategy: "LearningStrategy") -> None:
        """Give the strategy its own action noise process for exploration.

        DDPG and its TD3 subclass act deterministically, so exploration is driven by
        the noise added to the actor output, preceded by an initial phase of purely
        random actions.
        """
        off_policy_config = self.algorithm_config

        strategy.collect_initial_experience_mode = True
        strategy.exploration_noise_std = off_policy_config.exploration_noise_std
        strategy.action_noise = NormalActionNoise(
            mu=0.0,
            sigma=off_policy_config.noise_sigma,
            action_dimension=strategy.act_dim,
            scale=off_policy_config.noise_scale,
            dt=off_policy_config.noise_dt,
        )

    def on_episode_start(self) -> None:
        """Set the exploration of the strategies for the episode that starts.

        The strategies are created anew in every episode, with the initial noise and
        in initial exploration mode (see ``setup_strategy_noise``). This applies the
        noise decay of the episode start, instead of waiting for the first policy
        update, and ends the initial exploration once its episodes are done.
        """
        self.update_noise_decay(
            self.get_progress_remaining(timestamp=self.learning_role.start)
        )

        if (
            self.learning_role.episodes_done
            >= self.episodes_collecting_initial_experience
        ):
            self.learning_role.turn_off_initial_exploration()
        # In continue_learning mode, end it only for strategies with a loaded actor
        elif self.learning_config.continue_learning:
            self.learning_role.turn_off_initial_exploration(loaded_only=True)

    def update_noise_decay(self, progress_remaining: float) -> None:
        """Apply the noise decay of the given training progress to all strategies.

        Args:
            progress_remaining: The remaining training progress, between 0 and 1.
        """
        noise_decay = self.calc_noise_from_progress(progress_remaining)
        for strategy in self.learning_role.rl_strats.values():
            strategy.action_noise.update_noise_decay(noise_decay)

    def get_action(
        self, strategy: "LearningStrategy", obs: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor, None]:
        """Sample an action using the off-policy strategy.

        During learning mode the agent either performs pure-noise initial
        exploration (first N episodes) or uses its deterministic actor plus
        Gaussian action noise.  During evaluation mode the actor is used
        without any noise.

        Shared with the TD3 subclass.  Neither has extra per-action data to
        cache, so `extra_data` is always None.
        """
        if strategy.learning_mode and not strategy.evaluation_mode:
            if strategy.collect_initial_experience_mode:
                # Pure Gaussian noise for initial random exploration
                noise = th.normal(
                    mean=0.0,
                    std=strategy.exploration_noise_std,
                    size=(strategy.act_dim,),
                    dtype=strategy.float_type,
                    device=strategy.device,
                )
                return noise, noise, None

            action = strategy.actor(obs).detach()
            noise = strategy.action_noise.noise(
                device=strategy.device, dtype=strategy.float_type
            )
            action = th.clamp(
                action + noise,
                strategy.actor.min_output,
                strategy.actor.max_output,
            )
            return action, noise, None

        # Evaluation
        action = strategy.actor(obs).detach()
        noise = th.zeros(
            strategy.act_dim, dtype=strategy.float_type, device=strategy.device
        )
        return action, noise, None

    def update_policy(self) -> None:
        """Update actor and critic networks using DDPG algorithm.

        Performs one complete training iteration consisting of:
        1. Sampling batches from replay buffer
        2. Updating critic networks using MSE loss
        3. Updating actor networks using policy gradient
        4. Updating target networks via Polyak averaging

        """
        logger.debug("Updating Policy (MADDPG/DDPG)")

        strategies = list(self.learning_role.rl_strats.values())
        n_rl_agents = len(strategies)

        # Initialize metrics storage for gradient logging
        unit_params = [
            {
                u_id: {
                    "actor_loss": None,
                    "actor_total_grad_norm": None,
                    "actor_max_grad_norm": None,
                    "critic_loss": None,
                    "critic_total_grad_norm": None,
                    "critic_max_grad_norm": None,
                }
                for u_id in self.learning_role.rl_strats.keys()
            }
            for _ in range(self.algorithm_config.gradient_steps)
        ]

        # Update noise decay and learning rate based on training progress
        progress_remaining = self.get_progress_remaining()
        self.update_noise_decay(progress_remaining)
        learning_rate = self.learning_role.calc_lr_from_progress(progress_remaining)

        for strategy in strategies:
            self.update_learning_rate(
                [strategy.critics.optimizer, strategy.actor.optimizer],
                learning_rate=learning_rate,
            )

        # Perform gradient updates for specified number of steps
        for step in range(self.algorithm_config.gradient_steps):
            self.n_updates += 1

            # Sample transition batch from replay buffer
            transitions = self.buffer.sample(self.learning_config.batch_size)

            states, actions, next_states, rewards = (
                transitions.observations,
                transitions.actions,
                transitions.next_observations,
                transitions.rewards,
            )

            # Compute target actions using target actors
            with th.no_grad():
                next_actions = th.stack(
                    [
                        strategy.actor_target(next_states[:, i, :]).clamp(
                            strategy.actor_target.min_output,
                            strategy.actor_target.max_output,
                        )
                        for i, strategy in enumerate(strategies)
                    ]
                )
                next_actions = next_actions.transpose(0, 1).contiguous()
                next_actions = next_actions.view(-1, n_rl_agents * self.act_dim)

            all_actions = actions.view(self.learning_config.batch_size, -1)

            # Extract unique observations for centralized critic construction
            unique_obs_from_others = states[
                :, :, self.obs_dim - self.unique_obs_dim :
            ].reshape(self.learning_config.batch_size, n_rl_agents, -1)

            next_unique_obs_from_others = next_states[
                :, :, self.obs_dim - self.unique_obs_dim :
            ].reshape(self.learning_config.batch_size, n_rl_agents, -1)

            # ------------------------------------------------------------
            # CRITIC UPDATE PHASE
            # ------------------------------------------------------------
            for strategy in strategies:
                strategy.critics.optimizer.zero_grad(set_to_none=True)

            total_critic_loss = 0.0

            for i, strategy in enumerate(strategies):
                critic = strategy.critics
                critic_target = strategy.target_critics

                # Build centralized observation
                other_unique_obs = th.cat(
                    (unique_obs_from_others[:, :i], unique_obs_from_others[:, i + 1 :]),
                    dim=1,
                )
                other_next_unique_obs = th.cat(
                    (
                        next_unique_obs_from_others[:, :i],
                        next_unique_obs_from_others[:, i + 1 :],
                    ),
                    dim=1,
                )

                all_states = th.cat(
                    (
                        states[:, i, :].reshape(self.learning_config.batch_size, -1),
                        other_unique_obs.reshape(self.learning_config.batch_size, -1),
                    ),
                    dim=1,
                )
                all_next_states = th.cat(
                    (
                        next_states[:, i, :].reshape(
                            self.learning_config.batch_size, -1
                        ),
                        other_next_unique_obs.reshape(
                            self.learning_config.batch_size, -1
                        ),
                    ),
                    dim=1,
                )

                # Compute target Q-value (single critic, no min)
                with th.no_grad():
                    next_q_value = critic_target(all_next_states, next_actions)
                    target_Q_value = (
                        rewards[:, i].unsqueeze(1)
                        + self.learning_config.gamma * next_q_value
                    )

                # Compute current Q-value
                current_Q_value = critic(all_states, all_actions)

                # MSE loss (single critic)
                critic_loss = F.mse_loss(current_Q_value, target_Q_value)

                unit_params[step][strategy.unit_id]["critic_loss"] = critic_loss.item()
                total_critic_loss += critic_loss

            # Backward pass for critics
            total_critic_loss.backward()

            for strategy in strategies:
                parameters = list(strategy.critics.parameters())
                max_grad_norm = max(
                    (p.grad.norm() for p in parameters if p.grad is not None),
                    default=th.tensor(0.0, device=self.device),
                )
                total_norm = th.nn.utils.clip_grad_norm_(
                    parameters, max_norm=self.grad_clip_norm
                )
                strategy.critics.optimizer.step()

                unit_params[step][strategy.unit_id]["critic_total_grad_norm"] = (
                    total_norm
                )
                unit_params[step][strategy.unit_id]["critic_max_grad_norm"] = (
                    max_grad_norm
                )

            # ------------------------------------------------------------
            # ACTOR UPDATE PHASE (updated every step)
            # ------------------------------------------------------------
            for strategy in strategies:
                strategy.actor.optimizer.zero_grad(set_to_none=True)

            total_actor_loss = 0.0

            for i, strategy in enumerate(strategies):
                actor = strategy.actor
                critic = strategy.critics

                state_i = states[:, i, :]
                action_i = actor(state_i)

                other_unique_obs = th.cat(
                    (unique_obs_from_others[:, :i], unique_obs_from_others[:, i + 1 :]),
                    dim=1,
                )
                all_states_i = th.cat(
                    (
                        state_i.reshape(self.learning_config.batch_size, -1),
                        other_unique_obs.reshape(self.learning_config.batch_size, -1),
                    ),
                    dim=1,
                )

                all_actions_clone = actions.clone().detach()
                all_actions_clone[:, i, :] = action_i
                all_actions_clone = all_actions_clone.view(
                    self.learning_config.batch_size, -1
                )

                # Actor loss: maximize Q-value
                actor_loss = -critic(all_states_i, all_actions_clone).mean()

                unit_params[step][strategy.unit_id]["actor_loss"] = actor_loss.item()
                total_actor_loss += actor_loss

            # Backward pass for actors
            total_actor_loss.backward()

            for strategy in strategies:
                parameters = list(strategy.actor.parameters())
                max_grad_norm = max(
                    (p.grad.norm() for p in parameters if p.grad is not None),
                    default=th.tensor(0.0, device=self.device),
                )
                total_norm = th.nn.utils.clip_grad_norm_(
                    parameters, max_norm=self.grad_clip_norm
                )
                strategy.actor.optimizer.step()

                unit_params[step][strategy.unit_id]["actor_total_grad_norm"] = (
                    total_norm
                )
                unit_params[step][strategy.unit_id]["actor_max_grad_norm"] = (
                    max_grad_norm
                )

            # ------------------------------------------------------------
            # TARGET NETWORK UPDATE PHASE (Polyak averaging)
            # ------------------------------------------------------------
            all_critic_params = []
            all_target_critic_params = []
            all_actor_params = []
            all_target_actor_params = []

            for strategy in strategies:
                all_critic_params.extend(strategy.critics.parameters())
                all_target_critic_params.extend(strategy.target_critics.parameters())
                all_actor_params.extend(strategy.actor.parameters())
                all_target_actor_params.extend(strategy.actor_target.parameters())

            polyak_update(
                all_critic_params,
                all_target_critic_params,
                self.algorithm_config.tau,
            )
            polyak_update(
                all_actor_params,
                all_target_actor_params,
                self.algorithm_config.tau,
            )

        # Log gradient parameters and metrics to output
        self.learning_role.write_rl_grad_params_to_output(learning_rate, unit_params)
