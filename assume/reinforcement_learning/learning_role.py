# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
from collections import defaultdict
from datetime import datetime
from functools import partial
from pathlib import Path

import pandas as pd
import torch as th
from mango import Role

from assume.common.base import (
    DEFAULT_LEARNING_LEVEL,
    LearningConfig,
    LearningStrategy,
)
from assume.common.utils import (
    create_rrule,
    datetime2timestamp,
    timestamp2datetime,
)
from assume.reinforcement_learning.algorithms.base_algorithm import RLAlgorithm
from assume.reinforcement_learning.algorithms.matd3 import TD3
from assume.reinforcement_learning.buffer import ReplayBuffer
from assume.reinforcement_learning.learning_utils import (
    linear_schedule_func,
    resolve_device,
    transform_buffer_data,
)
from assume.reinforcement_learning.tensorboard_logger import TensorBoardLogger

logger = logging.getLogger(__name__)


def _new_cache() -> defaultdict:
    """Create an empty experience cache, keyed by start and unit_id."""
    return defaultdict(lambda: defaultdict(list))


def _constant(value: float, progress_remaining: float) -> float:
    """Schedule function which returns a constant value."""
    return value


def _level_attribute(name: str) -> property:
    """Property of a LevelView that returns the entry of its level in the per-level attribute of the learning role."""

    def get(view: "LevelView"):
        return getattr(view._role, name)[view._level]

    def set(view: "LevelView", value):
        getattr(view._role, name)[view._level] = value

    return property(get, set)


class LevelView:
    """
    A view of the learning role restricted to one learning level.

    Strategies and RL algorithms get a LevelView instead of the learning role, so they
    access the strategies, buffer, config and caches of their level as if there was only
    one level. Everything else (episodes, device, timestamps) is taken from the learning role.

    Args:
        learning_role (LearningRole): The learning role.
        level (str): The learning level of this view.
    """

    def __init__(self, learning_role: "LearningRole", level: str):
        object.__setattr__(self, "_role", learning_role)
        object.__setattr__(self, "_level", level)

    rl_strats = _level_attribute("rl_strats")
    buffer = _level_attribute("buffer")
    rl_algorithm = _level_attribute("rl_algorithm")
    learning_config = _level_attribute("learning_config")
    calc_lr_from_progress = _level_attribute("calc_lr_from_progress")
    calc_noise_from_progress = _level_attribute("calc_noise_from_progress")
    update_steps = _level_attribute("update_steps")
    all_obs = _level_attribute("all_obs")
    all_actions = _level_attribute("all_actions")
    all_noises = _level_attribute("all_noises")
    all_rewards = _level_attribute("all_rewards")
    all_regrets = _level_attribute("all_regrets")
    all_profits = _level_attribute("all_profits")

    @property
    def level(self) -> str:
        return self._level

    def register_strategy(self, strategy: LearningStrategy) -> None:
        self._role.register_strategy(strategy, level=self._level)

    def add_observation_to_cache(self, unit_id, start, observation) -> None:
        self._role.add_observation_to_cache(
            unit_id, start, observation, level=self._level
        )

    def add_actions_to_cache(self, unit_id, start, action, noise) -> None:
        self._role.add_actions_to_cache(
            unit_id, start, action, noise, level=self._level
        )

    def add_reward_to_cache(self, unit_id, start, reward, regret, profit) -> None:
        self._role.add_reward_to_cache(
            unit_id, start, reward, regret, profit, level=self._level
        )

    def trigger_buffer_flush(self) -> None:
        """
        Store the cached experience of this level in the buffer right away.

        Use this when the experience is complete at a time at which the recurrent buffer
        update may already have run, e.g. a reward given with the last market clearing.
        """
        self._role.context.schedule_instant_task(
            coroutine=self._role.store_to_buffer_and_update(level=self._level)
        )

    def write_rl_grad_params_to_output(self, learning_rate, unit_params_list) -> None:
        self._role.write_rl_grad_params_to_output(
            learning_rate, unit_params_list, level=self._level
        )

    def get_progress_remaining(self, timestamp: float | None = None) -> float:
        return self._role.get_progress_remaining(level=self._level, timestamp=timestamp)

    def __getattr__(self, name):
        return getattr(self._role, name)


class LearningRole(Role):
    """
    This class manages the learning process of reinforcement learning agents, including initializing key components such as
    neural networks, replay buffer, and learning hyperparameters. It handles both training and evaluation modes based on
    the provided learning configuration.

    The agents can learn on several levels (e.g. "units" and "markets"). Each level has its own strategies,
    learning config, replay buffer, RL algorithm and experience caches, while the episodes and evaluation
    metrics are shared. Strategies and algorithms access their level through a :class:`LevelView`.

    Args:
        learning_config (dict[str, LearningConfig] | LearningConfig): The learning config per level.
            A single LearningConfig is used for the level "units".
        start (datetime.datetime): The start datetime for the simulation.
        end (datetime.datetime): The end datetime for the simulation.
        shared_config (LearningConfig, optional): The config of the settings shared by all levels, e.g. the
            training episodes, the validation interval, early stopping and the device.
            Defaults to the config of the first level.
    """

    def __init__(
        self,
        learning_config: dict[str, LearningConfig] | LearningConfig,
        start: datetime,
        end: datetime,
        shared_config: LearningConfig | None = None,
    ):
        super().__init__()

        if isinstance(learning_config, LearningConfig):
            learning_config = {DEFAULT_LEARNING_LEVEL: learning_config}
        self.learning_config: dict[str, LearningConfig] = learning_config
        self.shared_config: LearningConfig = shared_config or next(
            iter(learning_config.values())
        )
        self.levels: tuple[str, ...] = tuple(learning_config)
        self.level_views = {level: LevelView(self, level) for level in self.levels}

        self.episodes_done = 0
        self.rl_strats: dict[str, dict[str, LearningStrategy]] = {
            level: {} for level in self.levels
        }
        self.buffer: dict[str, ReplayBuffer | None] = {
            level: None for level in self.levels
        }
        self.rl_algorithm: dict[str, RLAlgorithm] = {}

        self.device = resolve_device(self.shared_config.device or "cpu")

        # future: add option to choose between float16 and float32
        # float_type = learning_config.float_type
        self.float_type = th.float

        th.backends.cuda.matmul.allow_tf32 = True
        th.backends.cudnn.allow_tf32 = True

        self.start = datetime2timestamp(start)
        self.start_datetime = start
        self.end = datetime2timestamp(end)
        self.end_datetime = end

        self.datetime = None
        if any(config.learning_mode for config in learning_config.values()):
            # configure additional learning parameters per level in learning mode
            self.calc_lr_from_progress = {}
            self.calc_noise_from_progress = {}
            for level, config in learning_config.items():
                if not config.learning_mode:
                    continue
                if config.learning_rate_schedule == "linear":
                    self.calc_lr_from_progress[level] = linear_schedule_func(
                        config.learning_rate
                    )
                else:
                    self.calc_lr_from_progress[level] = partial(
                        _constant, config.learning_rate
                    )

                if config.action_noise_schedule == "linear":
                    self.calc_noise_from_progress[level] = linear_schedule_func(
                        config.noise_dt
                    )
                else:
                    self.calc_noise_from_progress[level] = partial(
                        _constant, config.noise_dt
                    )

                # function that initializes learning, needs to be an extra function so that it can be called after buffer is given to Role
                self.create_learning_algorithm(config.algorithm, level)

            self.eval_episodes_done = 0

            # store evaluation values
            self.max_eval = defaultdict(lambda: -1e9)
            self.rl_eval = defaultdict(list)
            # list of avg_changes
            self.avg_rewards = []

            self.tensor_board_logger = None
            self.update_steps = {level: None for level in self.levels}

            # init dictionaries for all learning instances in this role
            # Note: we use atomic-swaps later to ensure no overwrites while we write the data into the buffer
            # this works since we do not use multi-threading, otherwise threading.locks would be needed here.
            self.all_obs = {level: _new_cache() for level in self.levels}
            self.all_actions = {level: _new_cache() for level in self.levels}
            self.all_noises = {level: _new_cache() for level in self.levels}
            self.all_rewards = {level: _new_cache() for level in self.levels}
            self.all_regrets = {level: _new_cache() for level in self.levels}
            self.all_profits = {level: _new_cache() for level in self.levels}

    @property
    def active_levels(self) -> list[str]:
        """The levels with registered strategies."""
        return [level for level in self.levels if self.rl_strats[level]]

    def get_level_view(self, level: str) -> LevelView:
        """
        Get the view of the learning role for one level.

        Args:
            level (str): The learning level.

        Returns:
            LevelView: The view of the given level.
        """
        if level not in self.level_views:
            raise KeyError(
                f"Unknown learning level '{level}'. Available levels: {list(self.levels)}"
            )
        return self.level_views[level]

    def on_ready(self):
        """
        Set up the learning role for reinforcement learning training.

        Notes:
            This method prepares the learning role for the reinforcement learning training process. It schedules
            recurrent tasks for policy updates based on the training frequency of each level.
            This cannot happen in the init since the context (compare mango agents) is not yet available there.To avoid inconsistent replay buffer states (e.g. observation and action has been stored but not the reward), this
            slightly shifts the timing of the buffer updates.
        """
        super().on_ready()

        for level in self.active_levels:
            train_freq = self.learning_config[level].train_freq
            # shift start by hours in time frequency
            shifted_start = self.start_datetime + pd.Timedelta(train_freq)

            recurrency_task = create_rrule(
                start=shifted_start,
                end=self.end_datetime,
                freq=train_freq,
            )

            self.context.schedule_recurrent_task(
                partial(self.store_to_buffer_and_update, level=level),
                recurrency_task,
                src="no_wait",
            )

    def sync_train_freq_with_simulation_horizon(self) -> dict[str, str | None]:
        """
        Ensure the train_freq of each level evenly divides the simulation length.
        If not, adjust the train_freq of the level (in-place).

        Returns:
            dict[str, str | None]: The train_freq per level, None for levels not in learning mode.
        """
        train_freqs = {}
        for level, config in self.learning_config.items():
            train_freqs[level] = None
            if not config.learning_mode:
                continue

            train_freq_str = str(config.train_freq)
            try:
                train_freq = pd.Timedelta(train_freq_str)
            except Exception:
                logger.warning(
                    f"Invalid train_freq '{train_freq_str}' of level '{level}' — skipping adjustment."
                )
                continue
            total_length = self.end_datetime - self.start_datetime
            assert total_length >= train_freq, (
                f"Simulation length ({total_length}) must be at least as long as train_freq ({train_freq_str}) of level '{level}'"
            )
            quotient, remainder = divmod(total_length, train_freq)

            if remainder != pd.Timedelta(0):
                n_intervals = int(quotient) + 1
                new_train_freq_hours = int(
                    (total_length / n_intervals).total_seconds() / 3600
                )
                new_train_freq_str = f"{new_train_freq_hours}h"
                config.train_freq = new_train_freq_str

                logger.warning(
                    f"Simulation length ({total_length}) is not divisible by train_freq ({train_freq_str}) of level '{level}'. "
                    f"Adjusting train_freq to {new_train_freq_str}."
                )

            train_freqs[level] = config.train_freq

        return train_freqs

    def determine_validation_interval(self) -> int:
        """
        Compute and validate validation_interval.

        The initial experience episodes of the level that collects longest are used, so that every level
        learns before the first validation.

        Returns:
            validation_interval (int)
        Raises:
            ValueError if training_episodes is too small.
        """
        default_interval = self.shared_config.validation_episodes_interval
        training_episodes = self.shared_config.training_episodes
        validation_interval = min(training_episodes, default_interval)

        initial_experience_episodes = self.max_initial_experience_episodes()
        min_required_episodes = initial_experience_episodes + validation_interval

        if training_episodes < min_required_episodes:
            raise ValueError(
                f"Training episodes ({training_episodes}) must be greater than the sum of initial experience episodes ({initial_experience_episodes}) and evaluation interval ({validation_interval})."
            )

        return validation_interval

    def max_initial_experience_episodes(self) -> int:
        """The largest number of initial experience episodes of all levels."""
        return max(
            config.episodes_collecting_initial_experience
            for config in self.learning_config.values()
        )

    def register_strategy(
        self, strategy: LearningStrategy, level: str = DEFAULT_LEARNING_LEVEL
    ) -> None:
        """
        Register a learning strategy with this learning role.

        Args:
            strategy (LearningStrategy): The learning strategy to register.
            level (str): The learning level of the strategy.
        """

        self.rl_strats[level][strategy.unit_id] = strategy

    async def store_to_buffer_and_update(
        self, level: str = DEFAULT_LEARNING_LEVEL
    ) -> None:
        """
        Store the complete experience of one level in its buffer and update its policies.

        Args:
            level (str): The learning level.
        """
        # Atomic dict operations - create new references
        current_obs = self.all_obs[level]
        current_actions = self.all_actions[level]
        current_rewards = self.all_rewards[level]
        current_noises = self.all_noises[level]
        current_regrets = self.all_regrets[level]
        current_profits = self.all_profits[level]

        # Reset cache dicts immediately with new defaultdicts
        self.all_obs[level] = _new_cache()
        self.all_actions[level] = _new_cache()
        self.all_rewards[level] = _new_cache()
        self.all_noises[level] = _new_cache()
        self.all_regrets[level] = _new_cache()
        self.all_profits[level] = _new_cache()

        # Get timestamps from cache we took
        all_timestamps = sorted(current_obs.keys())
        if not all_timestamps:
            logger.warning(
                f"No experience of level '{level}' retrieved to store in buffer at update step!"
            )
            return

        # Identify all incomplete timesteps (no reward yet)
        incomplete_timestamps = [
            ts for ts in all_timestamps if ts not in current_rewards
        ]

        # Process only complete timesteps
        timestamps_to_process = [
            ts for ts in all_timestamps if ts not in incomplete_timestamps
        ]
        # Carry over incomplete timesteps to new cache dicts
        for ts in incomplete_timestamps:
            self.all_obs[level][ts] = current_obs[ts]
            self.all_actions[level][ts] = current_actions[ts]
            self.all_noises[level][ts] = current_noises[ts]

        # levels which act once per episode only have incomplete experience before the end
        if not timestamps_to_process:
            return

        # Create filtered cache (only complete timesteps)
        cache = {
            "obs": {t: current_obs[t] for t in timestamps_to_process},
            "actions": {t: current_actions[t] for t in timestamps_to_process},
            "rewards": {t: current_rewards[t] for t in timestamps_to_process},
            "noises": {t: current_noises[t] for t in timestamps_to_process},
            "regret": {t: current_regrets[t] for t in timestamps_to_process},
            "profit": {t: current_profits[t] for t in timestamps_to_process},
        }

        # write data to output agent
        self.write_rl_params_to_output(cache, level)

        # if we are training also update the policy and write data into buffer
        if not self.learning_config[level].evaluation_mode:
            # Process cache in background
            await self._store_to_buffer_and_update_sync(cache, self.device, level)

    async def _store_to_buffer_and_update_sync(
        self, cache, device, level: str = DEFAULT_LEARNING_LEVEL
    ) -> None:
        """
        This function takes all the information that the strategies of one level wrote into the learning_role cache dicts and post_processes them to fit into the buffer.
        Further triggers the next policy update of the level.

        """
        rl_strats = self.rl_strats[level]
        first_start = next(iter(cache["obs"]))
        for name, buffer in [
            ("observations", cache["obs"]),
            ("actions", cache["actions"]),
            ("rewards", cache["rewards"]),
        ]:
            # check if all entries for the buffers have the same number of unit_ids as rl_strats
            if len(buffer[first_start]) != len(rl_strats):
                logger.error(
                    f"Number of unit_ids with {name} in learning role level '{level}' ({len(buffer[first_start])}) does not match number of rl_strats ({len(rl_strats)}). "
                    "It seems like some learning_instances are not reporting experience. Cannot store to buffer and update policy!"
                )
                return

        # rewrite dict so that obs.shape == (n_rl_units, obs_dim) and sorted by keys and store in buffer
        self.buffer[level].add(
            obs=transform_buffer_data(cache["obs"], device, rl_strats.keys()),
            actions=transform_buffer_data(cache["actions"], device, rl_strats.keys()),
            reward=transform_buffer_data(cache["rewards"], device, rl_strats.keys()),
        )

        if (
            self.episodes_done
            >= self.learning_config[level].episodes_collecting_initial_experience
        ):
            self.rl_algorithm[level].update_policy()

    def add_observation_to_cache(
        self, unit_id, start, observation, level: str = DEFAULT_LEARNING_LEVEL
    ) -> None:
        """
        Add the observation to the cache dict, per unit_id.

        Args:
            unit_id (str): The id of the unit.
            observation (torch.Tensor): The observation to be added.
            level (str): The learning level of the unit.

        """
        self.all_obs[level][start][unit_id].append(observation)

    def add_actions_to_cache(
        self, unit_id, start, action, noise, level: str = DEFAULT_LEARNING_LEVEL
    ) -> None:
        """
        Add the action and noise to the cache dict, per unit_id.

        Args:
            unit_id (str): The id of the unit.
            action (torch.Tensor): The action to be added.
            noise (torch.Tensor): The noise to be added.
            level (str): The learning level of the unit.

        """

        # Add validation to catch unexpected unit_ids
        if unit_id == 0 or unit_id is None:
            logger.warning(
                f"Got invalid unit_id while storing learning experience: {unit_id}"
            )
            return

        self.all_actions[level][start][unit_id].append(action)
        self.all_noises[level][start][unit_id].append(noise)

    def add_reward_to_cache(
        self,
        unit_id,
        start,
        reward,
        regret,
        profit,
        level: str = DEFAULT_LEARNING_LEVEL,
    ) -> None:
        """
        Add the reward to the cache dict, per unit_id.

        Args:
            unit_id (str): The id of the unit.
            reward (float): The reward to be added.
            regret (float): The regret to be added.
            profit (float): The profit to be added.
            level (str): The learning level of the unit.

        """
        self.all_rewards[level][start][unit_id].append(reward)
        self.all_regrets[level][start][unit_id].append(regret)
        self.all_profits[level][start][unit_id].append(profit)

    def load_inter_episodic_data(self, inter_episodic_data):
        """
        Load the inter-episodic data from the dict stored across simulation runs.

        The buffer and the actors and critics are given per level. A single buffer or the actors and
        critics of a single algorithm are used for the first active level.

        Args:
            inter_episodic_data (dict): The inter-episodic data to be loaded.

        """
        self.episodes_done = inter_episodic_data["episodes_done"]
        self.eval_episodes_done = inter_episodic_data["eval_episodes_done"]
        self.max_eval = inter_episodic_data["max_eval"]
        self.rl_eval = inter_episodic_data["all_eval"]
        self.avg_rewards = inter_episodic_data["avg_all_eval"]

        first_level = (self.active_levels or self.levels)[0]
        buffers = inter_episodic_data["buffer"]
        if not isinstance(buffers, dict):
            buffers = {first_level: buffers}
        self.buffer.update(buffers)

        actors_and_critics = inter_episodic_data["actors_and_critics"]
        if actors_and_critics is not None and "actors" in actors_and_critics:
            actors_and_critics = {first_level: actors_and_critics}
        self.initialize_policy(actors_and_critics)

        # Strategies are recreated each episode with the initial noise_dt, so apply the
        # decay of the episode start instead of waiting for the first policy update
        for level in self.active_levels:
            if level not in self.calc_noise_from_progress:
                continue
            noise_decay = self.calc_noise_from_progress[level](
                self.get_progress_remaining(level=level, timestamp=self.start)
            )
            for strategy in self.rl_strats[level].values():
                strategy.action_noise.update_noise_decay(noise_decay)

        # Disable initial exploration of the levels which completed the initial experience collection
        self.turn_off_initial_exploration()
        # In continue_learning mode, disable it for loaded strategies of the other levels
        self.turn_off_initial_exploration(loaded_only=True)

    def get_inter_episodic_data(self):
        """
        Dump the inter-episodic data to a dict for storing across simulation runs.

        Returns:
            dict: The inter-episodic data to be stored.
        """

        return {
            "episodes_done": self.episodes_done,
            "eval_episodes_done": self.eval_episodes_done,
            "max_eval": self.max_eval,
            "all_eval": self.rl_eval,
            "avg_all_eval": self.avg_rewards,
            "buffer": dict(self.buffer),
            "actors_and_critics": {
                level: self.rl_algorithm[level].extract_policy()
                for level in self.active_levels
            },
        }

    def turn_off_initial_exploration(self, loaded_only=False) -> None:
        """
        Disable initial exploration mode.

        If `loaded_only=False`, turn it off for all strategies of the levels that collected their initial experience.
        If `loaded_only=True`, only turn it off for loaded strategies of levels in continue_learning mode.
        Each level uses its own ``episodes_collecting_initial_experience``, so that e.g. units can start
        learning before the market.

        Args:
            loaded_only (bool): Whether to disable exploration only for loaded strategies.
        """
        for level in self.active_levels:
            config = self.learning_config[level]
            if loaded_only and not config.continue_learning:
                continue
            if (
                not loaded_only
                and self.episodes_done < config.episodes_collecting_initial_experience
            ):
                continue
            for strategy in self.rl_strats[level].values():
                if not loaded_only or strategy.actor.loaded:
                    strategy.collect_initial_experience_mode = False

    def get_progress_remaining(
        self, level: str = DEFAULT_LEARNING_LEVEL, timestamp: float | None = None
    ) -> float:
        """
        Get the remaining learning progress of a level from the simulation run.

        The progress starts after the initial experience episodes of the level, so that the
        schedules of each level decay over its own learning episodes.

        Args:
            level (str): The learning level.
            timestamp (float, optional): The timestamp to get the progress for. Defaults to the current simulation time.
        """
        if timestamp is None:
            timestamp = self.context.current_timestamp
        total_duration = self.end - self.start
        elapsed_duration = timestamp - self.start

        initial_experience_episodes = self.learning_config[
            level
        ].episodes_collecting_initial_experience
        learning_episodes = (
            self.shared_config.training_episodes - initial_experience_episodes
        )

        if self.episodes_done < initial_experience_episodes:
            progress_remaining = 1
        else:
            progress_remaining = (
                1
                - (
                    (self.episodes_done - initial_experience_episodes)
                    / learning_episodes
                )
                - ((1 / learning_episodes) * (elapsed_duration / total_duration))
            )

        return progress_remaining

    def create_learning_algorithm(
        self, algorithm: str, level: str = DEFAULT_LEARNING_LEVEL
    ):
        """
        Create and initialize the reinforcement learning algorithm of a level.

        This method creates and initializes the reinforcement learning algorithm based on the specified algorithm name. The algorithm
        is associated with the view of its level and configured with relevant hyperparameters.

        Args:
            algorithm (str): The name of the reinforcement learning algorithm.
            level (str): The learning level.
        """
        if algorithm == "matd3":
            self.rl_algorithm[level] = TD3(learning_role=self.get_level_view(level))
        else:
            logger.error(f"Learning algorithm {algorithm} not implemented!")

    def initialize_policy(self, actors_and_critics: dict = None) -> None:
        """
        Initialize the policies of all active levels considering the respective algorithm.

        This method initializes the policy (actor) of the reinforcement learning agent. It tests if we want to continue the learning process with
        stored policies from a former training process. If so, it loads the policies from the specified directory. Otherwise, it initializes the
        respective new policies.

        Args:
            actors_and_critics (dict, optional): The actors and critics per level.
        """
        actors_and_critics = actors_and_critics or {}
        for level in self.active_levels:
            level_actors_and_critics = actors_and_critics.get(level)
            self.rl_algorithm[level].initialize_policy(level_actors_and_critics)

            config = self.learning_config[level]
            if config.continue_learning is True and level_actors_and_critics is None:
                load_path = config.trained_policies_load_path
                directory = Path(load_path) if load_path else None
                if directory and directory.is_dir():
                    logger.info(
                        f"Loading pretrained policies of level '{level}' from {directory}!"
                    )
                    self.rl_algorithm[level].load_params(directory)
                else:
                    raise FileNotFoundError(
                        f"Directory {load_path} does not exist! Cannot load pretrained policies of level '{level}' from trained_policies_load_path!"
                    )

    def save_policies(self, folder: str) -> None:
        """
        Save the policies of all active levels.

        Args:
            folder (str): The folder in the trained_policies_save_path of each level.
        """
        for level in self.active_levels:
            self.rl_algorithm[level].save_params(
                directory=f"{self.learning_config[level].trained_policies_save_path}/{folder}"
            )

    def compare_and_save_policies(self, metrics: dict) -> bool:
        """
        Compare evaluation metrics and save policies based on the best achieved performance according to the metrics calculated.

        This method compares the evaluation metrics, such as reward, profit, and regret, and saves the policies if they achieve the
        best performance in their respective categories. It iterates through the specified modes, compares the current evaluation
        value with the previous best, and updates the best value if necessary. If an improvement is detected, it saves the policy
        and associated parameters.

        metrics contain a metric key like "reward" and the current value.
        This function stores the policies with the highest metric.
        So if minimize is required one should add for example "minus_regret" which is then maximized.

        Returns:
            bool: True if early stopping criteria is triggered.

        Note:
            This method is typically used during the evaluation phase to save policies that achieve superior performance.
            Currently the best evaluation metric is still assessed by the development team and preliminary we use the average rewards.
        """
        if not metrics:
            logger.error("tried to save policies but did not get any metrics")
            return False

        # the first metric is the default one: it decides which policies are saved
        # and, as avg_rewards tracks only a single metric, also the early stopping
        default_metric = next(iter(metrics))
        improved = {}

        for metric, value in metrics.items():
            # add current value to list of all values
            self.rl_eval[metric].append(value)

            # check if the current value is the best value
            improved[metric] = value > self.max_eval[metric]
            if improved[metric]:
                self.max_eval[metric] = value
            else:
                logger.info(
                    f"Current policy not better than best policy, episode: {self.eval_episodes_done + 1}, {metric=}, value={value:.2f}"
                )

        # if the current value is a new max in the default metric - we store the policies in its folder
        if improved[default_metric]:
            self.save_policies(f"{default_metric}_eval_policies")
            logger.info(
                f"New best policy saved, episode: {self.eval_episodes_done + 1}, metric={default_metric}, value={metrics[default_metric]:.2f}"
            )
        return self._early_stopping_triggered(default_metric)

    def _early_stopping_triggered(self, metric: str) -> bool:
        """
        Check whether the evaluation of the given metric has stopped improving.

        Appends the rolling average over the last ``early_stopping_steps`` evaluations to
        ``avg_rewards``. Training is stopped once the relative change of these averages
        over the last ``early_stopping_steps`` entries is below ``early_stopping_threshold``.
        In that case the current policies are saved in the ``last_policies`` folder.

        Args:
            metric (str): The metric whose evaluation history is checked.

        Returns:
            bool: True if the early stopping criteria is triggered.
        """
        config = self.shared_config
        steps = config.early_stopping_steps
        if steps is None:
            # Early stopping is disabled
            return False

        # if we do not see any improvement in the last x evaluation runs we stop the training
        if len(self.rl_eval[metric]) < steps:
            return False

        self.avg_rewards.append(sum(self.rl_eval[metric][-steps:]) / steps)

        if len(self.avg_rewards) < steps:
            return False

        recent_rewards = self.avg_rewards[-steps:]
        min_reward = min(recent_rewards)
        max_reward = max(recent_rewards)

        # Avoid division by zero or unexpected behavior with negative values
        denominator = max(abs(min_reward), 1e-8)
        avg_change = abs((max_reward - min_reward) / denominator)

        if avg_change >= config.early_stopping_threshold:
            return False

        logger.info(
            f"Stopping training as no improvement above {config.early_stopping_threshold * 100}% in last {steps} evaluations for {metric}"
        )
        if (
            config.learning_rate_schedule is not None
            or config.action_noise_schedule is not None
        ):
            logger.info(
                f"Learning rate schedule ({config.learning_rate_schedule}) or action noise schedule ({config.action_noise_schedule}) were scheduled to decay, further learning improvement can be possible. End value of schedule may not have been reached."
            )

        self.save_policies("last_policies")

        return True

    def init_logging(
        self,
        simulation_id: str,
        episode: int,
        eval_episode: int,
        db_uri: str,
        output_agent_addr: str,
        train_start: str,
    ):
        """
        Initialize the logging for the reinforcement learning agent.

        This method initializes the tensor board logger for the reinforcement learning agent.
        It also initializes the parameters required for sending data to the output role.

        Args:
            simulation_id (str): The unique identifier for the simulation.
            episode (int): The current training episode number.
            eval_episode (int): The current evaluation episode number.
            db_uri (str): URI for connecting to the database.
            output_agent_addr (str): The address of the output agent.
            train_start (str): The start time of simulation.
        """

        self.tensor_board_logger = TensorBoardLogger(
            simulation_id=simulation_id,
            db_uri=db_uri,
            learning_mode=self.shared_config.learning_mode,
            evaluation_mode=self.shared_config.evaluation_mode,
            episode=episode,
            eval_episode=eval_episode,
            episodes_collecting_initial_experience={
                level: config.episodes_collecting_initial_experience
                for level, config in self.learning_config.items()
                if config.learning_mode
            },
        )

        # Parameters required for sending data to the output role
        self.db_addr = output_agent_addr

        self.datetime = pd.to_datetime(train_start)

        self.update_steps = {level: 0 for level in self.levels}

    def write_rl_params_to_output(self, cache, level: str = DEFAULT_LEARNING_LEVEL):
        """
        Sends the current rl_strategy update of a level to the output agent.

        Args:
            cache (dict): The complete experience per start and unit_id.
            level (str): The learning level.
        """
        output_agent_list = []

        for unit_id in sorted(cache["obs"][next(iter(cache["obs"]))].keys()):
            starts = cache["obs"].keys()
            for idx, start in enumerate(starts):
                output_dict = {
                    "datetime": start,
                    "unit": unit_id,
                    "level": level,
                    "reward": cache["rewards"][start][unit_id][0],
                    "regret": cache["regret"][start][unit_id][0],
                    "profit": cache["profit"][start][unit_id][0],
                }

                action_tuple = cache["actions"][start][unit_id][0]

                noise_tuple = cache["noises"][start][unit_id][0]

                if action_tuple is not None:
                    action_dim = len(action_tuple)
                    for i in range(action_dim):
                        output_dict[f"actions_{i}"] = action_tuple[i]
                if noise_tuple is not None:
                    for i in range(len(noise_tuple)):
                        output_dict[f"exploration_noise_{i}"] = noise_tuple[i]

                output_agent_list.append(output_dict)

        if self.db_addr and output_agent_list:
            self.context.schedule_instant_message(
                receiver_addr=self.db_addr,
                content={
                    "context": "write_results",
                    "type": "rl_params",
                    "data": output_agent_list,
                },
            )

    def write_rl_grad_params_to_output(
        self,
        learning_rate: float,
        unit_params_list: list[dict],
        level: str = DEFAULT_LEARNING_LEVEL,
    ) -> None:
        """
        Writes learning parameters and critic losses of a level to output at specified time intervals.

        This function processes training metrics for each critic over multiple time steps and
        sends them to a database for storage. It tracks the learning rate and critic losses
        across training iterations, associating each record with a timestamp.

        Parameters
        ----------
        learning_rate : float
            The current learning rate used in training.
        unit_params_list : list[dict]
            A list of dictionaries containing critic losses for each time step.
            Each dictionary maps critic names to their corresponding loss values.
        level : str
            The learning level.
        """
        config = self.learning_config[level]
        # gradient steps performed in previous training episodes
        gradient_steps_done = (
            max(
                self.episodes_done - config.episodes_collecting_initial_experience,
                0,
            )
            * int(
                (timestamp2datetime(self.end) - timestamp2datetime(self.start))
                / pd.Timedelta(config.train_freq)
            )
            * config.gradient_steps
        )

        output_list = [
            {
                "step": gradient_steps_done
                + self.update_steps[level]
                * config.gradient_steps  # gradient steps performed in current training episode
                + gradient_step,
                "unit": u_id,
                "level": level,
                "actor_loss": params["actor_loss"],
                "actor_total_grad_norm": params["actor_total_grad_norm"],
                "actor_max_grad_norm": params["actor_max_grad_norm"],
                "critic_loss": params["critic_loss"],
                "critic_total_grad_norm": params["critic_total_grad_norm"],
                "critic_max_grad_norm": params["critic_max_grad_norm"],
                "learning_rate": learning_rate,
            }
            for gradient_step in range(config.gradient_steps)
            for u_id, params in unit_params_list[gradient_step].items()
        ]

        if self.db_addr:
            self.context.schedule_instant_message(
                receiver_addr=self.db_addr,
                content={
                    "context": "write_results",
                    "type": "rl_grad_params",
                    "data": output_list,
                },
            )

        # Number of network updates (with `self.gradient_steps`) during this episode
        self.update_steps[level] += 1
