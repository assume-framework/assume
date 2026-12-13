# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch as th
from mango import Role

from assume.common.base import (
    LearningConfig,
    LearningStrategy,
)
from assume.common.utils import (
    create_rrule,
    datetime2timestamp,
)
from assume.reinforcement_learning.algorithms.base_algorithm import RLAlgorithm
from assume.reinforcement_learning.algorithms.maddpg import DDPG
from assume.reinforcement_learning.algorithms.mappo import PPO
from assume.reinforcement_learning.algorithms.matd3 import TD3
from assume.reinforcement_learning.learning_utils import (
    linear_schedule_func,
    resolve_device,
)
from assume.reinforcement_learning.tensorboard_logger import TensorBoardLogger

logger = logging.getLogger(__name__)


class Learning(Role):
    """Manages the learning process of reinforcement learning agents.

    This class handles the general processes for reinforcement learning,
    including the management of learning strategies, handling necessary communication
    within the framework and coordinating auxiliary functions. Algorithmic-specific
    details are delegated to the respective RLAlgorithm class.

    Args:
        learning_config (LearningConfig): The configuration for the learning process.
        start (datetime.datetime): The start datetime for the simulation.
        end (datetime.datetime): The end datetime for the simulation.

    """

    def __init__(
        self,
        learning_config: LearningConfig,
        start: datetime,
        end: datetime,
    ):
        super().__init__()

        self.episodes_done = 0
        self.rl_strats: dict[int, LearningStrategy] = {}
        self.learning_config = learning_config

        self.device = resolve_device(self.learning_config.device or "cpu")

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
        if self.learning_config.learning_mode:
            # only in learning mode, where policies are updated
            # configure additional learning parameters if we are in learning or evaluation mode
            if self.learning_config.learning_rate_schedule == "linear":
                self.calc_lr_from_progress = linear_schedule_func(
                    self.learning_config.learning_rate
                )
            else:
                self.calc_lr_from_progress = lambda x: (
                    self.learning_config.learning_rate
                )

            self.eval_episodes_done = 0

            # store evaluation values
            self.max_eval = defaultdict(lambda: -1e9)
            self.rl_eval = defaultdict(list)
            # list of avg_changes
            self.avg_rewards = []

            self.tensor_board_logger = None
            self.update_steps = None

        if self.learning_config.learning_mode or self.learning_config.evaluation_mode:
            # either in leanring or eval mode
            # function that initializes learning, needs to be an extra function so that it can be called after buffer is given to Role
            self.create_learning_algorithm(self.learning_config.algorithm)

            # init the cache dict for all learning instances in this role.
            # Which fields are collected per time-step is determined by the chosen algorithm (see RLAlgorithm.buffer_fields), so e.g. only
            # on-policy algorithms (PPO/MAPPO) end up caching log-probs for GAE computation.
            # Note: we use atomic-swaps later to ensure no overwrites while we write the data into the buffer
            # this works since we do not use multi-threading, otherwise threading.locks would be needed here.
            self.buffer_fields = self.rl_algorithm.buffer_fields
            self.cache = self._new_cache()

    def on_ready(self):
        """Set up the learning role for reinforcement learning training.

        Note:
            This method prepares the learning role for the reinforcement learning training process.
            It subscribes to relevant messages for handling the training process and schedules
            recurrent tasks for policy updates based on the specified training frequency.
            This cannot happen in the init since the context (compare mango agents) is not
            yet available there. To avoid inconsistent replay buffer states (e.g. observation
            and action has been stored but not the reward), this slightly shifts the timing
            of the buffer updates.
        """
        super().on_ready()

        shifted_start = self.start_datetime + pd.Timedelta(
            self.learning_config.train_freq
        )  # shift start by hours in time frequency

        recurrency_task = create_rrule(
            start=shifted_start,
            end=self.end_datetime,
            freq=self.learning_config.train_freq,
        )

        self.context.schedule_recurrent_task(
            self.store_to_buffer_and_update,
            recurrency_task,
            src="no_wait",
        )

    def sync_train_freq_with_simulation_horizon(self) -> str | None:
        """Ensure self.train_freq evenly divides the simulation length.

        If not, adjust self.train_freq (in-place) and return the new string, otherwise return None.
        Uses self.start_datetime/self.end_datetime when available, otherwise falls back to timestamp fields.
        """

        # ensure train_freq evenly divides simulation length (may adjust self.train_freq)

        if not self.learning_config.learning_mode:
            return None

        train_freq_str = str(self.learning_config.train_freq)
        try:
            train_freq = pd.Timedelta(train_freq_str)
        except Exception:
            logger.warning(
                f"Invalid train_freq '{train_freq_str}' — skipping adjustment."
            )
            return None
        total_length = self.end_datetime - self.start_datetime
        assert total_length >= train_freq, (
            f"Simulation length ({total_length}) must be at least as long as train_freq ({train_freq_str})"
        )
        quotient, remainder = divmod(total_length, train_freq)

        if remainder != pd.Timedelta(0):
            n_intervals = int(quotient) + 1
            new_train_freq_hours = int(
                (total_length / n_intervals).total_seconds() / 3600
            )
            new_train_freq_str = f"{new_train_freq_hours}h"
            self.learning_config.train_freq = new_train_freq_str

            logger.warning(
                f"Simulation length ({total_length}) is not divisible by train_freq ({train_freq_str}). "
                f"Adjusting train_freq to {new_train_freq_str}."
            )

        return self.learning_config.train_freq

    def determine_validation_interval(self) -> int:
        """Compute and validate validation_interval.

        Returns:
            validation_interval (int)
        Raises:
            ValueError if training_episodes is too small.
        """
        default_interval = self.learning_config.validation_episodes_interval
        training_episodes = self.learning_config.training_episodes
        validation_interval = min(training_episodes, default_interval)

        initial_experience_episodes = (
            self.rl_algorithm.episodes_collecting_initial_experience
        )
        min_required_episodes = initial_experience_episodes + validation_interval

        if training_episodes < min_required_episodes:
            requirement = (
                f"greater than the sum of initial experience episodes ({initial_experience_episodes}) and evaluation interval ({validation_interval})"
                if initial_experience_episodes
                else f"greater than the evaluation interval ({validation_interval})"
            )
            raise ValueError(
                f"Training episodes ({training_episodes}) must be {requirement}."
            )

        return validation_interval

    def determine_min_episode_for_eval(self, validation_interval: int) -> int:
        """Determine the first episode at which evaluation runs may start.

        Evaluating a policy is meaningless while the agents are still collecting
        initial experience with random actions, so the first evaluation run is
        pushed back by ``episodes_collecting_initial_experience``

        Args:
            validation_interval: The interval as returned by
                ``determine_validation_interval``.

        Returns:
            The first episode number eligible for an evaluation run.
        """
        return (
            self.rl_algorithm.episodes_collecting_initial_experience
            + validation_interval
        )

    def register_strategy(self, strategy: LearningStrategy) -> None:
        """Register a learning strategy with this learning role.

        Args:
            strategy (LearningStrategy): The learning strategy to register.

        """

        self.rl_strats[strategy.unit_id] = strategy

        # let the algorithm attach its exploration noise to the strategy, if it uses any
        self.rl_algorithm.setup_strategy_noise(strategy)

    def _new_cache(self) -> dict[str, defaultdict]:
        """Create an empty cache dict, one defaultdict per field this algorithm collects.

        Which fields are present is determined by ``self.buffer_fields`` (see ``RLAlgorithm.buffer_fields``), so off-policy and on-policy
        algorithms end up with different sets of fields without any         conditional logic here.
        """
        return {
            field: defaultdict(lambda: defaultdict(list))
            for field in self.buffer_fields
        }

    async def store_to_buffer_and_update(self) -> None:
        # Atomic dict operations - create new reference, then reset the live
        # cache immediately with fresh defaultdicts.
        current_cache = self.cache
        self.cache = self._new_cache()

        # Get timestamps from cache we took
        all_timestamps = sorted(current_cache["obs"].keys())
        if len(all_timestamps) > 1:
            # Identify all incomplete timesteps (no reward yet)
            incomplete_timestamps = [
                ts for ts in all_timestamps if ts not in current_cache["rewards"]
            ]

            # Process only complete timesteps
            timestamps_to_process = [
                ts for ts in all_timestamps if ts not in incomplete_timestamps
            ]

            # Carry over incomplete timesteps to the new cache dict so they are not lost when the cache was reset above. Reward-time
            # fields are excluded since they only ever arrive together with the reward, i.e. never on an incomplete timestep.
            carry_over_fields = [
                f
                for f in self.buffer_fields
                if f not in ("rewards", "regret", "profit")
            ]
            for ts in incomplete_timestamps:
                for field in carry_over_fields:
                    if ts in current_cache[field]:
                        self.cache[field][ts] = current_cache[field][ts]

            # Create filtered cache (only complete timesteps)
            cache = {
                field: {t: current_cache[field][t] for t in timestamps_to_process}
                for field in self.buffer_fields
            }

            # write data to output agent
            self.write_rl_params_to_output(cache)

            # if we are training also update the policy and write data into buffer
            if not self.learning_config.evaluation_mode:
                # Process cache in background
                await self._store_to_buffer_and_update_sync(cache, self.device)
        else:
            logger.warning("No experience retrieved to store in buffer at update step!")

    async def _store_to_buffer_and_update_sync(self, cache, device) -> None:
        """Process strategy data into the buffer and trigger policy update.

        This function takes all the information that the strategies wrote into the
        learning_role cache dicts and post-processes them to fit into the buffer.
        """
        first_start = next(iter(cache["obs"]))
        for name, buffer in [
            ("observations", cache["obs"]),
            ("actions", cache["actions"]),
            ("rewards", cache["rewards"]),
        ]:
            # check if all entries for the buffers have the same number of unit_ids as rl_strats
            if len(buffer[first_start]) != len(self.rl_strats):
                logger.error(
                    f"Number of unit_ids with {name} in learning role ({len(buffer[first_start])}) does not match number of rl_strats ({len(self.rl_strats)}). "
                    "It seems like some learning_instances are not reporting experience. Cannot store to buffer and update policy!"
                )
                return

        # Add data to buffer - the algorithm knows the layout of its own buffer
        self.rl_algorithm.store_experience(cache, device)

        # Only update policy after initial experience episodes, if any.
        if (
            self.episodes_done
            >= self.rl_algorithm.episodes_collecting_initial_experience
        ):
            self.rl_algorithm.update_policy()

    def add_observation_to_cache(self, unit_id, start, observation) -> None:
        """Add the observation to the cache dict, per unit_id.

        Args:
            unit_id (str): The id of the unit.
            start: The start time.
            observation (torch.Tensor): The observation to be added.

        """
        self.cache["obs"][start][unit_id].append(observation)

    def add_actions_to_cache(
        self, unit_id, start, action, noise, extra_data: dict[str, object] | None = None
    ) -> None:
        """Add the action and noise to the cache dict, per unit_id.

        Args:
            unit_id (str): The id of the unit.
            start: The start time.
            action (torch.Tensor): The action to be added.
            noise (torch.Tensor): The noise to be added.
            extra_data: Extra per-action data returned by
                ``RLAlgorithm.get_action`` alongside the action, keyed by
                buffer field name (e.g. PPO/MAPPO's value estimate, log-prob,
                and done flag for GAE). None for algorithms with nothing
                extra to cache at action time.

        """

        # Reject only a missing identifier. Integer 0 is a valid unit id.
        if unit_id is None or unit_id == "":
            logger.warning(
                f"Got invalid unit_id while storing learning experience: {unit_id}"
            )
            return

        self.cache["actions"][start][unit_id].append(action)
        self.cache["noises"][start][unit_id].append(noise)

        if not extra_data:
            return

        for field, value in extra_data.items():
            # Avoid duplicate appends if add_actions_to_cache is called
            # multiple times for the same unit/timestamp during one market step.
            if self.cache[field][start][unit_id]:
                continue
            self.cache[field][start][unit_id].append(value)

    def add_reward_to_cache(self, unit_id, start, reward, regret, profit) -> None:
        """Add the reward to the cache dict, per unit_id.

        Args:
            unit_id: The id of the unit.
            start: The start time.
            reward: The reward to be added.
            regret: The regret to be added.
            profit: The profit to be added.
        """
        self.cache["rewards"][start][unit_id].append(reward)
        self.cache["regret"][start][unit_id].append(regret)
        self.cache["profit"][start][unit_id].append(profit)

    def load_inter_episodic_data(self, inter_episodic_data):
        """Load the inter-episodic data from the dict stored across simulation runs.

        Args:
            inter_episodic_data: The inter-episodic data to be loaded.
        """
        self.episodes_done = inter_episodic_data["episodes_done"]
        self.eval_episodes_done = inter_episodic_data["eval_episodes_done"]
        self.max_eval = inter_episodic_data["max_eval"]
        self.rl_eval = inter_episodic_data["all_eval"]
        self.avg_rewards = inter_episodic_data["avg_all_eval"]
        self.rl_algorithm.buffer = inter_episodic_data["buffer"]

        self.initialize_policy(inter_episodic_data["actors_and_critics"])
        if hasattr(self.rl_algorithm, "cumulative_gradient_steps"):
            self.rl_algorithm.cumulative_gradient_steps = inter_episodic_data.get(
                "cumulative_gradient_steps", 0
            )

        # Strategies are recreated each episode with the initial noise_dt, so apply the
        # decay of the episode start instead of waiting for the first policy update.
        # The schedule lives on the algorithm, because MAPPO has no action noise.
        if hasattr(self.rl_algorithm, "calc_noise_from_progress"):
            noise_decay = self.rl_algorithm.calc_noise_from_progress(
                self.get_progress_remaining(timestamp=self.start)
            )
            for strategy in self.rl_strats.values():
                action_noise = getattr(strategy, "action_noise", None)
                if action_noise is not None:
                    action_noise.update_noise_decay(noise_decay)

        # Disable initial exploration if initial experience collection is complete or not performed.
        if (
            self.episodes_done
            >= self.rl_algorithm.episodes_collecting_initial_experience
        ):
            self.turn_off_initial_exploration()

        # In continue_learning mode, disable it only for loaded strategies
        elif self.learning_config.continue_learning:
            self.turn_off_initial_exploration(loaded_only=True)

    def get_inter_episodic_data(self):
        """Dump the inter-episodic data to a dict for storing across simulation runs.

        Returns:
            The inter-episodic data to be stored.
        """

        buffer = self.rl_algorithm.buffer
        if buffer is not None and not self.rl_algorithm.retain_buffer_between_episodes:
            close_rollout = getattr(self.rl_algorithm, "close_rollout", None)
            if close_rollout is not None:
                close_rollout()
            else:
                buffer.reset()

        return {
            "episodes_done": self.episodes_done,
            "eval_episodes_done": self.eval_episodes_done,
            "max_eval": self.max_eval,
            "all_eval": self.rl_eval,
            "avg_all_eval": self.avg_rewards,
            "buffer": buffer,
            "actors_and_critics": self.rl_algorithm.extract_policy(),
            "cumulative_gradient_steps": getattr(
                self.rl_algorithm, "cumulative_gradient_steps", 0
            ),
        }

    def turn_off_initial_exploration(self, loaded_only=False) -> None:
        """Disable initial exploration mode.

        If `loaded_only=True`, only turn off exploration for strategies that were loaded (used in continue_learning mode).
        If `loaded_only=False`, turn it off for all strategies.

        Args:
            loaded_only: Whether to disable exploration only for loaded strategies.
        """
        for strategy in self.rl_strats.values():
            if loaded_only:
                if strategy.actor.loaded:
                    strategy.collect_initial_experience_mode = False
            else:
                strategy.collect_initial_experience_mode = False

    def get_progress_remaining(self, timestamp: float | None = None) -> float:
        """Get the remaining learning progress from the simulation run.

        Args:
            timestamp: The timestamp to get the progress for. Defaults to the current simulation time.
        """
        if timestamp is None:
            timestamp = self.context.current_timestamp
        total_duration = self.end - self.start
        elapsed_duration = timestamp - self.start

        initial_experience_episodes = (
            self.rl_algorithm.episodes_collecting_initial_experience
        )
        learning_episodes = (
            self.learning_config.training_episodes - initial_experience_episodes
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

    def create_learning_algorithm(self, algorithm: RLAlgorithm):
        """Create and initialize the reinforcement learning algorithm.

        This method creates and initializes the reinforcement learning algorithm based on
        the specified algorithm name. The algorithm is associated with the learning role
        and configured with relevant hyperparameters.

        Args:
            algorithm: The name of the reinforcement learning algorithm.
        """
        if algorithm == "matd3":
            self.rl_algorithm = TD3(learning_role=self)
        elif algorithm == "maddpg":
            self.rl_algorithm = DDPG(learning_role=self)
        elif algorithm == "mappo":
            self.rl_algorithm = PPO(learning_role=self)
        else:
            raise ValueError(
                f"Learning algorithm {algorithm} not implemented! Please go back to the config and configure a know algorithm"
            )

    def initialize_policy(self, actors_and_critics: dict = None) -> None:
        """
        Initialize the policy of the reinforcement learning agent considering the respective algorithm.

        This method initializes the policy (actor) of the reinforcement learning agent. It
        tests if we want to continue the learning process with stored policies from a former
        training process. If so, it loads the policies from the specified directory.
        Otherwise, it initializes the respective new policies.

        Args:
            actors_and_critics: The pre-initialized actor and critic policies.
        """

        self.rl_algorithm.initialize_policy(actors_and_critics)

        if (
            self.learning_config.continue_learning is True
            and actors_and_critics is None
        ):
            load_path = self.learning_config.trained_policies_load_path
            directory = Path(load_path) if load_path else None
            if directory and directory.is_dir():
                logger.info(f"Loading pretrained policies from {directory}!")
                self.rl_algorithm.load_params(directory)
            else:
                raise FileNotFoundError(
                    f"Directory {load_path} does not exist! Cannot load pretrained policies from trained_policies_load_path!"
                )

    def compare_and_save_policies(self, metrics: dict) -> bool:
        """Compare evaluation metrics and save best performing policies.

        This method compares the evaluation metrics, such as reward, profit, and regret,
        and saves the policies if they achieve the best performance in their respective
        categories. It iterates through the specified modes, compares the current evaluation
        value with the previous best, and updates the best value if necessary. If an improvement
        is detected, it saves the policy and associated parameters.

        Metrics contain a metric key like "reward" and the current value. This function
        stores the policies with the highest metric. If minimize is required, one should
        add for example "minus_regret" which is then maximized.

        Args:
            metrics: Dictionary of metrics evaluated.

        Returns:
            True if early stopping criteria is triggered, False otherwise.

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
            self.rl_algorithm.save_params(
                directory=f"{self.learning_config.trained_policies_save_path}/{default_metric}_eval_policies"
            )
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
        steps = self.learning_config.early_stopping_steps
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

        if avg_change >= self.learning_config.early_stopping_threshold:
            return False

        logger.info(
            f"Stopping training as no improvement above {self.learning_config.early_stopping_threshold * 100}% in last {steps} evaluations for {metric}"
        )
        decaying = []
        if self.learning_config.learning_rate_schedule:
            decaying.append("learning rate")
        if self.learning_config.off_policy.action_noise_schedule:
            decaying.append("action noise")
        if decaying:
            logger.info(
                f"Further learning improvement may be possible, as the {' and '.join(decaying)} decay might not have reached its end value."
            )

        self.rl_algorithm.save_params(
            directory=f"{self.learning_config.trained_policies_save_path}/last_policies"
        )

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
        """Initialize the logging for the reinforcement learning agent.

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
            learning_mode=self.learning_config.learning_mode,
            evaluation_mode=self.learning_config.evaluation_mode,
            episode=episode,
            eval_episode=eval_episode,
            episodes_collecting_initial_experience=self.rl_algorithm.episodes_collecting_initial_experience,
        )

        # Parameters required for sending data to the output role
        self.db_addr = output_agent_addr

        self.datetime = pd.to_datetime(train_start)

        self.update_steps = 0

    def write_rl_params_to_output(self, cache):
        """Sends the current rl_strategy update to the output agent.

        Args:
            cache: The data cache from the strategies.
        """
        output_agent_list = []

        for unit_id in sorted(cache["obs"][next(iter(cache["obs"]))].keys()):
            starts = cache["obs"].keys()
            for idx, start in enumerate(starts):
                output_dict = {
                    "datetime": start,
                    "unit": unit_id,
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
        self, learning_rate: float, unit_params_list: list[dict]
    ) -> None:
        """Writes learning parameters and critic losses to output at specified intervals.

        This function processes training metrics for each critic over multiple time steps and
        sends them to a database for storage. It tracks the learning rate and critic losses
        across training iterations, associating each record with a timestamp.

        Args:
            learning_rate: The current learning rate used in training.
            unit_params_list: A list of dictionaries containing critic losses for each
                time step (mapping critic names to their losses in dict).
        """
        # How many gradient steps this update performed, and what global step
        # index to start counting from, depends on the algorithm (off-policy
        # vs on-policy) — see RLAlgorithm.compute_gradient_step_range.
        gradient_step_range, base_step = self.rl_algorithm.compute_gradient_step_range(
            unit_params_list
        )

        output_list = [
            {
                "step": base_step + gradient_step,
                "unit": u_id,
                "actor_loss": params["actor_loss"],
                "actor_total_grad_norm": params["actor_total_grad_norm"],
                "actor_max_grad_norm": params["actor_max_grad_norm"],
                "critic_loss": params["critic_loss"],
                "critic_total_grad_norm": params["critic_total_grad_norm"],
                "critic_max_grad_norm": params["critic_max_grad_norm"],
                "learning_rate": learning_rate,
            }
            for gradient_step in gradient_step_range
            for u_id, params in unit_params_list[gradient_step].items()
        ]

        try:
            import asyncio

            asyncio.get_running_loop()
            loop_is_running = True
        except RuntimeError:
            loop_is_running = False

        if self.db_addr and loop_is_running:
            self.context.schedule_instant_message(
                receiver_addr=self.db_addr,
                content={
                    "context": "write_results",
                    "type": "rl_grad_params",
                    "data": output_list,
                },
            )

        # Number of network updates (with `self.gradient_steps`) during this episode
        self.update_steps += 1
