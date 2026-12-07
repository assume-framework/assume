# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
from datetime import datetime

import numpy as np
import torch as th

from assume.common.fast_pandas import FastSeries
from assume.common.market_objects import Orderbook
from assume.common.utils import (
    datetime2timestamp,
    get_available_products,
    min_max_scale,
    timestamp2datetime,
)
from assume.markets.base_market import MarketRole
from assume.strategies.learning_strategies import TorchLearningStrategy

logger = logging.getLogger(__name__)


class TorchMarketLearningStrategy(TorchLearningStrategy):
    """
    A strategy to enable machine learning with pytorch for markets.

    The market role calls ``adjust_once_per_episode`` once at the start of the simulation,
    ``adjust_once_per_opening`` before every market opening, and ``calculate_reward`` after
    each clearing. A subclass overrides whichever hook matches the timescale it learns on
    and leaves the other one at its no-op default.

    Args:
        market_role (MarketRole): The market role whose config is adjusted.
        unit_id (str): The id of the learning agent, the market_id.
    """

    def __init__(self, *args, market_role: MarketRole, **kwargs):
        self.market_role = market_role
        super().__init__(*args, **kwargs)

    def adjust_once_per_episode(self) -> None:
        """Adjust the market config based on the action, once at the start of the episode."""

    def adjust_once_per_opening(self) -> None:
        """Adjust the market config based on the action, once before every market opening."""

    def calculate_reward(self, orderbook: Orderbook, market_meta: list[dict]) -> None:
        """
        Calculate the reward of a clearing.

        Args:
            orderbook (Orderbook): All orders of the clearing, accepted and rejected.
            market_meta (list[dict]): The clearing results per product.
        """
        raise NotImplementedError

    def prepare_observations(self, market_id: str) -> None:
        """
        Scale the price and residual load forecasts of the market to [0, 1].

        Args:
            market_id (str): The id of the market.
        """
        forecaster = self.market_role.forecaster
        price = forecaster.price[market_id]
        residual_load = forecaster.residual_load.get(
            market_id, FastSeries(index=forecaster.index, value=0)
        )
        self.scaled_res_load_obs = min_max_scale(
            residual_load, min(residual_load), max(residual_load)
        )
        self.scaled_prices_obs = min_max_scale(price, min(price), max(price))
        self.is_prepared = True

    def create_observation(
        self, market_id: str, start: datetime, end: datetime
    ) -> th.Tensor:
        """
        Constructs the observation tensor from the forecasts of the market.

        The observation is the maximum of the scaled residual load and price forecasts
        over the given window, from start to end.

        Args:
            market_id (str): The id of the market.
            start (datetime): The start of the observation window.
            end (datetime): The end of the observation window.

        Returns:
            torch.Tensor: The observation.
        """
        if not self.is_prepared:
            self.prepare_observations(market_id)

        steps = max(int((end - start).total_seconds() / 3600), 1)
        observation = np.array(
            [
                self.scaled_res_load_obs.window(
                    start, steps, direction="forward"
                ).max(),
                self.scaled_prices_obs.window(start, steps, direction="forward").max(),
            ]
        )
        observation = th.as_tensor(
            observation, dtype=self.float_type, device=self.device
        ).flatten()

        if self.learning_mode:
            self.learning_role.add_observation_to_cache(
                self.unit_id, start, observation
            )

        return observation


class MarketLearningMaxPriceStrategy(TorchMarketLearningStrategy):
    """
    A market strategy which learns the maximum bid price (price cap) of a market.

    The cap is set once per episode, as the action times ``max_bid_price`` of the learning config.
    The observations are the maximum of the residual load and price forecasts of the episode.
    At the end of the episode, the reward is the weighted social welfare of all clearings,
    normalised by the maximum attainable welfare, plus a penalty for clearing prices above the
    price forecast.

    Args:
        market_role (MarketRole): The market role whose price cap is learned.
        unit_id (str): The id of the learning agent, the market_id.
    """

    # mean of the actions during the initial exploration, so the cap starts at max_bid_price
    initial_exploration_mean = 1.0
    # weight of the consumer welfare: 1 = consumer welfare, 0 = producer welfare,
    # 0.5 = allocative efficiency, > 0.5 penalises high clearing prices
    alpha = 1.0
    # weight of the transfer term P* * Q* in the welfare
    price_penalty_weight = 1.0
    # weight of the relative excess of the clearing prices over the price forecast
    forecast_error_weight = 1 / 24

    def __init__(self, *args, market_role: MarketRole, **kwargs):
        super().__init__(
            *args,
            market_role=market_role,
            foresight=kwargs.pop("foresight", 1),
            act_dim=kwargs.pop("act_dim", 1),
            unique_obs_dim=kwargs.pop("unique_obs_dim", 0),
            num_timeseries_obs_dim=kwargs.pop("num_timeseries_obs_dim", 2),
            **kwargs,
        )
        self._reset_episode_sums()

    def _reset_episode_sums(self) -> None:
        """Reset the sums over the clearings of an episode."""
        # realised weighted social welfare
        self._episode_sw = 0.0
        # maximum attainable social welfare (all demand served at zero cost)
        self._episode_max_sw = 0.0
        self._episode_error = 0.0

    def adjust_once_per_episode(self) -> None:
        """Set the maximum bid price of the market for this episode."""
        self._reset_episode_sums()
        start = self.learning_role.start_datetime

        next_observation = self.create_observation(
            market_id=self.market_role.marketconfig.market_id,
            start=start,
            end=self.learning_role.end_datetime,
        )
        actions, noise = self.get_actions(next_observation)

        self.market_role.marketconfig.maximum_bid_price = float(
            actions[0] * self.max_bid_price
        )
        logger.info(
            f"{self.unit_id}: maximum bid price set to {self.market_role.marketconfig.maximum_bid_price:.2f} (action {actions[0]:.4f}, noise {noise[0]:.4f})"
        )

        if self.learning_mode:
            self.learning_role.add_actions_to_cache(self.unit_id, start, actions, noise)

    def calculate_reward(self, orderbook: Orderbook, market_meta: list[dict]) -> None:
        """
        Sum the weighted social welfare (SW) of a clearing and give the reward at the end of the episode.

        The SW of a clearing is

            SW = alpha * sum_{accepted demand} price_d * |v_d*|
               - (1 - alpha) * sum_{accepted supply} price_s * v_s*
               + price_penalty_weight * (1 - 2 * alpha) * P* * Q*

        Rejected demand adds nothing, so a cap which causes unserved demand reduces the SW.
        The reward of the episode is SW / max_SW, where max_SW serves all demand at a clearing
        price of 0, minus ``forecast_error_weight`` times the relative excess of the clearing
        prices over the price forecast.

        Args:
            orderbook (Orderbook): All orders of the clearing, accepted and rejected.
            market_meta (list[dict]): The clearing results per product.
        """
        if not orderbook and not market_meta:
            return

        alpha = self.alpha
        market_id = self.market_role.marketconfig.market_id
        price_forecast = self.market_role.forecaster.price[market_id]

        for order in orderbook:
            accepted_volume = abs(order.get("accepted_volume") or 0.0)
            if order["volume"] < 0:
                self._episode_sw += alpha * order["price"] * accepted_volume
                self._episode_max_sw += alpha * order["price"] * abs(order["volume"])
            else:
                self._episode_sw -= (1 - alpha) * order["price"] * accepted_volume

        for meta in market_meta:
            clearing_price = meta.get("price", 0.0)
            self._episode_sw += (
                self.price_penalty_weight
                * (1 - 2 * alpha)
                * clearing_price
                * meta.get("supply_volume", 0.0)
            )

            forecast_price = price_forecast[meta["product_start"]]
            if forecast_price > 0:
                self._episode_error -= max(
                    (clearing_price - forecast_price) / forecast_price, 0
                )

        # the reward is given once at the end of the episode
        if market_meta:
            last_product_end = market_meta[-1]["product_end"]
        else:
            last_product_end = max(order["end_time"] for order in orderbook)
        if datetime2timestamp(last_product_end) < self.learning_role.end:
            return

        welfare = (
            self._episode_sw / self._episode_max_sw if self._episode_max_sw > 0 else 0.0
        )
        reward = welfare + self.forecast_error_weight * self._episode_error

        if self.learning_mode:
            self.learning_role.add_reward_to_cache(
                self.unit_id,
                self.learning_role.start_datetime,
                reward,
                1 - reward,
                welfare,
            )
            # the recurrent buffer update may run before this last clearing at the same
            # timestamp, so store the complete experience right away
            self.learning_role.trigger_buffer_flush()


class MarketLearningMaxPriceOpeningStrategy(TorchMarketLearningStrategy):
    """
    A market strategy which learns the maximum bid price (price cap) of a market.

    Unlike :class:`MarketLearningMaxPriceStrategy`, which sets the cap once for the whole
    episode, this strategy sets it anew before every market opening, as the action times
    ``max_bid_price`` of the learning config. The observations are the maximum of the residual
    load and price forecasts over the products of the upcoming opening. The reward is given
    right after that opening's clearing: the weighted social welfare of the clearing, normalised
    by the maximum attainable welfare, plus a penalty for clearing prices above the price
    forecast.

    Args:
        market_role (MarketRole): The market role whose price cap is learned.
        unit_id (str): The id of the learning agent, the market_id.
    """

    # mean of the actions during the initial exploration, so the cap starts at max_bid_price
    initial_exploration_mean = 1.0
    # weight of the consumer welfare: 1 = consumer welfare, 0 = producer welfare,
    # 0.5 = allocative efficiency, > 0.5 penalises high clearing prices
    alpha = 1.0
    # weight of the transfer term P* * Q* in the welfare
    price_penalty_weight = 1.0
    # weight of the relative excess of the clearing prices over the price forecast
    forecast_error_weight = 1 / 24

    def __init__(self, *args, market_role: MarketRole, **kwargs):
        super().__init__(
            *args,
            market_role=market_role,
            foresight=kwargs.pop("foresight", 1),
            act_dim=kwargs.pop("act_dim", 1),
            unique_obs_dim=kwargs.pop("unique_obs_dim", 0),
            num_timeseries_obs_dim=kwargs.pop("num_timeseries_obs_dim", 2),
            **kwargs,
        )
        # start of the opening the current action and observation belong to,
        # used to key the matching reward in the learning role's cache
        self._opening_start = None

    def adjust_once_per_opening(self) -> None:
        """Set the maximum bid price of the market for the upcoming opening."""
        market_open = timestamp2datetime(
            self.market_role.context.current_timestamp
        ).replace(microsecond=0)
        products = get_available_products(
            self.market_role.marketconfig.market_products, market_open
        )
        opening_end = (
            max(product[1] for product in products)
            if products
            else market_open + self.market_role.marketconfig.opening_duration
        )
        self._opening_start = market_open

        next_observation = self.create_observation(
            market_id=self.market_role.marketconfig.market_id,
            start=market_open,
            end=opening_end,
        )
        actions, noise = self.get_actions(next_observation)

        self.market_role.marketconfig.maximum_bid_price = float(
            actions[0] * self.max_bid_price
        )
        logger.info(
            f"{self.unit_id}: maximum bid price set to {self.market_role.marketconfig.maximum_bid_price:.2f} (action {actions[0]:.4f}, noise {noise[0]:.4f})"
        )

        if self.learning_mode:
            self.learning_role.add_actions_to_cache(
                self.unit_id, market_open, actions, noise
            )

    def calculate_reward(self, orderbook: Orderbook, market_meta: list[dict]) -> None:
        """
        Give the reward of this opening's clearing right away.

        The weighted social welfare (SW) of the clearing is

            SW = alpha * sum_{accepted demand} price_d * |v_d*|
               - (1 - alpha) * sum_{accepted supply} price_s * v_s*
               + price_penalty_weight * (1 - 2 * alpha) * P* * Q*

        Rejected demand adds nothing, so a cap which causes unserved demand reduces the SW.
        The reward is SW / max_SW, where max_SW serves all demand at a clearing price of 0,
        minus ``forecast_error_weight`` times the relative excess of the clearing prices over
        the price forecast.

        Args:
            orderbook (Orderbook): All orders of the clearing, accepted and rejected.
            market_meta (list[dict]): The clearing results per product.
        """
        if not orderbook and not market_meta:
            return

        alpha = self.alpha
        market_id = self.market_role.marketconfig.market_id
        price_forecast = self.market_role.forecaster.price[market_id]

        sw = 0.0
        max_sw = 0.0
        error = 0.0

        for order in orderbook:
            accepted_volume = abs(order.get("accepted_volume") or 0.0)
            if order["volume"] < 0:
                sw += alpha * order["price"] * accepted_volume
                max_sw += alpha * order["price"] * abs(order["volume"])
            else:
                sw -= (1 - alpha) * order["price"] * accepted_volume

        for meta in market_meta:
            clearing_price = meta.get("price", 0.0)
            sw += (
                self.price_penalty_weight
                * (1 - 2 * alpha)
                * clearing_price
                * meta.get("supply_volume", 0.0)
            )

            forecast_price = price_forecast[meta["product_start"]]
            if forecast_price > 0:
                error -= max((clearing_price - forecast_price) / forecast_price, 0)

        welfare = sw / max_sw if max_sw > 0 else 0.0
        reward = welfare + self.forecast_error_weight * error

        if self.learning_mode:
            self.learning_role.add_reward_to_cache(
                self.unit_id,
                self._opening_start,
                reward,
                1 - reward,
                welfare,
            )
