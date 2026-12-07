# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from assume.common.base import LearningConfig
from assume.common.forecaster import MarketForecaster
from assume.common.market_objects import MarketConfig, MarketProduct
from assume.common.utils import datetime2timestamp

try:
    from assume.reinforcement_learning import LearningRole
    from assume.strategies.market_strategies import (
        MarketLearningMaxPriceOpeningStrategy,
        MarketLearningMaxPriceStrategy,
    )
except ImportError:
    LearningRole = None

start = datetime(2023, 7, 1)
end = start + timedelta(hours=2)


@pytest.fixture
def market_strategy():
    index = pd.date_range(start, end, freq="h")
    market_role = SimpleNamespace(
        marketconfig=MarketConfig(market_id="EOM", maximum_bid_price=3000),
        forecaster=MarketForecaster(
            index,
            market_prices={"EOM": pd.Series([50, 50, 60], index)},
            residual_load={"EOM": pd.Series([100, 200, 300], index)},
        ),
    )
    learning_config = LearningConfig(
        learning_mode=True,
        algorithm="matd3",
        max_bid_price=100,
        exploration_noise_std=0.0,
        train_freq="2h",
    )
    learning_role = LearningRole({"markets": learning_config}, start, end)
    view = learning_role.get_level_view("markets")
    view.trigger_buffer_flush = MagicMock()
    return MarketLearningMaxPriceStrategy(
        unit_id="EOM", market_role=market_role, learning_role=view
    )


def order(product_start, volume, price, accepted_volume):
    return {
        "start_time": product_start,
        "end_time": product_start + timedelta(hours=1),
        "volume": volume,
        "price": price,
        "accepted_volume": accepted_volume,
    }


def meta(product_start, price, supply_volume):
    return {
        "product_start": product_start,
        "product_end": product_start + timedelta(hours=1),
        "price": price,
        "supply_volume": supply_volume,
    }


@pytest.mark.require_learning
def test_market_strategy_sets_price_cap(market_strategy):
    market_strategy.adjust_once_per_episode()

    # initial exploration without noise: action 1 sets the cap to max_bid_price
    assert market_strategy.market_role.marketconfig.maximum_bid_price == 100
    learning_role = market_strategy.learning_role
    assert learning_role.all_actions[start]["EOM"][0].item() == 1
    # maximum of the scaled residual load and price forecast of the episode
    assert learning_role.all_obs[start]["EOM"][0].tolist() == [0.5, 0.0]


@pytest.mark.require_learning
def test_market_strategy_reward_at_episode_end(market_strategy):
    first, second = start, start + timedelta(hours=1)

    market_strategy.calculate_reward(
        orderbook=[order(first, -100, 3000, -100), order(first, 100, 50, 100)],
        market_meta=[meta(first, 50, 100)],
    )
    # no reward before the end of the episode
    assert start not in market_strategy.learning_role.all_rewards

    # 20 MWh of demand are unserved, the price is set at the cap of 100
    market_strategy.calculate_reward(
        orderbook=[
            order(second, -100, 3000, -80),
            order(second, 80, 60, 80),
            order(second, 50, 150, 0),
        ],
        market_meta=[meta(second, 100, 80)],
    )

    # alpha = 1: SW = demand value - P* * Q*
    welfare = (3000 * 100 - 50 * 100 + 3000 * 80 - 100 * 80) / (3000 * 200)
    # the clearing price of 100 is 100 % above the forecast of 50
    expected_reward = welfare - 1 / 24
    learning_role = market_strategy.learning_role
    assert learning_role.all_rewards[start]["EOM"] == [pytest.approx(expected_reward)]
    assert learning_role.all_profits[start]["EOM"] == [pytest.approx(welfare)]
    learning_role.trigger_buffer_flush.assert_called_once()


@pytest.fixture
def market_opening_strategy():
    index = pd.date_range(start, end, freq="h")
    market_role = SimpleNamespace(
        context=SimpleNamespace(current_timestamp=datetime2timestamp(start)),
        marketconfig=MarketConfig(
            market_id="EOM",
            maximum_bid_price=3000,
            market_products=[MarketProduct(duration=timedelta(hours=1), count=2)],
        ),
        forecaster=MarketForecaster(
            index,
            market_prices={"EOM": pd.Series([50, 50, 60], index)},
            residual_load={"EOM": pd.Series([100, 200, 300], index)},
        ),
    )
    learning_config = LearningConfig(
        learning_mode=True,
        algorithm="matd3",
        max_bid_price=100,
        exploration_noise_std=0.0,
        train_freq="2h",
    )
    learning_role = LearningRole({"markets": learning_config}, start, end)
    view = learning_role.get_level_view("markets")
    return MarketLearningMaxPriceOpeningStrategy(
        unit_id="EOM", market_role=market_role, learning_role=view
    )


@pytest.mark.require_learning
def test_market_opening_strategy_sets_price_cap(market_opening_strategy):
    market_opening_strategy.adjust_once_per_opening()

    # initial exploration without noise: action 1 sets the cap to max_bid_price
    assert market_opening_strategy.market_role.marketconfig.maximum_bid_price == 100
    learning_role = market_opening_strategy.learning_role
    assert learning_role.all_actions[start]["EOM"][0].item() == 1
    # maximum of the scaled residual load and price forecast of the opening's products
    assert learning_role.all_obs[start]["EOM"][0].tolist() == [0.5, 0.0]


@pytest.mark.require_learning
def test_market_opening_strategy_reward_per_opening(market_opening_strategy):
    market_opening_strategy.adjust_once_per_opening()
    first, second = start, start + timedelta(hours=1)

    # 20 MWh of demand are unserved in the second hour, the price is set at the cap of 100
    market_opening_strategy.calculate_reward(
        orderbook=[
            order(first, -100, 3000, -100),
            order(first, 100, 50, 100),
            order(second, -100, 3000, -80),
            order(second, 80, 60, 80),
            order(second, 50, 150, 0),
        ],
        market_meta=[meta(first, 50, 100), meta(second, 100, 80)],
    )

    # alpha = 1: SW = demand value - P* * Q*, summed over both hours of the opening
    welfare = (3000 * 100 - 50 * 100 + 3000 * 80 - 100 * 80) / (3000 * 200)
    # the clearing price of 100 in the second hour is 100 % above the forecast of 50
    expected_reward = welfare - 1 / 24
    learning_role = market_opening_strategy.learning_role
    # unlike the per-episode strategy, the reward is given right away for this one opening
    assert learning_role.all_rewards[start]["EOM"] == [pytest.approx(expected_reward)]
    assert learning_role.all_profits[start]["EOM"] == [pytest.approx(welfare)]
