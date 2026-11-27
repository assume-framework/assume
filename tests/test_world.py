# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import asyncio
from datetime import timedelta
from unittest.mock import MagicMock

import dateutil.rrule as rr
import pytest

from assume import World
from assume.common.forecaster import DemandForecaster, MarketForecaster
from assume.common.market_objects import MarketConfig, MarketProduct
from assume.markets import MarketRole
from assume.scenario.loader_csv import load_scenario_folder
from assume.units.demand import Demand
from assume.world import create_learning_configs
from tests.utils import index, setup_simple_world


def test_world_scenario():
    world = World(database_uri=None, export_csv_path=None)
    load_scenario_folder(
        world, inputs_path="examples/inputs", scenario="example_01a", study_case="base"
    )

    assert world.db_uri is None
    assert world.export_csv_path is None

    assert isinstance(world.loop, asyncio.BaseEventLoop)
    assert world.market_operators.keys()
    assert world.markets.keys()
    assert world.unit_operators.keys()


def test_world_operators_default():
    world = setup_simple_world()
    world.add_unit_operator("test_operator")
    world.add_unit(
        id="test_unit",
        unit_type="demand",
        unit_operator_id="test_operator",
        unit_params={
            "min_power": 0,
            "max_power": -1000,
            "technology": "demand",
            "bidding_strategies": {},
        },
        forecaster=DemandForecaster(index, demand=-100),
    )
    assert "test_operator" in world.unit_operators
    assert len(world.unit_operators["test_operator"].units) == 1


def test_world_operators_by_instance():
    world = setup_simple_world()
    world.add_unit_operator("test_operator")
    world.add_unit_instance(
        operator_id="test_operator",
        unit=Demand(
            id="test_unit",
            unit_operator="test_operator",
            min_power=0,
            max_power=-1000,
            technology="demand",
            bidding_strategies={},
            forecaster=DemandForecaster(index, demand=-100),
        ),
    )
    assert "test_operator" in world.unit_operators
    assert len(world.unit_operators["test_operator"].units) == 1


def test_create_learning_configs():
    assert create_learning_configs({}) == (None, None)

    # a flat learning dict is the config of the units and the shared config
    learning_configs, shared_config = create_learning_configs(
        {"learning_mode": True, "train_freq": "12h"}
    )
    assert learning_configs == {"units": shared_config}
    assert shared_config.train_freq == "12h"

    learning_configs, shared_config = create_learning_configs(
        {
            "shared": {"training_episodes": 20, "train_freq": "6h"},
            "levels": {
                "units": {"learning_mode": True, "train_freq": "12h"},
                "markets": {"learning_mode": True, "learning_rate": 0.01},
            },
            "learning_mode": True,
            "evaluation_mode": False,
        }
    )
    # level settings override the shared ones
    assert learning_configs["units"].train_freq == "12h"
    assert learning_configs["markets"].train_freq == "6h"
    assert learning_configs["markets"].training_episodes == 20
    assert learning_configs["markets"].learning_rate == 0.01
    assert shared_config.learning_mode is True


def test_world_market_forecaster():
    world = setup_simple_world()
    world.add_market_operator("market_operator")
    market_config = MarketConfig(
        "EOM",
        opening_hours=rr.rrule(rr.DAILY, dtstart=world.start, until=world.end),
        market_products=[MarketProduct(timedelta(days=1), 1, timedelta(days=1))],
    )
    forecaster = MagicMock(spec=MarketForecaster, _registries=None)
    world.add_market("market_operator", market_config, forecaster=forecaster)

    market_role = next(
        role
        for role in world.market_operators["market_operator"].roles
        if isinstance(role, MarketRole)
    )
    assert market_role.forecaster is forecaster

    # initialized against all units and markets of the world
    world.init_forecasts()
    assert forecaster._registries is not None
    forecaster.initialize.assert_called_once()
    assert list(forecaster.initialize.call_args.args[1]) == [market_config]


@pytest.mark.require_learning
def test_world_market_strategy_requires_markets_level():
    world = setup_simple_world()
    world.add_market_operator("market_operator")
    market_config = MarketConfig(
        "EOM",
        opening_hours=rr.rrule(rr.DAILY, dtstart=world.start, until=world.end),
        market_products=[MarketProduct(timedelta(days=1), 1, timedelta(days=1))],
        market_strategy="market_learning",
    )
    with pytest.raises(ValueError, match="requires a learning_config"):
        world.add_market("market_operator", market_config)
