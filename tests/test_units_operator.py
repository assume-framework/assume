# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from collections.abc import AsyncIterator
from copy import copy
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import pandas as pd
import pytest
from dateutil import rrule as rr
from dateutil.relativedelta import relativedelta as rd
from mango import RoleAgent, activate, create_tcp_container
from mango.util.clock import ExternalClock
from mango.util.termination_detection import tasks_complete_or_sleeping

from assume.common.fast_pandas import FastIndex
from assume.common.forecaster import (
    DemandForecaster,
    PowerplantForecaster,
    UnitForecaster,
)
from assume.common.market_objects import MarketConfig, MarketProduct
from assume.common.units_operator import UnitsOperator
from assume.common.utils import datetime2timestamp
from assume.strategies.flexable_storage import StorageEnergyHeuristicFlexableStrategy
from assume.strategies.naive_strategies import EnergyNaiveStrategy
from assume.strategies.portfolio_strategies import (
    UnitsOperatorDirectStrategy,
    UnitsOperatorEnergyHeuristicCournotStrategy,
)
from assume.units.demand import Demand
from assume.units.powerplant import PowerPlant
from assume.units.storage import Storage

start = datetime(2020, 1, 1)
end = datetime(2020, 12, 2)


@pytest.fixture
async def units_operator() -> UnitsOperator:
    market_id = "EOM"
    marketconfig = MarketConfig(
        market_id=market_id,
        opening_hours=rr.rrule(rr.HOURLY, dtstart=start, until=end),
        opening_duration=rd(hours=1),
        market_mechanism="pay_as_clear",
        market_products=[MarketProduct(rd(hours=1), 1, rd(hours=1))],
    )
    clock = ExternalClock(0)
    container = create_tcp_container(addr=("0.0.0.0", 9098), clock=clock)
    units_agent = RoleAgent()
    units_role = UnitsOperator(available_markets=[marketconfig])
    units_agent.add_role(units_role)
    agent_id = container.register(units_agent)

    index = FastIndex(start=start, end=end + pd.Timedelta(hours=4), freq="1h")

    params_dict = {
        "bidding_strategies": {"EOM": EnergyNaiveStrategy()},
        "technology": "energy",
        "unit_operator": agent_id,
        "max_power": -1000,
        "min_power": 0,
        "forecaster": DemandForecaster(index, market_prices={"EOM": 50}, demand=-1000),
    }
    unit = Demand("testdemand", **params_dict)
    units_role.add_unit(unit)

    start_ts = datetime2timestamp(start)
    clock.set_time(start_ts)

    async with activate(container):
        yield units_role
        end_ts = datetime2timestamp(end)
        clock.set_time(end_ts)
        await tasks_complete_or_sleeping(container)


async def test_set_unit_dispatch(units_operator: UnitsOperator):
    orderbook = [
        {
            "start_time": start,
            "end_time": start + rd(hours=1),
            "volume": 500,
            "accepted_volume": 500,
            "price": 1000,
            "accepted_price": 1000,
            "agent_addr": "gen1",
            "unit_id": "testdemand",
            "only_hours": None,
        }
    ]
    marketconfig = units_operator.available_markets[0]

    assert units_operator.units["testdemand"].outputs["energy"].max() == 0

    units_operator.set_unit_dispatch(orderbook, marketconfig)
    assert units_operator.units["testdemand"].outputs["energy"].max() == 500


async def test_write_actual_dispatch(units_operator: UnitsOperator):
    units_operator.write_actual_dispatch("energy")
    assert units_operator.last_sent_dispatch["energy"] > 0
    assert units_operator.last_sent_dispatch["test"] == 0
    units_operator.write_actual_dispatch("test")
    assert units_operator.last_sent_dispatch["test"] > 0


async def test_independent_bids_portfolio(units_operator: UnitsOperator):
    marketconfig = units_operator.available_markets[0]
    from assume.common.utils import get_available_products

    products = get_available_products(marketconfig.market_products, start)
    strategy = UnitsOperatorDirectStrategy()
    orderbook = strategy.calculate_bids(units_operator, marketconfig, products)
    assert len(orderbook) == 1

    assert orderbook[0]["volume"] == -1000
    assert orderbook[0]["price"] == 3000


def add_plant(units_operator: UnitsOperator) -> PowerPlant:
    """Adds a power plant of 1000 MW with a marginal cost of 20 €/MWh."""
    index = units_operator.units["testdemand"].index
    plant = PowerPlant(
        id="testplant",
        unit_operator="test_operator",
        technology="hard coal",
        bidding_strategies={"EOM": EnergyNaiveStrategy()},
        max_power=1000,
        min_power=0,
        efficiency=0.5,
        fuel_type="hard coal",
        forecaster=PowerplantForecaster(index, fuel_prices={"hard coal": 10}),
    )
    units_operator.units["testplant"] = plant
    return plant


async def test_cournot_portfolio(units_operator: UnitsOperator):
    """The markup depends on the generation capacity in the market and only applies to it."""
    plant = add_plant(units_operator)
    other_plant = copy(plant)
    other_plant.bidding_strategies = {"other_market": EnergyNaiveStrategy()}
    storage = Storage(
        id="teststorage",
        unit_operator="test_operator",
        technology="hydro",
        bidding_strategies={"EOM": StorageEnergyHeuristicFlexableStrategy()},
        max_power_charge=-100,
        max_power_discharge=100,
        capacity=1000,
        initial_soc=0.5,
        forecaster=UnitForecaster(plant.index, market_prices={"EOM": 50}),
    )
    units_operator.units |= {"other_plant": other_plant, "teststorage": storage}
    market_config = units_operator.available_markets[0]
    market_config.additional_fields = ["bid_type"]

    bids = UnitsOperatorEnergyHeuristicCournotStrategy(markup=0.01).calculate_bids(
        units_operator, market_config, [(start, start + rd(hours=1), None)]
    )
    storage_bid = storage.calculate_bids(
        market_config, [(start, start + rd(hours=1), None)]
    )[0]
    assert [(b["unit_id"], b["bid_id"], b["volume"], b["price"]) for b in bids] == [
        ("testdemand", "testdemand_1", -1000, 3000),
        ("testplant", "testplant_1", 1000, 20 + 0.01 * 1000),
        ("teststorage", "teststorage_1", storage_bid["volume"], storage_bid["price"]),
    ]
    assert all("bid_type" in bid for bid in bids)
    assert {bid["agent_addr"] for bid in bids} == {units_operator.context.addr}


async def test_average_operating_time_after_execution(units_operator: UnitsOperator):
    """The operating time is updated when the dispatch is executed, without the current step."""
    plant = add_plant(units_operator)
    plant.outputs["energy"].loc[start : start + rd(hours=3)] = [500, 500, 0, 500]
    clock = units_operator.context.context.clock
    last = datetime2timestamp(start)
    clock.set_time(last + 3 * 3600)
    units_operator.get_actual_dispatch("energy", last)
    assert plant.avg_op_time == 2


async def test_get_actual_dispatch(units_operator: UnitsOperator):
    # GIVEN the first hour happened
    # the UnitOperator does not
    clock = units_operator.context.context.clock

    last = clock.time
    clock.set_time(clock.time + 3600)
    # WHEN actual_dispatch is called
    market_dispatch, unit_dfs = units_operator.get_actual_dispatch("energy", last)
    # THEN resulting unit dispatch dataframe contains one row for the previous step,
    # as the current step may still change with a clearing at the same time
    assert datetime2timestamp(unit_dfs[0]["time"][0]) == last
    assert len(unit_dfs[0]["time"]) == 1
    assert len(market_dispatch) == 0
    # all units export their costs, independent of the bidding strategy
    assert {"starting_costs", "total_costs"} <= unit_dfs[0].keys()

    # WHEN another hour passes
    last = clock.time
    clock.set_time(clock.time + 3600)

    # THEN resulting unit dispatch dataframe contains only one row for the previous step
    market_dispatch, unit_dfs = units_operator.get_actual_dispatch("energy", last)
    assert datetime2timestamp(unit_dfs[0]["time"][0]) == last
    assert len(unit_dfs[0]["time"]) == 1
    assert len(market_dispatch) == 0

    last = clock.time
    clock.set_time(clock.time + 3600)

    market_dispatch, unit_dfs = units_operator.get_actual_dispatch("energy", last)
    assert datetime2timestamp(unit_dfs[0]["time"][0]) == last
    assert len(unit_dfs[0]["time"]) == 1
    assert len(market_dispatch) == 0


plant_index = FastIndex(start=start, end=start + pd.Timedelta(hours=6), freq="1h")
t0 = start + pd.Timedelta(hours=1)
t1 = t0 + pd.Timedelta(hours=1)
t2 = t1 + pd.Timedelta(hours=1)


@dataclass
class PlantOperator:
    """The units operator under test and everything it sent to the output agent."""

    operator: UnitsOperator
    clock: ExternalClock
    container: Any
    exports: list[dict]


@pytest.fixture
async def plant_operator(monkeypatch) -> AsyncIterator[PlantOperator]:
    """
    A units operator with one power plant (min power 200 MW) on three markets:
    EOM and LTM trade energy, CRM trades positive capacity.
    """
    markets = [
        MarketConfig(
            market_id=market_id,
            opening_hours=rr.rrule(rr.HOURLY, dtstart=start, until=end),
            product_type=product_type,
            market_products=[MarketProduct(rd(hours=1), 1, rd(hours=1))],
        )
        for market_id, product_type in [
            ("EOM", "energy"),
            ("LTM", "energy"),
            ("CRM", "capacity_pos"),
        ]
    ]
    clock = ExternalClock(0)
    container = create_tcp_container(addr=("0.0.0.0", 9097), clock=clock)
    units_agent = RoleAgent()
    operator = UnitsOperator(available_markets=markets)
    units_agent.add_role(operator)
    container.register(units_agent)

    forecaster = PowerplantForecaster(
        plant_index,
        availability=1,
        fuel_prices={"lignite": 10, "co2": 10},
        market_prices={"EOM": 50},
    )
    plant = PowerPlant(
        id="plant",
        unit_operator="operator",
        technology="lignite",
        bidding_strategies={
            market.market_id: EnergyNaiveStrategy() for market in markets
        },
        index=plant_index,
        max_power=1000,
        min_power=200,
        efficiency=0.5,
        fuel_type="lignite",
        emission_factor=0.5,
        forecaster=forecaster,
    )
    operator.add_unit(plant)
    for market in markets:
        operator.registered_markets[market.market_id] = market

    clock.set_time(datetime2timestamp(start))
    async with activate(container):
        # collect what would be sent to the output agent instead of sending it:
        # the operator only exports with an output agent address, so here the dispatch
        # is scheduled as instant message and the units are sent directly
        exports = []

        async def send_message(content, receiver_addr, **kwargs):
            exports.append(content)

        monkeypatch.setattr(
            operator.context.data, "output_agent_addr", "db", raising=False
        )
        monkeypatch.setattr(
            operator.context,
            "schedule_instant_message",
            lambda content, receiver_addr, **kwargs: exports.append(content),
        )
        monkeypatch.setattr(operator.context, "send_message", send_message)
        yield PlantOperator(operator, clock, container, exports)
        clock.set_time(datetime2timestamp(end))
        await tasks_complete_or_sleeping(container)


def clear(setup: PlantOperator, market_id: str, at: datetime, *orders) -> None:
    """
    A market clears at ``at`` and accepts the given orders of the plant,
    each given as (start, end, volume, price).
    """
    setup.clock.set_time(datetime2timestamp(at))
    accepted_orders = [
        {
            "start_time": order_start,
            "end_time": order_end,
            "volume": volume,
            "accepted_volume": volume,
            "price": price,
            "accepted_price": price,
            "agent_addr": "operator",
            "unit_id": "plant",
            "only_hours": None,
        }
        for order_start, order_end, volume, price in orders
    ]
    setup.operator.handle_market_feedback(
        {
            "market_id": market_id,
            "accepted_orders": accepted_orders,
            "rejected_orders": [],
        },
        {},
    )


def unit_rows(setup: PlantOperator) -> dict[datetime, list[dict]]:
    """All exported unit dispatch rows, grouped by time step."""
    rows = {}
    for export in setup.exports:
        if export["type"] != "unit_dispatch":
            continue
        for dispatch in export["data"]:
            for i, time in enumerate(dispatch["time"]):
                row = {
                    key: value[i]
                    for key, value in dispatch.items()
                    if key not in ("time", "unit")
                }
                rows.setdefault(time, []).append(row)
    return rows


def market_rows(setup: PlantOperator) -> list[list]:
    """All exported market dispatch rows: [time, power, market_id, unit_id]."""
    return [
        row
        for export in setup.exports
        if export["type"] == "market_dispatch"
        for row in export["data"]
    ]


async def test_unit_dispatch_once_per_time_step(plant_operator: PlantOperator):
    # GIVEN an energy and a capacity market clearing at the same times
    for at in [t0, t1, t2]:
        clear(plant_operator, "EOM", at)
        clear(plant_operator, "CRM", at)

    # THEN every time step is exported exactly once, without gaps: the first export
    # starts at the beginning of the index, the current step (t2) is not exported yet
    rows = unit_rows(plant_operator)
    assert sorted(rows) == [start, t0, t1]
    assert all(len(rows_at) == 1 for rows_at in rows.values())


async def test_unit_dispatch_contains_cashflow_of_step(plant_operator: PlantOperator):
    # GIVEN 300 MW sold at 50 €/MWh for t0, by a market clearing at t0
    clear(plant_operator, "EOM", t0, (t0, t1, 300, 50))
    clear(plant_operator, "EOM", t1)

    # THEN the row of t0 is sent at t1, after its cashflow was booked at t0
    [row] = unit_rows(plant_operator)[t0]
    assert row["power"] == 300
    assert row["energy_cashflow"] == 300 * 50


async def test_market_dispatch_drops_to_zero_at_order_end(
    plant_operator: PlantOperator,
):
    # GIVEN an order for t0 only, and no order afterwards
    clear(plant_operator, "EOM", t0, (t0, t1, 300, 50))
    clear(plant_operator, "EOM", t1)
    clear(plant_operator, "EOM", t2)

    # THEN the market dispatch drops to 0 when the order ends
    assert market_rows(plant_operator) == [
        [t0, 300, "EOM", "plant"],
        [t1, 0, "EOM", "plant"],
    ]


async def test_second_clearing_at_same_time_is_executed(plant_operator: PlantOperator):
    # GIVEN two energy markets clearing at t0, and only the second sells 100 MW for t0
    clear(plant_operator, "LTM", t0)
    clear(plant_operator, "EOM", t0, (t0, t1, 100, 50))
    clear(plant_operator, "EOM", t1)

    # THEN 200 MW are executed: the plant cannot run below its min power of 200 MW
    [row] = unit_rows(plant_operator)[t0]
    assert row["power"] == 200
    # AND the market dispatch of t0 is sent once, although both clearings could write
    assert [
        market_row for market_row in market_rows(plant_operator) if market_row[0] == t0
    ] == [[t0, 100, "EOM", "plant"]]


@pytest.mark.xfail(
    strict=True,
    reason="the second clearing adds its volume to the value the first execution "
    "already raised to the min power (200 + 150 instead of 100 + 150), fixed by executing once after delivery in the #853 follow-up",
)
async def test_second_clearing_at_same_time_executes_accepted_volumes(
    plant_operator: PlantOperator,
):
    # GIVEN two energy markets clearing at t0 that sell 100 MW and 150 MW for t0
    clear(plant_operator, "LTM", t0, (t0, t1, 100, 50))
    clear(plant_operator, "EOM", t0, (t0, t1, 150, 50))
    clear(plant_operator, "EOM", t1)

    # THEN the plant runs at the sum of what it sold, which is feasible
    [row] = unit_rows(plant_operator)[t0]
    assert row["power"] == 250


async def test_remaining_dispatch_is_written_at_end_of_index(
    plant_operator: PlantOperator,
):
    # GIVEN one clearing at t0 that sells 300 MW until the end of the index
    clear(plant_operator, "EOM", t0, (t0, plant_index[-1], 300, 50))

    # WHEN the simulation reaches the end of the index without another clearing
    plant_operator.clock.set_time(datetime2timestamp(plant_index[-1]))
    await tasks_complete_or_sleeping(plant_operator.container)

    # THEN all delivered steps are written, up to the last step before the end
    rows = unit_rows(plant_operator)
    assert sorted(rows) == plant_index.get_date_list(start, plant_index[-2])
    assert [rows[time][0]["power"] for time in sorted(rows) if time >= t0] == [300] * 5
    assert market_rows(plant_operator) == [[t0, 300, "EOM", "plant"]]


def test_participate():
    """
    Tests that an operator without units does not participate.
    And an operator with units for the wrong market does not participate.
    A correct units operator participates correctly.
    """
    market_id = "EOM"
    marketconfig = MarketConfig(
        market_id=market_id,
        opening_hours=rr.rrule(rr.HOURLY, dtstart=start, until=end),
        opening_duration=rd(hours=1),
        market_mechanism="pay_as_clear",
        market_products=[MarketProduct(rd(hours=1), 1, rd(hours=1))],
    )
    clock = ExternalClock(0)
    units_role = UnitsOperator(available_markets=[marketconfig])

    index = FastIndex(start=start, end=end + pd.Timedelta(hours=4), freq="1h")

    assert not units_role.participate(marketconfig)

    params_dict = {
        "bidding_strategies": {"wrong_market": EnergyNaiveStrategy()},
        "technology": "energy",
        "unit_operator": "x",
        "max_power": -1000,
        "min_power": 0,
        "forecaster": DemandForecaster(index, demand=-1000),
    }
    unit = Demand("testdemand", **params_dict)
    units_role.add_unit(unit)

    assert not units_role.participate(marketconfig)

    params_dict = {
        "bidding_strategies": {"EOM": EnergyNaiveStrategy()},
        "technology": "energy",
        "unit_operator": "x",
        "max_power": -1000,
        "min_power": 0,
        "forecaster": DemandForecaster(index, demand=-1000),
    }
    unit = Demand("testdemand", **params_dict)
    units_role.add_unit(unit)

    assert units_role.participate(marketconfig)


def test_participate_lambda():
    """
    Tests that one of the selected lambda functions works correctly in the participation
    """
    market_id = "EOM"
    marketconfig = MarketConfig(
        market_id=market_id,
        opening_hours=rr.rrule(rr.HOURLY, dtstart=start, until=end),
        opening_duration=rd(hours=1),
        market_mechanism="pay_as_clear",
        market_products=[MarketProduct(rd(hours=1), 1, rd(hours=1))],
        eligible_obligations_lambda="only_renewables",
    )
    units_role = UnitsOperator(available_markets=[marketconfig])
    index = FastIndex(start=start, end=end + pd.Timedelta(hours=4), freq="1h")

    assert not units_role.participate(marketconfig)

    params_dict = {
        "bidding_strategies": {"EOM": EnergyNaiveStrategy()},
        "technology": "energy",
        "unit_operator": "x",
        "max_power": 10,
        "min_power": 0,
        "forecaster": PowerplantForecaster(index),
    }
    unit = PowerPlant("testdemand", **params_dict)
    units_role.add_unit(unit)
    assert not units_role.participate(marketconfig)

    params_dict = {
        "bidding_strategies": {"EOM": EnergyNaiveStrategy()},
        "technology": "wind offshore",
        "unit_operator": "x",
        "max_power": 1000,
        "min_power": 0,
        "forecaster": PowerplantForecaster(index),
    }
    unit = PowerPlant("testdemand", **params_dict)
    units_role.add_unit(unit)

    assert units_role.participate(marketconfig)


def test_participate_custom_lambda():
    """
    Tests that the custom lambda function is respected in the participation
    """
    market_id = "EOM"
    marketconfig = MarketConfig(
        market_id=market_id,
        opening_hours=rr.rrule(rr.HOURLY, dtstart=start, until=end),
        opening_duration=rd(hours=1),
        market_mechanism="pay_as_clear",
        market_products=[MarketProduct(rd(hours=1), 1, rd(hours=1))],
        eligible_obligations_lambda=lambda u: abs(u.get("max_power", 0)) > 100,
    )
    units_role = UnitsOperator(available_markets=[marketconfig])
    index = FastIndex(start=start, end=end + pd.Timedelta(hours=4), freq="1h")

    assert not units_role.participate(marketconfig)

    params_dict = {
        "bidding_strategies": {"EOM": EnergyNaiveStrategy()},
        "technology": "energy",
        "unit_operator": "x",
        "max_power": 10,
        "min_power": 0,
        "forecaster": PowerplantForecaster(index),
    }
    unit = PowerPlant("testdemand", **params_dict)
    units_role.add_unit(unit)
    assert not units_role.participate(marketconfig)

    params_dict = {
        "bidding_strategies": {"EOM": EnergyNaiveStrategy()},
        "technology": "energy",
        "unit_operator": "x",
        "max_power": 1000,
        "min_power": 0,
        "forecaster": PowerplantForecaster(index),
    }
    unit = PowerPlant("testdemand", **params_dict)
    units_role.add_unit(unit)

    assert units_role.participate(marketconfig)
