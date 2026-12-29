# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

"""Bids for products which are longer than the time step of the simulation."""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from assume.common.fast_pandas import FastSeries
from assume.common.forecaster import (
    DemandForecaster,
    PowerplantForecaster,
    UnitForecaster,
)
from assume.strategies import (
    CapacityHeuristicBalancingNegStrategy,
    CapacityHeuristicBalancingPosStrategy,
    EnergyHeuristicFlexableStrategy,
    EnergyNaiveOtcStrategy,
    EnergyNaiveProfileStrategy,
    EnergyNaiveStrategy,
    StorageCapacityHeuristicBalancingNegStrategy,
    StorageCapacityHeuristicBalancingPosStrategy,
    StorageEnergyHeuristicFlexableStrategy,
)
from assume.strategies.extended import MarkupStrategy
from assume.units import Demand, PowerPlant, Storage

start = datetime(2023, 7, 1)
hour = timedelta(hours=1)
index = pd.date_range(start, periods=48 * 4, freq="15min")


def products(first_hour, hours, count):
    begin = start + first_hour * hour
    return [
        (begin + i * hours * hour, begin + (i + 1) * hours * hour, None)
        for i in range(count)
    ]


def volumes(strategy, unit, market_config, product_tuples, product_type="energy"):
    market_config.product_type = product_type
    bids = strategy().calculate_bids(unit, market_config, product_tuples)
    volume = dict.fromkeys([product[0] for product in product_tuples], 0)
    for bid in bids:
        volume[bid["start_time"]] += bid["volume"]
    return list(volume.values())


@pytest.fixture
def plant() -> PowerPlant:
    forecaster = PowerplantForecaster(index, fuel_prices={"lignite": 10, "co2": 10})
    unit = PowerPlant(
        id="test_pp",
        unit_operator="test_operator",
        technology="hard coal",
        index=forecaster.index,
        max_power=1000,
        min_power=200,
        efficiency=0.5,
        bidding_strategies={},
        fuel_type="lignite",
        emission_factor=0.5,
        min_operating_time=0,
        min_down_time=0,
        forecaster=forecaster,
    )
    return unit


def make_storage(soc, price, capacity=100) -> Storage:
    """100 MW without losses. The given price is for the first 4 hours, afterwards it is 50."""
    prices = pd.Series(50.0, index=index)
    prices[: start + 3.75 * hour] = price
    return Storage(
        id="test_storage",
        unit_operator="test_operator",
        technology="PSPP",
        bidding_strategies={},
        forecaster=UnitForecaster(index, market_prices={"EOM": prices}),
        max_power_charge=-100,
        max_power_discharge=100,
        capacity=capacity,
        initial_soc=soc,
        efficiency_charge=1,
        efficiency_discharge=1,
    )


def set_availability(unit, first_hour, last_hour, value):
    availability = pd.Series(1.0, index=index)
    availability[start + first_hour * hour : start + last_hour * hour] = value
    unit.forecaster.availability = FastSeries(
        index=unit.index, value=availability.to_numpy()
    )


@pytest.mark.parametrize(
    "strategy", [EnergyNaiveStrategy, EnergyHeuristicFlexableStrategy]
)
def test_each_product_uses_its_own_period(mock_market_config, plant, strategy):
    set_availability(plant, 1, 1.75, 0.5)
    assert volumes(strategy, plant, mock_market_config, products(0, 1, 3)) == [
        1000,
        500,
        1000,
    ]


def test_naive_profile_is_feasible_in_all_hours(mock_market_config, plant):
    set_availability(plant, 5, 6, 0.5)
    bids = EnergyNaiveProfileStrategy().calculate_bids(
        plant, mock_market_config, products(0, 1, 24)
    )
    assert set(bids[0]["volume"].values()) == {500}


@pytest.mark.parametrize(
    "strategy, product_type, expected",
    [
        (CapacityHeuristicBalancingPosStrategy, "capacity_pos", [1000, 0, 400, 400]),
        (CapacityHeuristicBalancingNegStrategy, "capacity_neg", [400, 0, 0, 0]),
    ],
)
def test_reserve_with_an_outage_during_a_product(
    mock_market_config, plant, strategy, product_type, expected
):
    """The outage starts in the second hour of the second product. The unit is off
    afterwards, so it can only offer what it can start up with."""
    plant.ramp_up = 400  # MW/timestep
    plant.outputs["energy"].loc[start : start + 4 * hour] = 600
    plant.outputs["energy"].at[start + 4 * hour] = 0
    set_availability(plant, 9, 11.75, 0)
    assert (
        volumes(strategy, plant, mock_market_config, products(4, 4, 4), product_type)
        == expected
    )


def test_reserve_on_top_of_a_changing_schedule(mock_market_config, plant):
    """The highest sold power limits positive reserve and the lowest negative reserve."""
    plant.outputs["energy"].loc[start : start + 6 * hour] = 600
    plant.outputs["energy"].loc[start + 6 * hour : start + 7 * hour] = 900
    plant.outputs["energy"].loc[start + 7 * hour : start + 8 * hour] = 300
    block = products(4, 4, 1)
    for strategy, product_type in (
        (CapacityHeuristicBalancingPosStrategy, "capacity_pos"),
        (CapacityHeuristicBalancingNegStrategy, "capacity_neg"),
    ):
        assert volumes(strategy, plant, mock_market_config, block, product_type) == [
            100
        ]


@pytest.mark.parametrize(
    "strategy", [EnergyNaiveStrategy, EnergyHeuristicFlexableStrategy]
)
def test_minimum_operating_time_does_not_exceed_the_free_power(
    mock_market_config, plant, strategy
):
    """The unit has to stay on, but its minimum power is not free in the last two hours."""
    plant.min_operating_time = 32  # time steps
    plant.outputs["energy"].loc[start : start + 3.75 * hour] = 600
    plant.outputs["energy"].loc[start + 6 * hour : start + 7.75 * hour] = 900
    block = products(4, 4, 1)
    assert volumes(strategy, plant, mock_market_config, block) == [0]


@pytest.mark.parametrize(
    "strategy", [EnergyNaiveStrategy, EnergyHeuristicFlexableStrategy]
)
def test_minimum_down_time_is_counted_in_time_steps(
    mock_market_config, plant, strategy
):
    """Off since 02:00 with a minimum down time of 2 hours: the first possible hourly
    product starts at 04:15, not after 8 products."""
    plant.min_down_time = 8  # time steps
    plant.outputs["energy"].loc[start : start + 1.75 * hour] = 600
    offers = volumes(strategy, plant, mock_market_config, products(2.25, 1, 4))
    assert offers == [0, 0, 1000, 1000]


@pytest.mark.parametrize(
    "strategy", [EnergyNaiveStrategy, EnergyHeuristicFlexableStrategy]
)
def test_ramps_start_at_the_end_of_the_previous_product(
    mock_market_config, plant, strategy
):
    """600 MW are sold in the last 15 minutes of the first hour. With 100 MW per step, 700 MW
    are possible in the first step of the second hour."""
    plant.ramp_up = 100  # MW/timestep
    plant.min_power = 0
    plant.outputs["energy"].at[start + 0.75 * hour] = 600
    offers = volumes(strategy, plant, mock_market_config, products(0, 1, 2))
    assert offers == [100, 800]


@pytest.mark.parametrize("strategy", [EnergyNaiveOtcStrategy, MarkupStrategy])
def test_otc_product(mock_market_config, plant, strategy):
    """Limited by the hours with the highest sold power. With a minimum power of 200 MW,
    the remaining 100 MW cannot be offered, as nothing is sold in the other hours."""
    plant.outputs["energy"].loc[start + 2 * hour : start + 3 * hour] = 900
    block = products(0, 4, 1)
    assert volumes(strategy, plant, mock_market_config, block) == [0]
    plant.min_power = 50
    assert volumes(strategy, plant, mock_market_config, block) == [100]


@pytest.mark.parametrize(
    "strategy, expected",
    [
        (EnergyNaiveStrategy, [-25, -25]),
        # base load, the rest is left for later markets
        (EnergyNaiveOtcStrategy, [-10, -10]),
    ],
)
def test_demand_buys_its_average_or_its_base_load(
    mock_market_config, strategy, expected
):
    forecaster = DemandForecaster(index, demand=[-10, -20, -30, -40] * 48)
    demand = Demand(
        id="demand",
        unit_operator="test_operator",
        technology="energy",
        bidding_strategies={},
        index=forecaster.index,
        max_power=-100,
        min_power=0,
        forecaster=forecaster,
    )
    hours = products(0, 1, 2)
    assert volumes(strategy, demand, mock_market_config, hours) == expected
    # nothing is bought if one quarter hour is already covered
    demand.outputs["energy"].at[start] = -10
    offers = volumes(EnergyNaiveOtcStrategy, demand, mock_market_config, hours)
    assert offers == [0, -10]
    # or if more is bought than needed
    demand.outputs["energy"].at[start] = -15
    offers = volumes(EnergyNaiveOtcStrategy, demand, mock_market_config, hours)
    assert offers == [0, -10]


@pytest.mark.parametrize(
    "strategy, product_type, expected",
    [
        (EnergyNaiveStrategy, "energy", 500),
        (EnergyNaiveOtcStrategy, "energy", 500),
        (MarkupStrategy, "energy", 500),
        (EnergyHeuristicFlexableStrategy, "energy", 500),
        (CapacityHeuristicBalancingPosStrategy, "capacity_pos", 500),
        # nothing runs in the first half hour, so there is no output to reduce
        (CapacityHeuristicBalancingNegStrategy, "capacity_neg", 0),
    ],
)
def test_products_after_the_end_of_the_simulation(
    mock_market_config, plant, strategy, product_type, expected
):
    """The last hour has as many time steps as there are products. Only the first product
    is part of the simulation, and 500 MW are sold in its second half."""
    plant.outputs["energy"].data[-2:] = 500
    auction = products(47, 1, 4)
    offers = volumes(strategy, plant, mock_market_config, auction, product_type)
    assert offers == [expected, 0, 0, 0]


def test_auction_with_gaps_and_different_lengths(mock_market_config, plant):
    """Two quarter hours with a gap in between, and a block which ends after them."""
    plant.outputs["energy"].data[:4] = [100, 200, 300, 400]
    quarter = timedelta(minutes=15)
    auction = [
        (start, start + quarter, None),
        (start, start + hour, None),
        (start + 2 * quarter, start + 3 * quarter, None),
    ]
    min_power, max_power = plant.calculate_product_min_max_power(auction)
    assert list(max_power) == [900, 600, 700]


@pytest.mark.parametrize(
    "strategy, product_type, soc, price, sign",
    [
        (StorageEnergyHeuristicFlexableStrategy, "energy", 1, 90, 1),
        (StorageEnergyHeuristicFlexableStrategy, "energy", 0, 10, -1),
        (StorageCapacityHeuristicBalancingPosStrategy, "capacity_pos", 1, 90, 1),
        (StorageCapacityHeuristicBalancingNegStrategy, "capacity_neg", 0, 10, 1),
    ],
)
def test_storage_is_limited_in_the_whole_product(
    mock_market_config, strategy, product_type, soc, price, sign
):
    unit = make_storage(soc, price)
    # 100 MWh are 25 MW for 4 hours
    offers = volumes(
        strategy, unit, mock_market_config, products(0, 4, 1), product_type
    )
    assert offers == [pytest.approx(sign * 25)]

    # 60 of 100 MW are held in the last half hour
    unit.capacity = 1000
    held = "capacity_neg" if price < 50 else "capacity_pos"
    unit.outputs[held].loc[start + 0.5 * hour : start + 0.75 * hour] = 60
    offers = volumes(
        strategy, unit, mock_market_config, products(0, 1, 1), product_type
    )
    assert offers == [pytest.approx(sign * 40)]


@pytest.mark.parametrize(
    "strategy, product_type",
    [
        (StorageEnergyHeuristicFlexableStrategy, "energy"),
        (StorageCapacityHeuristicBalancingPosStrategy, "capacity_pos"),
        (StorageCapacityHeuristicBalancingNegStrategy, "capacity_neg"),
    ],
)
def test_storage_products_after_the_end_of_the_simulation(
    mock_market_config, strategy, product_type
):
    unit = make_storage(0.5, 50)
    auction = products(47, 1, 4)
    offers = volumes(strategy, unit, mock_market_config, auction, product_type)
    assert offers == [pytest.approx(50), 0, 0, 0]
