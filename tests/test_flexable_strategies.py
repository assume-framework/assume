# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import math
from datetime import datetime, timedelta

import pandas as pd
import pytest

from assume.common.fast_pandas import FastSeries
from assume.common.forecaster import PowerplantForecaster
from assume.strategies import (
    CapacityHeuristicBalancingNegStrategy,
    CapacityHeuristicBalancingPosStrategy,
    EnergyHeuristicFlexableBlockStrategy,
    EnergyHeuristicFlexableLinkedStrategy,
    EnergyHeuristicFlexableStrategy,
    EnergyNaiveProfileStrategy,
    EnergyNaiveStrategy,
)
from assume.strategies.flexable import (
    calculate_EOM_price_if_off,
    calculate_EOM_price_if_on,
)
from assume.units import PowerPlant

start = datetime(2023, 7, 1)
end = datetime(2023, 7, 2)
hour = timedelta(hours=1)


@pytest.fixture
def power_plant() -> PowerPlant:
    # Create a PowerPlant instance with some example parameters
    index = pd.date_range("2023-07-01", periods=48, freq="h")
    forecaster = PowerplantForecaster(
        index,
        fuel_prices={"lignite": 10, "co2": 10},
    )
    return PowerPlant(
        id="test_pp",
        unit_operator="test_operator",
        technology="hard coal",
        index=forecaster.index,
        max_power=1000,
        min_power=200,
        efficiency=0.5,
        additional_cost=10,
        bidding_strategies={},
        fuel_type="lignite",
        emission_factor=0.5,
        forecaster=forecaster,
    )


def test_flexable_eom(mock_market_config, power_plant):
    end = datetime(2023, 7, 1, 1)
    strategy = EnergyHeuristicFlexableStrategy()
    mc = mock_market_config
    product_tuples = [(start, end, None)]
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 2
    assert bids[0]["price"] == 40
    assert bids[0]["volume"] == 200
    assert bids[1]["price"] == 40
    assert bids[1]["volume"] == 800

    # start-up situation with ramping restriction
    power_plant.ramp_up = 400  # MW per timestep
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 2
    assert bids[0]["price"] == 40
    assert bids[0]["volume"] == 200
    assert bids[1]["price"] == 40
    assert bids[1]["volume"] == 200

    # CHP with ramping restrictions, still a start-up (hour 0 is assumed off),
    # so the heat discount of calculate_EOM_price_if_on does not apply
    power_plant.outputs["heat"][start] = 300
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 2
    assert bids[0]["price"] == 40
    assert bids[0]["volume"] == 300
    assert bids[1]["price"] == 40
    assert bids[1]["volume"] == 100


@pytest.mark.parametrize("freq", ["h", "15min"])
def test_flexable_start_up_markup_independent_of_resolution(freq):
    """The start-up markup (unit off) and the restart price reduction (unit on) are in
    €/MWh, so they spread the start-up cost over the minimum times in hours. They must
    not depend on the resolution, although the minimum times are stored in time steps."""
    index = pd.date_range("2023-07-01", periods=48 * 4, freq=freq)
    forecaster = PowerplantForecaster(
        index,
        fuel_prices={"lignite": 10, "co2": 10},
        market_prices={"EOM": 100},
    )
    pp = PowerPlant(
        id="test_pp",
        unit_operator="test_operator",
        technology="hard coal",
        index=forecaster.index,
        max_power=1000,
        min_power=200,
        efficiency=0.5,
        additional_cost=10,
        bidding_strategies={},
        fuel_type="lignite",
        emission_factor=0.5,
        forecaster=forecaster,
        cold_start_cost=10,  # €/MW -> 10,000 € per start, every start is cold
        min_operating_time=4,  # hours
        min_down_time=2,  # hours
    )
    steps_per_hour = {"h": 1, "15min": 4}[freq]
    assert pp.min_operating_time == 4 * steps_per_hour
    assert pp.min_down_time == 2 * steps_per_hour

    marginal_cost = 40
    bid_quantity = 200

    # off: 10,000 € / 4 h / 200 MW = 12.5 €/MWh on top of the marginal cost
    price_off = calculate_EOM_price_if_off(
        pp, marginal_cost, bid_quantity, op_time=-pp.get_max_lookback_op_time()
    )
    assert math.isclose(price_off, marginal_cost + 12.5)

    # on: 10,000 € / 2 h / 200 MW = 25 €/MWh below the marginal cost
    price_on = calculate_EOM_price_if_on(
        pp,
        "EOM",
        index[0],
        marginal_cost,
        bid_quantity,
        foresight=pd.Timedelta(hours=12),
    )
    assert math.isclose(price_on, marginal_cost - 25)


def test_flexable_pos_reserve(mock_market_config, power_plant):
    end = datetime(2023, 7, 1, 4, 0, 0)
    strategy = CapacityHeuristicBalancingPosStrategy()
    mc = mock_market_config
    mc.product_type = "energy_pos"
    product_tuples = [(start, end, None)]
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    assert bids[0]["price"] == 40
    assert bids[0]["volume"] == 1000

    mc.product_type = "capacity_pos"
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    # margin of 10 €/MWh for 4 hours
    assert bids[0]["price"] == 40
    assert bids[0]["volume"] == 1000

    # increase the marginal cost to ensure specific_revenue < 0
    power_plant.marginal_cost[start] = 60
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    # loss of 10 €/MWh for 4 hours, for 200 MW minimum power paid by 1000 MW reserve
    assert bids[0]["price"] == 8
    assert bids[0]["volume"] == 1000


def test_flexable_neg_reserve(mock_market_config, power_plant):
    end = datetime(2023, 7, 1, 4, 0, 0)
    strategy = CapacityHeuristicBalancingNegStrategy()
    mc = mock_market_config
    # Calculations for negative energy
    mc.product_type = "energy_neg"
    product_tuples = [(start, end, None)]
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert bids == []

    # change previous power to max_power/2 to enable ramp down
    power_plant.outputs["energy"][start] = power_plant.max_power / 2
    product_tuples = [
        (start + pd.Timedelta(hours=1), end + pd.Timedelta(hours=1), None)
    ]

    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    assert bids[0]["price"] == -40
    assert bids[0]["volume"] == 300

    # Calculations for negative capacity
    mc.product_type = "capacity_neg"
    # the 500 MW sold above can be reduced to the minimum power
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert [bid["volume"] for bid in bids] == [300]

    # nothing is sold
    power_plant.outputs["energy"][start] = 0
    product_tuples = [(start, end, None)]
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert bids == []

    # change previous power to max_power/2 to enable ramp down
    power_plant.outputs["energy"][start] = power_plant.max_power / 2
    product_tuples = [
        (start + pd.Timedelta(hours=1), end + pd.Timedelta(hours=1), None)
    ]

    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    assert bids[0]["price"] == 0
    assert bids[0]["volume"] == 300

    # increase the marginal cost to ensure specific_revenue < 0
    power_plant.marginal_cost[start + pd.Timedelta(hours=1)] = 60

    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    # loss of 10 €/MWh for 4 hours, 500 MW output needed to offer 300 MW
    assert math.isclose(bids[0]["price"], 40 * 500 / 300)
    assert bids[0]["volume"] == 300


def products(first_hour, hours, count):
    """Consecutive products of an auction."""
    begin = start + first_hour * hour
    return [
        (begin + i * hours * hour, begin + (i + 1) * hours * hour, None)
        for i in range(count)
    ]


@pytest.mark.parametrize(
    "sold, ramp_down, held_reserve, heat, expected",
    [
        ([600, 300], None, 0, 0, [400, 100]),  # down to the minimum power of 200 MW
        ([300, 0], None, 0, 0, [100, 100]),  # nothing sold: continues at 300 MW
        # heat needs 300 MW and 150 MW are already held
        ([600, 600], None, 150, 300, [150, 150]),
        ([600, 600], 100, 60, 0, [40, 40]),  # held reserve uses the ramp as well
        ([200, 200], None, 0, 0, []),
    ],
)
def test_neg_reserve_reduces_the_sold_schedule(
    mock_market_config, power_plant, sold, ramp_down, held_reserve, heat, expected
):
    """Two blocks of 4 hours after a day at 600 MW."""
    auction = products(4, 4, 2)
    power_plant.ramp_down = ramp_down
    power_plant.outputs["energy"].loc[start : start + 3 * hour] = 600
    for (first, last, _), power in zip(auction, sold):
        power_plant.outputs["energy"].loc[first : last - hour] = power
    power_plant.outputs["capacity_neg"].data[:] = held_reserve
    power_plant.outputs["heat"].data[:] = heat

    mock_market_config.product_type = "capacity_neg"
    bids = CapacityHeuristicBalancingNegStrategy().calculate_bids(
        power_plant, mock_market_config, auction
    )
    assert [bid["volume"] for bid in bids] == expected
    # each bid ends with its own product and not with the last one of the auction
    assert [(bid["start_time"], bid["end_time"], None) for bid in bids] == auction[
        : len(expected)
    ]


@pytest.mark.parametrize(
    "schedule, held_reserve, expected",
    [
        ([600, 0], 800, [200]),  # the ramp allows 700 MW, but 200 MW are free
        ([200, 600], 0, []),  # the schedule already rises faster than the ramp
    ],
)
def test_pos_reserve_is_limited_by_the_free_power(
    mock_market_config, power_plant, schedule, held_reserve, expected
):
    power_plant.ramp_up = power_plant.ramp_down = 100  # MW per timestep
    power_plant.min_operating_time = 8
    power_plant.outputs["energy"].loc[start : start + hour] = schedule
    power_plant.outputs["capacity_pos"].at[start + hour] = held_reserve
    mock_market_config.product_type = "capacity_pos"
    bids = CapacityHeuristicBalancingPosStrategy().calculate_bids(
        power_plant, mock_market_config, products(1, 1, 1)
    )
    assert [bid["volume"] for bid in bids] == expected


@pytest.mark.parametrize(
    "strategy, product_type, expected",
    [
        # after the outage, the plant has to start and ramp up from 0
        (CapacityHeuristicBalancingPosStrategy, "capacity_pos", {0: 700, 2: 100}),
        # and has no output which could be reduced
        (CapacityHeuristicBalancingNegStrategy, "capacity_neg", {0: 100}),
    ],
)
def test_reserve_offer_after_an_outage(
    mock_market_config, power_plant, strategy, product_type, expected
):
    """Three blocks of 4 hours for a plant at 600 MW, with an outage in the second block."""
    power_plant.ramp_up = power_plant.ramp_down = 100  # MW per timestep
    power_plant.min_power = 50
    power_plant.outputs["energy"].at[start] = 600
    auction = products(1, 4, 3)
    availability = FastSeries(index=power_plant.index, value=1)
    availability.at[auction[1][0]] = 0
    power_plant.forecaster.availability = availability
    mock_market_config.product_type = product_type
    bids = strategy().calculate_bids(power_plant, mock_market_config, auction)
    offers = {auction.index((b["start_time"], b["end_time"], None)): b for b in bids}
    assert {i: bid["volume"] for i, bid in offers.items()} == expected


def test_reserve_capacity_price_at_the_end(mock_market_config, power_plant):
    """The price does not depend on the foresight if the price forecast ends before."""
    last_block = power_plant.index[-1] - 3 * hour
    mock_market_config.product_type = "capacity_pos"
    for foresight in ("4h", "24h"):
        bids = CapacityHeuristicBalancingPosStrategy(
            crm_foresight=foresight
        ).calculate_bids(
            power_plant,
            mock_market_config,
            [(last_block, last_block + 4 * hour, None)],
        )
        # margin of 10 €/MWh for 4 hours
        assert [bid["price"] for bid in bids] == pytest.approx([40])


@pytest.mark.parametrize("freq, hours", [("h", 1), ("15min", 4)])
@pytest.mark.parametrize(
    "price, pos_price, neg_price",
    [
        # margin of 10 €/MWh: positive reserve costs the margin, negative reserve nothing
        (50, 10, 0),
        # loss of 10 €/MWh: the 200 MW needed to run are paid by 1000 MW positive reserve,
        # and the 600 MW needed to offer negative reserve by its 400 MW
        (30, 10 * 200 / 1000, 10 * 600 / 400),
    ],
)
def test_reserve_capacity_price(
    mock_market_config, freq, hours, price, pos_price, neg_price
):
    """The price is in €/MW for the whole block, whatever the time step is."""
    index = pd.date_range(start, periods=192, freq=freq)
    prices = pd.Series(1000.0, index=index)  # the prices after the block do not matter
    prices[index < start + 5 * hour] = price
    forecaster = PowerplantForecaster(
        index, fuel_prices={"lignite": 10, "co2": 10}, market_prices={"EOM": prices}
    )
    unit = PowerPlant(
        id="test_pp",
        unit_operator="test_operator",
        technology="hard coal",
        index=forecaster.index,
        max_power=1000,
        min_power=200,
        efficiency=0.5,
        additional_cost=10,
        bidding_strategies={},
        fuel_type="lignite",
        emission_factor=0.5,
        forecaster=forecaster,
    )
    unit.outputs["energy"].at[start + hour - unit.index.freq] = 600
    for strategy, product_type, expected in (
        (CapacityHeuristicBalancingPosStrategy, "capacity_pos", pos_price),
        (CapacityHeuristicBalancingNegStrategy, "capacity_neg", neg_price),
    ):
        mock_market_config.product_type = product_type
        bids = strategy().calculate_bids(
            unit, mock_market_config, products(1, hours, 1)
        )
        assert [bid["price"] for bid in bids] == pytest.approx([expected * hours])


@pytest.mark.parametrize(
    "strategy, product_type",
    [
        (EnergyNaiveStrategy, "energy"),
        (EnergyNaiveProfileStrategy, "energy"),
        (EnergyHeuristicFlexableStrategy, "energy"),
        (EnergyHeuristicFlexableBlockStrategy, "energy"),
        (EnergyHeuristicFlexableLinkedStrategy, "energy"),
        (CapacityHeuristicBalancingPosStrategy, "capacity_pos"),
        (CapacityHeuristicBalancingNegStrategy, "capacity_neg"),
    ],
)
def test_no_offer_below_minimum_power(
    mock_market_config, power_plant, strategy, product_type
):
    """A running plant offers nothing if only 100 MW are available, less than its minimum
    power of 200 MW, although it should stay on."""
    power_plant.ramp_up = power_plant.ramp_down = 100  # MW per timestep
    power_plant.min_operating_time = 8
    power_plant.outputs["energy"].loc[start : start + 3 * hour] = 600
    mock_market_config.product_type = product_type

    def bids():
        return strategy().calculate_bids(
            power_plant, mock_market_config, products(4, 1, 3)
        )

    assert bids()
    power_plant.forecaster.availability = FastSeries(index=power_plant.index, value=0.1)
    assert bids() == []


@pytest.mark.parametrize(
    "sold, ramp, energy, pos_reserve, neg_reserve",
    [
        (0, 100, 300, 300, 100),
        (250, None, 50, 50, 50),
        (600, None, 0, 0, 100),  # sold before the derating: only 300 MW can run
    ],
)
def test_offers_with_derating(
    mock_market_config, power_plant, sold, ramp, energy, pos_reserve, neg_reserve
):
    """Only 300 of 1000 MW are available for a plant that was running at 900 MW."""
    power_plant.ramp_up = power_plant.ramp_down = ramp  # MW per timestep
    power_plant.outputs["energy"].loc[start : start + hour] = [900, sold]
    power_plant.forecaster.availability = FastSeries(index=power_plant.index, value=0.3)
    for strategy, product_type, expected in (
        (EnergyNaiveStrategy, "energy", energy),
        (EnergyHeuristicFlexableStrategy, "energy", energy),
        (CapacityHeuristicBalancingPosStrategy, "capacity_pos", pos_reserve),
        (CapacityHeuristicBalancingNegStrategy, "capacity_neg", neg_reserve),
    ):
        mock_market_config.product_type = product_type
        bids = strategy().calculate_bids(
            power_plant, mock_market_config, products(1, 1, 1)
        )
        assert sum(bid["volume"] for bid in bids) == expected, product_type


if __name__ == "__main__":
    # run pytest and enable prints
    import pytest

    pytest.main(["-s", __file__])
