# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

"""One unit trades one day in several markets, in the order of the real markets."""

from datetime import datetime, timedelta

import pandas as pd
import pytest

from assume.common.fast_pandas import FastSeries
from assume.common.forecaster import PowerplantForecaster
from assume.strategies import (
    CapacityHeuristicBalancingNegStrategy,
    CapacityHeuristicBalancingPosStrategy,
    EnergyHeuristicFlexableStrategy,
)
from assume.units import PowerPlant

start = datetime(2023, 7, 1)
hour = timedelta(hours=1)
index = pd.date_range(start, periods=24, freq="h")


def products(first, last, hours=1):
    return [
        (start + i * hour, start + (i + hours) * hour, None)
        for i in range(first, last, hours)
    ]


def auction(unit, strategy, market_config, product_type, product_tuples, demand=0):
    """Returns the bids of one auction, in which up to ``demand`` MW are sold per product."""
    market_config.product_type = product_type
    bids = strategy().calculate_bids(unit, market_config, product_tuples)
    left = dict.fromkeys([product[0] for product in product_tuples], demand)
    for bid in bids:
        bid["accepted_volume"] = min(bid["volume"], left[bid["start_time"]])
        bid["accepted_price"] = bid["price"]
        left[bid["start_time"]] -= bid["accepted_volume"]
    unit.set_dispatch_plan(market_config, bids)
    return bids


def offered(bids, product_tuples):
    return [
        sum(bid["volume"] for bid in bids if bid["start_time"] == product[0])
        for product in product_tuples
    ]


def test_power_plant_in_reserve_day_ahead_and_intraday(mock_market_config):
    """200 to 1000 MW, ramps of 300 MW per hour, marginal cost of 30 €/MWh and a price of
    50 €/MWh. The plant runs at 600 MW before."""
    forecaster = PowerplantForecaster(
        index, fuel_prices={"lignite": 10, "co2": 10}, market_prices={"EOM": 50}
    )
    plant = PowerPlant(
        id="plant",
        unit_operator="operator",
        technology="hard coal",
        index=forecaster.index,
        max_power=1000,
        min_power=200,
        efficiency=0.5,
        bidding_strategies={},
        fuel_type="lignite",
        emission_factor=0.5,
        ramp_up=5,  # MW per minute
        ramp_down=5,
        min_operating_time=8,
        min_down_time=8,
        forecaster=forecaster,
    )
    # outage in the last hour of the third block
    availability = [1] * 11 + [0] + [1] * 12
    forecaster.availability = FastSeries(index=plant.index, value=availability)
    plant.outputs["energy"].at[start] = 600
    blocks = products(1, 13, hours=4)

    # 1. reserve: the same offer for each block, and none for the block with the outage
    bids = auction(
        plant,
        CapacityHeuristicBalancingPosStrategy,
        mock_market_config,
        "capacity_pos",
        blocks,
        demand=100,
    )
    assert offered(bids, blocks) == [900, 900, 0]
    # margin of 20 €/MWh for 4 hours
    assert [bid["price"] for bid in bids] == pytest.approx([80, 80])
    bids = auction(
        plant,
        CapacityHeuristicBalancingNegStrategy,
        mock_market_config,
        "capacity_neg",
        blocks,
        demand=100,
    )
    assert offered(bids, blocks) == [300, 300, 0]

    # 2. day-ahead: 100 MW are held as positive reserve
    hours = products(1, 5)
    bids = auction(
        plant,
        EnergyHeuristicFlexableStrategy,
        mock_market_config,
        "energy",
        hours,
        demand=600,
    )
    assert offered(bids, hours) == [900] * 4

    # 3. intraday: the rest at marginal cost, the minimum power is not offered again
    bids = auction(
        plant, EnergyHeuristicFlexableStrategy, mock_market_config, "energy", hours
    )
    assert [(bid["volume"], bid["price"]) for bid in bids] == [(300, 30)] * 4

    # 4. more negative reserve: 300 MW ramp minus 100 MW which are already held
    bids = auction(
        plant,
        CapacityHeuristicBalancingNegStrategy,
        mock_market_config,
        "capacity_neg",
        blocks[:1],
    )
    assert offered(bids, blocks[:1]) == [200]

    delivered = plant.execute_current_dispatch(start + hour, start + 4 * hour)
    assert list(delivered) == [600] * 4
