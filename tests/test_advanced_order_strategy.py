# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from datetime import datetime

import pandas as pd
import pytest

from assume.common.fast_pandas import FastIndex, FastSeries
from assume.common.forecaster import PowerplantForecaster
from assume.strategies import (
    EnergyHeuristicFlexableBlockStrategy,
    EnergyHeuristicFlexableLinkedStrategy,
)
from assume.units import PowerPlant

start = datetime(2023, 7, 1)
end = datetime(2023, 7, 2)


@pytest.fixture
def power_plant() -> PowerPlant:
    # Create a PowerPlant instance with some example parameters
    index = FastIndex(start="2023-07-01", periods=48, freq="h")
    ff = PowerplantForecaster(
        index,
        availability=FastSeries(index, 1),
        market_prices={
            "EOM": FastSeries(index, 0),
        },
        fuel_prices={"lignite": FastSeries(index, 10), "co2": FastSeries(index, 10)},
    )
    return PowerPlant(
        id="test_pp",
        unit_operator="test_operator",
        technology="coal",
        max_power=1000,
        min_power=200,
        efficiency=0.5,
        additional_cost=10,
        bidding_strategies={},
        fuel_type="lignite",
        emission_factor=0.5,
        forecaster=ff,
    )


def test_eom_with_blocks(mock_market_config, power_plant):
    power_plant.ramp_up = 400  # MW/timestep
    product_index = pd.date_range("2023-07-01", periods=24, freq="h")
    strategy = EnergyHeuristicFlexableBlockStrategy()
    mc = mock_market_config
    mc.product_type = "energy_eom"
    product_tuples = [
        (start, start + pd.Timedelta(hours=1), None) for start in product_index
    ]
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 25
    assert bids[0]["price"] == 40
    assert bids[0]["volume"] == 200
    assert bids[1]["price"] == 40
    assert bids[1]["volume"] == 600
    assert bids[2]["price"] == 40
    assert bids[2]["volume"] == 800
    assert bids[-1]["price"] == 40
    assert bids[-1]["volume"] == {time: 200 for time in product_index}

    # add min_down_time, min_operating_time
    power_plant.index = FastIndex(start="2023-07-01", periods=48, freq="h")
    power_plant.min_down_time = 2
    power_plant.min_operating_time = 3
    product_index = pd.date_range("2023-07-02", periods=24, freq="h")
    product_tuples = [
        (start, start + pd.Timedelta(hours=1), None) for start in product_index
    ]

    # set the outputs before the first bid to 0
    power_plant.outputs["energy"][power_plant.index[0:24]] = 0
    assert power_plant.get_operation_time(product_index[0]) == -3

    # test min_down_time, set op_time to -1
    power_plant.outputs["energy"][power_plant.index[10:23]] = 200
    assert power_plant.get_operation_time(product_index[0]) == -1

    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 24
    assert bids[0]["price"] == 40
    assert bids[0]["volume"] == 200
    assert bids[1]["price"] == 40
    assert bids[1]["volume"] == 600
    assert bids[2]["price"] == 40
    assert bids[2]["volume"] == 800
    assert bids[-1]["price"] == 40
    assert bids[-1]["volume"] == {
        product_index[i]: 0 if i == 0 else 200 for i in range(len(product_index))
    }


@pytest.mark.parametrize(
    "strategy",
    [EnergyHeuristicFlexableBlockStrategy, EnergyHeuristicFlexableLinkedStrategy],
)
def test_block_price_uses_the_volumes_of_its_hours(
    mock_market_config, power_plant, strategy
):
    """The first two hours are blocked by the minimum down time. The start-up costs of the
    third hour are still part of the average price of the block."""
    power_plant.ramp_up = power_plant.ramp_down = 1000  # MW/timestep
    power_plant.min_down_time = 3
    power_plant.min_operating_time = 4
    power_plant.hot_start_cost = power_plant.warm_start_cost = 20_000
    power_plant.cold_start_cost = 20_000
    index = pd.date_range("2023-07-01", periods=12, freq="h")
    power_plant.outputs["energy"].loc[index[0] : index[4]] = 600
    products = [(t, t + pd.Timedelta(hours=1), None) for t in index[6:10]]

    bids = strategy().calculate_bids(power_plant, mock_market_config, products)
    block = [bid for bid in bids if bid["bid_type"] == "BB"]
    assert len(block) == 1
    assert list(block[0]["volume"].values()) == [0, 0, 200, 200]
    # start-up: 40 + 20000 / 4 h / 200 MW = 65, afterwards 40 - 20000 / 3 h / 200 MW = 6.67
    assert block[0]["price"] == pytest.approx((65 + 40 - 100 / 3) / 2)


def test_eom_with_links(mock_market_config, power_plant):
    power_plant.ramp_up = 400  # MW/timestep
    product_index = pd.date_range("2023-07-01", periods=24, freq="h")
    strategy = EnergyHeuristicFlexableLinkedStrategy()
    mc = mock_market_config
    mc.product_type = "energy_eom"
    product_tuples = [
        (start, start + pd.Timedelta(hours=1), None) for start in product_index
    ]
    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 25
    assert bids[0]["price"] == 40
    assert bids[0]["volume"] == {product_index[0]: 200}
    assert bids[0]["parent_bid_id"] == power_plant.id + "_block"
    assert bids[1]["price"] == 40
    assert bids[1]["volume"] == {product_index[1]: 600}
    assert bids[1]["parent_bid_id"] == power_plant.id + "_block"
    assert bids[2]["price"] == 40
    assert bids[2]["volume"] == {product_index[2]: 800}
    assert bids[2]["parent_bid_id"] == power_plant.id + "_block"
    assert bids[-1]["price"] == 40
    assert bids[-1]["volume"] == {time: 200 for time in product_index}
    assert bids[-1]["bid_id"] == power_plant.id + "_block"

    # add min_down_time, min_operating_time
    power_plant.index = FastIndex(start="2023-07-01", periods=48, freq="h")
    power_plant.min_down_time = 2
    power_plant.min_operating_time = 3
    product_index = pd.date_range("2023-07-02", periods=24, freq="h")
    product_tuples = [
        (start, start + pd.Timedelta(hours=1), None) for start in product_index
    ]

    # set the outputs before the first bid to 0
    power_plant.outputs["energy"][power_plant.index[0:24]] = 0
    assert power_plant.get_operation_time(product_index[0]) == -3

    # test min_down_time, set op_time to -1
    power_plant.outputs["energy"][power_plant.index[10:23]] = 200
    assert power_plant.get_operation_time(product_index[0]) == -1

    bids = strategy.calculate_bids(power_plant, mc, product_tuples=product_tuples)
    assert len(bids) == 24
    assert bids[0]["price"] == 40
    assert bids[0]["volume"] == {product_index[1]: 200}
    assert bids[0]["parent_bid_id"] == power_plant.id + "_block"
    assert bids[1]["price"] == 40
    assert bids[1]["volume"] == {product_index[2]: 600}
    assert bids[1]["parent_bid_id"] == power_plant.id + "_block"
    assert bids[-1]["price"] == 40
    assert bids[-1]["volume"] == {
        product_index[i]: 0 if i == 0 else 200 for i in range(len(product_index))
    }
    assert bids[-1]["bid_id"] == power_plant.id + "_block"
