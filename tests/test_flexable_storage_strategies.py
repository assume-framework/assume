# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import math
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from assume.common.forecaster import UnitForecaster
from assume.strategies import (
    StorageCapacityHeuristicBalancingNegStrategy,
    StorageCapacityHeuristicBalancingPosStrategy,
    StorageEnergyHeuristicFlexableStrategy,
)
from assume.units import Storage


def assert_allclose_with_indices(actual, expected, atol):
    assert len(actual) == len(expected), (
        f"Expected {len(expected)} values, got {len(actual)}"
    )

    mismatches = [
        (index, expected_value, actual_value)
        for index, (actual_value, expected_value) in enumerate(zip(actual, expected))
        if not np.isclose(actual_value, expected_value, atol=atol)
    ]
    assert not mismatches, "Values not close: " + ", ".join(
        f"index {index}: expected {expected_value}, actual {actual_value}"
        for index, expected_value, actual_value in mismatches
    )


# run all tests with two versions of handling simultaneous charge and discharge: True and False
# False is the new default (10/2026) ramping behavior, True is the previous default behavior. The tests should pass for both versions.
@pytest.fixture(
    params=[False, True],
    ids=[
        "no-simultaneous-charge-discharge_ramping",
        "simultaneous-charge-discharge_ramping",
    ],
)
def storage(request: pytest.FixtureRequest) -> Storage:
    # Create a PowerPlant instance with some example parameters
    index = pd.date_range("2023-07-01", periods=48, freq="h")
    forecaster = UnitForecaster(index, market_prices={"EOM": 50})
    return Storage(
        id="Test_Storage",
        unit_operator="TestOperator",
        technology="TestTechnology",
        bidding_strategies={},
        forecaster=forecaster,
        max_power_charge=-100,
        max_power_discharge=100,
        capacity=1000,
        initial_soc=0.5,
        efficiency_charge=0.9,
        efficiency_discharge=0.95,
        ramp_down_charge=-50 / 60,
        ramp_down_discharge=50 / 60,
        ramp_up_charge=-60 / 60,
        ramp_up_discharge=60 / 60,
        additional_cost_charge=3,
        additional_cost_discharge=4,
        additional_cost=1,
        simultaneous_charge_discharge_ramping=request.param,
    )


def test_flexable_eom_storage(mock_market_config, storage):
    index = pd.date_range("2023-07-01", periods=4, freq="h")
    start = datetime(2023, 7, 1)
    end = datetime(2023, 7, 1, 1)
    strategy = StorageEnergyHeuristicFlexableStrategy()
    mc = mock_market_config
    product_tuples = [(start, end, None)]

    # constant price of 50
    storage.forecaster = UnitForecaster(index, market_prices={"EOM": 50})
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    # no change in price forecast -> no bidding
    assert len(bids) == 1
    assert bids[0]["price"] == 50 / storage.efficiency_discharge
    assert bids[0]["volume"] == 60

    # increase the current price forecast -> discharging
    storage.forecaster = UnitForecaster(index, market_prices={"EOM": [60, 50, 50, 50]})
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    assert bids[0]["price"] == 52.5 / storage.efficiency_discharge
    assert bids[0]["volume"] == 60

    # decrease current price forecast -> charging
    storage.forecaster = UnitForecaster(index, market_prices={"EOM": [40, 50, 50, 50]})
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    assert bids[0]["price"] == 47.5 * storage.efficiency_charge
    assert bids[0]["volume"] == -60

    # change to dam bidding
    day = pd.date_range(start, start + timedelta(hours=23), freq="h")
    index = pd.date_range("2023-07-01", periods=24, freq="h")
    product_tuples = [(start, start + timedelta(hours=1), None) for start in day]
    storage.foresight = pd.Timedelta(hours=4)
    forecast = [
        20,
        50,
        50,
        50,
        80,
        50,
        50,
        50,
        80,
        50,
        50,
        50,
        80,
        50,
        50,
        50,
        20,
        50,
        50,
        50,
        20,
        50,
        50,
        50,
    ]
    storage.forecaster = UnitForecaster(index, market_prices={"EOM": forecast})
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    if storage.simultaneous_charge_discharge_ramping:
        # if simultaneously ramping charge and discharge is allowed, a storage can switch faster between charging and discharging, ramp constraints are less restricitve
        assert_allclose_with_indices(
            [b["volume"] for b in bids],
            [
                -60,
                -100,
                -100,
                -100,
                -50,
                -100,
                -45.555,
                # 0,
                60,
                100,
                100,
                100,
                100,
                50,
                -60,
                -100,
                -100,
                -50,
                60,
                100,
                50,
                100,
                100,
                100,
            ],
            atol=0.01,
        )
        assert_allclose_with_indices(
            [b["price"] for b in bids],
            [
                np.mean(forecast[0:13]) * storage.efficiency_charge,
                np.mean(forecast[0:14]) * storage.efficiency_charge,
                np.mean(forecast[0:15]) * storage.efficiency_charge,
                np.mean(forecast[0:16]) * storage.efficiency_charge,
                np.mean(forecast[0:17]) * storage.efficiency_charge,
                np.mean(forecast[0:18]) * storage.efficiency_charge,
                np.mean(forecast[0:19]) * storage.efficiency_charge,
                # 0,
                np.mean(forecast[0:21]) / storage.efficiency_discharge,
                np.mean(forecast[0:22]) / storage.efficiency_discharge,
                np.mean(forecast[0:23]) / storage.efficiency_discharge,
                np.mean(forecast[0:23]) / storage.efficiency_discharge,
                np.mean(forecast[0:24]) / storage.efficiency_discharge,
                np.mean(forecast[1:24]) / storage.efficiency_discharge,
                np.mean(forecast[2:24]) * storage.efficiency_charge,
                np.mean(forecast[3:24]) * storage.efficiency_charge,
                np.mean(forecast[4:24]) * storage.efficiency_charge,
                np.mean(forecast[5:24]) * storage.efficiency_charge,
                np.mean(forecast[6:24]) / storage.efficiency_discharge,
                np.mean(forecast[7:24]) / storage.efficiency_discharge,
                np.mean(forecast[8:24]) / storage.efficiency_discharge,
                np.mean(forecast[9:24]) / storage.efficiency_discharge,
                np.mean(forecast[10:24]) / storage.efficiency_discharge,
                np.mean(forecast[11:24]) / storage.efficiency_discharge,
            ],
            atol=0.01,
        )

    elif not storage.simultaneous_charge_discharge_ramping:
        # we have 24 timesteps, from 0 to 23, first 4 we want to charge [-60, -100, -100, -100]
        # the price in timestep 4 is high, so we would like to discharge, but ramp_down_charge=-50 restricts this, the strategy issues a -50 charging bid (could also be handled differently)
        # in timesteps 5, 6, 7 prices favor charging again, but the SoC is near 1, so [-100, -45.55, 0]. Timestep 6 with volume -45.55 violates ramping (-100 - -50) = -50, but SoC is enforced.
        # Timestep 7 is 0 because SoC is 1.
        # timesteps 8 to 12 favor discharge, we get [60, 100, 100, 100, 100]
        # timesteps 13 to 16 favor charging, starting from SoC 0.5158. Timestep 12 was discharging 100, so in step 13 we should still discharge 50 because of the ramp limit. timestep 14 0, so [50, 0, -60, -100]
        # timesteps 17, 18, 19 favor discharge, but we first need to ramp back, so we get [-50, 0, 60]
        # timestep 20 favors charging but we have previous_power = 60, so we ramp back and get [10]
        # timesteps 21, 22, 23 discharge, so ramp_up_discharge from previous_power = 10 and we get [70, 100, 100]
        # 0 volume (empty) bids in 3 timesteps results in 21 bids
        assert len(bids) == 21
        assert_allclose_with_indices(
            [b["volume"] for b in bids],
            [
                -60,
                -100,
                -100,
                -100,
                -50,
                -100,
                -41 / 0.9,
                # 0,
                60,
                100,
                100,
                100,
                100,
                50,
                # 0,
                -60,
                -100,
                -50,
                # 0,
                60,
                10,
                70,
                100,
                100,
            ],
            atol=0.01,
        )
        assert_allclose_with_indices(
            [b["price"] for b in bids],
            [
                np.mean(forecast[0:13]) * storage.efficiency_charge,
                np.mean(forecast[0:14]) * storage.efficiency_charge,
                np.mean(forecast[0:15]) * storage.efficiency_charge,
                np.mean(forecast[0:16]) * storage.efficiency_charge,
                np.mean(forecast[0:17]) * storage.efficiency_charge,
                np.mean(forecast[0:18]) * storage.efficiency_charge,
                np.mean(forecast[0:19]) * storage.efficiency_charge,
                # 0,
                np.mean(forecast[0:21]) / storage.efficiency_discharge,
                np.mean(forecast[0:22]) / storage.efficiency_discharge,
                np.mean(forecast[0:23]) / storage.efficiency_discharge,
                np.mean(forecast[0:23]) / storage.efficiency_discharge,
                np.mean(forecast[0:24]) / storage.efficiency_discharge,
                np.mean(forecast[1:24]) / storage.efficiency_discharge,
                # 0,
                np.mean(forecast[3:24]) * storage.efficiency_charge,
                np.mean(forecast[4:24]) * storage.efficiency_charge,
                np.mean(forecast[5:24]) * storage.efficiency_charge,
                # 0,
                np.mean(forecast[7:24]) / storage.efficiency_discharge,
                np.mean(forecast[8:24]) / storage.efficiency_discharge,
                np.mean(forecast[9:24]) / storage.efficiency_discharge,
                np.mean(forecast[10:24]) / storage.efficiency_discharge,
                np.mean(forecast[11:24]) / storage.efficiency_discharge,
            ],
            atol=0.01,
        )


def test_flexable_pos_crm_storage(mock_market_config, storage):
    index = pd.date_range("2023-07-01", periods=4, freq="h")
    start = datetime(2023, 7, 1)
    end = datetime(2023, 7, 1, 4, 0, 0)
    strategy = StorageCapacityHeuristicBalancingPosStrategy()
    mc = mock_market_config
    mc.product_type = "energy_pos"
    product_tuples = [(start, end, None)]

    # constant price of 50, marginal cost of 4, volume of 360, theoretic soc change (without efficiency) of 0.36, capacity of 1000
    specific_revenue = (50 - 4) * 360 / (0.36 * 1000)

    storage.forecaster = UnitForecaster(index, market_prices={"EOM": 50})
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    assert math.isclose(bids[0]["price"], specific_revenue)
    assert bids[0]["volume"] == 60

    # assert capacity_pos, in €/MW for the product of 4 hours
    mc.product_type = "capacity_pos"
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    assert math.isclose(bids[0]["price"], specific_revenue * 4)
    assert bids[0]["volume"] == 60

    # specific revenue < 0
    storage.forecaster = UnitForecaster(index, market_prices={"EOM": 3})
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    assert bids[0]["price"] == 0
    assert bids[0]["volume"] == 60

    # was charging before and ramping constraint makes it impossible to discharge in the next step
    storage.outputs["energy"][start] = -60
    product_tuples = [
        (start + pd.Timedelta(hours=1), end + pd.Timedelta(hours=1), None)
    ]
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 0

    # two steps after the charging step, ramping constraint allows to discharge again
    storage.outputs["energy"][start] = -60
    product_tuples = [
        (start + pd.Timedelta(hours=2), end + pd.Timedelta(hours=2), None)
    ]
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 1


def test_flexable_neg_crm_storage(mock_market_config, storage):
    index = pd.date_range("2023-07-01", periods=4, freq="h")
    start = datetime(2023, 7, 1)
    end = datetime(2023, 7, 1, 4, 0, 0)
    strategy = StorageCapacityHeuristicBalancingNegStrategy()
    mc = mock_market_config
    # Calculations for negative energy
    mc.product_type = "energy_neg"
    product_tuples = [(start, end, None)]

    # constant price of 50
    storage.forecaster = UnitForecaster(index, market_prices={"EOM": 50})
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    assert math.isclose(bids[0]["price"], 0)
    assert bids[0]["volume"] == 60

    # assert capacity_pos
    mc.product_type = "capacity_neg"
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 1
    assert math.isclose(bids[0]["price"], 0)
    assert bids[0]["volume"] == 60

    # was charging before and ramping constraint makes it impossible to discharge in the next step
    storage.outputs["energy"][start] = 60
    product_tuples = [
        (start + pd.Timedelta(hours=1), end + pd.Timedelta(hours=1), None)
    ]
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 0

    # two steps after the charging step, ramping constraint allows to discharge again
    storage.outputs["energy"][start] = 60
    product_tuples = [
        (start + pd.Timedelta(hours=2), end + pd.Timedelta(hours=2), None)
    ]
    bids = strategy.calculate_bids(storage, mc, product_tuples=product_tuples)
    assert len(bids) == 1


def make_storage(soc, plan=None, prices=50, freq="h", **kwargs) -> Storage:
    """100 MW / 100 MWh without losses. The plan is the energy sold (positive) or bought in
    earlier markets for each time step."""
    index = pd.date_range("2023-07-01", periods=192, freq=freq)
    parameters = {
        "max_power_charge": -100,
        "max_power_discharge": 100,
        "capacity": 100,
        "initial_soc": soc,
        "efficiency_charge": 1,
        "efficiency_discharge": 1,
    }
    if isinstance(prices, list):
        prices = pd.Series(prices + [50.0] * (192 - len(prices)), index=index)
    unit = Storage(
        id="Test_Storage",
        unit_operator="TestOperator",
        technology="TestTechnology",
        bidding_strategies={},
        forecaster=UnitForecaster(index, market_prices={"EOM": prices}),
        **parameters | kwargs,
    )
    for step, power in (plan or {}).items():
        unit.outputs["energy"].at[unit.index[step]] = power
    return unit


def offers(unit, strategy, market_config, steps, product_type="energy"):
    """The offered volumes by time step, for products of one time step."""
    market_config.product_type = product_type
    products = [(unit.index[i], unit.index[i] + unit.index.freq, None) for i in steps]
    bids = strategy.calculate_bids(unit, market_config, products)
    return {
        unit.index.get_idx_from_date(bid["start_time"]): pytest.approx(bid["volume"])
        for bid in bids
    }


@pytest.mark.parametrize("freq, hours", [("h", 4), ("15min", 4)])
@pytest.mark.parametrize(
    "strategy, product_type, price",
    [
        # 50 €/MWh minus costs of 4 €/MWh, the capacity is paid for all hours
        (StorageCapacityHeuristicBalancingPosStrategy, "capacity_pos", 46),
        (StorageCapacityHeuristicBalancingPosStrategy, "energy_pos", 46),
        (StorageCapacityHeuristicBalancingNegStrategy, "capacity_neg", 0),
    ],
)
def test_storage_reserve_bids_of_two_blocks(
    mock_market_config, freq, hours, strategy, product_type, price
):
    """Price in €/MW for the whole block, and each bid ends with its own block."""
    steps_per_hour = {"h": 1, "15min": 4}[freq]
    unit = make_storage(
        0.5,
        # the prices after the second block do not matter
        prices=[50.0] * 8 * steps_per_hour + [1000.0] * 100,
        freq=freq,
        capacity=2000,
        additional_cost_discharge=4,
    )
    block = timedelta(hours=hours)
    start = datetime(2023, 7, 1)
    products = [(start + i * block, start + (i + 1) * block, None) for i in range(2)]
    mock_market_config.product_type = product_type
    bids = strategy(crm_foresight="4h").calculate_bids(
        unit, mock_market_config, products
    )
    assert [(bid["start_time"], bid["end_time"], None) for bid in bids] == products
    if product_type == "capacity_pos":
        price *= hours
    assert [bid["price"] for bid in bids] == pytest.approx([price] * 2)


@pytest.mark.parametrize(
    "soc, price, plan, expected",
    [
        # the 100 MWh of the full storage are already sold for hour 10
        (1, 90, {10: 100}, {}),
        # energy bought in between can be sold now
        (1, 90, {5: -30, 10: 100}, {1: 30}),
        # 50 MWh of free space, of which 40 MWh are needed for energy bought for hour 10
        (0.5, 10, {10: -40}, {1: -10}),
        # 25 MW bought now are needed for the sale in hour 10, so nothing is sold back
        (0.75, 90, {1: -25, 10: 100}, {}),
    ],
)
def test_storage_keeps_energy_for_later_deliveries(
    mock_market_config, soc, price, plan, expected
):
    unit = make_storage(soc, plan, prices=[float(price)] * 4)
    strategy = StorageEnergyHeuristicFlexableStrategy()
    assert offers(unit, strategy, mock_market_config, [1]) == expected


@pytest.mark.parametrize(
    "soc, plan, hours, request_power, expected, parameters",
    [
        # 60 MWh are 30 MW for 2 hours, and 15 MW for 4 hours, which is below the minimum power
        (0.6, {}, 2, 100, 30, {"min_power_discharge": 30}),
        (0.6, {}, 4, 100, 0, {"min_power_discharge": 30}),
        # the sold power limits the additional power in all hours, in both directions
        (0.5, {1: 80}, 2, 50, 20, {"capacity": 1000}),
        (0.5, {1: -80}, 2, -50, -20, {"capacity": 1000}),
        # 35 MW need 50 MWh. Selling 14 MW less saves 20 MWh, as 30 MWh are bought for later
        (1, {0: 35, 2: -30}, 1, -35, -14, {"efficiency_discharge": 0.7}),
        # 100 MW are bought, but only 20 MWh fit. With 20 MW for 3 hours, the storage is full
        # after hour 0 and has 60 MWh left for hour 3
        (0.8, {0: -100, 3: 60}, 3, 100, 20, {}),
        # the same for 100 MW sold with only 20 MWh stored
        (0.2, {0: 100, 3: -60}, 3, -100, -20, {}),
        # only 20 of 50 MWh bought for hour 1 fit, so the storage is empty after hour 2 and
        # nothing is left for hour 3. The same for purchases
        (0.8, {1: -50, 2: 100, 3: 20}, 1, 100, 0, {}),
        (0.2, {1: 50, 2: -100, 3: -20}, 1, -100, 0, {}),
        # 20 MWh have to be left for reserve in the last hour of the period
        (1, {}, 4, 100, 20, {"capacity_pos": {3: 20}}),
        # 40 MW of reserve afterwards need 50 MWh, the other 50 MWh are 10 MW for 4 hours
        (1, {}, 4, 15, 10, {"capacity_pos": {6: 40}, "efficiency_discharge": 0.8}),
        # 20 MW of reserve need 10 MWh of space, the other 90 MWh are 45 MW for 4 hours
        (0, {}, 4, -50, -45, {"capacity_neg": {6: 20}, "efficiency_charge": 0.5}),
        # all energy is needed in hour 4, as reserve in hour 2 allows to charge only to 70 MWh
        (1, {2: -60, 4: 100}, 1, 100, 0, {"capacity_neg": {2: 30}}),
        (0, {2: 60, 4: -100}, 1, -100, 0, {"capacity_pos": {2: 30}}),
    ],
)
def test_soc_limited_power(soc, plan, hours, request_power, expected, parameters):
    """Additional power for some hours which is possible with the energy already traded and
    the held reserve."""
    held = {key: value for key, value in parameters.items() if "capacity_" in key}
    parameters = {key: parameters[key] for key in parameters if key not in held}
    unit = make_storage(soc, plan, **parameters)
    for product_type, volumes in held.items():
        for step, volume in volumes.items():
            unit.outputs[product_type].at[unit.index[step]] = volume
    power = unit.calculate_soc_limited_power(
        request_power, unit.index[0], unit.index[hours], soc
    )
    assert power == pytest.approx(expected)


@pytest.mark.parametrize(
    "strategy, product_type, soc, bought",
    [
        (StorageCapacityHeuristicBalancingPosStrategy, "capacity_pos", 0, 50),
        (StorageCapacityHeuristicBalancingNegStrategy, "capacity_neg", 1, -50),
    ],
)
def test_storage_reserve_uses_the_schedule_of_each_block(
    mock_market_config, strategy, product_type, soc, bought
):
    """An empty storage offers the 50 MWh bought for the first hour in the second hour, and a
    full storage the space from the sale in the first hour."""
    unit = make_storage(soc, {0: -bought})
    bids = offers(unit, strategy(), mock_market_config, [0, 1], product_type)
    assert bids[1] == 50


def test_negative_reserve_energy_ramps_up_charging(mock_market_config):
    """Negative reserve energy is charging, so the charging power can rise further."""
    ramp = 50 / 60  # MW per minute
    unit = make_storage(
        0.1,
        capacity=1000,
        ramp_up_charge=-ramp,
        ramp_down_charge=-ramp,
        ramp_up_discharge=ramp,
        ramp_down_discharge=ramp,
    )
    strategy = StorageCapacityHeuristicBalancingNegStrategy()
    assert offers(unit, strategy, mock_market_config, [4, 5, 6], "energy_neg") == {
        4: 50,
        5: 100,
        6: 100,
    }


@pytest.mark.parametrize(
    "strategy, product_type, soc, plan, expected",
    [
        # 100 MW are sold for hour 1, but only 20 MWh are stored. The storage is empty
        # afterwards and not below: it is filled in hour 2 and sells everything in hour 3
        (
            StorageEnergyHeuristicFlexableStrategy(eom_foresight="4h"),
            "energy",
            0.2,
            {1: 100, 2: -50},
            {2: -50, 3: 100},
        ),
        # positive reserve: the 70 MW bought for hour 2 can be reduced
        (
            StorageCapacityHeuristicBalancingPosStrategy(),
            "energy_pos",
            0.2,
            {1: 100, 2: -70},
            {2: 70},
        ),
        # 100 MW are bought, but only 20 MWh fit: the 70 MW sold for hour 2 can be reduced
        (
            StorageCapacityHeuristicBalancingNegStrategy(),
            "energy_neg",
            0.8,
            {1: -100, 2: 70},
            {2: 70},
        ),
    ],
)
def test_storage_bids_after_an_undeliverable_hour(
    mock_market_config, strategy, product_type, soc, plan, expected
):
    """The strategies expect the SoC which the storage really has after the delivery."""
    unit = make_storage(soc, plan, prices=[50, 50, 50, 80, 80, 80, 80, 80])
    bids = offers(unit, strategy, mock_market_config, [1, 2, 3], product_type)
    assert bids == expected


if __name__ == "__main__":
    # run pytest and enable prints
    import pytest

    pytest.main(["-s", __file__])
