# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from datetime import timedelta

import pandas as pd
import pytest

from assume.common.base import BaseStrategy, BaseUnit
from assume.common.forecaster import PowerplantForecaster, UnitForecaster
from assume.common.market_objects import MarketConfig, Orderbook, Product


class BasicStrategy(BaseStrategy):
    def calculate_bids(
        self,
        unit: BaseUnit,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        bids = []
        for product in product_tuples:
            bids.append(
                {
                    "start_time": product[0],
                    "end_time": product[1],
                    "only_hours": product[2],
                    "price": 10,
                    "volume": 20,
                }
            )
        return bids


@pytest.fixture(params=["1h", "15min"])
def base_unit(request) -> BaseUnit:
    # Create a PowerPlant instance with some example parameters
    index = pd.date_range("2022-01-01", periods=4, freq=request.param)
    forecaster = PowerplantForecaster(
        index,
        availability=1,
        fuel_prices={"others": [10, 11, 12, 13], "co2": [10, 20, 30, 30]},
    )
    return BaseUnit(
        id="test_pp",
        unit_operator="test_operator",
        technology="base",
        bidding_strategies={"EOM": BasicStrategy()},
        forecaster=forecaster,
        index=forecaster.index,
    )


def test_init_function(base_unit, mock_market_config):
    assert base_unit.id == "test_pp"
    assert base_unit.unit_operator == "test_operator"
    assert base_unit.technology == "base"
    assert base_unit.as_dict() == {
        "id": "test_pp",
        "technology": "base",
        "unit_operator": "test_operator",
        "node": "node0",
        "unit_type": "base_unit",
    }


def test_output_before(base_unit, mock_market_config):
    index = base_unit.index
    assert base_unit.get_output_before(index[0], "energy") == 0
    assert base_unit.get_output_before(index[0], "fictional_product_type") == 0

    base_unit.outputs["energy"][index[0]] = 100
    assert base_unit.get_output_before(index[1], "energy") == 100
    assert base_unit.get_output_before(index[0], "energy") == 0

    base_unit.outputs["fictional_product_type"][index[0]] = 200
    assert base_unit.get_output_before(index[1], "fictional_product_type") == 200
    assert base_unit.get_output_before(index[0], "fictional_product_type") == 0


def test_calculate_bids(base_unit, mock_market_config):
    index = base_unit.index
    start = index[0]
    end = index[1]
    product_tuples = [(start, end, None)]
    bids = base_unit.calculate_bids(mock_market_config, product_tuples)
    assert bids == [
        {
            "start_time": start,
            "end_time": end,
            "only_hours": None,
            "price": 10,
            "volume": 20,
        }
    ]

    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "only_hours": None,
            "price": 10,
            "volume": 10,
            "accepted_price": 11,
            "accepted_volume": 10,
        }
    ]
    # cashflow and costs are in € per time step
    hours = base_unit.index.freq / timedelta(hours=1)
    # mock calculate_marginal_cost
    base_unit.calculate_marginal_cost = lambda *x: 10
    base_unit.set_dispatch_plan(mock_market_config, orderbook)
    base_unit.calculate_generation_cost(index[0], index[1], "energy")
    base_unit.calculate_cashflow_and_reward(mock_market_config, orderbook)

    # we apply the dispatch plan of 10 MW
    assert base_unit.outputs["energy"][start] == 10
    assert base_unit.outputs["energy_generation_costs"][start] == 10 * 10 * hours
    # we received more, as accepted_price is higher
    assert base_unit.outputs["energy_cashflow"][start] == 10 * 11 * hours

    # we somehow sold an additional 10 MW
    base_unit.set_dispatch_plan(mock_market_config, orderbook)
    base_unit.calculate_generation_cost(index[0], index[1], "energy")
    base_unit.calculate_cashflow_and_reward(mock_market_config, orderbook)

    # the final output should be 10+10
    assert base_unit.outputs["energy"][start] == 20
    # the marginal cost for this volume should be twice as much too
    assert base_unit.outputs["energy_generation_costs"][start] == 200 * hours
    assert base_unit.outputs["energy_cashflow"][start] == 20 * 11 * hours


@pytest.fixture
def quarter_hourly_unit() -> BaseUnit:
    return BaseUnit(
        id="test_unit",
        unit_operator="test_operator",
        technology="base",
        bidding_strategies={},
        forecaster=UnitForecaster(
            pd.date_range("2022-01-01", periods=32, freq="15min")
        ),
        node="empty",
    )


@pytest.mark.parametrize(
    "product_type, volumes, expected",
    [
        ("energy", 16, 100 * 50 * 4),  # €/MWh
        ("energy_pos", None, 100 * 50 * 4),
        ("capacity_pos", None, 100 * 50),  # €/MW for the whole product
        ("capacity_pos", 1, 100 * 50),  # block bid with one product of 4 hours
        ("capacity_pos", 16, 100 * 50 * 16),  # block bid with 16 products
    ],
)
def test_cashflow_of_a_long_product(
    quarter_hourly_unit, product_type, volumes, expected
):
    """100 MW for 4 hours at a price of 50, distributed over 16 time steps."""
    index = quarter_hourly_unit.index
    steps = list(index)[:volumes]
    order = {
        "start_time": index[0],
        "end_time": index[16],
        "accepted_volume": dict.fromkeys(steps, 100) if volumes else 100,
        "accepted_price": dict.fromkeys(steps, 50) if volumes else 50,
    }
    quarter_hourly_unit.calculate_cashflow(product_type, [order])
    cashflow = quarter_hourly_unit.outputs[f"{product_type}_cashflow"].data
    assert list(cashflow) == pytest.approx([expected / 16] * 16 + [0] * 16)


@pytest.mark.parametrize(
    "marginal_cost, power, expected",
    [
        (-20, 100, -500),  # e.g. a subsidy for generation
        (3, -100, 75),  # charging a storage has costs as well
    ],
)
def test_generation_costs(quarter_hourly_unit, marginal_cost, power, expected):
    """The costs are in € per time step and keep the sign of the marginal cost."""
    unit, start = quarter_hourly_unit, quarter_hourly_unit.index[1]
    unit.calculate_marginal_cost = lambda *x: marginal_cost
    unit.outputs["energy"].at[start] = power
    unit.calculate_generation_cost(start, start, "energy")
    assert unit.outputs["energy_generation_costs"].at[start] == expected


def test_calculate_multi_bids(base_unit, mock_market_config):
    index = base_unit.index

    # when we set
    orderbook = [
        {
            "start_time": index[0],
            "end_time": index[1],
            "only_hours": None,
            "price": 10,
            "volume": 10,
            "accepted_price": 11,
            "accepted_volume": 10,
        },
        {
            "start_time": index[1],
            "end_time": index[2],
            "only_hours": None,
            "price": 10,
            "volume": 10,
            "accepted_price": 11,
            "accepted_volume": 10,
        },
    ]
    # cashflow and costs are in € per time step
    hours = base_unit.index.freq / timedelta(hours=1)
    # mock calculate_marginal_cost
    base_unit.calculate_marginal_cost = lambda *x: 10
    base_unit.set_dispatch_plan(mock_market_config, orderbook)
    base_unit.calculate_generation_cost(index[0], index[1], "energy")
    base_unit.calculate_cashflow_and_reward(mock_market_config, orderbook)

    assert base_unit.outputs["energy"][index[0]] == 10
    assert base_unit.outputs["energy_generation_costs"][index[0]] == 100 * hours
    assert base_unit.outputs["energy_cashflow"][index[0]] == 110 * hours
    assert base_unit.outputs["energy"][index[1]] == 10
    assert base_unit.outputs["energy_generation_costs"][index[1]] == 100 * hours
    assert base_unit.outputs["energy_cashflow"][index[1]] == 110 * hours

    base_unit.set_dispatch_plan(mock_market_config, orderbook)
    base_unit.calculate_generation_cost(index[0], index[1], "energy")
    base_unit.calculate_cashflow_and_reward(mock_market_config, orderbook)

    # should be correctly applied for the sum, even if different hours are applied
    assert base_unit.outputs["energy"][index[0]] == 20
    assert base_unit.outputs["energy_generation_costs"][index[0]] == 200 * hours
    assert base_unit.outputs["energy_cashflow"][index[0]] == 220 * hours
    assert base_unit.outputs["energy"][index[1]] == 20
    assert base_unit.outputs["energy_generation_costs"][index[1]] == 200 * hours
    assert base_unit.outputs["energy_cashflow"][index[1]] == 220 * hours

    # in base_unit - this should not do anything but get return the energy dispatch
    assert (
        base_unit.execute_current_dispatch(index[0], index[2])
        == base_unit.outputs["energy"][index[0] : index[2]]
    ).all()


def test_calculate_generation_cost_unaligned_start(base_unit):
    # the units operator passes start = last dispatch + 1 s, which is not on the index grid
    index = base_unit.index
    calculated = []

    def marginal_cost(t, power):
        calculated.append(t)
        return 10

    base_unit.calculate_marginal_cost = marginal_cost
    base_unit.outputs["energy"].loc[index[0] : index[3]] = 1

    base_unit.calculate_generation_cost(
        index[1] + timedelta(seconds=1), index[3], "energy"
    )

    # only the steps after the last dispatch are calculated
    assert calculated == [index[2], index[3]]
    assert base_unit.outputs["energy_generation_costs"][index[1]] == 0
    assert base_unit.outputs["energy_generation_costs"][index[2]] == 10 * (
        index.freq / timedelta(hours=1)
    )

    # a start before the index is clamped to the first step
    calculated.clear()
    base_unit.calculate_generation_cost(
        index[0] - timedelta(hours=1), index[1], "energy"
    )
    assert calculated == [index[0], index[1]]


def test_clear_empty_bids(base_unit, mock_market_config):
    # Test empty bids
    bids = []
    index = base_unit.index
    for start in index:
        bids.append(
            {
                "start_time": start,
                "end_time": start + timedelta(hours=1),
                "only_hours": None,
                "price": 10,
                "volume": 0,
            }
        )
    assert (
        base_unit.bidding_strategies[mock_market_config.market_id].remove_empty_bids(
            bids
        )
        == []
    )

    # Test non-empty bids
    non_empty_bids = []
    for start in index:
        non_empty_bids.append(
            {
                "start_time": start,
                "end_time": start + timedelta(hours=1),
                "only_hours": None,
                "price": 10,
                "volume": 10,
            }
        )
    non_empty_bids_result = base_unit.bidding_strategies[
        mock_market_config.market_id
    ].remove_empty_bids(non_empty_bids)
    assert non_empty_bids_result == non_empty_bids

    # Test mixed empty and non-empty bids
    mixed_bids = []
    for start in index:
        mixed_bids.append(
            {
                "start_time": start,
                "end_time": start + timedelta(hours=1),
                "only_hours": None,
                "price": 10,
                "volume": 0 if start.hour % 2 == 0 else 10,
            }
        )
    mixed_bids_result = base_unit.bidding_strategies[
        mock_market_config.market_id
    ].remove_empty_bids(mixed_bids)
    assert mixed_bids_result == [bid for bid in mixed_bids if bid["volume"] > 0]


if __name__ == "__main__":
    pytest.main(["-s", __file__])
