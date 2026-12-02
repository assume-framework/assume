# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import copy
from datetime import datetime, timedelta

import numpy as np
import pytest
from dateutil import rrule as rr

from assume.common.market_objects import MarketConfig, MarketProduct
from assume.common.utils import get_available_products
from assume.markets.clearing_algorithms import (
    PayAsBidRole,
    PayAsClearRole,
    clearing_mechanisms,
)
from assume.markets.clearing_algorithms.simple import clear_merit_order

from .utils import create_orderbook, extend_orderbook

simple_dayahead_auction_config = MarketConfig(
    market_id="simple_dayahead_auction",
    market_products=[MarketProduct(timedelta(hours=1), 1, timedelta(hours=1))],
    additional_fields=["node"],
    opening_hours=rr.rrule(
        rr.HOURLY,
        dtstart=datetime(2005, 6, 1),
        until=datetime(2005, 6, 2),
        cache=True,
    ),
    opening_duration=timedelta(hours=1),
    volume_unit="MW",
    volume_tick=0.1,
    price_unit="€/MW",
    market_mechanism="pay_as_clear",
)


def test_market():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    print(products)

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -1000, price = 3000
        - gen1: volume = 1000, price = 100
        - gen2: volume = 900, price = 50
    """
    orderbook = extend_orderbook(products, -1000, 3000)
    orderbook = extend_orderbook(products, 1000, 100, orderbook)
    orderbook = extend_orderbook(products, 900, 50, orderbook)

    mr = PayAsClearRole(simple_dayahead_auction_config)
    accepted, rejected, meta, flows = mr.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    import pandas as pd

    print(pd.DataFrame(mr.all_orders))
    print(pd.DataFrame(accepted))
    print(meta)


def test_pay_as_bid_demand_exceeds_supply_completes_orders():
    """
    Regression: when demand exceeds the offered supply (e.g. an aFRR reserve
    shortfall), PayAsBidRole must still return every accepted and rejected order with
    both ``accepted_volume`` and ``accepted_price`` set. Previously a demand order
    left unserved after supply was exhausted got a bogus positive ``accepted_volume``
    with no ``accepted_price``, which crashed ``set_dispatch_plan`` downstream
    (``KeyError: 'accepted_price'``) on long runs.
    """
    config = MarketConfig(
        market_id="crm_like_pay_as_bid",
        market_products=[MarketProduct(timedelta(hours=1), 1, timedelta(hours=1))],
        additional_fields=["node"],
        opening_hours=rr.rrule(
            rr.HOURLY,
            dtstart=datetime(2005, 6, 1),
            until=datetime(2005, 6, 2),
            cache=True,
        ),
        opening_duration=timedelta(hours=1),
        volume_unit="MW",
        price_unit="€/MW",
        market_mechanism="pay_as_bid",
    )
    products = get_available_products(
        config.market_products, config.opening_hours.after(datetime(2005, 6, 1))
    )
    p = products[0]

    # mimic real bids: no accepted_* keys pre-set (unlike the test helper). Three
    # 600 MW demand blocks (1800 MW) but only 500 MW of supply offered.
    def order(uid, volume, price):
        return {
            "start_time": p[0],
            "end_time": p[1],
            "only_hours": p[2],
            "agent_addr": uid,
            "bid_id": f"{uid}_bid",
            "volume": volume,
            "price": price,
            "node": "node0",
        }

    orderbook = [
        order("dem1", -600, 3000),
        order("dem2", -600, 3000),
        order("dem3", -600, 3000),
        order("gen1", 500, 50),
    ]

    role = PayAsBidRole(config)
    accepted, rejected, meta, flows = role.clear(orderbook, products)

    # every returned order carries the fields set_dispatch_plan reads
    for o in accepted + rejected:
        assert "accepted_volume" in o
        assert o.get("accepted_price") is not None

    # no phantom demand: accepted demand matches the 500 MW that could be served
    acc_sup = sum(o["accepted_volume"] for o in accepted if o["volume"] > 0)
    acc_dem = sum(o["accepted_volume"] for o in accepted if o["volume"] < 0)
    assert acc_sup == 500
    assert acc_dem == -500


async def test_simple_market_mechanism():
    for name, role in clearing_mechanisms.items():
        skip = False
        for skip_name in ["complex", "nodal", "redispatch", "contract"]:
            if skip_name in name:
                skip = True
        if skip:
            continue

        print(name)
        market_config = copy.copy(simple_dayahead_auction_config)
        market_config.market_mechanism = name
        next_opening = market_config.opening_hours.after(datetime(2005, 6, 1))
        products = get_available_products(market_config.market_products, next_opening)
        assert len(products) == 1
        order = {
            "start_time": products[0][0],
            "end_time": products[0][1],
            "only_hours": products[0][2],
        }

        orderbook = create_orderbook(order, node_ids=[0, 1, 2])
        mr = role(simple_dayahead_auction_config)
        accepted, rejected, meta, flows = mr.clear(orderbook, products)
        assert meta[0]["supply_volume"] > 0
        assert meta[0]["price"] > 0
        # import pandas as pd
        # print(pd.DataFrame(mr.all_orders))
        # print(pd.DataFrame(clearing_result))
        # print(meta)

    # return mr.all_orders, meta


def test_market_pay_as_clear():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -400, price = 3000
        - dem2: volume = -100, price = 3000
        - gen1: volume = 300, price = 100
        - gen2: volume = 200, price = 50
    """
    orderbook = extend_orderbook(products, -400, 3000)
    orderbook = extend_orderbook(products, -100, 3000, orderbook)
    orderbook = extend_orderbook(products, 300, 100, orderbook)
    orderbook = extend_orderbook(products, 200, 50, orderbook)

    mr = PayAsClearRole(simple_dayahead_auction_config)
    accepted, rejected, meta, flows = mr.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 4
    assert len(rejected) == 0
    assert meta[0]["supply_volume"] == 500
    assert meta[0]["demand_volume"] == 500
    assert meta[0]["price"] == 100
    for bid in accepted:
        assert bid["volume"] == bid["accepted_volume"]


def test_market_pay_as_clears_single_demand_is_price_setting():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -700, price = 3000
        - gen1: volume = 300, price = 100
        - gen2: volume = 200, price = 50
    Supply cannot serve demand and therefore the last accepted demand order sets the price.
    The accepted volume of the last accepted demand order is reduced to match the supply volume.
    """
    orderbook = extend_orderbook(products, -700, 3000)
    orderbook = extend_orderbook(products, 300, 100, orderbook)
    orderbook = extend_orderbook(products, 200, 50, orderbook)

    mr = PayAsClearRole(simple_dayahead_auction_config)
    accepted, rejected, meta, flows = mr.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 3
    assert len(rejected) == 0
    assert meta[0]["supply_volume"] == 500
    assert meta[0]["demand_volume"] == 500
    assert meta[0]["price"] == 3000
    assert accepted[0]["volume"] == -700
    assert accepted[0]["accepted_volume"] == -500


def test_market_pay_as_clears_single_demand_more_generation():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -400, price = 3000
        - gen1: volume = 300, price = 100
        - gen2: volume = 200, price = 50
        - gen3: volume = 230, price = 60
    """
    orderbook = extend_orderbook(products, -400, 3000)
    orderbook = extend_orderbook(products, 300, 100, orderbook)
    orderbook = extend_orderbook(products, 200, 50, orderbook)
    orderbook = extend_orderbook(products, 230, 60, orderbook)

    mr = PayAsClearRole(simple_dayahead_auction_config)
    accepted, rejected, meta, flows = mr.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 3
    assert len(rejected) == 1
    assert meta[0]["supply_volume"] == 400
    assert meta[0]["demand_volume"] == 400
    assert meta[0]["price"] == 60
    assert accepted[0]["volume"] == -400
    assert accepted[0]["accepted_volume"] == -400


def test_market_pay_as_bid_supply_scarcity():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -400, price = 3000
        - gen1: volume = 100, price = 100
        - gen2: volume = 200, price = 50
    """
    orderbook = extend_orderbook(products, -400, 3000)
    orderbook = extend_orderbook(products, 100, 100, orderbook)
    orderbook = extend_orderbook(products, 200, 50, orderbook)

    pay_as_bid_auction_config = copy.copy(simple_dayahead_auction_config)
    pay_as_bid_auction_config.market_mechanism = "pay_as_bid"
    mr = PayAsBidRole(pay_as_bid_auction_config)
    accepted, rejected, meta, flows = mr.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 3
    assert len(rejected) == 0
    assert meta[0]["supply_volume"] == 300
    assert meta[0]["demand_volume"] == 300
    assert accepted[0]["volume"] == -400
    assert accepted[0]["accepted_volume"] == -300
    assert accepted[0]["price"] == 3000
    assert accepted[1]["volume"] == 200
    assert accepted[1]["accepted_volume"] == 200
    assert accepted[1]["price"] == 50
    assert accepted[2]["volume"] == 100
    assert accepted[2]["accepted_volume"] == 100
    assert accepted[2]["price"] == 100
    # demand pays the prices of the supply it is matched with
    assert accepted[0]["accepted_price"] == pytest.approx((200 * 50 + 100 * 100) / 300)
    assert accepted[1]["accepted_price"] == 50
    assert accepted[2]["accepted_price"] == 100


def test_market_pay_as_bid_demand_price():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -150, price = 3000
        - dem2: volume = -50, price = 70
        - gen1: volume = 100, price = 10
        - gen2: volume = 100, price = 50
        - gen3: volume = 100, price = 80
    gen1 serves the first 100MW of dem1, gen2 serves the remaining 50MW of dem1 and dem2.
    gen3 is too expensive for dem2 and rejected.
    Supply receives its own price: gen1 10€, gen2 50€.
    Demand pays the prices of the supply it is matched with:
    dem1 (100 * 10€ + 50 * 50€) / 150, dem2 50€.
    """
    orderbook = extend_orderbook(products, -150, 3000)
    orderbook = extend_orderbook(products, -50, 70, orderbook)
    orderbook = extend_orderbook(products, 100, 10, orderbook)
    orderbook = extend_orderbook(products, 100, 50, orderbook)
    orderbook = extend_orderbook(products, 100, 80, orderbook)

    pay_as_bid_auction_config = copy.copy(simple_dayahead_auction_config)
    pay_as_bid_auction_config.market_mechanism = "pay_as_bid"
    mr = PayAsBidRole(pay_as_bid_auction_config)
    accepted, rejected, meta, flows = mr.clear(orderbook, products)

    prices = {order["price"]: order["accepted_price"] for order in accepted}
    volumes = {order["price"]: order["accepted_volume"] for order in accepted}
    assert prices == pytest.approx(
        {3000: (100 * 10 + 50 * 50) / 150, 70: 50, 10: 10, 50: 50}
    )
    assert volumes == {3000: -150, 70: -50, 10: 100, 50: 100}
    assert [order["price"] for order in rejected] == [80]
    assert meta[0]["price"] == (100 * 10 + 100 * 50) / 200
    # demand pays exactly what supply receives
    paid = sum(o["accepted_price"] * o["accepted_volume"] for o in accepted)
    assert paid == pytest.approx(0)


def test_clear_merit_order_demand_cost():
    """The kernel sums up the cost of the supply each demand bid is matched with."""
    _, _, accepted_demand, demand_cost = clear_merit_order(
        supply_price=[20, 10],
        supply_volume=[50, 50],
        demand_price=[50, 100],
        demand_volume=[40, 60],
    )
    # dem2 (100€) is matched first: 50MW@10€ + 10MW@20€, dem1 gets the other 40MW@20€
    assert accepted_demand.tolist() == [40, 60]
    assert demand_cost.tolist() == [800, 700]


def test_clear_merit_order_on_arrays():
    """
    clear_merit_order is used directly by the price forecasts: the accepted volumes are returned
    in input order, price ties keep the input order without rng and volume 0 is ignored.
    """
    price, accepted_supply, accepted_demand, _ = clear_merit_order(
        supply_price=[50, 10, 30, 30, 0],
        supply_volume=[100, 100, 100, 100, 0],
        demand_price=[1000],
        demand_volume=[250],
    )
    assert price == 30
    assert accepted_supply.tolist() == [0, 100, 100, 50, 0]
    assert accepted_demand.tolist() == [250]

    # no trade: the price of the next MWh sets the price
    # no supply: the highest demand bid (scarcity)
    price, accepted_supply, accepted_demand, _ = clear_merit_order(
        [], [], [10, 3000], [100, 100]
    )
    assert price == 3000
    assert len(accepted_supply) == 0
    assert accepted_demand.tolist() == [0, 0]
    # supply too expensive: the cheapest supply bid
    price, accepted_supply, accepted_demand, _ = clear_merit_order(
        [400, 200], [100, 100], [100], [100]
    )
    assert price == 200
    assert accepted_supply.tolist() == [0, 0]
    assert accepted_demand.tolist() == [0]
    # no demand: the cheapest supply bid, bids with volume 0 are ignored
    price, _, _, _ = clear_merit_order([10, 20, 50], [0, 100, 100], [], [])
    assert price == 20
    # no bids at all
    price, _, _, _ = clear_merit_order([], [], [], [])
    assert price == 0


def test_clear_merit_order_random_ties_are_seedable():
    def clear(seed):
        _, accepted_supply, _, _ = clear_merit_order(
            supply_price=[10, 10, 10, 10],
            supply_volume=[100, 100, 100, 100],
            demand_price=[100],
            demand_volume=[150],
            rng=np.random.default_rng(seed),
        )
        return tuple(accepted_supply.tolist())

    assert clear(1) == clear(1)
    outcomes = {clear(seed) for seed in range(20)}
    assert len(outcomes) > 1
    assert all(sum(outcome) == 150 for outcome in outcomes)


@pytest.mark.parametrize("role", [PayAsClearRole, PayAsBidRole])
def test_orders_for_unwanted_products_are_rejected(role):
    """Orders for products which are not cleared must be returned as rejected, not dropped."""
    start = datetime(2005, 6, 1)
    wanted = (start, start + timedelta(hours=1), None)
    unwanted = (start + timedelta(hours=1), start + timedelta(hours=2), None)

    def order(product, price, volume):
        return {
            "start_time": product[0],
            "end_time": product[1],
            "only_hours": product[2],
            "price": price,
            "volume": volume,
        }

    unwanted_order = order(unwanted, 10, 100)
    orderbook = [order(wanted, 10, 100), order(wanted, 50, -100), unwanted_order]

    accepted, rejected, meta, _ = role(simple_dayahead_auction_config).clear(
        orderbook, [wanted]
    )

    assert len(accepted) == 2
    assert rejected == [unwanted_order]
    assert len(meta) == 1
