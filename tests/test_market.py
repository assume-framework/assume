# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from datetime import datetime

import pandas as pd
import pytest
from dateutil import rrule as rr
from dateutil.relativedelta import relativedelta as rd
from mango import RoleAgent, activate, create_tcp_container, sender_addr
from mango.util.clock import ExternalClock
from mango.util.termination_detection import tasks_complete_or_sleeping

from assume.common.market_objects import MarketConfig
from assume.common.utils import datetime2timestamp, round_to_tick
from assume.markets.base_market import MarketProduct, MarketRole
from assume.markets.clearing_algorithms.simple import PayAsBidRole, PayAsClearRole

start = datetime(2020, 1, 1)
end = datetime(2020, 12, 2)


def test_market_config_hash_consistent():
    """Hash of the same MarketConfig instance is stable across calls."""
    mc = MarketConfig(market_id="EOM")
    assert hash(mc) == hash(mc)


def test_market_config_hash_equal_instances():
    """Two MarketConfig instances with identical values hash the same."""
    mc1 = MarketConfig(market_id="EOM", minimum_bid_price=-100.0)
    mc2 = MarketConfig(market_id="EOM", minimum_bid_price=-100.0)
    assert hash(mc1) == hash(mc2)


def test_market_config_hash_different_instances():
    """MarketConfig instances with different values hash differently."""
    mc1 = MarketConfig(market_id="EOM")
    mc2 = MarketConfig(market_id="OTHER")
    assert hash(mc1) != hash(mc2)


@pytest.fixture
async def market_role() -> MarketRole:
    market_id = "Test"
    marketconfig = MarketConfig(
        market_id=market_id,
        opening_hours=rr.rrule(rr.HOURLY, dtstart=start, until=end),
        opening_duration=rd(hours=1),
        market_mechanism="pay_as_clear",
        market_products=[MarketProduct(rd(hours=1), 1, rd(hours=1))],
    )
    clock = ExternalClock(0)
    container = create_tcp_container(addr=("0.0.0.0", 9098), clock=clock)
    market_agent = RoleAgent()
    market_role = MarketRole(marketconfig=marketconfig)
    market_agent.add_role(market_role)
    container.register(market_agent)

    async with activate(container):
        yield market_role

        end_ts = datetime2timestamp(end)
        clock.set_time(end_ts)
        await tasks_complete_or_sleeping(container)


async def test_market_init(market_role: MarketRole):
    meta = {
        "sender_addr": market_role.context.addr,
        "sender_id": market_role.context.aid,
    }
    end = start + rd(hours=1)
    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "volume": 120,
            "price": 120,
            "agent_addr": "gen1",
            "only_hours": None,
        }
    ]
    market_role.open_auctions |= {(start, end, None)}
    market_role.handle_orderbook(content={"orderbook": orderbook}, meta=meta)
    assert len(market_role.all_orders) == 1


@pytest.mark.parametrize(
    "value, tick, towards_zero, expected",
    [
        (0.3, 0.1, True, 0.3),  # 0.3 / 0.1 is slightly below 3
        (100.06, 0.1, True, 100.0),
        (0.09, 0.1, True, 0.0),
        (120.126, 0.01, False, 120.13),
        (-0.004, 0.01, False, 0.0),
    ],
)
def test_round_to_tick(value, tick, towards_zero, expected):
    assert round_to_tick(value, tick, towards_zero) == expected


def _order(volume, price, bid_id="bid", end_time=None, **kwargs):
    return {
        "start_time": start,
        "end_time": end_time or start + rd(hours=1),
        "volume": volume,
        "price": price,
        "bid_id": bid_id,
        "only_hours": None,
    } | kwargs


async def test_market_applies_ticks(market_role: MarketRole):
    """The market rounds bids in MW and €/MWh, bidders do not have to know the ticks."""
    meta = {
        "sender_addr": market_role.context.addr,
        "sender_id": market_role.context.aid,
    }
    market_role.marketconfig.volume_tick = 0.1
    market_role.marketconfig.price_tick = 0.01
    hours = [start, start + rd(hours=1)]
    market_role.open_auctions |= {(hour, hour + rd(hours=1), None) for hour in hours}
    orderbook = [
        _order(120.17, 50.126),
        _order(-120.17, 3000),
        _order(5000, float("inf")),
        _order(dict(zip(hours, [50.05, 0.04])), 20.001, end_time=start + rd(hours=2)),
    ]
    market_role.marketconfig.maximum_bid_volume = 1000
    market_role.marketconfig.maximum_bid_price = 3000
    market_role.handle_orderbook(content={"orderbook": orderbook}, meta=meta)
    assert [(o["volume"], o["price"]) for o in market_role.all_orders] == [
        (120.1, 50.13),
        (-120.1, 3000),
        (1000, 3000),
        ({hours[0]: 50.0, hours[1]: 0.0}, 20.0),
    ]


@pytest.mark.parametrize("mechanism", ["pay_as_clear", "nodal_clearing", "redispatch"])
async def test_market_orders_below_volume_tick(market_role: MarketRole, mechanism):
    """Bids below the volume_tick are not cleared, but the bidder gets a result."""
    meta = {
        "sender_addr": market_role.context.addr,
        "sender_id": market_role.context.aid,
    }
    config = market_role.marketconfig
    config.volume_tick = 0.1
    # the redispatch needs all units
    config.market_mechanism = mechanism
    product = (start, start + rd(hours=1), None)
    market_role.open_auctions |= {product}
    # a block bid for the second and third hour, together with a bid for these hours
    hours = [start + rd(hours=i) for i in range(1, 3)]
    block = {"start_time": hours[0], "end_time": start + rd(hours=3), "node": "node0"}
    orderbook = [
        _order(100, 20, "large", node="node0"),
        _order(dict.fromkeys(hours, 5), 20, "block") | block,
        _order(dict.fromkeys(hours, 0.05), 20, "small_block") | block,
        _order(0.08, 10, "small", node="node0"),
        _order(-0.0999, 90, "small_demand", node="node0"),
    ]
    market_role.handle_orderbook(content={"orderbook": orderbook}, meta=meta)

    cleared = []

    def clear(orders, products):
        cleared.extend(order["bid_id"] for order in orders)
        prices = zip([start, *hours], [42, 43, 44])
        meta = [{"price": price, "product_start": hour} for hour, price in prices]
        return [], list(orders), meta, None

    market_role.clear = clear
    results = []

    async def store_order_book(orderbook):
        results.extend(orderbook)

    market_role.store_order_book = store_order_book
    await market_role.clear_market([product])

    small = {"small", "small_demand", "small_block"}
    assert set(cleared) == {"large", "block"} | (
        small if mechanism == "redispatch" else set()
    )
    results = {o["bid_id"]: o for o in results}
    assert results.keys() == {"large", "block"} | small
    for bid_id in ("small", "small_demand"):
        assert results[bid_id]["volume"] == results[bid_id]["accepted_volume"] == 0
        assert results[bid_id]["accepted_price"] == 42
    assert results["small_block"]["accepted_volume"] == dict.fromkeys(hours, 0)
    assert results["small_block"]["accepted_price"] == {hours[0]: 43, hours[1]: 44}


async def test_split_empty_orders(market_role: MarketRole):
    market_role.marketconfig.volume_tick = 0.1
    second_hour = {"start_time": start + rd(hours=1), "end_time": start + rd(hours=2)}
    cleared = [
        _order(100, 20, "large"),
        # the only bid of its product, which still needs a price
        _order(0, 20, "only_bid") | second_hour,
        _order(5, 20, "child", parent_bid_id="large"),
        _order(5, 20, "grandchild", parent_bid_id="child"),
    ]
    separated = [
        _order(0, 20, "empty"),
        _order(0, 20, None),
        # cannot be accepted without its parent
        _order(5, 20, "child_of_empty", parent_bid_id="empty"),
        _order(5, 20, "grandchild_of_empty", parent_bid_id="child_of_empty"),
    ]
    orders = [order for pair in zip(cleared, separated) for order in pair]
    assert market_role.split_empty_orders(orders) == (cleared, separated)


@pytest.mark.parametrize("role_class", [PayAsClearRole, PayAsBidRole])
def test_rounding_errors_do_not_set_the_price(role_class):
    """0.1 + 0.2 MW exactly serve 0.3 MW, the next bid must not set the price (#843)."""
    product = (start, start + rd(hours=1), None)
    config = MarketConfig(
        market_id="EOM",
        opening_hours=rr.rrule(rr.HOURLY, dtstart=start, until=end),
        opening_duration=rd(hours=1),
        market_products=[MarketProduct(rd(hours=1), 1, rd(hours=1))],
    )

    def clear(tick):
        config.volume_tick = tick
        orders = [
            _order(-0.8, 3000, "demand"),
            _order(0.1, 10, "a"),
            _order(0.7, 20, "b"),
            _order(100, 1000, "expensive"),
        ]
        for order in orders:
            order["agent_addr"] = "agent"
        accepted, _, meta, _ = role_class(config).clear(orders, [product])
        return {o["bid_id"]: o["accepted_volume"] for o in accepted}, meta[0][
            "max_price"
        ]

    if role_class is PayAsClearRole:
        # without a tick, a rounding error of the demand is left for the expensive bid
        assert clear(None)[1] == 1000
    assert clear(0.1) == ({"demand": -0.8, "a": 0.1, "b": 0.7}, 20)


async def test_market_max(market_role: MarketRole):
    meta = {
        "sender_addr": market_role.context.addr,
        "sender_id": market_role.context.aid,
    }
    market_role.marketconfig.maximum_bid_price = 1000
    market_role.marketconfig.minimum_bid_price = -500
    market_role.marketconfig.maximum_bid_volume = 9090
    market_role.open_auctions |= {(start, end, None)}

    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "volume": 9091,
            "price": 120,
            "agent_addr": "gen1",
            "only_hours": None,
        }
    ]
    market_role.handle_orderbook(content={"orderbook": orderbook}, meta=meta)
    # assert if the volume was reduced to the maximum
    assert market_role.all_orders[0]["volume"] == 9090

    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "volume": 9090,
            "price": 1001,
            "agent_addr": "gen1",
            "only_hours": None,
        }
    ]
    market_role.handle_orderbook(content={"orderbook": orderbook}, meta=meta)
    # assert if the price was reduced to the maximum
    assert market_role.all_orders[1]["price"] == 1000

    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "volume": 9090,
            "price": -550,
            "agent_addr": "gen1",
            "only_hours": None,
        }
    ]
    market_role.handle_orderbook(content={"orderbook": orderbook}, meta=meta)
    # assert if the price was increased to the minimum
    assert market_role.all_orders[2]["price"] == -500

    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "volume": 9090,
            "price": 1000,
            "agent_addr": "gen1",
            "only_hours": None,
        }
    ]
    market_role.handle_orderbook(content={"orderbook": orderbook}, meta=meta)
    assert len(market_role.all_orders) == 4
    assert market_role.all_orders[3]["price"] == 1000
    assert market_role.all_orders[3]["volume"] == 9090


async def test_market_for_BB(market_role: MarketRole):
    meta = {
        "sender_addr": market_role.context.addr,
        "sender_id": market_role.context.aid,
    }
    market_role.marketconfig.maximum_bid_price = 1000
    market_role.marketconfig.minimum_bid_price = -500
    market_role.marketconfig.maximum_bid_volume = 9090

    end = start + rd(hours=24)
    time_range = pd.date_range(start, end - pd.Timedelta("1h"), freq="1h")
    market_role.open_auctions |= {
        (time, time + rd(hours=1), None) for time in time_range
    }

    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "volume": {time: 50 for time in time_range},
            "price": {time: 1000 for time in time_range},
            "agent_addr": "gen1",
            "only_hours": None,
            "bid_type": "BB",
        }
    ]
    market_role.handle_orderbook(content={"orderbook": orderbook}, meta=meta)
    assert len(market_role.all_orders) == 1


async def test_market_registration(market_role: MarketRole):
    meta = {
        "sender_addr": "test_address",
        "sender_id": "test_aid",
    }

    assert market_role.registered_agents == {}
    info = [{"technology": "nuclear", "max_power": 2}]
    market_role.handle_registration(
        {"market_id": market_role.marketconfig.market_id, "information": info},
        meta=meta,
    )
    assert len(market_role.registered_agents.keys()) == 1
    assert market_role.registered_agents[sender_addr(meta)] == info


async def test_market_unmatched(market_role: MarketRole):
    meta = {
        "sender_addr": "test_address",
        "sender_id": "test_aid",
    }

    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "volume": 10,
            "price": 20,
            "agent_addr": "gen1",
            "only_hours": None,
        }
    ]
    market_role.open_auctions |= {(start, end, None)}
    market_role.handle_orderbook(content={"orderbook": orderbook}, meta=meta)

    content = {
        "order": {
            "start_time": start,
            "end_time": start + rd(hours=1),
            "only_hours": None,
        }
    }

    market_role.handle_get_unmatched(content, meta)


async def test_market_accepted(market_role: MarketRole):
    meta = {
        "sender_addr": "test_address",
        "sender_id": "test_aid",
    }

    orderbook = [
        {
            "start_time": start,
            "end_time": end,
            "volume": 10,
            "price": 20,
            "agent_addr": "gen1",
            "only_hours": None,
        },
        {
            "start_time": start,
            "end_time": end,
            "volume": -10,
            "price": 20,
            "agent_addr": "gen1",
            "only_hours": None,
        },
    ]
    market_role.open_auctions |= {(start, end, None)}
    market_role.handle_orderbook(content={"orderbook": orderbook}, meta=meta)

    content = {
        "order": {
            "start_time": start,
            "end_time": start + rd(hours=1),
            "only_hours": None,
        }
    }

    def accept_clear(all_orders, products):
        return all_orders, [], [{"price": 0, "product_start": products[0][0]}], None

    market_role.clear = accept_clear
    # todo add exception handler

    accepted, meta = await market_role.clear_market([(start, end, None)])
    assert accepted == orderbook
