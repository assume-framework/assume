# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import copy
from datetime import datetime, timedelta

from dateutil import rrule as rr

from assume.common.market_objects import MarketConfig, MarketProduct
from assume.common.utils import get_available_products
from assume.markets.clearing_algorithms import (
    ComplexClearingRole,
    PayAsBidRole,
    PayAsClearRole,
)

from .utils import extend_orderbook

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

complex_dayahead_auction_config = MarketConfig(
    market_id="complex_dayahead_auction",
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
    market_mechanism="complex_clearing",
)

pay_as_bid_dayahead_auction_config = copy.copy(simple_dayahead_auction_config)
pay_as_bid_dayahead_auction_config.market_mechanism = "pay_as_bid"


def test_supply_and_demand_curves_horizontal_overlap():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -60, price = 20
        - dem2: volume = -60, price = 10
        - dem3: volume = -60, price = 0
        - gen1: volume = 100, price = 0
        - gen2: volume = 100, price = 10
    The dem2 bid and gen2 bid overlap horizontally at 10€ between 100MW and 120MW.
    SimpleClearing should clear at 10€ with 120MW.
    ComplexClearing should clear at 10€ with 100MW (no volume maximization postprocessing step).
    """
    orderbook = extend_orderbook(products, -60, 20)
    orderbook = extend_orderbook(products, -60, 10, orderbook)
    orderbook = extend_orderbook(products, -60, 0, orderbook)
    orderbook = extend_orderbook(products, 100, 0, orderbook)
    orderbook = extend_orderbook(products, 100, 10, orderbook)

    orderbook_copy = copy.deepcopy(orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    mr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)
    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 4
    assert len(rejected) == 1
    assert meta[0]["supply_volume"] == 120
    assert meta[0]["demand_volume"] == 120
    assert meta[0]["price"] == 10
    assert accepted[0]["volume"] == -60
    assert accepted[1]["volume"] == -60
    assert accepted[0]["accepted_volume"] == -60
    assert accepted[1]["accepted_volume"] == -60

    accepted, rejected, meta, flows = mr_complex_pac.clear(orderbook_copy, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 3
    assert len(rejected) == 2
    assert meta[0]["supply_volume"] == 100
    assert meta[0]["demand_volume"] == 100
    assert meta[0]["price"] == 10
    assert accepted[0]["volume"] == -60
    assert accepted[1]["volume"] == -60
    assert accepted[0]["accepted_volume"] == -60
    assert accepted[1]["accepted_volume"] == -40


def test_supply_and_demand_curves_full_horizontal_overlap():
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
        - dem2: volume = -300, price = 200
        - dem3: volume = -200, price = 100
        - gen1: volume = 700, price = 100
        - gen2: volume = 300, price = 200
    The dem2 bid and gen2 bid fully overlap horizontally at 200€, and the next orders should not be accepted.
    SimpleClearing should clear at 200€ with 1000MW.
    ComplexClearing should clear at 200€ with 700MW (no volume maximization postprocessing step).
    """
    orderbook = extend_orderbook(products, -700, 3000)
    orderbook = extend_orderbook(products, -300, 200, orderbook)
    orderbook = extend_orderbook(products, -200, 100, orderbook)
    orderbook = extend_orderbook(products, 700, 100, orderbook)
    orderbook = extend_orderbook(products, 300, 200, orderbook)

    orderbook_copy = copy.deepcopy(orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    mr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)
    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 4
    assert len(rejected) == 1
    assert meta[0]["supply_volume"] == 1000
    assert meta[0]["demand_volume"] == 1000
    assert meta[0]["price"] == 200
    assert accepted[0]["volume"] == -700
    assert accepted[1]["volume"] == -300
    assert accepted[0]["accepted_volume"] == -700
    assert accepted[1]["accepted_volume"] == -300

    accepted, rejected, meta, flows = mr_complex_pac.clear(orderbook_copy, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 2
    assert len(rejected) == 3
    assert meta[0]["supply_volume"] == 700
    assert meta[0]["demand_volume"] == 700
    assert meta[0]["price"] == 200


def test_supply_and_demand_curves_vertical_overlap():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -100, price = 20
        - dem2: volume = -100, price = 10
        - gen1: volume = 100, price = 8
        - gen2: volume = 100, price = 12
    Supply and demand curves intersect at volume 100MW from 10€ to 12€.
    SimpleClearing should clear at 10€ with 100MW, as dem2 would pay more than gen1,
    so a price of 8€ would paradoxically reject dem2.
    ComplexClearing should clear at 10€ with 100MW too.
    (Any price between 10€ and 12€ is correct in reality.)
    """
    orderbook = extend_orderbook(products, -100, 20)
    orderbook = extend_orderbook(products, -100, 10, orderbook)
    orderbook = extend_orderbook(products, 100, 8, orderbook)
    orderbook = extend_orderbook(products, 100, 12, orderbook)

    orderbook_copy = copy.deepcopy(orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    mr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)

    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 2
    assert len(rejected) == 2
    assert meta[0]["supply_volume"] == 100
    assert meta[0]["demand_volume"] == 100
    assert meta[0]["price"] == 10  # next demand bid sets price
    assert accepted[0]["volume"] == -100
    assert accepted[0]["accepted_volume"] == -100

    accepted, rejected, meta, flows = mr_complex_pac.clear(orderbook_copy, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 2
    assert len(rejected) == 2
    assert meta[0]["supply_volume"] == 100
    assert meta[0]["demand_volume"] == 100
    assert meta[0]["price"] == 10  # next demand bid sets price
    assert accepted[0]["volume"] == -100
    assert accepted[0]["accepted_volume"] == -100


def test_supply_and_demand_curves_partially_accepted_demand_with_supply_left():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -100, price = 50
        - gen1: volume = 60, price = 10
        - gen2: volume = 100, price = 80
    dem1 is partially accepted with 60MW, gen2 is too expensive.
    SimpleClearing should clear at 50€ with 60MW, as dem1 would pay more than gen1,
    so a price of 10€ would paradoxically reject the rest of dem1.
    ComplexClearing should clear at 50€ with 60MW too.
    """
    orderbook = extend_orderbook(products, -100, 50)
    orderbook = extend_orderbook(products, 60, 10, orderbook)
    orderbook = extend_orderbook(products, 100, 80, orderbook)

    orderbook_copy = copy.deepcopy(orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    mr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)

    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)
    assert len(accepted) == 2
    assert len(rejected) == 1
    assert meta[0]["supply_volume"] == 60
    assert meta[0]["demand_volume"] == 60
    assert meta[0]["price"] == 50  # partially accepted demand bid sets price
    assert accepted[0]["volume"] == -100
    assert accepted[0]["accepted_volume"] == -60

    accepted, rejected, meta, flows = mr_complex_pac.clear(orderbook_copy, products)
    assert len(accepted) == 2
    assert len(rejected) == 1
    assert meta[0]["supply_volume"] == 60
    assert meta[0]["demand_volume"] == 60
    assert meta[0]["price"] == 50
    assert accepted[0]["volume"] == -100
    assert accepted[0]["accepted_volume"] == -60


def test_supply_and_demand_curves_full_vertical_overlap():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -700, price = 300
        - dem2: volume = -100, price = 20
        - dem3: volume = -200, price = 10
        - gen1: volume = 800, price = 10
        - gen2: volume = 200, price = 20
    Supply and demand curves fully overlap at volume 800MW from 10€ to 20€.
    SimpleClearing should clear at 10€ with 800MW, ComplexClearing should clear at 10€ with 800MW too.
    (but any price between 10€ and 20€ is correct in reality).
    """
    orderbook = extend_orderbook(products, -700, 300)
    orderbook = extend_orderbook(products, -100, 20, orderbook)
    orderbook = extend_orderbook(products, -200, 10, orderbook)
    orderbook = extend_orderbook(products, 800, 10, orderbook)
    orderbook = extend_orderbook(products, 200, 20, orderbook)

    orderbook_copy = copy.deepcopy(orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    mr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)

    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 3
    assert len(rejected) == 2
    assert meta[0]["supply_volume"] == 800
    assert meta[0]["demand_volume"] == 800
    assert meta[0]["price"] == 10
    assert accepted[0]["volume"] == -700
    assert accepted[0]["accepted_volume"] == -700
    assert accepted[1]["volume"] == -100
    assert accepted[1]["accepted_volume"] == -100

    accepted, rejected, meta, flows = mr_complex_pac.clear(orderbook_copy, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 3
    assert len(rejected) == 2
    assert meta[0]["supply_volume"] == 800
    assert meta[0]["demand_volume"] == 800
    assert meta[0]["price"] == 10
    assert accepted[0]["volume"] == -700
    assert accepted[0]["accepted_volume"] == -700
    assert accepted[1]["volume"] == -100
    assert accepted[1]["accepted_volume"] == -100


def test_supply_and_demand_curves_no_overlap_demand_scarcity():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -75, price = 20
        - dem2: volume = -75, price = 15
        - gen1: volume = 60, price = 0
        - gen2: volume = 60, price = 5
        - gen3: volume = 60, price = 10
    Supply and demand curves do not overlap and supply is abundant.
    SimpleClearing should clear at 10€ (supply side) with 150MW,
    ComplexClearing should clear at 10€ (supply side) with 150MW too.
    """
    orderbook = extend_orderbook(products, -75, 20)
    orderbook = extend_orderbook(products, -75, 15, orderbook)
    orderbook = extend_orderbook(products, 60, 0, orderbook)
    orderbook = extend_orderbook(products, 60, 5, orderbook)
    orderbook = extend_orderbook(products, 60, 10, orderbook)

    orderbook_copy = copy.deepcopy(orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    mr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)

    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 5
    assert len(rejected) == 0
    assert meta[0]["supply_volume"] == 150
    assert meta[0]["demand_volume"] == 150
    assert meta[0]["price"] == 10

    accepted, rejected, meta, flows = mr_complex_pac.clear(orderbook_copy, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 5
    assert len(rejected) == 0
    assert meta[0]["supply_volume"] == 150
    assert meta[0]["demand_volume"] == 150
    assert meta[0]["price"] == 10


def test_supply_and_demand_curves_no_overlap_supply_scarcity():
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -60, price = 20
        - dem2: volume = -60, price = 15
        - dem3: volume = -60, price = 10
        - gen1: volume = 75, price = 0
        - gen2: volume = 75, price = 5
    Supply and demand curves do not overlap and supply is scarce.
    SimpleClearing should clear at 10€ (last accepted demand bid price) with 150MW, because this is a scarcity situation.
    ComplexClearing should clear at 10€ with 150MW too.
    """
    orderbook = extend_orderbook(products, -60, 20)
    orderbook = extend_orderbook(products, -60, 15, orderbook)
    orderbook = extend_orderbook(products, -60, 10, orderbook)
    orderbook = extend_orderbook(products, 75, 0, orderbook)
    orderbook = extend_orderbook(products, 75, 5, orderbook)

    orderbook_copy = copy.deepcopy(orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    mr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)

    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 5
    assert len(rejected) == 0
    assert meta[0]["supply_volume"] == 150
    assert meta[0]["demand_volume"] == 150
    assert meta[0]["price"] == 10

    accepted, rejected, meta, flows = mr_complex_pac.clear(orderbook_copy, products)
    assert meta[0]["demand_volume"] > 0
    assert meta[0]["price"] > 0
    assert len(accepted) == 5
    assert len(rejected) == 0
    assert meta[0]["supply_volume"] == 150
    assert meta[0]["demand_volume"] == 150
    assert meta[0]["price"] == 10


def test_supply_and_demand_no_overlap_and_volume_at_supply_and_demand_curve_step():
    """
    Special case of supply scarcity, where the step of the supply curve ends at 100 MW, and there is a step in the demand curve at 100 MW.
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -50, price = 30
        - dem2: volume = -50, price = 20
        - dem3: volume = -50, price = 10
        - gen1: volume = 100, price = 0
    Supply and demand curves do not overlap and supply is scarce.
    Both clearings clear at 10€, as dem3 is the first demand bid not served and would pay more than gen1.
    (Any price between 10€ and 20€ is correct in reality.)
    """
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    orderbook = extend_orderbook(products, -50, 30)
    orderbook = extend_orderbook(products, -50, 20, orderbook)
    orderbook = extend_orderbook(products, -50, 10, orderbook)
    orderbook = extend_orderbook(products, 100, 0, orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)

    assert len(accepted) == 3
    assert len(rejected) == 1
    assert meta[0]["supply_volume"] == 100
    assert meta[0]["demand_volume"] == 100
    assert meta[0]["price"] == 10  # next demand bid sets price

    cr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)
    accepted, rejected, meta, flows = cr_complex_pac.clear(orderbook, products)
    assert len(accepted) == 3
    assert len(rejected) == 1
    assert meta[0]["supply_volume"] == 100
    assert meta[0]["demand_volume"] == 100
    assert meta[0]["price"] == 10


def test_supply_and_demand_curves_no_trade_supply_too_expensive():
    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -100, price = 100
        - gen1: volume = 100, price = 200
    All supply is more expensive than the demand, so nothing is traded.
    SimpleClearing (pay as clear and pay as bid) reports 200€, the price of the next MWh,
    ComplexClearing reports 200€ too.
    (Any price between 100€ and 200€ is correct in reality, the solver returns 200€.)

    NOTE: Rejected orders receive the price of the next MWh in SimpleClearing, which learning
    strategies use for their opportunity cost (ComplexClearing sets the accepted_price of
    rejected orders to 0, PayAsBidRole receives it from the market results in the base market).
    Changing the price without trade changes the rewards and observations of learning
    strategies in setups where no trade happens, so this should only be changed deliberately.
    """
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    orderbook = extend_orderbook(products, -100, 100)
    orderbook = extend_orderbook(products, 100, 200, orderbook)

    orderbook_pab = copy.deepcopy(orderbook)
    orderbook_complex = copy.deepcopy(orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    mr_simple_pab = PayAsBidRole(pay_as_bid_dayahead_auction_config)
    mr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)

    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)
    assert len(accepted) == 0
    assert len(rejected) == 2
    assert meta[0]["demand_volume"] == 0
    assert meta[0]["price"] == 200  # cheapest supply bid sets price
    assert meta[0]["min_price"] == meta[0]["max_price"] == 200
    assert all(order["accepted_price"] == 200 for order in rejected)

    accepted, rejected, meta, flows = mr_simple_pab.clear(orderbook_pab, products)
    assert len(accepted) == 0
    assert len(rejected) == 2
    assert meta[0]["demand_volume"] == 0
    assert meta[0]["price"] == 200
    assert meta[0]["min_price"] == meta[0]["max_price"] == 200

    accepted, rejected, meta, flows = mr_complex_pac.clear(orderbook_complex, products)
    assert len(accepted) == 0
    assert len(rejected) == 2
    assert meta[0]["demand_volume"] == 0
    assert meta[0]["price"] == 200
    assert all(order["accepted_price"] == 0 for order in rejected)


def test_supply_and_demand_curves_no_trade_without_supply():
    """
    Create Orderbook with constant order volumes and prices:
        - dem1: volume = -100, price = 3000
    There is no supply at all, so nothing is traded.
    SimpleClearing (pay as clear and pay as bid) reports 3000€, the highest willingness to pay
    (scarcity), ComplexClearing reports 3000€ too.
    See the NOTE of test_supply_and_demand_curves_no_trade_supply_too_expensive.
    """
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    orderbook = extend_orderbook(products, -100, 3000)

    orderbook_pab = copy.deepcopy(orderbook)
    orderbook_complex = copy.deepcopy(orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    mr_simple_pab = PayAsBidRole(pay_as_bid_dayahead_auction_config)
    mr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)

    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)
    assert len(accepted) == 0
    assert len(rejected) == 1
    assert meta[0]["demand_volume"] == 0
    assert meta[0]["price"] == 3000  # highest demand bid sets price
    assert meta[0]["min_price"] == meta[0]["max_price"] == 3000
    assert all(order["accepted_price"] == 3000 for order in rejected)

    accepted, rejected, meta, flows = mr_simple_pab.clear(orderbook_pab, products)
    assert len(accepted) == 0
    assert len(rejected) == 1
    assert meta[0]["demand_volume"] == 0
    assert meta[0]["price"] == 3000
    assert meta[0]["min_price"] == meta[0]["max_price"] == 3000

    accepted, rejected, meta, flows = mr_complex_pac.clear(orderbook_complex, products)
    assert len(accepted) == 0
    assert len(rejected) == 1
    assert meta[0]["demand_volume"] == 0
    assert meta[0]["price"] == 3000
    assert all(order["accepted_price"] == 0 for order in rejected)


def test_supply_and_demand_curves_no_trade_without_demand():
    """
    Create Orderbook with constant order volumes and prices:
        - gen1: volume = 100, price = 20
        - gen2: volume = 100, price = 50
    There is no demand at all, so nothing is traded.
    SimpleClearing (pay as clear and pay as bid) reports 20€, the price of the next MWh,
    ComplexClearing reports 20€ too.
    See the NOTE of test_supply_and_demand_curves_no_trade_supply_too_expensive.
    """
    next_opening = simple_dayahead_auction_config.opening_hours.after(
        datetime(2005, 6, 1)
    )
    products = get_available_products(
        simple_dayahead_auction_config.market_products, next_opening
    )
    assert len(products) == 1

    orderbook = extend_orderbook(products, 100, 20)
    orderbook = extend_orderbook(products, 100, 50, orderbook)

    orderbook_pab = copy.deepcopy(orderbook)
    orderbook_complex = copy.deepcopy(orderbook)

    mr_simple_pac = PayAsClearRole(simple_dayahead_auction_config)
    mr_simple_pab = PayAsBidRole(pay_as_bid_dayahead_auction_config)
    mr_complex_pac = ComplexClearingRole(complex_dayahead_auction_config)

    accepted, rejected, meta, flows = mr_simple_pac.clear(orderbook, products)
    assert len(accepted) == 0
    assert len(rejected) == 2
    assert meta[0]["supply_volume"] == 0
    assert meta[0]["price"] == 20  # cheapest supply bid sets price
    assert meta[0]["min_price"] == meta[0]["max_price"] == 20
    assert all(order["accepted_price"] == 20 for order in rejected)

    accepted, rejected, meta, flows = mr_simple_pab.clear(orderbook_pab, products)
    assert len(accepted) == 0
    assert len(rejected) == 2
    assert meta[0]["supply_volume"] == 0
    assert meta[0]["price"] == 20
    assert meta[0]["min_price"] == meta[0]["max_price"] == 20

    accepted, rejected, meta, flows = mr_complex_pac.clear(orderbook_complex, products)
    assert len(accepted) == 0
    assert len(rejected) == 2
    assert meta[0]["supply_volume"] == 0
    assert meta[0]["price"] == 20
    assert all(order["accepted_price"] == 0 for order in rejected)
