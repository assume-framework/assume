# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import itertools
import logging
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import linopy
import numpy as np
import pandas as pd
import pytest
import yaml
from dateutil.rrule import DAILY, rrule

from assume import World
from assume.common.market_objects import MarketConfig, MarketProduct
from assume.markets.clearing_algorithms import ComplexClearingRole
from assume.markets.clearing_algorithms.market_coupling import algorithm, prices
from assume.markets.clearing_algorithms.market_coupling.algorithm import (
    MarketCoupling,
    Network,
)
from assume.scenario.loader_csv import (
    load_scenario_folder,
    read_exchange_limits,
)


def single(bid_id, volume, price, product=0, node="A"):
    return {
        "bid_id": bid_id,
        "bid_type": "SB",
        "start_time": product,
        "volume": volume,
        "price": price,
        "node": node,
    }


def block(bid_id, volumes, price, ratio=1, node="A", **kwargs):
    """Block order with a volume for each product, starting with the first one."""
    return {
        "bid_id": bid_id,
        "bid_type": "BB",
        "volume": dict(enumerate(volumes)) if isinstance(volumes, list) else volumes,
        "start_time": 0,
        "price": price,
        "min_acceptance_ratio": ratio,
        "node": node,
        **kwargs,
    }


def clear(orders, products=1, zones=("A",), network=None, hours=1.0, **kwargs):
    hours = np.full(products, hours)
    coupling = MarketCoupling(
        orders, list(range(products)), hours, list(zones), network, **kwargs
    )
    result = coupling.solve()
    ratio = {order["bid_id"]: r for order, r in zip(orders, result.ratio)}
    return result, ratio


def lines(ends, forward, reverse, products=1):
    start, end = np.array(ends).T
    return Network(
        start,
        end,
        np.repeat(np.array(forward, dtype=float)[:, None], products, axis=1),
        np.repeat(np.array(reverse, dtype=float)[:, None], products, axis=1),
    )


@pytest.mark.parametrize(
    "parent_price, child_price, ratio, accepted",
    [
        # surplus of the child: 30 MW * 30 €/MWh, loss of the parent 500 €
        (70, 30, 1, True),
        (70, 50, 1, False),  # 300 € are not enough
        # a child in the money is not accepted without its divisible parent
        (100, 30, 0, False),
    ],
)
def test_child_can_save_its_parent(parent_price, child_price, ratio, accepted):
    orders = [
        single("demand", -200, 3000),
        single("supply", 300, 60),
        block("parent", 50, parent_price, ratio),
        block("child", [30], child_price, parent_bid_id="parent"),
    ]
    result, shares = clear(orders)
    assert shares["parent"] == shares["child"] == accepted
    assert result.price[0, 0] == pytest.approx(60)


def test_divisible_blocks_limit_the_price_although_one_is_rejected_in_the_money():
    """
    In the first product, the indivisible block is needed and costs 110 €/MWh, so the price can
    not follow the rejected child at 100 €/MWh. This must not remove the upper limit of the
    prices: they would jump to the middle between the lowest offer and 3000 €/MWh.
    """
    orders = [
        single("demand 0", -100, 3000, 0),
        single("demand 1", -80, 3000, 1),
        block("parent", [60, 60], 50),
        block("child 0", {0: 30}, 100, 0, parent_bid_id="parent"),
        block("child 1", {1: 30}, 100, 0, parent_bid_id="parent"),
        block("indivisible", {0: 40}, 110),
    ]
    result, shares = clear(orders, products=2)
    assert shares["indivisible"] == 1
    assert shares["child 0"] == 0
    assert shares["child 1"] == pytest.approx(2 / 3)
    np.testing.assert_allclose(result.price[0], [110, 100], atol=0.1)


@pytest.mark.parametrize("split", [1, 5])
def test_relaxed_divisible_blocks_are_symmetric_and_invariant_to_splitting(split):
    """
    A symmetric conflict between a 2-hour indivisible block and rejected divisible children must
    give symmetric prices regardless of whether one child order is split into several pieces.
    """
    orders = [
        single("demand 0", -100, 3000, 0),
        single("demand 1", -100, 3000, 1),
        block("parent", [60, 60], 50),
        *[
            block(f"child 0_{i}", {0: 30 / split}, 100, 0, parent_bid_id="parent")
            for i in range(split)
        ],
        block("child 1", {1: 30}, 100, 0, parent_bid_id="parent"),
        block("indivisible", [40, 40], 110),
    ]
    result, shares = clear(orders, products=2)
    assert shares["indivisible"] == 1
    assert shares["child 1"] == 0
    np.testing.assert_allclose(result.price[0], [110, 110], atol=0.1)


def test_relaxed_divisible_blocks_respect_single_order_target():
    """
    When the minimum missed surplus can be placed in either product, the price closest to the
    single-order midpoint target is chosen.
    """
    orders = [
        single("demand 0", -100, 3000, 0),
        single("demand 1", -100, 3000, 1),
        single("supply 0 lo", 10, 50, 0),
        single("supply 0 hi", 50, 150, 0),
        block("parent", [50, 60], 50),
        block("child 0", {0: 30}, 100, 0, parent_bid_id="parent"),
        block("child 1", {1: 30}, 100, 0, parent_bid_id="parent"),
        block("indivisible", [40, 40], 110),
    ]
    result, _ = clear(orders, products=2)
    np.testing.assert_allclose(result.price[0], [100, 120], atol=0.1)


def test_relaxed_divisible_blocks_do_not_leak_tolerance_to_other_products():
    """
    Slack from a large conflicting divisible child must not leak into a tiny non-conflicting
    divisible child in another product.
    """
    orders = [
        single("demand 0", -1061, 3000, 0),
        single("demand 1", -60.05, 3000, 1),
        block("parent", [60, 60], 50),
        block("child 0", {0: 1000}, 100, 0, parent_bid_id="parent"),
        block("child 1", {1: 0.1}, 100, 0, parent_bid_id="parent"),
        block("indivisible", {0: 1001}, 110),
    ]
    result, shares = clear(orders, products=2)
    assert shares["indivisible"] == 1
    assert shares["child 0"] == 0
    assert shares["child 1"] == pytest.approx(0.5)
    np.testing.assert_allclose(result.price[0], [110, 100], atol=0.1)


def test_child_forces_its_divisible_parent_to_a_loss(monkeypatch):
    """
    Large auctions can reject a divisible parent if its child has a minimum acceptance ratio.

    50 MW of the parent are needed, but the child forces 60 MW. The price then falls to 10 €/MWh,
    and the family loses 600 €. The other family is only valid as a whole and has to stay.
    """
    monkeypatch.setattr(algorithm, "SMALL_AUCTION", 0)
    orders = [
        single("supply 0", 100, 10),
        single("expensive 0", 200, 100),
        single("demand 0", -150, 3000),
        single("supply 1", 2000, 50, product=1),
        single("demand 1", -1000, 3000, product=1),
        block("parent", [60], 30, 0),
        block("child", [0, 60], 40, parent_bid_id="parent"),
        block("other parent", [0, 100], 60),
        block("other child", [0, 100], 10, parent_bid_id="other parent"),
    ]
    result, shares = clear(orders, products=2, max_rounds=1)
    assert shares["parent"] == pytest.approx(50 / 60)
    assert shares["child"] == 0
    assert shares["other parent"] == shares["other child"] == 1
    assert result.price[0] == pytest.approx([30, 50])


@pytest.mark.parametrize(
    "price, parent_price, child, grandchild, accepted",
    [
        # The parent loses 500 €. Half of the child earns 50 MW * 20 €/MWh, which is enough.
        (60, 70, [0, 100], None, [1, 0.5, 0.5]),
        # Demand and supply of parent and child cancel out, but they lose 2,000 € at any price.
        # The grandchild only earns 500 €.
        (70, 20, [50], [0, 100], [0, 0, 1]),
    ],
)
def test_surplus_of_a_family(price, parent_price, child, grandchild, accepted):
    """
    The last member of the family shares a group with another block. Only one half of it is worth
    100 €/MWh, the other one just 10 €/MWh.
    """
    half = {"ratio": 0.5, "exclusive_group_id": "group"}
    orders = [
        single("demand 0", -300, 3000),
        single("supply 0", 500, price),
        single("demand 1", -300, 3000, 1),
        single("cheap 1", 251, 10, 1),
        single("expensive 1", 200, 100, 1),
    ]
    if grandchild:
        orders += [
            block("parent", [-50], parent_price),
            block("child", child, 60, parent_bid_id="parent"),
            block("grandchild", grandchild, 0, parent_bid_id="child", **half),
            block("other", [100], 50, **half),
        ]
    else:
        orders += [
            block("parent", [50], parent_price),
            block("child", child, -10, parent_bid_id="parent", **half),
            block("other", [100], 35, **half),
        ]
    result, ratio = clear(orders, products=2, gap=0)
    names = ("parent", "child", "other")
    assert [ratio[name] for name in names] == pytest.approx(accepted)
    assert result.has_valid_prices


def test_block_at_the_money_makes_another_one_valid():
    """
    Block A alone would need 20 €/MWh, but gets (29.99 + 10) / 2. The demand of block B lifts the
    first price to 30.01 €/MWh. It loses less than the tolerance of the prices.
    """
    orders = [
        single("small", 0.1, 29.99),
        single("supply", 200, 30.01),
        single("demand", -100, 200),
        single("supply 1", 100, 10, 1),
        single("expensive 1", 200, 100, 1),
        single("demand 1", -150, 200, 1),
        block("A", [100, 100], 20),
        block("B", [-10], 30.0091),
    ]
    result, ratio = clear(orders, products=2, hours=0.25, gap=0)
    assert (ratio["A"], ratio["B"]) == (1, 1)
    assert result.bound >= result.welfare


def test_rejected_family_is_not_in_the_money():
    """
    The child would earn 50 MW * 10 €/MWh, so the price has to be 10 €/MWh below the one of the
    parent. Otherwise the family would be accepted. Without it, the middle would be 72.5 €/MWh.
    """
    orders = [
        single("demand", -100, 3000),
        single("supply", 100, 55),
        single("next", 100, 90),
        single("demand 1", -100, 3000, 1),
        single("supply 1", 200, 40, 1),
        block("parent", [50], 70, ratio=0),
        block("child", [0, 50], 30, ratio=0, parent_bid_id="parent"),
    ]
    result, _ = clear(orders, products=2)
    assert result.price[0] == pytest.approx([60, 40], abs=2e-3)


def test_exclusive_group_accepts_the_better_block():
    orders = [
        single("demand", -200, 3000),
        single("supply", 300, 60),
        block("first", 50, 40, 0, exclusive_group_id="group"),
        block("second", 50, 30, 0, exclusive_group_id="group"),
    ]
    _, ratio = clear(orders)
    assert (ratio["first"], ratio["second"]) == pytest.approx((0, 1))


def test_length_of_products():
    """Prices do not depend on the length of the products, the surplus does."""
    orders = [
        single("demand", -100, 200),
        single("supply", 300, 60),
        block("block", [40], 50),
    ]
    result, _ = clear(orders, hours=0.25)
    assert result.price[0, 0] == pytest.approx(60)
    assert result.welfare == pytest.approx((60 * 140 + 40 * 150) / 4)


def test_price_is_the_middle_of_the_range():
    """The range ends at the next orders or at the limits of the market (-500 and 3,000)."""
    orders = [
        # range from 50 to 80
        single("demand", -100, 3000),
        single("low", 100, 50),
        single("high", 100, 80),
        # no trade, range from 40 to 80
        single("too low", -100, 40, product=1),
        single("too high", 100, 80, product=1),
        # Blocks do not change the range from -500 to 3000. The block needs at least 56.
        single("demand 2", -100, 3000, product=2),
        {**block("block", [], 56), "volume": {2: 100}},
        # no trade and only one side
        single("unused", 100, 30, product=3),
        single("no demand", 0, 3000, product=4),
        single("no supply", 0, 20, product=4),
    ]
    result, ratio = clear(orders, products=5)
    assert result.price[0] == pytest.approx([65, 60, 1250, 30, 0], abs=2e-3)
    assert ratio["no demand"] == ratio["no supply"] == 0


@pytest.mark.parametrize(
    "capacity, prices",
    [
        # Without congestion, the mean of the middle of both zones: 45 and 50
        (500, [47.5, 47.5, 47.5]),
        # C has the price of its neighbour
        (100, [45, 50, 50]),
    ],
)
def test_middle_of_several_zones(capacity, prices):
    """Zone C has only supply, so it has no influence on the prices."""
    orders = [
        single("A", 200, 10, node="A"),
        single("A next", 100, 80, node="A"),
        single("demand A", -100, 3000, node="A"),
        single("B next", 100, 60, node="B"),
        single("B", 100, 40, node="B"),
        single("demand B", -300, 3000, node="B"),
        single("C", 100, 20, node="C"),
    ]
    network = lines([(0, 1), (2, 1)], [capacity] * 2, [0, 0])
    result, _ = clear(orders, zones="ABC", network=network)
    assert result.price[:, 0] == pytest.approx(prices, abs=2e-3)


@pytest.mark.parametrize("seed", range(3))
def test_auction_without_blocks_needs_no_solver(monkeypatch, seed):
    """Supply and demand curves give the same result as the optimization."""
    rng = np.random.default_rng(seed)
    orders = [
        single(
            str(i),
            float(rng.choice([-1, 1]) * rng.integers(1, 6) * 10),
            float(rng.choice([-500, 10, 20, 30, 40, 50, 3000])),
            int(rng.integers(3)),
            str(rng.choice(["A", "B"])),
        )
        for i in range(40)
    ]
    fast, _ = clear(orders, products=4, zones="AB", hours=0.25)
    monkeypatch.setattr(MarketCoupling, "_merit_order", lambda self: None)
    slow, _ = clear(orders, products=4, zones="AB", hours=0.25)
    assert (fast.stats["lp"], slow.stats["lp"]) == (0, 1)
    assert fast.price == pytest.approx(slow.price, abs=1e-6)
    assert fast.ratio == pytest.approx(slow.ratio, abs=1e-6)
    assert fast.welfare == pytest.approx(slow.welfare)
    assert fast.bound == pytest.approx(fast.welfare)


def test_orders_close_to_the_price_do_not_replace_better_ones():
    """The rejected orders are 0.0015 €/MWh out of the money, which is not enough to trade."""
    orders = [
        single("supply", 100, 50),
        single("demand", -50, 100),
        single("other supply", 5000, 50.0015),
        single("other demand", -5000, 49.9985),
    ]
    network = lines([(0, 1)], [100], [100])
    result, ratio = clear(orders, zones="AB", network=network)
    assert list(ratio.values()) == pytest.approx([0.5, 1, 0, 0], abs=1e-4)
    assert result.welfare == pytest.approx(2500)


def test_local_matching_with_rounding_errors():
    """Ten orders of 0.1 MW are enough for a demand of 1 MW, although their sum is smaller."""
    orders = [single(f"supply {i}", 0.1, 10) for i in range(10)]
    orders.append(single("demand", -1, 3000))
    book = MarketCoupling(orders, [0], np.ones(1), ["A"]).book
    assert book.step_minimum == pytest.approx([0, 1])


def test_congested_lines_have_exact_prices():
    """
    Block B only makes block A valid if each of the five congested lines leads to a price which is
    slightly lower than at its start. The cut would wrongly exclude this selection.
    """
    orders = [
        single("supply 0", 999, 30, node=0),
        single("next 0", 100, 30.004, node=0),
        single("demand 0", -100, 200, node=0),
        single("demand 5", -1000, 30.001, node=5),
        single("supply 5", 10, 30.001, node=5),
        single("supply 1", 100, 10, 1, node=0),
        single("demand 1", -150, 200, 1, node=0),
        block("A", [100, 100], 20.0025, node=0),
        block("B", [1, 0], 30.0035, node=0),
    ]
    network = lines([(i, i + 1) for i in range(5)], [1000] * 5, [1000] * 5, 2)
    result, ratio = clear(orders, 2, zones=range(6), network=network, gap=0)
    assert (ratio["A"], ratio["B"]) == (0, 0)
    assert result.has_valid_prices
    assert (np.diff(result.price, axis=0) >= -1e-5).all()


@pytest.mark.parametrize("isolated", [False, True])
def test_price_without_a_zone_with_both_sides(isolated):
    """
    The limits of the market have no influence on the price between 20 and 100 €/MWh, also if
    a zone without connection has a price in the middle.
    """
    orders = [single("supply", 50, 20, node="B"), single("demand", -50, 100, node="C")]
    if isolated:
        orders += [single("supply A", 50, 20), single("demand A", -50, 100)]
    network = lines([(1, 2)], [50], [50])
    result, _ = clear(orders, zones="ABC", network=network, price_min=-3000)
    assert result.price[1:, 0] == pytest.approx([60, 60])


@pytest.mark.parametrize("with_children", [False, True])
def test_long_demand_blocks_do_not_curtail_demand(with_children):
    """
    The demand block would gain more in the other hours than the usual penalty for the curtailed
    demand in the first one. The children of a block have the same effect.
    """
    orders = [single("demand", -100, 3000), single("import", 100, -500, node="C")]
    products = 2 if with_children else 10
    orders += [single(f"supply {t}", 500, -500, t) for t in range(1, products)]
    if with_children:
        orders.append(block("block", [-50, 0], 0))
        for i in range(10):
            child = block(f"child {i}", [0, -50], 2500, parent_bid_id="block")
            orders.append(child)
    else:
        orders.append(block("block", [-50] * 10, 2500))
    network = lines([(1, 0)], [100], [100], products)
    _, ratio = clear(orders, products, zones="AC", network=network)
    assert (ratio["demand"], ratio["block"]) == (1, 0)


@pytest.mark.parametrize("ratio, small_auction", [(0, 0), (0.1, 100)])
def test_divisible_block_makes_no_loss(monkeypatch, ratio, small_auction):
    """
    With both blocks, the prices would be 3,000 and at most -500 €/MWh, and the demand block
    would pay 30,000 € for energy with a value of 8,000 €. Divisible blocks are rejected as well.
    """
    monkeypatch.setattr(algorithm, "SMALL_AUCTION", small_auction)
    orders = [
        single("demand 0", -200, 3000),
        single("demand 1", -40, 3000, product=1),
        block("supply", [100, 100], 50, ratio=0),
        block("demand", [-20, -60], 100, ratio=ratio),
    ]
    result, accepted = clear(orders, products=2)
    assert result.has_valid_prices
    assert accepted["demand"] == 0
    assert accepted["supply"] == pytest.approx(0.4)
    assert result.price.sum() >= 100 - 0.01


def test_equal_shares_behind_a_congestion():
    """Zone C can only be supplied with 10 MW, A and B share the remaining 80 MW."""
    orders = [single("supply", 90, 20)]
    orders += [single(f"demand {z}", -100, 3000, node=z) for z in "ABC"]
    network = lines([(0, 1), (1, 2)], forward=[500, 10], reverse=[500, 10])
    _, ratio = clear(orders, zones="ABC", network=network)
    assert [ratio[f"demand {z}"] for z in "ABC"] == pytest.approx([0.4, 0.4, 0.1])


def test_zone_with_enough_supply_is_not_curtailed():
    """Zone A only exports what remains after its own demand, although B is short."""
    orders = [single("supply", 150, 20)]
    orders += [single(f"demand {z}", -100, 3000, node=z) for z in "AB"]
    network = lines([(0, 1)], forward=[500], reverse=[500])
    result, ratio = clear(orders, zones="AB", network=network)
    assert (ratio["demand A"], ratio["demand B"]) == pytest.approx((1, 0.5))
    # the surplus and its bound contain the same penalty for curtailment
    assert result.bound == pytest.approx(result.welfare)


def test_curtailment_of_another_zone_changes_nothing():
    """
    Half of the demand in zone A can not be supplied. A demand block in zone B must not lead to the
    same share there, whatever its length.
    """
    hours = 7
    orders = [single("A", 50, 20, node="A"), single("demand A", -100, 3000, node="A")]
    orders += [single("B", 50, 20, node="B"), single("demand B", -100, 3000, node="B")]
    orders += [single("C", 500, 20, node="C")]
    orders += [single(f"B {t}", 500, 20, t, "B") for t in range(1, hours)]
    orders += [block("block", [-50] * hours, 2500, node="B")]
    network = lines([(2, 1)], [50], [50], products=hours)
    _, ratio = clear(orders, hours, zones="ABC", network=network)
    names = ("demand A", "demand B", "block")
    assert [ratio[name] for name in names] == pytest.approx([0.5, 1, 0])


def test_blocks_which_avoid_curtailment_are_preferred():
    """
    The single supply is not sufficient in the first hour. The second block of the group has a
    higher surplus (100 MWh * 490 €/MWh), but only the first one avoids the curtailment.
    """
    orders = [
        single("supply", 90, 20),
        single("demand", -100, 3000),
        single("supply 1", 300, 500, product=1),
        single("demand 1", -100, 3000, product=1),
        block("first", [10], 100, exclusive_group_id="group"),
        block("second", [0, 100], 10, exclusive_group_id="group"),
    ]
    result, ratio = clear(orders, products=2)
    assert (ratio["first"], ratio["second"], ratio["demand"]) == pytest.approx(
        (1, 0, 1)
    )
    assert result.welfare == pytest.approx(200 * 3000 - 90 * 20 - 10 * 100 - 100 * 500)


def test_blocks_which_need_each_other(monkeypatch):
    """
    Supply and demand blocks are only possible together. Rejecting one of them after the other
    must not end without a result, also if the master problem is solved only once.
    """
    monkeypatch.setattr(algorithm, "SMALL_AUCTION", 0)
    orders = [
        single("supply", 60, 10),
        block("supply block", [100], 50),
        block("demand block", [-100], 200),
        block("demand loss", [-60], 5),
    ]
    result, ratio = clear(orders, max_rounds=1)
    assert ratio["demand loss"] == 0
    assert result.price[0, 0] <= 200


def test_solver_without_quadratic_problems(monkeypatch):
    """The linear replacement of the price problem also respects the blocks."""
    orders = [
        single("demand 0", -100, 3000),
        single("low", 50, 20),
        single("high", 50, 80),
        single("demand 1", -100, 3000, product=1),
        single("low 1", 50, 20, product=1),
        single("high 1", 50, 80, product=1),
        block("block", [50, 50], 60),
    ]
    solve = prices.Problem.solve

    def no_quadratic(self):
        if self.model.is_quadratic:
            raise ValueError("not supported")
        return solve(self)

    result, ratio = clear(orders, products=2)
    monkeypatch.setattr(prices.Problem, "solve", no_quadratic)
    linear, _ = clear(orders, products=2)
    assert ratio["block"] == 1
    # the block needs 60 €/MWh on average, the middle of the range is 50 €/MWh
    assert result.price[0] == pytest.approx([60, 60])
    assert linear.price.mean() == pytest.approx(60, abs=2e-3)


def flow_based(ptdf, ram, network=None):
    network = network or Network.empty(1)
    network.fb_zones = np.arange(len(ptdf[0]))
    network.fb_product = np.zeros(len(ptdf), dtype=int)
    network.ptdf, network.ram = np.array(ptdf), np.array(ram, dtype=float)
    return network


def test_flow_based_exchange():
    """
    Example of the EUPHEMIA description (section 4.4). B exports although it is the most
    expensive zone, as this relieves the critical element for exports of A.
    """
    orders = [
        single("supply A", 1000, 40, node="A"),
        single("supply B", 1000, 70, node="B"),
        single("demand C", -400, 3000, node="C"),
    ]
    network = flow_based([[0.25, -0.5, -0.25]], [125])
    result, _ = clear(orders, zones="ABC", network=network)
    assert result.net_position[:, 0] == pytest.approx([300, 100, -400])
    assert result.price[:, 0] == pytest.approx([40, 70, 60])
    assert result.element_load == pytest.approx([125])
    assert result.element_price == pytest.approx([40])


def test_demand_which_needs_an_export():
    """
    B has to export at least 40 MW, so 40 of its 60 MW are not available for its own demand,
    although this is price-taking. A block over two hours would pay more in total for them.
    """
    orders = [
        single("supply B", 60, 20, node="B"),
        single("demand B", -50, 3000, node="B"),
        single("demand A", -100, 200, node="A"),
    ]
    _, ratio = clear(orders, zones="AB", network=flow_based([[0, -1]], [-40]))
    assert ratio["demand B"] == pytest.approx(20 / 50)

    orders += [
        single("supply 1", 100, 20, 1, "B"),
        block("block", [-20, -20], 2900, node="B"),
    ]
    network = flow_based([[0, -1]], [-40], Network.empty(2))
    _, ratio = clear(orders, 2, zones="AB", network=network)
    assert ratio["demand B"] == pytest.approx(20 / 50)
    assert ratio["block"] == 0


def test_equal_shares_in_the_region():
    """
    B needs much less margin than C, but both get the same share. Zone A is not connected and has
    its own shortage, which does not matter for the region.
    """
    ptdf, ram = [0.02, 0.4], 10
    orders = [single(f"demand {z}", -100, 3000, node=z) for z in "ABC"]
    orders += [single("A", 50, 20, node="A"), single("S", 500, 20, node="S")]
    network = flow_based([[0, -ptdf[0], -ptdf[1]]], [ram])
    network.fb_zones = np.array([1, 2, 3])
    _, ratio = clear(orders, zones="ASBC", network=network)
    share = ram / (100 * sum(ptdf))
    assert ratio["demand A"] == pytest.approx(0.5)
    assert [ratio["demand B"], ratio["demand C"]] == pytest.approx([share, share])


def test_hub_has_no_influence_on_the_prices():
    """
    The hub has no orders, only the congested line from DK. The critical element allows the middle
    of the ranges from 50 to 80 €/MWh in DE and from 100 to 120 €/MWh in NL.
    """
    orders = [
        single("DE", 200, 50, node="DE"),
        single("DE next", 100, 80, node="DE"),
        single("demand DE", -80, 3000, node="DE"),
        single("demand NL", -170, 120, node="NL"),
        single("NL next", -50, 100, node="NL"),
        single("DK", 100, 10, node="DK"),
    ]
    # an order of supply which is not accepted, so that NL has orders of both sides
    orders.append(single("NL", 100, 2000, node="NL"))
    network = lines([(2, 3)], [50], [50])
    network = flow_based([[0.5, 0, 0.8]], [100], network)
    network.fb_zones = np.array([0, 1, 3])
    result, _ = clear(orders, zones=["DE", "NL", "DK", "hub"], network=network)
    assert result.price[:, 0] == pytest.approx([65, 110, 10, 38], abs=2e-3)


@pytest.mark.parametrize("other_zone", ["shortage", "block"])
def test_prices_outside_of_the_limits(other_zone):
    """
    Supply in C needs three times the margin of the one in B, so C would need a price below the
    limit. Neither B nor C has price-taking orders, and the result is marked. A shortage in a zone
    without connection to them does not change this. Blocks make no loss there.
    """
    orders = [
        single("demand", -500, 20, node="A"),
        single("supply B", 100, -499, node="B"),
        single("supply C", 100, -499, node="C"),
    ]
    orders.append(single("demand D", -110, 3000, node="D"))
    orders.append(single("supply D", 50, 10, node="D"))
    if other_zone == "block":
        orders.append(single("expensive D", 200, 90, node="D"))
        orders.append(block("block D", [100], 40, node="D"))
    network = flow_based([[0, 0.3, 0.9]], [10])
    result, ratio = clear(orders, zones="ABCD", network=network)
    assert ratio["supply C"] == pytest.approx(0)
    assert not result.has_valid_prices
    assert ratio.get("block D", 0) == 0
    assert (result.price >= -500).all()
    assert np.isnan(result.element_price).all()


def test_curtailed_supply_in_the_region():
    """
    Price-taking supply in C needs three times the margin of the one in B and is curtailed. The
    price is the minimum price in both zones, no matter if demand in A is curtailed as well.
    """
    orders = [
        single("demand", -500, 20, node="D"),
        single("supply", 500, 20, node="D"),
        single("supply B", 100, -500, node="B"),
        single("supply C", 100, -500, node="C"),
        single("demand A", -40, 3000, node="A"),
    ]
    network = flow_based([[0, 0.3, 0.9, 0], [-0.5, 0, 0, 0]], [10, 25])
    result, accepted = clear(orders, zones="ABCD", network=network)
    assert result.has_valid_prices
    assert accepted["demand A"] == pytest.approx(1)
    assert accepted["supply C"] == pytest.approx(0)
    assert result.price[1:, 0] == pytest.approx([-500, -500, 20])


def test_prices_within_the_limits_are_preferred():
    """
    The shadow prices of a dispatch are not always unique. If they are above the maximum price, the
    block would make a loss there, but it is supported by prices between 20 and 200 €/MWh.
    """
    orders = [
        single("supply", 150, 20),
        single("demand", -100, 3000, node="B"),
        block("block", [-50], 200, node="B"),
    ]
    network = flow_based([[1, 0]], [500])
    coupling = MarketCoupling(orders, [0], np.ones(1), ["A", "B"], network)
    with linopy.options:
        linopy.options["semantics"] = "v1"
        dispatch = coupling._solve_dispatch(np.array([True]))
        dispatch.price[:], dispatch.capped[:] = 3000, 1
        price, _ = coupling._find_prices(dispatch)
        assert price == pytest.approx([200, 200])
        assert coupling._find_losses(dispatch) is None


def two_hours_in_a_region(orders, ptdf, ram):
    """Coupling of A, B and C with one critical element for imports in each hour."""
    network = flow_based(ptdf, ram, Network.empty(2))
    network.fb_product = np.arange(len(ptdf))
    return MarketCoupling(orders, [0, 1], np.ones(2), list("ABC"), network)


def test_maximum_price_only_in_the_region_and_hour_with_a_shortage():
    """
    In the first region, only C has a shortage in the first hour: 20 + 0.3 * (3000 - 20) =
    914 €/MWh in B. Neither the shortage of B and C in the second hour nor the one of E and F in
    the second region changes this.
    """
    orders = []
    for t in (0, 1):
        orders += [
            single(f"supply A{t}", 1000, 20, t, "A"),
            single(f"supply D{t}", 1000, 20, t, "D"),
            single(f"demand E{t}", -100, 3000, t, "E"),
            single(f"demand F{t}", -100, 3000, t, "F"),
        ]
    orders += [
        single("supply B", 10, 100, node="B"),
        single("demand C", -100, 3000, node="C"),
        single("demand B1", -100, 3000, 1, node="B"),
        single("demand C1", -100, 3000, 1, node="C"),
    ]
    region, other = [0, -0.3, -1, 0, 0, 0], [0, 0, 0, 0, -0.3, -0.9]
    ptdf = [region, [0, -0.3, -0.9, 0, 0, 0], other, other]
    network = flow_based(ptdf, [10] * 4, Network.empty(2))
    network.fb_balance = np.array([0, 0, 0, 1, 1, 1])
    network.fb_product = np.array([0, 1, 0, 1])
    result, _ = clear(orders, 2, "ABCDEF", network)
    assert result.has_valid_prices
    assert result.price[:3, 0] == pytest.approx([20, 914, 3000], abs=1e-2)
    assert result.price[:3, 1] == pytest.approx([20, 3000, 3000])
    assert result.price[4:] == pytest.approx(np.full((2, 2), 3000))


def test_maximum_price_only_in_the_zones_with_a_shortage():
    """
    C and D share a shortage. The price of C gives a shadow price of 2980 / 0.6 €/MW, so the
    price of B is 20 + 0.3 * 2980 / 0.6 = 1510 €/MWh.
    """
    orders = [
        single("supply A", 1000, 20, node="A"),
        single("supply B", 10, 100, node="B"),
        single("demand C", -100, 3000, node="C"),
        single("demand D", -100, 3000, node="D"),
    ]
    network = flow_based([[0, -0.3, -0.6, -0.9]], [10])
    result, _ = clear(orders, zones="ABCD", network=network)
    assert result.has_valid_prices
    assert result.price[:, 0] == pytest.approx([20, 1510, 3000, 3000], abs=1e-2)


def test_losses_without_cut_off_prices():
    """
    Block "good" pays 350 €/MWh in B, where the price is 318 €/MWh as above. The penalty for the
    curtailment in C leads to a shadow price above the maximum, but at 3,000 €/MWh the block
    would seem to make a loss. Only block "bad" makes one: 100 MW * (40 - 10) €/MWh.
    """
    orders = [
        single("supply A", 1000, 20, node="A"),
        single("demand C", -100, 3000, node="C"),
        single("supply A1", 500, 10, 1, node="A"),
        single("demand A1", -300, 3000, 1, node="A"),
        block("good", [-50, 0], 350, node="B"),
        block("bad", [0, 100], 40, node="A"),
    ]
    coupling = two_hours_in_a_region(orders, [[0, -0.1, -1]], [10])
    with linopy.options:
        linopy.options["semantics"] = "v1"
        dispatch = coupling._solve_dispatch(np.array([True, True]))
        assert dispatch.capped[2] == 1
        assert coupling._find_losses(dispatch) == pytest.approx([0, 3000])


def test_divisible_blocks_stay_divisible_without_local_matching():
    """
    B has to export 40 MW, so its price-taking demand can not be matched locally first. The second
    attempt without this rule does not need a decision for each divisible block.
    """
    orders = [
        single("supply B", 5, 20, node="B"),
        single("more supply B", 60, 30, node="B"),
        single("demand B", -50, 3000, node="B"),
        single("demand A", -100, 200, node="A"),
        block("block", [1], 25, node="B"),
    ]
    orders += [block(f"divisible {i}", [0.1], 20, 0, "B") for i in range(105)]
    network = flow_based([[0, -1]], [-40])
    coupling = MarketCoupling(orders, [0], np.ones(1), ["A", "B"], network)
    result = coupling.solve()
    assert result.has_valid_prices
    assert result.net_position[1, 0] >= 40 - 1e-6
    assert coupling.book.n_binary == 1


def test_shifted_factors_change_nothing():
    """A constant added to all PTDFs of an element has no effect, as the balance is zero."""
    prices = {"A": (10, 50), "B": (20, 50), "C": (30, 200)}
    orders = []
    for zone, (price, volume) in prices.items():
        orders.append(single(f"supply {zone}", 100, price, node=zone))
        orders.append(single(f"demand {zone}", -volume, 100, node=zone))
    ptdf = np.array([[-0.25, 0.25, 0], [0.25, -0.25, 0]]) - 1.25
    result, _ = clear(orders, zones="ABC", network=flow_based(ptdf, [0, 0]))
    assert result.has_valid_prices
    assert result.price[:, 0] == pytest.approx([57.5, 62.5, 60], abs=2e-3)
    # the smallest shadow prices, only the difference between them is given by the prices
    assert result.element_price == pytest.approx([0, 10], abs=1e-2)


def random_network_auction(seed, has_region):
    """
    Three zones with single orders and up to seven blocks, some of them linked or in a group.

    They are connected by lines. With a flow-based region, the first two zones and a virtual hub
    are part of it, and a line connects the hub to the third zone. Margins can be negative.
    """
    rng = np.random.default_rng(seed)
    n, orders = int(rng.integers(1, 4)), []

    def add(zone, price, volume, **kwargs):
        orders.append(
            single(len(orders), float(volume), float(price), node="ABC"[zone]) | kwargs
        )

    for zone, t in itertools.product(range(3), range(n)):
        for _ in range(rng.integers(1, 5)):
            price = -500 if rng.random() < 0.1 else rng.integers(-20, 150)
            add(zone, price, rng.integers(5, 80), start_time=t)
        add(zone, 3000, -rng.integers(10, 150), start_time=t)
        if rng.random() < 0.7:
            add(zone, rng.integers(10, 150), -rng.integers(5, 60), start_time=t)
    first = len(orders)
    for number in range(first, first + rng.integers(2, 8)):
        side = -1 if rng.random() < 0.2 else 1
        start = rng.integers(n)
        volumes = {t: float(side * rng.integers(10, 90)) for t in range(start, n)}
        kwargs = {"min_acceptance_ratio": float(rng.choice([1, 1, 1, 0.5, 0]))}
        if number > first and rng.random() < 0.4:
            kwargs["parent_bid_id"] = int(rng.integers(first, number))
        elif rng.random() < 0.3:
            kwargs["exclusive_group_id"] = 0
        add(rng.integers(3), rng.integers(0, 140), 0, **kwargs)
        orders[-1]["volume"] = volumes
    ends = [(3, 2), (0, 1)] if has_region else [(0, 1), (0, 2), (1, 2)]
    forward, reverse = rng.integers(0, 60, (2, len(ends)))
    network = lines(ends, forward, reverse, n)
    if has_region:
        network.fb_zones = np.array([0, 1, 3])
        network.fb_product = np.repeat(np.arange(n), 2)
        network.ptdf = np.round(rng.uniform(-0.6, 0.6, (2 * n, 3)), 2)
        network.ram = rng.integers(-5, 40, 2 * n).astype(float)
    return orders, n, "ABCH"[: 3 + has_region], network


@pytest.mark.parametrize(
    "seed, has_region, welfare, price, flow",
    [
        (27, False, 1012334, 60, 78),
        (426, False, 801783, 108, 94),
        (12, True, 1634304.55, 70.3218, 58.586),
        (52, True, 2627920.5, 719.5556, 54),
    ],
)
@pytest.mark.parametrize("small_auction", [-1, 100])
def test_search_finds_the_best_selection(
    monkeypatch, seed, has_region, welfare, price, flow, small_auction
):
    """
    The search for large auctions finds the best selection without testing all of them. It is
    known from an independent calculation with every possible selection, and all solvers find it.
    """
    monkeypatch.setattr(algorithm, "SMALL_AUCTION", small_auction)
    orders, products, zones, network = random_network_auction(seed, has_region)
    result, _ = clear(orders, products, zones, network, gap=0)
    assert result.welfare == pytest.approx(welfare)
    assert result.price[:3].mean() == pytest.approx(price, abs=1e-2)
    assert np.abs(result.flow).sum() == pytest.approx(flow, abs=1e-2)


START = datetime(2027, 1, 1)


def clear_role(
    orders,
    atcs=None,
    flow_based=None,
    additional_fields=None,
    hubs=None,
    areas=None,
    **param_dict,
):
    """
    Clears two products of 15 minutes with the market role.

    ``flow_based`` is the table of one flow-based region or a dictionary with several ones.
    """
    if isinstance(flow_based, pd.DataFrame):
        flow_based = {"region": flow_based}
        hubs, areas = {"region": hubs}, {"region": areas}
    hubs, areas = hubs or {}, areas or {}
    if flow_based:
        param_dict["flow_based_data"] = flow_based
        param_dict["flow_based_regions"] = {
            name: {"virtual_hubs": hubs.get(name), "synchronous_areas": areas.get(name)}
            for name in flow_based
        }
    if atcs:
        param_dict["atc_data"] = pd.DataFrame(atcs, index=[0])
    step = timedelta(minutes=15)
    products = [(START + i * step, START + (i + 1) * step, None) for i in range(2)]
    config = MarketConfig(
        market_id="EOM",
        opening_hours=rrule(DAILY, dtstart=START, until=START + timedelta(days=1)),
        opening_duration=timedelta(days=1),
        market_products=[MarketProduct(step, 2, timedelta(0))],
        additional_fields=["bid_type", "node", *(additional_fields or [])],
        param_dict=param_dict,
    )
    for order in orders:
        if isinstance(order["volume"], dict):
            volume = order["volume"]
            order["volume"] = {products[i][0]: v for i, v in volume.items()}
        i = order.get("start_time", 0)
        order |= {"start_time": products[i][0], "end_time": products[i][1]}
        order["only_hours"] = None
    role = ComplexClearingRole(config)
    return role.clear(orders, products)


@pytest.mark.parametrize("side", [0, 1])
def test_hub_with_other_ptdf(side):
    """
    Cheap supply of DK reaches NL over DE. The hub loads the element more (0.8) than the zone
    (0.5), so 100 MW / 0.8 can reach NL. Net positions add up to zero, so that the same amount
    added to all PTDFs changes nothing.
    """
    orders = [
        single("supply DK", 1000, 10, node="DK"),
        single("supply DE", 1000, 50, node="DE"),
        single("supply NL", 1000, 90, node="NL"),
        single("demand NL", -400, 3000, node="NL"),
    ]
    atcs = {"DE->DK": 0, "DK->DE": 300} if side else {"DK->DE": 300}
    hubs = {"DE->DK": "hub"}
    ptdf = {"DE": 0.5, "NL": 0.0, "hub": 0.8}
    table = pd.DataFrame([{"cnec": "element", "ram": 100.0}]).assign(
        **{name: value + 0.3 for name, value in ptdf.items()}
    )
    *_, flows = clear_role(orders, atcs, table, hubs=hubs, log_flows=True)
    name, sign = ("DE->DK", -1) if side else ("DK->DE", 1)
    assert flows[START, name] == pytest.approx(sign * 125)
    assert flows[START, "element"] == pytest.approx(100)


@pytest.mark.parametrize(
    "content, volumes",
    [
        # margins for each product, times with different time zones
        (
            "datetime,cnec,ram,A,B\n"
            "2027-01-01T01:00:00+01:00,element,30,1.0,0.0\n"
            "2027-01-01T02:15:00.000+02:00,element,50,1.0,0.0\n",
            [30, 50],
        ),
        # one margin for the hour
        (
            "datetime,cnec,ram,A,B\n"
            "2027-01-01,element,40,1.0,0.0\n2027-01-01 01:00,element,0,1.0,0.0\n",
            [40, 40],
        ),
        # transfer capacities, without B->A
        ("datetime,A->B\n2027-01-01 00:15,50\n2027-01-01,30\n", [30, 50]),
        # constant values
        ("A->B\n40\n", [40, 40]),
    ],
)
def test_files_with_limits(tmp_path, content, volumes):
    path = tmp_path / "limits.csv"
    path.write_text(content)
    orders = [
        single(f"{name}{t}", volume, price, t, node)
        for t in (0, 1)
        for name, volume, price, node in (
            ("cheap", 200, 10, "A"),
            ("expensive", 200, 50, "B"),
            ("demand", -100, 3000, "B"),
        )
    ]
    table = read_exchange_limits(path)
    name = "flow_based_data" if "cnec" in table else "atc_data"
    table = {"region": table} if "cnec" in table else table
    accepted, *_ = clear_role(orders, **{name: table})
    result = {order["bid_id"]: order["accepted_volume"] for order in accepted}
    assert [result["cheap0"], result["cheap1"]] == pytest.approx(volumes)


def times(*minutes):
    """Changes the table to one row for each time."""

    def change(table):
        tables = [table.assign(datetime=START + timedelta(minutes=m)) for m in minutes]
        return pd.concat(tables, ignore_index=True)

    return change


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t.drop(columns="hub"), "No PTDF for the virtual hub hub"),
        (lambda t: t.drop(columns="ram"), "no columns"),
        (lambda t: t.assign(ram=np.nan), "missing values"),
        (lambda t: t[:0], "no critical elements$"),
        (lambda t: pd.concat([t, t]), "duplicates"),
        (lambda t: t.assign(ram="many"), "not numbers ..ram"),
        (lambda t: t.assign(ram=np.inf), "not numbers ..ram"),
        (lambda t: t.assign(A=True), "not numbers ..A"),
        (lambda t: t.set_axis([*t.columns[:-1], "A"], axis=1), "several columns"),
        (lambda t: t.assign(A=10.0), "not percent"),
        (
            lambda t: t.assign(ram=-10.0, A=0.1, B=0.1 + 5e-7, hub=0.1),
            "no exchange can change",
        ),
        (times(0), "no values for 1 products"),
        (times(0, 5, 15), "no values for 2 products .* can not be shorter"),
        (times(15, 30), "no values for 1 products .* 00:00:00 to"),
    ],
)
def test_wrong_flow_based_table(change, message):
    table = pd.DataFrame([{"cnec": "e", "ram": 10.0, "A": 0.1, "B": 0.2, "hub": 0.3}])
    with pytest.raises(ValueError, match=message):
        clear_role([], {"C->A": 10}, change(table), hubs={"A->C": "hub"})


@pytest.mark.parametrize(
    "table, message",
    [
        ({"A->B": [1, 2]}, "need the column datetime"),
        ({"datetime": [START, START], "A->B": [1, 2]}, "duplicates of times"),
        ({"datetime": [START], "A->B": [1]}, "no values for 1 products"),
        ({"A->B": [-1.0], "B->A": [np.nan]}, "negative values ..A->B., .B->A"),
        ({"A->B": [True]}, "negative values ..A->B"),
        ({"A->B": pd.array([None], dtype="Int64")}, "negative values ..A->B"),
        ({"A->B": [1], "A -> B": [2]}, "several columns for ..A->B"),
        ({"A-B": [1]}, "A-B is not a direction like DE->FR"),
    ],
)
def test_wrong_transfer_capacities(table, message):
    with pytest.raises(ValueError, match=message):
        clear_role([], atc_data=pd.DataFrame(table))


def test_zones_need_transfer_capacities():
    """The lines of the grid are only used by nodal clearing and redispatch."""
    grid = {"buses": pd.DataFrame(index=["A", "B"]), "lines": pd.DataFrame()}
    with pytest.raises(ValueError, match="several zones, but neither"):
        clear_role([], grid_data=grid)
    with pytest.raises(ValueError, match="'C'. in the transfer capacities"):
        clear_role([], {"A->C": 1}, grid_data=grid)
    with pytest.raises(ValueError, match="only read by the CSV loader"):
        clear_role([], atc_path="atcs.csv")
    assert clear_role([], atc_path=None)[0] == []


@pytest.mark.parametrize("has_atcs", [True, False])
def test_flow_based_scenario(tmp_path, has_atcs):
    """
    A simulation with the files given in the config. The two zones in the north form the region,
    and north_1 can only import 50 MW from it. The south is connected by transfer capacities, or is
    part of the region. Then the file only contains the day which is traded.
    """
    folder = tmp_path / "example_01d"
    examples = Path(__file__).parents[1] / "examples" / "inputs"
    shutil.copytree(examples / "example_01d", folder)
    config = yaml.safe_load((folder / "config.yaml").read_text())["zonal_case"]
    config["end_date"] = "2019-01-03 00:00"
    param_dict = config["markets_config"]["DAM"]["param_dict"]
    region = {"file_path": "grid/domain.csv"}
    param_dict |= {"flow_based_regions": {"north": region}, "log_flows": True}
    atcs = pd.read_csv(folder / "atcs.csv")
    inside = ["north_1->north_2", "north_2->north_1"]
    atcs.drop(columns=inside).to_csv(folder / "atcs.csv", index=False)
    if not has_atcs:
        del param_dict["atc_path"]
    (folder / "grid").mkdir()
    domain = pd.DataFrame(
        {"cnec": ["NA", "reverse"], "ram": [0, 50], "north_1": [1, -1], "north_2": 0}
    )
    if not has_atcs:
        domain["south"] = 0
        hours = pd.date_range("2019-01-02", periods=24, freq="h")
        domain = domain.merge(pd.DataFrame({"datetime": hours}), how="cross")
    domain.to_csv(folder / "grid/domain.csv", index=False)
    (folder / "config.yaml").write_text(
        yaml.safe_dump({"case": config}, sort_keys=False)
    )
    world = World(database_uri=None, export_csv_path=str(tmp_path / "results"))
    load_scenario_folder(world, str(tmp_path), "example_01d", "case")
    world.run()
    (path,) = (tmp_path / "results").glob("*/grid_flows.csv")
    flows = pd.read_csv(path, keep_default_na=False)
    assert "NA" in set(flows["line"])
    load = flows[flows["line"] == "reverse"]["flow"]
    assert len(load) and load.min() >= -1e-4
    assert load.max() == pytest.approx(50)
    assert flows["line"].str.contains("->").any() == has_atcs


def elements(rows):
    """Table with one critical element for each entry: name, margin and PTDFs."""
    return pd.DataFrame(
        [{"cnec": name, "ram": float(ram), **ptdf} for name, ram, ptdf in rows]
    ).fillna(0.0)


def results(accepted, meta):
    """Returns the volume of the orders and the price of the zones in the first product."""
    volumes = {order["bid_id"]: order["accepted_volume"] for order in accepted}
    first = [row for row in meta if row["product_start"] == START]
    return volumes, {row["node"]: row["price"] for row in first}


def test_elements_without_an_effect(caplog):
    """The same PTDF for all zones has no effect."""
    table = elements([("element", 100, {"A": 0.5, "B": 0.5})])
    clear_role([], None, table)
    assert "no critical element limits the exchange" in caplog.text


def test_direct_current_line_within_the_region():
    """
    ALEGrO: 200 MW over the cable need a margin of 0.5 - 0.3 + 0.1 for each MW, together 60 MW.
    The other 40 MW allow an exchange of 80 MW over the grid. The published table contains the
    limits of the cable and conditions for the sum of the net positions, which have no effect.
    """
    orders = [
        single("DE", 1000, 10, node="DE"),
        single("BE", 1000, 90, node="BE"),
        single("demand", -500, 3000, node="BE"),
    ]
    hubs = {"DE->BE": "ALDE", "BE->DE": "ALBE"}
    everything = dict.fromkeys(("DE", "BE", "ALDE", "ALBE"), 1.0)
    table = elements(
        [
            ("element", 100, {"DE": 0.5, "BE": 0.0, "ALDE": 0.3, "ALBE": 0.1}),
            ("DE_AL_import", 200, {"ALDE": -1}),
            ("BE_AL_export", 200, {"ALBE": 1}),
            ("sum 1", 0, everything),
            ("sum 2", 0, {name: -1.0 for name in everything}),
            ("cable 1", 0, {"ALDE": 1, "ALBE": 1}),
            ("cable 2", 0, {"ALDE": -1, "ALBE": -1}),
        ]
    )
    accepted, _, meta, flows = clear_role(
        orders, {"DE->BE": 1000, "BE->DE": 1000}, table, hubs=hubs, log_flows=True
    )
    volumes, prices = results(accepted, meta)
    assert flows[START, "DE->BE"] == pytest.approx(200)
    assert volumes["DE"] == pytest.approx(280)
    assert prices == pytest.approx({"DE": 10, "BE": 90})
    names = {name for _, name in flows}
    assert names == {"DE->BE", "element", "DE_AL_import", "BE_AL_export"}


def two_regions(**changes):
    """Core and Nordic region with a cable from NO to DE and a border from ES to FR."""
    tables = {
        "core": elements(
            [
                ("into DE", 60, {"DE": 0.0, "DE_NO": 0.4, "FR": 0.0}),
                ("FR-DE", 100, {"FR": 0.5}),
            ]
        ),
        "nordic": elements([("out of NO", 120, {"NO": 0.0, "NO_DE": -0.6, "SE": 0.2})]),
    }
    tables["nordic"] = tables["nordic"].assign(**changes.pop("nordic", {}))
    hubs = {"core": {"DE->NO": "DE_NO"}, "nordic": {"NO->DE": "NO_DE"}}
    hubs |= changes.pop("hubs", {})
    atcs = {"NO->DE": 500, "DE->NO": 500, "ES->FR": 100, "FR->ES": 100}
    return {"atcs": atcs, "flow_based": tables, "hubs": hubs} | changes


@pytest.mark.parametrize(
    "margin, flow, price_se",
    [
        # 60 MW / 0.4 in the core region
        (60, 150, 5),
        # The nordic region allows (120 + 0.2 * 100) MW / 0.6. Demand in SE relieves the element,
        # which costs (60 - 5) / 0.6 €/MWh, so it pays 5 - 0.2 * 91.7 €/MWh.
        (100, 140 / 0.6, 5 - 0.2 * 55 / 0.6),
    ],
)
def test_two_flow_based_regions(caplog, margin, flow, price_se):
    """
    The cable uses the critical elements of both regions. The regions have their own balance, so
    power only gets from one to the other over the cable.
    """
    orders = [
        single("NO", 2000, 5, node="NO"),
        single("demand SE", -100, 3000, node="SE"),
        single("DE", 2000, 60, node="DE"),
        single("demand DE", -800, 3000, node="DE"),
        single("ES", 500, 20, node="ES"),
    ]
    setup = two_regions()
    setup["flow_based"]["core"].loc[0, "ram"] = margin
    with caplog.at_level(logging.INFO):
        accepted, _, meta, flows = clear_role(orders, **setup, log_flows=True)
    volumes, prices = results(accepted, meta)
    assert flows[START, "NO->DE"] == pytest.approx(flow)
    assert flows[START, "core: into DE"] == pytest.approx(0.4 * flow)
    assert volumes["NO"] == pytest.approx(100 + flow)
    assert volumes["ES"] == pytest.approx(100)
    assert volumes["DE"] == pytest.approx(700 - flow)
    expected = {"NO": 5, "SE": price_se, "DE": 60, "FR": 60, "ES": 20}
    assert prices == pytest.approx(expected)
    text = "Border NO->DE: NO_DE (virtual hub, nordic) - DE_NO (virtual hub, core)"
    assert text in caplog.text
    assert "Border ES->FR: ES (zone) - FR (zone, core)" in caplog.text


@pytest.mark.parametrize(
    "areas, limit, flow",
    [
        ({"DK1": 0}, 1000, 300),
        ({"DK1": "west", "NO2": "nordic"}, 100, 100),
        (None, 1000, 1000),
    ],
)
def test_synchronous_areas(caplog, areas, limit, flow):
    """
    DK1 and NO2 are in the same region, but only connected by a cable with 300 MW. A critical
    element can limit the import of DK1, although it has the same PTDF at both ends of the cable.
    Without the synchronous areas they could exchange any volume, which leads to a warning.
    """
    orders = [
        single("NO2", 2000, 5, node="NO2"),
        single("DK1", 2000, 70, node="DK1"),
        single("demand", -1000, 3000, node="DK1"),
    ]
    hubs = {"NO2->DK1": "NO2_SK", "DK1->NO2": "DK1_SK"}
    table = elements(
        [
            ("cable NO2", 1000, {"NO2_SK": -1, "NO2": 0.0}),
            ("cable DK1", 1000, {"DK1_SK": 1, "DK1": 0.5}),
            ("import DK1", limit, {"DK1": -1}),
        ]
    )
    accepted, _, meta, _ = clear_role(
        orders, {"NO2->DK1": 300, "DK1->NO2": 300}, table, hubs=hubs, areas=areas
    )
    volumes, _ = results(accepted, meta)
    assert volumes["NO2"] == pytest.approx(flow)
    assert ("synchronous_areas" in caplog.text) == (areas is None)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"hubs": {"core": {"DE->SE": "DE_NO"}}}, "no transfer capacity for DE->SE"),
        ({"hubs": {"core": {"ES->FR": "DE_NO"}}}, "at zone ES, which is not"),
        ({"hubs": {"core": {"DE->NO": "FR"}}}, "FR has the name of a zone"),
        (
            {"hubs": {"core": {"DE->NO": "DE_NO", "FR->ES": "X"}}},
            "No PTDF for the .* X",
        ),
        (
            {"hubs": {"core": {"DE->NO": "DE_NO", "FR->ES": "DE_NO"}}},
            "used for the zones DE and FR",
        ),
        (
            {
                "atcs": {"DE->NO": 1, "FR->DE": 1, "SE->ES": 1},
                "hubs": {"core": {"DE->NO": "DE_NO", "DE->FR": "DE_NO"}},
            },
            "needs a virtual hub at both ends",
        ),
        ({"nordic": {"DE": 0.0}}, "DE is part of two flow-based regions"),
        ({"areas": {"core": {"NO": "a"}}}, "synchronous_areas of unknown zones .'NO'"),
        ({"areas": {"core": {"DE_NO": "a"}}}, "unknown zones .'DE_NO'"),
    ],
)
def test_borders_and_regions_do_not_fit(changes, message):
    with pytest.raises(ValueError, match=message):
        clear_role([], **two_regions(**changes))


def test_validation_of_blocks_and_zones():
    """Orders can contain the bus or its zone, and blocks a single volume."""
    step = timedelta(minutes=15)
    config = MarketConfig(
        market_id="EOM",
        opening_hours=rrule(DAILY, dtstart=START, until=START + timedelta(days=1)),
        market_products=[MarketProduct(step, 1, timedelta(0))],
        maximum_bid_volume=100,
        param_dict={
            "grid_data": {
                "buses": pd.DataFrame({"zone": ["DE", "FR"]}, index=["b1", "b2"])
            },
            "atc_data": pd.DataFrame({"DE->FR": [1.0]}),
            "zones_identifier": "zone",
        },
    )
    role = ComplexClearingRole(config)
    role.open_auctions = {(START, START + step, None)}
    times = {"start_time": START, "end_time": START + step, "price": 10.0}
    orders = [
        {"bid_id": 0, "bid_type": "BB", "volume": 500.0, "node": "FR", **times},
        {
            "bid_id": 1,
            "bid_type": "BB",
            "volume": {START: 500.0},
            "node": "b2",
            **times,
        },
        {"bid_id": 2, "bid_type": "SB", "volume": 50.0, "node": "unknown", **times},
    ]
    orders[0]["price"], orders[1]["price"] = -900.0, 5000.0
    role.validate_orderbook(orders, "agent")
    assert [order["node"] for order in orders] == ["FR", "FR", "DE"]
    assert [orders[0]["volume"], orders[1]["volume"][START]] == [100, 100]
    assert [order["price"] for order in orders] == [-500, 3000, 10]


def simple_role(**param_dict):
    hour = MarketProduct(timedelta(hours=1), 1, timedelta(0))
    opening_hours = rrule(DAILY, dtstart=START, until=START + timedelta(days=1))
    return ComplexClearingRole(
        MarketConfig(
            opening_hours=opening_hours,
            market_products=[hour],
            maximum_bid_volume=100,
            param_dict=param_dict,
        )
    )


def test_nodes_can_have_the_number_zero():
    buses = pd.DataFrame({"zone": [0, 1]}, index=["b0", "b1"])
    atcs = pd.DataFrame({"0->1": [1.0]})
    role = simple_role(
        grid_data={"buses": buses}, zones_identifier="zone", atc_data=atcs
    )
    role.open_auctions = {(START, START, None)}
    order = {"start_time": START, "end_time": START, "price": 10.0, "volume": 5.0}
    orders = [order | {"node": 0}, order | {"node": None}]
    role.validate_orderbook(orders, "agent")
    assert [order["node"] for order in orders] == ["0", "0"]


def test_invalid_pricing_mechanism():
    with pytest.raises(ValueError, match="Invalid pricing mechanism"):
        simple_role(pricing_mechanism="other")


def test_surplus_of_a_child_with_a_ratio_above_its_parent():
    """The solver can return such ratios within its tolerance, even with 0 for the parent."""
    orders = [block("parent", [10], 40, 0), block("child", [10], 20, 0)]
    orders[1]["parent_bid_id"] = "parent"
    book = MarketCoupling(orders, [0], np.ones(1), ["A"]).book
    surplus = book.family_surplus(np.array([0, 2e-6]), np.array([30.0]))
    assert surplus == pytest.approx([0, 100])


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"min_acceptance_ratio": 50}, "not between 0 and 1"),
        ({"min_acceptance_ratio": np.nan}, "not between 0 and 1"),
        ({"bid_id": 1}, "bid_id of"),
        ({"parent_bid_id": 0}, "generations or form a circle"),
    ],
)
def test_wrong_blocks(changes, message):
    orders = [block(0, [10], 5) | changes, block(1, [10], 5)]
    orders.append(block(2, [10], 5, parent_bid_id=1))
    with pytest.raises(ValueError, match=message):
        clear(orders)


def test_role_results(caplog):
    """Quarter hours, prices of the bids and a missing parent."""
    orders = [
        single("demand", -100, 200, node="A"),
        single("supply", 100, 30, node="A"),
        single("next", 100, 60, node="A"),
        block("block", [40, 40], 20, node="A", parent_bid_id="missing"),
        single("demand 2", -100, 200, product=1, node="A"),
    ]
    with caplog.at_level(logging.WARNING):
        accepted, rejected, meta, flows = clear_role(
            orders,
            {"A->B": 10, "B->A": 10},
            additional_fields=["min_acceptance_ratio"],
            pricing_mechanism="pay_as_bid",
            log_flows=True,
        )
    assert "Parent bid missing" in caplog.text
    result = {order["bid_id"]: order for order in accepted}
    assert [order["bid_id"] for order in rejected] == ["next"]
    assert rejected[0]["accepted_volume"] == rejected[0]["accepted_price"] == 0
    assert result["supply"]["accepted_volume"] == pytest.approx(60)
    assert result["supply"]["accepted_price"] == 30
    products = list(result["block"]["volume"])
    assert result["block"]["accepted_volume"] == {
        t: pytest.approx(40) for t in products
    }
    assert result["block"]["accepted_price"] == dict.fromkeys(products, 20)
    first = meta[0]
    assert first["price"] == pytest.approx(30)
    assert first["supply_volume"] == pytest.approx(100)
    assert first["supply_volume_energy"] == pytest.approx(25)
    assert first["demand_volume_energy"] == pytest.approx(25)
    assert set(flows) == {(t, "A->B") for t in products}
