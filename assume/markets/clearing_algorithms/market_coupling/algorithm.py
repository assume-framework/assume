# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

"""
Optimization behind the ``complex_clearing``: day-ahead market coupling with block orders.

The method follows the public description of EUPHEMIA, the algorithm of the European
day-ahead market (NEMO Committee, 18 December 2025):

1. The master problem selects the blocks with the highest economic surplus.
2. The price problem looks for uniform prices which support this selection, so that no
   accepted block makes a loss.
3. Without such prices, the block with the largest loss is rejected until prices exist.
   Rejected blocks which are in the money are then reinserted or exchanged if possible.
4. If the result is too far from the upper bound given by the master problem, a cut excludes
   the selection of step 1 and the master problem is solved again.
5. Prices and volumes which are not unique follow fixed rules: prices are as close as possible
   to the middle of their range.

Price-taking orders are curtailed as little as possible: they are matched with the orders of the
own zone first, and the master problem contains a penalty for curtailed price-taking demand and for
the largest curtailed share in each flow-based region (EUPHEMIA, section 7.9). The surplus which
the search compares contains the penalties.

The other modules of this folder contain the orders and the network as arrays (``data``), the
transfer capacities and flow-based regions of a market (``network``), the price problem
(``prices``), and the tools for linopy (``solver``).

Units: MW, €/MWh and €. Supply has positive and demand negative volumes.
"""

import heapq
import itertools
import logging
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field

import linopy
import numpy as np
import scipy.sparse as sp

from assume.markets.clearing_algorithms.market_coupling.data import (
    RATIO_TOLERANCE,
    VOLUME_TOLERANCE,
    Dispatch,
    Exchange,
    Network,
    OrderBook,
)
from assume.markets.clearing_algorithms.market_coupling.prices import (
    PRICE_TOLERANCE,
    PriceProblem,
)
from assume.markets.clearing_algorithms.market_coupling.solver import (
    FLOW_BASED_OPTIONS,
    Problem,
    data,
    index,
    sparse_dot,
    total,
)

logger = logging.getLogger(__name__)

NO_SOLUTION = (
    "The market clearing has no solution. Either the solver stopped, or the capacities or "
    "margins can not be kept (e.g. negative margins of critical elements)."
)

# Curtailment
# Penalty for each curtailed MWh of price-taking demand, as multiple of the price range of the
# market. Much higher values slow down the solver, and the search finds worse results in large
# auctions. If demand blocks over many products have high prices, they can gain more than this, and
# the penalty is increased. Blocks with a small part of their volume in the product with the
# shortage can still gain more.
CURTAILMENT_PENALTY = 3.0
# Additional penalty for the largest curtailed share in a flow-based region, for each MWh in the
# zone with the highest price-taking demand and as multiple of the penalty above. Supplying one
# zone can need much less margin than supplying another one.
SHARING_PENALTY = 30.0

# Search
# up to this number of blocks, all selections are considered
SMALL_AUCTION = 100
# up to this number of orders, the master problem is solved several times
MEDIUM_AUCTION = 30_000
# nodes of the search tree of the master problem in large auctions, more change less than the
# price problem
MAX_NODES = 100
# no further round after this number of rounds in a row without a better result
MAX_STALE_ROUNDS = 5
# no further round after this number of linear problems, if the rounds are not set by the user
MAX_PROBLEMS = 1000
# €, smaller improvements of the surplus are ignored
MIN_IMPROVEMENT = 1e-3
# number of selections tested in the local search, in the first and in each other round
MAX_TESTS = 300
MAX_LATER_TESTS = 30
# number of losing blocks tested if demand is missing without them
MAX_REJECTIONS = 6
# number of rejected blocks tested before the prices are updated
MAX_REINSERTIONS = 30
# part of the losses which is subtracted from the surplus for the order of the local search
LOSS_WEIGHT = 0.1
# number of changes of each kind proposed for a selection
CHANGES = 12
# number of accepted and of rejected blocks considered for exchanges
CANDIDATES = 40
# number of price groups considered for exchanges
GROUPS = 4
# €/MWh, estimated cost to replace unnecessarily removed volume
REPLACEMENT_COST = 50.0

# Volumes which are not unique
# number of problems to share volumes equally
MAX_SHARING_ROUNDS = 100
# weights of the shares and flows in relation to the accepted volume
SHARE_WEIGHT = 1e-2
FLOW_WEIGHT = 1e-4


@dataclass
class CouplingResult:
    """
    Result of the market coupling.

    Args:
        ratio (np.ndarray): Acceptance ratio of each order.
        price (np.ndarray): Prices in €/MWh, shape (zones, products).
        flow (np.ndarray): Flows in MW from start to end of the lines, shape (lines, products).
        welfare (float): Economic surplus in €.
        bound (float): Upper bound of the economic surplus in € for the same curtailment. If less
            curtailment is possible, the distance to the bound contains the penalty for it.
        net_position (np.ndarray): Net positions of the flow-based zones in MW, shape
            (flow-based zones, products).
        element_load (np.ndarray): Load of the critical elements in MW.
        element_price (np.ndarray): Shadow prices of the critical elements in €/MWh. If zones
            are curtailed, the price differences given by them can be higher than the ones of the
            prices, which are cut off at the limits of the market.
        accepted_distance (float): Distance to the bound in € which was accepted.
        has_valid_prices (bool): Whether the prices follow all market rules. If no selection of
            blocks has such prices within the price limits, the shadow prices are cut off at the
            limits. The price differences between zones do not fit to the flows then, and the
            shadow prices of the critical elements are not a number.
        stats (dict): Number of problems solved and blocks changed.
    """

    ratio: np.ndarray
    price: np.ndarray
    flow: np.ndarray
    welfare: float
    bound: float
    net_position: np.ndarray
    element_load: np.ndarray
    element_price: np.ndarray
    accepted_distance: float
    has_valid_prices: bool = True
    stats: dict = field(default_factory=dict)


class MarketCoupling:
    """
    Clears one auction with single, block and linked orders in one or several zones.

    Single orders (``SB``) of the same zone, product, side and price are summed up to one step,
    so that all of them get the same acceptance ratio. Orders with a minimum acceptance ratio,
    a parent or children are treated as blocks. Orders with the same ``exclusive_group_id``
    can only be accepted up to a total ratio of 1.

    Args:
        orders (list[dict]): The orders. The parent of each linked order has to be part of it.
        products (list): Start of each product of the auction.
        hours (np.ndarray): Length of each product in hours.
        zones (list): The zones. Each order has its zone in the field ``node``.
        network (Network | None): The capacities between the zones.
        price_min (float | None): Minimum price of the market in €/MWh. The lowest bid if None.
        price_max (float | None): Maximum price of the market in €/MWh. The highest bid if None.
        use_min_ratio (bool): Whether the minimum acceptance ratios are considered.
        solver_name (str): Name of a solver supported by linopy.
        solver_options (dict | None): Additional options, overwrite the default ones.
        gap (float): Accepted distance to the upper bound in € per MWh of demand.
        max_rounds (int | None): Maximum number of times the master problem is solved. By
            default, 30 for up to 100 blocks, otherwise 5 for up to 30,000 orders and 1 for
            larger auctions. It then also stops after five rounds without a better result or
            1,000 linear problems.
    """

    def __init__(
        self,
        orders: list[dict],
        products: list,
        hours: np.ndarray,
        zones: list,
        network: Network | None = None,
        price_min: float | None = -500.0,
        price_max: float | None = 3000.0,
        use_min_ratio: bool = True,
        solver_name: str = "highs",
        solver_options: dict | None = None,
        gap: float = 0.003,
        max_rounds: int | None = None,
    ):
        hours = np.asarray(hours, dtype=float)
        if (hours <= 0).any():
            raise ValueError("Each product needs a length of more than 0 hours")
        if price_min is not None and price_max is not None and price_min > price_max:
            raise ValueError("The minimum price is higher than the maximum price")
        bids = [order["price"] for order in orders] or [0.0]
        self.limits = (
            float(min(bids) if price_min is None else price_min),
            float(max(bids) if price_max is None else price_max),
        )
        self.book = OrderBook(orders, products, hours, zones, use_min_ratio)
        if price_min is not None and price_max is not None:
            self.book.set_price_limits(*self.limits)
        network = network or Network.empty(len(products))
        self.exchange = Exchange(network, len(zones), len(products))
        self.is_small = self.book.n_blocks <= SMALL_AUCTION
        if self.is_small:
            self.book.add_binary(np.ones(self.book.n_blocks, dtype=bool))
        self.gap = max(float(gap) * self.book.demand, MIN_IMPROVEMENT)
        self.solver_name = solver_name
        self.solver_options = solver_options or {}
        self.max_rounds = max_rounds
        self.max_problems, self.max_stale_rounds = np.inf, np.inf
        if max_rounds is None:
            medium = 5 if len(orders) <= MEDIUM_AUCTION else 1
            self.max_rounds = 30 if self.is_small else medium
            self.max_problems = MAX_PROBLEMS
            self.max_stale_rounds = MAX_STALE_ROUNDS
        self.stats = dict.fromkeys(
            ("master", "lp", "price", "rejected", "reinserted", "exchanged"), 0
        )
        self._set_penalties()
        # the dispatch problem with a fixed selection, built when it is needed first
        self._fixed: Problem | None = None

    def solve(self) -> CouplingResult:
        """
        Clears the auction.

        Returns:
            CouplingResult: Acceptance ratios, prices and flows.

        Raises:
            RuntimeError: If the solver finds no solution.
        """
        result = self._merit_order()
        if result is not None:
            return result
        with linopy.options, warnings.catch_warnings():
            # The new rules are needed for sparse models. The setting is restored afterwards.
            linopy.options["semantics"] = "v1"
            warnings.simplefilter("ignore", linopy.EvolvingAPIWarning)
            found = self._search()
            if found is None and self.book.step_minimum.any():
                # e.g. a critical element with a negative margin needs imports
                logger.warning(
                    "The network does not allow to match price-taking orders locally"
                )
                self.book.step_minimum[:] = 0
                self._set_penalties()
                self._fixed = None
                found = self._search()
            if found is None:
                raise RuntimeError(NO_SOLUTION)
            dispatch, bound = found
            prices = self._find_prices(dispatch)
            if prices is not None:
                self._share_volumes(dispatch, *prices)
        return self._result(dispatch, bound, prices)

    def _merit_order(self) -> CouplingResult | None:
        """
        Clears auctions without blocks and without exchange between zones.

        Supply and demand curves of each zone and product then give the same result as the
        optimization, without a solver.

        Returns:
            CouplingResult | None: The result, or None if the optimization is needed.
        """
        book = self.book
        low, high = self.limits
        in_range = (book.step_price >= low) & (book.step_price <= high)
        if book.n_blocks or self.exchange.n_columns or not in_range.all():
            return None
        dispatch = Dispatch.without_trade(book, self.exchange)
        # supply with rising and demand with falling prices, together for each row
        merit = book.step_sign * book.step_price
        order = np.lexsort((merit, book.step_sign, book.step_row))
        rows = np.arange(book.n_rows)
        start = np.searchsorted(book.step_row[order], rows)
        end = np.searchsorted(book.step_row[order], rows, side="right")
        for first, last in zip(start, end):
            steps = order[first:last]
            is_supply = book.step_sign[steps] > 0
            supply, demand = steps[is_supply], steps[~is_supply]
            if not len(supply) or not len(demand):
                continue
            offered = np.cumsum(book.step_volume[supply])
            wanted = np.cumsum(book.step_volume[demand])
            # demand which pays at least the price of each supply step
            position = np.searchsorted(
                -book.step_price[demand], -book.step_price[supply], side="right"
            )
            volume = np.minimum(offered, np.r_[0.0, wanted][position]).max()
            for chosen, total_volume in ((supply, offered), (demand, wanted)):
                rest = volume - (total_volume - book.step_volume[chosen])
                dispatch.step[chosen] = np.clip(rest, 0, book.step_volume[chosen])
        prices = self._find_prices(dispatch)
        if prices is None:
            return None
        value = -book.step_sign * book.step_price * book.row_hours[book.step_row]
        dispatch.welfare = float(value @ dispatch.step)
        return self._result(dispatch, dispatch.welfare, prices)

    def _result(
        self,
        dispatch: Dispatch,
        bound: float,
        prices: tuple[np.ndarray, np.ndarray] | None,
    ) -> CouplingResult:
        """Returns the result for the orders, zones and products."""
        book, exchange = self.book, self.exchange
        if prices is not None:
            price, element_price = prices
        else:
            price = np.clip(dispatch.price, *self.limits)
            element_price = np.full(len(exchange.ram), np.nan)
        ratio = np.zeros(len(book.order_step))
        in_step = book.order_step >= 0
        share = dispatch.step / np.where(book.step_volume > 0, book.step_volume, 1)
        ratio[in_step] = share[book.order_step[in_step]]
        in_block = book.order_block >= 0
        ratio[in_block] = dispatch.ratio[book.order_block[in_block]]
        shape = (-1, book.n_products)
        return CouplingResult(
            ratio=np.clip(ratio, 0, 1),
            price=price.reshape(shape),
            flow=dispatch.flow[: exchange.n_flows].reshape(shape),
            welfare=dispatch.welfare + dispatch.penalty,
            bound=max(bound, dispatch.welfare) + dispatch.penalty,
            net_position=dispatch.flow[exchange.n_flows :].reshape(shape),
            element_load=exchange.elements @ dispatch.flow,
            element_price=element_price,
            accepted_distance=self.gap,
            has_valid_prices=prices is not None,
            stats=self.stats,
        )

    # ------------------------------------------- dispatch and master problem

    def _solve_dispatch(self, active: np.ndarray) -> Dispatch | None:
        """
        Solves the problem with a fixed selection of the binary blocks.

        Args:
            active (np.ndarray): Whether each binary block is accepted.

        Returns:
            Dispatch | None: The dispatch or None if the selection is not possible.
        """
        book = self.book
        if self._fixed is None:
            model = self._dispatch_model(integer=False)
            self._fixed = Problem(model, self.solver_name, self.solver_options)
        problem = self._fixed
        if book.n_binary:
            lower, upper = np.zeros(book.n_blocks), np.ones(book.n_blocks)
            lower[book.binary] = book.min_ratio[book.binary] * active
            upper[book.binary] = active
            whole = book.children[book.min_ratio[book.parent[book.children]] >= 1]
            for level in range(1, book.n_levels + 1):
                blocks = whole[book.level[whole] == level]
                upper[blocks] = np.minimum(upper[blocks], upper[book.parent[blocks]])
            lower = np.minimum(lower, upper)
            problem.model.variables["ratio"].update(
                lower=data(lower, "block"), upper=data(upper, "block")
            )
        self.stats["lp"] += 1
        if not problem.solve():
            return None
        step = problem.value("step") if book.n_steps else np.zeros(0)
        price, capped = self._cap_prices(problem)
        # penalties for each curtailed MW and for the largest shares
        penalty = 0.0
        if len(self.curtailable):
            penalty += float(self.penalty @ problem.value("curtailed"))
        # price-taking orders keep at least this volume if volumes are shared
        minimum = book.step_minimum.copy()
        if len(self.sharing):
            largest = np.maximum(problem.value("largest_share"), 0)
            penalty += float(largest @ self.sharing_penalty)
            share = 1 - (largest / self.largest_taker)[self.sharing_balance]
            steps = self.curtailable[self.sharing]
            minimum[steps] = np.maximum(share, 0) * book.step_volume[steps]
        return Dispatch(
            active=np.array(active, dtype=bool),
            step=step,
            ratio=problem.value("ratio") if book.n_blocks else np.zeros(0),
            flow=(
                problem.value("exchange") if self.exchange.n_columns else np.zeros(0)
            ),
            price=price,
            welfare=-problem.objective,
            penalty=penalty,
            step_minimum=minimum,
            capped=capped,
        )

    def _master_problem(self) -> Problem:
        """Returns the problem which also selects the blocks."""
        options = {}
        if self.exchange.n_positions:
            options = FLOW_BASED_OPTIONS.get(self.solver_name, {})
        return Problem(
            self._dispatch_model(integer=True),
            self.solver_name,
            options | self.solver_options,
            # half of the accepted distance, the rest is left for the price problem
            gap=self.gap / 2,
            max_nodes=None if self.is_small else MAX_NODES,
        )

    def _dispatch_model(self, integer: bool) -> linopy.Model:
        """
        Builds the problem which maximizes the economic surplus (as minimum of the costs).

        Args:
            integer (bool): Whether the selection of the binary blocks is part of the problem.
                Otherwise, parents which can only be accepted as a whole are fixed. The links to
                them are then set as limits of the children, which is much faster.
        """
        book, exchange = self.book, self.exchange
        model = linopy.Model(sparse=True)
        balance, cost = [], []
        if book.n_steps:
            step = model.add_variables(
                lower=data(book.step_minimum, "step"),
                upper=data(book.step_volume, "step"),
                coords=index(book.n_steps, "step"),
                name="step",
            )
            balance.append(sparse_dot(book.step_matrix, step, "row"))
            price = book.step_sign * book.step_price * book.row_hours[book.step_row]
            cost.append((step * data(price, "step")).sum())
            if len(self.curtailable):
                cost.append(self._add_curtailment(model, step))
        if book.n_blocks:
            ratio = self._add_blocks(model, integer)
            balance.append(sparse_dot(book.block_volume, ratio, "row"))
            cost.append((ratio * data(book.block_cost, "block")).sum())
        if exchange.n_columns:
            flow = model.add_variables(
                lower=data(exchange.lower, "column"),
                upper=data(exchange.upper, "column"),
                coords=index(exchange.n_columns, "column"),
                name="exchange",
            )
            balance.append(sparse_dot(-exchange.export, flow, "row"))
            self._add_flow_based(model, flow, np.arange(exchange.n_columns))
        model.add_constraints(total(balance) == 0, name="balance")
        model.add_objective(total(cost) if cost else (0 * flow).sum())
        return model

    def _add_blocks(self, model: linopy.Model, integer: bool) -> linopy.Variable:
        """Adds the acceptance ratios of the blocks with links, groups and minimum ratios."""
        book = self.book
        ratio = model.add_variables(
            lower=0, upper=1, coords=index(book.n_blocks, "block"), name="ratio"
        )
        children = book.children
        if not integer:
            children = children[book.min_ratio[book.parent[children]] < 1]
        if len(children):
            n = len(children)
            matrix = sp.coo_array(
                (
                    np.repeat([1.0, -1.0], n),
                    (
                        np.tile(np.arange(n), 2),
                        np.r_[children, book.parent[children]],
                    ),
                ),
                shape=(n, book.n_blocks),
            )
            model.add_constraints(sparse_dot(matrix, ratio, "link") <= 0, name="link")
        if book.groups.shape[0]:
            model.add_constraints(
                sparse_dot(book.groups, ratio, "group") <= 1, name="group"
            )
        if integer and book.n_binary:
            active = model.add_variables(
                binary=True, coords=index(book.n_binary, "binary"), name="active"
            )
            select = sp.eye_array(book.n_blocks, format="csr")[book.binary]
            chosen = sparse_dot(select, ratio, "binary")
            minimum = data(book.min_ratio[book.binary], "binary")
            model.add_constraints(chosen - active <= 0, name="maximum_ratio")
            model.add_constraints(chosen - active * minimum >= 0, name="minimum_ratio")
        return ratio

    def _add_flow_based(self, model: linopy.Model, flow, columns, full=()) -> None:
        """
        Adds the limits of the flow-based regions.

        Args:
            model (linopy.Model): The model.
            flow (linopy.Variable): Variables of the exchange, with all net positions.
            columns (np.ndarray): The column of the exchange for each variable.
            full (np.ndarray): Critical elements which have to be at their limit.
        """
        exchange = self.exchange
        if not exchange.n_positions:
            return
        region = sparse_dot(exchange.region[:, columns], flow, "region")
        model.add_constraints(region == 0, name="region")
        elements = exchange.elements[:, columns]
        # elements without any PTDF have no effect
        used = np.flatnonzero(np.diff(elements.indptr))
        full = np.asarray(full, dtype=int)
        for name, rows in (("elements", used), ("full", full)):
            if len(rows):
                value = sparse_dot(elements[rows], flow, name)
                ram = exchange.ram[rows]
                if name == "full":
                    # elements this close to their limit count as full
                    limit = data(ram - VOLUME_TOLERANCE, name)
                    model.add_constraints(value >= limit, name=name)
                else:
                    model.add_constraints(value <= data(ram, name), name=name)

    # ----------------------------------------------------------- curtailment

    def _set_penalties(self) -> None:
        """
        Sets the penalties for the curtailment of price-taking demand.

        Demand which is matched with the supply of its own zone is never curtailed.
        """
        book, exchange = self.book, self.exchange
        low, high = self.limits
        hours = book.row_hours
        factor = CURTAILMENT_PENALTY
        if book.n_blocks and high > low:
            # Highest surplus of each demand block with its children, compared to its mean
            # energy in the shortest product, which could supply price-taking demand instead
            is_demand = book.net_energy < 0
            # In large auctions, a long block does not get the minimum price in all products
            lowest = low if self.is_small else max(low, 0.0)
            gain = np.maximum(book.block_price - lowest, 0)
            surplus = is_demand * book.block_size * gain
            surplus = (
                book.families(book.children, np.ones(len(book.children))) @ surplus
            )
            lengths = hours @ abs(book.block_volume).astype(bool) / hours.min()
            energy = book.block_size / np.maximum(lengths, 1)
            value = is_demand * surplus / np.maximum(energy, 1e-9)
            factor = max(factor, value.max() / (high - low))
        self.curtailable = book.takers[book.step_minimum[book.takers] == 0]
        rows = book.step_row[self.curtailable]
        # € per MW of each of these steps
        self.penalty = factor * (high - low) * hours[rows]
        # those in the flow-based regions, and the number of their balance
        balance = np.full(book.n_rows, -1)
        balance[exchange.position_row] = exchange.position_balance
        balance = balance[rows]
        self.sharing = np.flatnonzero(balance >= 0)
        _, self.sharing_balance = np.unique(balance[balance >= 0], return_inverse=True)
        # MW, highest price-taking demand of a zone for each balance
        self.largest_taker = np.zeros(self.sharing_balance.max(initial=-1) + 1)
        volume = book.step_volume[self.curtailable[self.sharing]]
        np.maximum.at(self.largest_taker, self.sharing_balance, volume)
        self.sharing_penalty = np.zeros(len(self.largest_taker))
        self.sharing_penalty[self.sharing_balance] = (
            SHARING_PENALTY * self.penalty[self.sharing]
        )

    def _add_curtailment(self, model, step):
        """
        Adds the curtailment of price-taking demand, and its largest share for each flow-based
        balance. The share is measured in MW of the zone with the highest price-taking demand.

        Returns:
            linopy.LinearExpression: The penalty.
        """
        n = len(self.curtailable)
        volume = self.book.step_volume[self.curtailable]
        curtailed = model.add_variables(
            lower=0, coords=index(n, "taker"), name="curtailed"
        )
        select = sp.eye_array(self.book.n_steps, format="csr")[self.curtailable]
        model.add_constraints(
            sparse_dot(select, step, "taker") + curtailed >= data(volume, "taker"),
            name="curtailment",
        )
        cost = (curtailed * data(self.penalty, "taker")).sum()
        if not len(self.sharing):
            return cost
        balance, n, n_balances = (
            self.sharing_balance,
            len(self.sharing),
            len(self.largest_taker),
        )
        largest = model.add_variables(
            lower=0, coords=index(n_balances, "balance"), name="largest_share"
        )
        share = volume[self.sharing] / self.largest_taker[balance]
        share = sp.coo_array((share, (np.arange(n), balance)), shape=(n, n_balances))
        select = sp.eye_array(len(volume), format="csr")[self.sharing]
        model.add_constraints(
            sparse_dot(share, largest, "sharing")
            - sparse_dot(select, curtailed, "sharing")
            >= 0,
            name="sharing",
        )
        return cost + (largest * data(self.sharing_penalty, "balance")).sum()

    def _cap_prices(self, problem: Problem) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns the shadow prices of a dispatch, cut off if the rules for curtailment set them.

        With the penalty or local matching, one more MWh can be worth more than the maximum price.
        In a flow-based region, one more MWh of supply can also be worth less than the minimum
        price if price-taking supply is curtailed because of a critical element. The price of the
        market then is the maximum or minimum price. All orders still get the best result at this
        price, as none of them has a limit beyond it.

        Returns:
            tuple[np.ndarray, np.ndarray]: The prices, and 1 or -1 for rows which are cut off at
            the maximum or minimum.
        """
        book = self.book
        price = problem.dual("balance") / book.row_hours
        in_range = np.clip(price, *self.limits)
        outside = np.abs(price - in_range) > PRICE_TOLERANCE
        if not outside.any():
            return price, np.zeros(book.n_rows, dtype=int)
        # zones with price-taking orders for which the price is too high or too low
        affected = np.zeros(book.n_rows, dtype=bool)
        demand = book.step_row[book.takers]
        affected[demand] = (price > in_range)[demand]
        supply = book.step_row[book.supply_takers]
        affected[supply] |= (price < in_range)[supply]
        # and all zones connected to them by lines without congestion or a flow-based region
        exchange = self.exchange
        flow = problem.value("exchange") if exchange.n_columns else np.zeros(0)
        area = exchange.connected(exchange.is_uncongested(flow))
        cut = outside & np.isin(area, area[affected & outside])
        capped = np.where(cut, np.sign(price - in_range), 0).astype(int)
        return np.where(cut, in_range, price), capped

    # ----------------------------------------------------- prices and losses

    def _price_problems(self, dispatch: Dispatch) -> Iterator[PriceProblem]:
        """
        Returns the price problems of a dispatch, the preferred one first.

        Prices which follow all conditions of the network can exist although the shadow prices of
        the dispatch are outside of the limits, as these are not always unique. Capped prices are
        only used without them, and if possible only for the zones and products which need them.
        Otherwise, a shortage would lead to the maximum price in others as well.
        """

        def create(caps, is_fixed=True):
            self.stats["price"] += 1
            return PriceProblem(
                self.book,
                self.exchange,
                self.limits,
                dispatch,
                caps,
                is_fixed,
                self.solver_name,
                self.solver_options,
            )

        without_caps = np.zeros(self.book.n_rows, dtype=int)
        yield create(without_caps)
        rows, caps = self.exchange.position_row, without_caps.copy()
        caps[rows] = dispatch.capped[rows]
        if caps.any():
            needed = create(caps, is_fixed=False).find_needed_caps()
            if needed is not None and needed.any() and (needed != caps).any():
                yield create(needed)
            yield create(caps)

    def _find_prices(self, dispatch: Dispatch) -> tuple[np.ndarray, np.ndarray] | None:
        """Returns the supporting prices of a dispatch, see ``PriceProblem.solve``."""
        for problem in self._price_problems(dispatch):
            prices = problem.solve()
            if prices is not None:
                return prices
        return None

    def _find_losses(
        self, dispatch: Dispatch, strict: bool = False
    ) -> np.ndarray | None:
        """
        Looks for prices which support a dispatch.

        Args:
            dispatch (Dispatch): The dispatch.
            strict (bool): Whether divisible blocks have to follow the prices as well, if there
                are such prices.

        Returns:
            np.ndarray | None: None if there are supporting prices, otherwise the loss of each
            binary block in €.
        """
        if self._is_supported(dispatch):
            return None
        losses = self._smallest_losses(dispatch, strict=True) if strict else None
        if losses is None:
            losses = self._smallest_losses(dispatch)
        if losses is not None:
            return losses if losses.any() else None

        # Prices would have to be outside of the limits of the market. Accepted blocks then
        # supply more than all others would take at the minimum price, or demand more than is
        # available at the maximum price.
        outside = dispatch.price - np.clip(dispatch.price, *self.limits)
        loss = -(self.book.block_energy.T @ outside)
        loss[np.abs(loss) <= PRICE_TOLERANCE * self.book.block_size] = 0
        return np.maximum(self._of_binary(dispatch, loss), 0)

    def _smallest_losses(
        self, dispatch: Dispatch, strict: bool = False
    ) -> np.ndarray | None:
        """Returns the smallest losses of the price problems, None if no prices are possible."""
        result = None
        for problem in self._price_problems(dispatch):
            losses = problem.smallest_losses(strict)
            if losses is not None and (result is None or losses.sum() < result.sum()):
                result = losses
            if result is not None and not result.any():
                break
        return result

    def _is_supported(self, dispatch: Dispatch) -> bool:
        """Returns whether the shadow prices of the dispatch support it (fast check)."""
        low, high = self.limits
        price = dispatch.price
        in_range = (price >= low - PRICE_TOLERANCE) & (price <= high + PRICE_TOLERANCE)
        return bool(in_range.all() and not self._block_losses(dispatch, price).any())

    def _losses(self, dispatch: Dispatch) -> np.ndarray:
        """Returns the loss of each binary block in € at the shadow prices."""
        return self._of_binary(dispatch, self._block_losses(dispatch, dispatch.price))

    def _block_losses(self, dispatch: Dispatch, price: np.ndarray) -> np.ndarray:
        """Returns the loss in € of each accepted block, without the ones below the tolerance."""
        loss = -self.book.family_surplus(dispatch.ratio, price)
        is_relevant = (dispatch.ratio > RATIO_TOLERANCE) & (
            loss > PRICE_TOLERANCE * self.book.block_size
        )
        return np.where(is_relevant, loss, 0.0)

    def _of_binary(self, dispatch: Dispatch, loss: np.ndarray) -> np.ndarray:
        """Returns the losses of the accepted binary blocks, and 0 for the rejected ones."""
        binary = self.book.binary
        is_accepted = dispatch.active & (dispatch.ratio[binary] > RATIO_TOLERANCE)
        return np.where(is_accepted, loss[binary], 0.0)

    # ------------------------------------ search for the selection of blocks

    def _search(self) -> tuple[Dispatch, float] | None:
        """
        Finds the best selection of the binary blocks and an upper bound of the surplus.

        Returns:
            tuple[Dispatch, float] | None: The result, or None if no selection is possible.
        """
        book = self.book
        if not book.n_steps and not book.block_volume.nnz:
            return Dispatch.without_trade(book, self.exchange), 0.0
        best, bound, first = self._select_blocks()
        if best is None and first is not None and not book.is_binary.all():
            # divisible blocks can make a loss at the price limits and have to be rejected then
            book.add_binary(np.ones(book.n_blocks, dtype=bool))
            self._fixed = None
            best, bound, first = self._select_blocks()
        if best is None and first is not None:
            best = self._without_losses(first)
        return None if best is None else (best, bound)

    def _select_blocks(self) -> tuple[Dispatch | None, float, Dispatch | None]:
        """
        Solves the master problem and looks for supporting prices in several rounds.

        Returns:
            tuple[Dispatch | None, float, Dispatch | None]: The best valid result, the upper bound
            of the surplus, and the best result without regard to the prices.
        """
        book = self.book
        if book.divisible.all():
            dispatch = self._solve_dispatch(np.ones(book.n_binary, dtype=bool))
            if dispatch is None:
                return None, np.inf, None
            if not book.n_blocks or self._find_losses(dispatch) is None:
                return dispatch, dispatch.welfare, dispatch
            if not book.n_binary:
                return None, dispatch.welfare, dispatch

        master, stats = self._master_problem(), self.stats
        best, bound, start, n_stale = None, np.inf, None, 0
        for number in range(self.max_rounds):
            stats["master"] += 1
            found = master.solve()
            # the limit for the nodes is part of the method for large auctions
            is_finished = master.is_optimal or not self.is_small
            if not is_finished and not master.is_infeasible:
                logger.warning(
                    f"Selection of the blocks stopped early ({master.condition}), "
                    "better results are possible"
                )
            if not found:
                if master.is_infeasible and self.is_small and best is not None:
                    # no selection is left
                    bound = best.welfare
                break
            first = self._solve_dispatch(master.value("active") > 0.5)
            if first is None:
                break
            limit = max(-master.bound, first.welfare)
            if number == 0:
                bound, start = limit, first
            elif self.is_small:
                bound = min(bound, max(limit, best.welfare if best else -np.inf))
            if best is not None and limit <= best.welfare:
                break
            max_tests = MAX_LATER_TESTS if number else MAX_TESTS
            valid = self._improve(first, bound, max_tests)
            n_stale += 1
            if valid is not None and (best is None or valid.welfare > best.welfare):
                best, n_stale = valid, 0
            if best is not None and bound - best.welfare <= self.gap:
                break
            if best is not None and n_stale >= self.max_stale_rounds:
                break
            if stats["lp"] + stats["price"] > self.max_problems:
                break
            if not self._add_cut(master, first, number):
                break
        if best is None:
            # nothing is forced if all indivisible blocks are rejected
            divisible = self._solve_dispatch(book.divisible)
            start = start or divisible
            best = divisible and self._repair(divisible)
            best = best and self._reinsert(best)
        return best, bound, start

    def _improve(
        self, first: Dispatch, bound: float, max_tests: int
    ) -> Dispatch | None:
        """Looks for a valid selection with a high surplus, starting from any selection."""
        repaired = self._repair(first)
        if repaired is None or bound - repaired.welfare <= self.gap:
            return repaired
        results = [self._reinsert(repaired)]
        if bound - results[0].welfare > self.gap:
            other = self._repair(first, strict=True)
            if other is not None:
                results.append(self._reinsert(other))
        best = max(results, key=lambda result: result.welfare)
        if bound - best.welfare > self.gap:
            # starts with the repaired selection, as a better one stops the search too early
            other = self._reinsert(self._exchange(first, repaired, max_tests))
            best = max(best, other, key=lambda result: result.welfare)
        return best

    def _repair(self, dispatch: Dispatch, strict: bool = False) -> Dispatch | None:
        """
        Rejects the block with the largest loss until prices support the selection.

        Args:
            dispatch (Dispatch): The result for any selection.
            strict (bool): Whether divisible blocks have to follow the prices as well. More
                blocks are rejected then, and often others can be reinserted.

        Returns:
            Dispatch | None: The result with supporting prices or None if nothing was found.
        """
        divisible = self.book.divisible
        # blocks whose rejection makes the selection impossible
        needed = np.zeros(self.book.n_binary, dtype=bool)
        while (losses := self._find_losses(dispatch, strict)) is not None:
            best = None
            while best is None:
                losses = np.where(needed, 0.0, np.round(losses, 6))
                if not losses.any():
                    if not (dispatch.active & ~divisible).any():
                        return None
                    # start again without any indivisible block, _improve accepts them again
                    start = self._solve_dispatch(divisible)
                    return start and self._repair(start, strict)
                order = np.argsort(-losses, kind="stable")[:MAX_REJECTIONS]
                for worst in order[losses[order] > 0]:
                    active = dispatch.active.copy()
                    active[worst] = False
                    self._reject_children(active)
                    other = self._solve_dispatch(active)
                    if other is None:
                        needed[worst] = True
                        continue
                    if best is None or other.welfare > best.welfare:
                        best = other
                    # others are only tested if demand is missing without this block
                    if other.penalty <= dispatch.penalty + MIN_IMPROVEMENT:
                        best = other
                        break
            dispatch = best
            self.stats["rejected"] += 1
        return dispatch

    def _reinsert(self, best: Dispatch) -> Dispatch:
        """Accepts rejected blocks in the money if this gives a better valid result."""
        book = self.book
        improved = True
        while improved:
            improved = False
            surplus = book.family_surplus(best.ratio, best.price)[book.binary]
            missed = np.where(best.active, 0.0, surplus)
            missed[missed <= PRICE_TOLERANCE * book.block_size[book.binary]] = 0
            candidates = np.argsort(-np.round(missed, 6), kind="stable")
            candidates = candidates[missed[candidates] > 0][:MAX_REINSERTIONS]
            for candidate in candidates:
                active = best.active.copy()
                active[candidate] = True
                self._reject_children(active)
                if not active[candidate]:
                    continue
                dispatch = self._solve_dispatch(active)
                if (
                    dispatch is None
                    or dispatch.welfare <= best.welfare + MIN_IMPROVEMENT
                ):
                    continue
                # Other prices than the shadow prices are only tested in small auctions, or if
                # just the price limits are the problem.
                is_promising = self.is_small or not self._losses(dispatch).any()
                if self._is_supported(dispatch) or (
                    is_promising and self._find_losses(dispatch) is None
                ):
                    best = dispatch
                    improved = True
                    self.stats["reinserted"] += 1
        return best

    def _reject_children(self, active: np.ndarray) -> None:
        """Rejects blocks with a minimum acceptance ratio whose parents are rejected."""
        book = self.book
        selected = np.ones(book.n_blocks, dtype=bool)
        selected[book.binary] = active
        for level in range(1, book.n_levels + 1):
            blocks = np.flatnonzero(book.level == level)
            selected[blocks] &= selected[book.parent[blocks]]
        active &= selected[book.binary] | book.divisible

    def _add_cut(self, master: Problem, dispatch: Dispatch, number: int) -> bool:
        """
        Excludes a selection of the master problem which has no supporting prices.

        In small auctions, only this selection is excluded. In large auctions, one of the losing
        blocks has to be rejected, as otherwise any small block would be exchanged. Better results
        can be missed (EUPHEMIA, annex B).

        Returns:
            bool: Whether another selection is possible.
        """
        losses = None if self.is_small else self._find_losses(dispatch)
        if losses is not None and losses.any():
            factor = (losses > 0).astype(float)
        else:
            factor = np.where(dispatch.active, 1.0, -1.0)
            # the result does not change if a block without accepted volume is rejected
            unused = dispatch.ratio[self.book.binary] <= RATIO_TOLERANCE
            factor[dispatch.active & unused] = 0.0
        if not factor.any():
            return False
        variable = master.model.variables["active"]
        master.model.add_constraints(
            sparse_dot(sp.coo_array(factor[None, :]), variable, "cut")
            <= (factor > 0).sum() - 1,
            name=f"cut_{number}",
        )
        return True

    def _without_losses(self, dispatch: Dispatch) -> Dispatch:
        """Rejects the blocks which make a loss at prices cut off at the price limits."""
        book = self.book
        needed = np.zeros(book.n_binary, dtype=bool)
        while True:
            price = np.clip(dispatch.price, *self.limits)
            losses = self._block_losses(dispatch, price)[book.binary]
            losses[needed] = 0
            if not losses.any():
                return dispatch
            worst = int(np.argmax(losses))
            active = dispatch.active.copy()
            active[worst] = False
            self._reject_children(active)
            changed = self._solve_dispatch(active)
            if changed is None:
                needed[worst] = True
            else:
                dispatch = changed

    # ---------------------------------------- local search in large auctions

    def _exchange(self, start: Dispatch, best: Dispatch, max_tests: int) -> Dispatch:
        """
        Searches for valid selections with a higher surplus than the best one so far.

        In a selection without supporting prices, one of the losing blocks has to be rejected,
        possibly in exchange for a similar one. In a valid selection, rejected blocks which are
        in the money are accepted again. The search continues with the selection which has the
        highest surplus after subtracting a part of the losses.

        Args:
            start (Dispatch): The selection of the master problem without supporting prices.
            best (Dispatch): The best valid result so far.
            max_tests (int): Maximum number of selections tested.

        Returns:
            Dispatch: The best valid result.
        """
        counter = itertools.count()

        def entry(dispatch: Dispatch) -> tuple:
            loss = self._losses(dispatch)
            score = dispatch.welfare - LOSS_WEIGHT * loss.sum()
            return -score, next(counter), dispatch, loss

        queue = [entry(best), entry(start)]
        heapq.heapify(queue)
        seen = {start.active.tobytes(), best.active.tobytes()}
        tests = 0
        while queue and tests < max_tests:
            _, _, current, loss = heapq.heappop(queue)
            if current.welfare < best.welfare:
                continue
            for old, new in self._find_changes(current, loss):
                active = current.active.copy()
                active[old] = False
                active[new] = True
                self._reject_children(active)
                if active.tobytes() in seen:
                    continue
                seen.add(active.tobytes())
                tests += 1
                dispatch = self._solve_dispatch(active)
                if (
                    dispatch is None
                    or dispatch.welfare <= best.welfare + MIN_IMPROVEMENT
                ):
                    continue
                if self._is_supported(dispatch):
                    best = dispatch
                    self.stats["exchanged"] += 1
                heapq.heappush(queue, entry(dispatch))
        return best

    def _find_changes(
        self, dispatch: Dispatch, loss: np.ndarray
    ) -> list[tuple[list, list]]:
        """
        Proposes changes of a selection.

        Args:
            dispatch (Dispatch): The result for the selection.
            loss (np.ndarray): Loss of each binary block in €.

        Returns:
            list[tuple[list, list]]: Blocks to reject and blocks to accept instead.
        """
        book = self.book
        # surplus of each binary block in € for a ratio of 1
        value = book.family_surplus(dispatch.ratio, dispatch.price)[book.binary]
        losing = np.flatnonzero(loss)
        if len(losing):
            order = np.argsort(value[losing], kind="stable")[: CHANGES // 2]
            changes = [([block], []) for block in losing[order]]
            return changes + self._find_exchanges(dispatch, loss, value)
        in_money = value > PRICE_TOLERANCE * book.block_size[book.binary]
        missed = np.flatnonzero(~dispatch.active & in_money)
        missed = missed[np.argsort(-value[missed], kind="stable")[:CHANGES]]
        return [([], [block]) for block in missed]

    def _find_exchanges(
        self, dispatch: Dispatch, loss: np.ndarray, value: np.ndarray
    ) -> list[tuple[list, list]]:
        """
        Proposes to reject one accepted block and to accept up to one other instead.

        For each product, the bid curve tells how much volume has to be removed, so that the
        price changes enough to cover the losses. Exchanges which remove only slightly more
        than this volume keep most of the surplus, if no demand is missing in other products.
        """
        book = self.book
        # with all children, e.g. the whole output of a power plant and not only the minimum
        family = book.families(book.children, np.ones(len(book.children)))
        volume = sp.csc_array((book.block_volume @ family.T)[:, book.binary])
        # only blocks of one direction, supply needs a higher price and demand a lower one
        side = np.sign(np.asarray(volume.sum(axis=0)))
        direction = 1.0 if side @ loss >= 0 else -1.0
        losing = np.flatnonzero((loss > 0) & (side == direction))
        accepted = np.flatnonzero(dispatch.active & (side == direction))
        rejected = np.flatnonzero(~dispatch.active & (side == direction))
        if not len(losing):
            return []
        # an additional block without volume stands for no replacement
        none = book.n_binary
        volume = sp.csc_array(sp.hstack([volume, sp.csc_array((book.n_rows, 1))]))
        value = np.r_[value, 0.0]
        group = self.exchange.price_groups(dispatch.flow)
        lost = volume[:, losing].tocoo()
        necessary = self._necessary_volume(
            dispatch, group, direction, lost, loss[losing]
        )
        # MW of supply in each group which are not accepted
        rows, rest, _ = self._open_children(dispatch)
        rows = np.r_[book.step_row, rows]
        steps = np.where(book.step_sign > 0, book.step_volume - dispatch.step, 0)
        rest = np.r_[steps, np.maximum(rest, 0)]
        spare = np.bincount(group[rows], rest, minlength=len(necessary))

        penalty = CURTAILMENT_PENALTY * (self.limits[1] - self.limits[0])
        proposals: dict[tuple, float] = {}
        groups = np.unique(group[lost.row])
        for number in groups[np.argsort(necessary[groups], kind="stable")][:GROUPS]:
            rows = np.flatnonzero(group == number)
            amount = np.abs(np.asarray(volume[rows].sum(axis=0)))
            old = accepted[amount[accepted] > necessary[number]]
            old = old[np.argsort(value[old], kind="stable")][:CANDIDATES]
            new = rejected[amount[rejected] > 0]
            new = np.r_[new[np.argsort(-value[new], kind="stable")][:CANDIDATES], none]
            excess = amount[old][:, None] - amount[new] - necessary[number]
            # the block lasts longer than this product, a quarter of the auction is assumed
            duration = book.row_hours[rows[0]] * book.n_products / 4
            score = value[new] - value[old][:, None]
            score = score - REPLACEMENT_COST * duration * excess
            if direction > 0:
                score = score - self._shortage(volume, group, spare, old, new) * penalty
            score[excess <= 0] = -np.inf
            for best in np.argsort(-score, axis=None, kind="stable")[:CHANGES]:
                i, j = np.unravel_index(best, score.shape)
                if np.isfinite(score[i, j]):
                    key = (int(old[i]), int(new[j]))
                    proposals[key] = max(proposals.get(key, -np.inf), score[i, j])
        ranked = sorted(proposals, key=lambda key: (-proposals[key], key))
        return [
            ([old], [new] if new != none else []) for old, new in ranked[: 2 * CHANGES]
        ]

    def _shortage(self, volume, group, spare, old, new) -> np.ndarray:
        """
        Estimates the missing supply in all products after an exchange.

        Args:
            volume (sp.csc_array): Volume of each binary block with its children.
            group (np.ndarray): Group of rows with the same price for each row.
            spare (np.ndarray): Available supply of each group in MW.
            old (np.ndarray): Blocks which are rejected.
            new (np.ndarray): Blocks which are accepted instead.

        Returns:
            np.ndarray: The missing energy in MWh, shape (old, new).
        """
        book = self.book
        select = sp.csr_array(
            (np.ones(book.n_rows), (group, np.arange(book.n_rows))),
            shape=(len(spare), book.n_rows),
        )
        hours = np.zeros(len(spare))
        hours[group] = book.row_hours
        lost = (select @ volume[:, old]).tocsc()
        added = (select @ volume[:, new]).tocsr()
        result = np.zeros((len(old), len(new)))
        for i in range(len(old)):
            missing = lost[:, [i]].toarray()[:, 0] - spare
            used = np.flatnonzero(missing > 0)
            rest = np.maximum(missing[used][:, None] - added[used].toarray(), 0)
            result[i] = hours[used] @ rest
        return result

    def _necessary_volume(
        self, dispatch: Dispatch, group, direction: float, lost, loss: np.ndarray
    ) -> np.ndarray:
        """
        Returns the volume in MW which has to be removed so that prices cover the losses.

        Args:
            dispatch (Dispatch): A selection without supporting prices.
            group (np.ndarray): Group of rows with the same price for each row.
            direction (float): 1 if the price has to rise and -1 if it has to fall.
            lost (sp.coo_array): Volumes of the losing blocks.
            loss (np.ndarray): Losses of these blocks in €.
        """
        book = self.book
        energy = np.abs(lost.data) * book.row_hours[lost.row]
        needed = np.zeros(group.max() + 1)
        np.maximum.at(
            needed, group[lost.row], loss[lost.col] / np.maximum(energy, 1e-9)
        )

        # volume of the orders which react before the price has changed that much
        rows, open_volume, prices = self._open_children(dispatch)
        rows, prices = np.r_[book.step_row, rows], np.r_[book.step_price, prices]
        same_side = book.step_sign == direction
        steps = np.where(same_side, book.step_volume - dispatch.step, dispatch.step)
        rest = np.r_[steps, np.maximum(direction * open_volume, 0)]
        distance = direction * (prices - dispatch.price[rows])
        reacts = (distance >= -PRICE_TOLERANCE) & (distance < needed[group[rows]])
        return np.bincount(group[rows], reacts * rest, minlength=len(needed))

    def _open_children(self, dispatch: Dispatch) -> tuple:
        """
        Finds the volume of divisible children which can still be accepted, like single orders.

        Returns:
            tuple: Row, volume in MW and price in €/MWh of each entry.
        """
        book = self.book
        volume = book.block_volume.tocoo()
        is_child = (book.min_ratio[volume.col] == 0) & (book.parent[volume.col] >= 0)
        rows, blocks = volume.row[is_child], volume.col[is_child]
        rest = np.maximum(
            dispatch.ratio[book.parent[blocks]] - dispatch.ratio[blocks], 0
        )
        return rows, volume.data[is_child] * rest, book.block_price[blocks]

    # ------------------------------------------ volumes which are not unique

    def _share_volumes(
        self, dispatch: Dispatch, price: np.ndarray, element_price: np.ndarray
    ) -> None:
        """
        Selects volumes and flows if several of them fit to the prices.

        Only orders at the money, flows between zones with the same price, and net positions of
        the flow-based regions can change:

        1. The accepted volume is maximized.
        2. The rejected shares of orders with the same price are made as equal as the network
           allows, which also shares the curtailment of price-taking orders between the zones.
        3. The flows on lines are minimized (EUPHEMIA, section 7.9).

        Args:
            dispatch (Dispatch): The dispatch, its volumes and flows are changed.
            price (np.ndarray): Price of each row in €/MWh.
            element_price (np.ndarray): Shadow price of each critical element in €/MWh.
        """
        exchange = self.exchange
        flows, steps, side = self._find_alternatives(price)
        # Without a circle, the balance of each zone gives all flows and net positions. A
        # flow-based region is like one node which is connected with all of its zones.
        n_nodes = exchange.n_rows + exchange.region.shape[0]
        n_parts = exchange.connected(flows).max(initial=-1) + 1
        has_circle = len(flows) + exchange.n_positions > n_nodes - n_parts
        if not len(steps) and not has_circle:
            return
        positions = exchange.n_flows + np.arange(exchange.n_positions)
        columns = np.r_[flows, positions]
        volume = self.book.step_volume[steps]
        # price-taking orders keep the volume which the rules for curtailment give them
        minimum = np.minimum(dispatch.step_minimum, dispatch.step)[steps]
        # elements with a shadow price stay at their limit
        full = np.flatnonzero(element_price > PRICE_TOLERANCE)
        model = linopy.Model(sparse=True)
        # the balance of each row stays the same
        parts, costs, balance = [], [], np.zeros(self.book.n_rows)
        if len(steps):
            parts.append(self._add_steps(model, dispatch, steps, minimum))
            balance += self.book.step_matrix[:, steps] @ dispatch.step[steps]
            costs.append(-model.variables["step"].sum())
            costs.append(self._add_shares(model, side, volume))
        if len(columns):
            parts.append(self._add_exchange(model, columns, full))
            balance -= exchange.export[:, columns] @ dispatch.flow[columns]
        if len(flows):
            costs.append(self._add_flow_sizes(model, len(flows)))
        model.add_constraints(total(parts) == data(balance, "row"), name="balance")
        model.add_objective(total(costs))
        problem = Problem(model, self.solver_name, self.solver_options)

        # Orders behind a congestion have the largest rejected share. They are fixed, so that
        # the shares of the others can be made equal in the next step.
        is_open = np.ones(len(steps), dtype=bool)
        for _ in range(MAX_SHARING_ROUNDS):
            if not problem.solve():
                logger.debug("Volumes at the money are not shared equally")
                return
            if len(columns):
                dispatch.flow[columns] = problem.value("exchange")
            if not len(steps):
                return
            values = problem.value("step")
            dispatch.step[steps] = values
            rejected = 1 - values / np.maximum(volume, VOLUME_TOLERANCE)
            shadow_price = np.abs(problem.dual("limit"))
            is_open &= ~self._find_largest(
                side, is_open, rejected, shadow_price / volume
            )
            if not (is_open & (rejected > RATIO_TOLERANCE)).any():
                return
            model.variables["step"].update(
                lower=data(np.where(is_open, minimum, values), "step"),
                upper=data(np.where(is_open, volume, values), "step"),
            )
            # fixed orders do not count for the largest share any more
            model.constraints["limit"].update(rhs=data(is_open.astype(float), "limit"))

    def _find_alternatives(
        self, price: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Finds the flows and orders which can change without a change of the prices.

        Returns:
            tuple[np.ndarray, np.ndarray, np.ndarray]: The flows, the steps, and the number of the
            group in which each of these steps shares the curtailment.
        """
        book, exchange, row = self.book, self.exchange, self.book.step_row
        difference = np.abs(price[exchange.flow_from] - price[exchange.flow_to])
        flows = np.flatnonzero(difference <= 2 * PRICE_TOLERANCE)
        # a single order at the money has no alternative
        linked = exchange.connected(flows)
        at_money = np.abs(price[row] - book.step_price) <= 2 * PRICE_TOLERANCE
        number = np.bincount(linked[row[at_money]], minlength=book.n_rows)
        steps = np.flatnonzero(at_money & (number[linked[row]] > 1))
        # Orders share the curtailment if their zones are linked and have the same price. Supply
        # and demand of each of these groups have their own largest rejected share.
        order = np.lexsort((price, linked))
        is_new = (np.diff(linked[order]) != 0) | (
            np.diff(price[order]) > 2 * PRICE_TOLERANCE
        )
        group = np.zeros(book.n_rows, dtype=int)
        group[order] = np.r_[0, np.cumsum(is_new)]
        side = 2 * group[row[steps]] + (book.step_sign[steps] > 0)
        return flows, steps, np.unique(side, return_inverse=True)[1]

    def _find_largest(self, side, is_open, rejected, shadow_price) -> np.ndarray:
        """
        Finds the orders with the largest rejected share of their group.

        Other orders can have the same share by chance, but only the shares with a shadow price
        can not be smaller.

        Args:
            side (np.ndarray): Number of the group of each order.
            is_open (np.ndarray): Whether the share of each order can still change.
            rejected (np.ndarray): Rejected share of each order.
            shadow_price (np.ndarray): Shadow price of the share for each MW of the order.
        """
        n_sides = side.max() + 1
        largest = np.zeros(n_sides)
        np.maximum.at(largest, side[is_open], rejected[is_open])
        fixed = is_open & (rejected >= largest[side] - RATIO_TOLERANCE)
        # the costs of the flows also lead to small shadow prices
        necessary = fixed & (shadow_price > SHARE_WEIGHT / 5)
        known = np.bincount(side[necessary], minlength=n_sides) > 0
        return fixed & (necessary | ~known[side])

    def _add_steps(self, model: linopy.Model, dispatch: Dispatch, steps, minimum):
        """Adds the volumes of orders at the money and returns their part of the balance."""
        book = self.book
        step = model.add_variables(
            lower=data(minimum, "step"),
            upper=data(book.step_volume[steps], "step"),
            coords=index(len(steps), "step"),
            name="step",
        )
        # The surplus stays the same. Orders within the tolerance of the price can be slightly out
        # of the money, and not all exchanges are equally good if a price is cut off.
        low, high = self.limits
        value = book.step_sign * book.step_price * book.row_hours[book.step_row]
        value = value[steps] / max(high - low, 1.0)
        costs = sparse_dot(sp.coo_array(value[None, :]), step, "surplus")
        present = data([value @ dispatch.step[steps]], "surplus")
        model.add_constraints(costs <= present, name="surplus")
        return sparse_dot(book.step_matrix[:, steps], step, "row")

    def _add_shares(self, model: linopy.Model, side: np.ndarray, volume: np.ndarray):
        """Adds the largest rejected share of each group and returns its costs."""
        n, n_sides = len(side), side.max() + 1
        share = model.add_variables(
            lower=0, upper=1, coords=index(n_sides, "side"), name="share"
        )
        ratio = sp.diags_array(1 / np.maximum(volume, VOLUME_TOLERANCE))
        accepted = sparse_dot(ratio, model.variables["step"], "limit")
        select = sp.coo_array((np.ones(n), (np.arange(n), side)), shape=(n, n_sides))
        model.add_constraints(
            accepted + sparse_dot(select, share, "limit") >= 1,
            name="limit",
            freeze=False,  # changed in each round
        )
        weight = SHARE_WEIGHT * np.bincount(side, weights=volume, minlength=n_sides)
        return (data(weight, "side") * share).sum()

    def _add_exchange(self, model: linopy.Model, columns, full):
        """Adds the flows and net positions and returns their part of the balance."""
        exchange = self.exchange
        flow = model.add_variables(
            lower=data(exchange.lower[columns], "column"),
            upper=data(exchange.upper[columns], "column"),
            coords=index(len(columns), "column"),
            name="exchange",
        )
        self._add_flow_based(model, flow, columns, full)
        return sparse_dot(-exchange.export[:, columns], flow, "row")

    def _add_flow_sizes(self, model: linopy.Model, n: int):
        """Adds the size of the first flows and returns its costs."""
        flow = model.variables["exchange"]
        size = model.add_variables(lower=0, coords=index(n, "line"), name="size")
        select = sp.eye_array(flow.size, format="csr")[:n]
        line = sparse_dot(select, flow, "line")
        model.add_constraints(size - line >= 0, name="forward")
        model.add_constraints(size + line >= 0, name="reverse")
        return FLOW_WEIGHT * size.sum()
