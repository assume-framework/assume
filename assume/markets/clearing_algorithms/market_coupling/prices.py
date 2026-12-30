# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

"""
Price problem of the market coupling.

Prices support a dispatch if each order gets the best result it can have at these prices. The
conditions follow from the optimality conditions of the dispatch problem. Two versions are used:

- *Market rules*: single orders follow the prices exactly and no accepted block makes a loss.
  Blocks may be rejected or partially accepted although they are in the money (EUPHEMIA, 5.4).
- *Strict*: divisible blocks and accepted ratios between the limits follow the prices like
  single orders. Such prices are preferred, but they do not always exist within the price limits
  of the market.
"""

import logging

import linopy
import numpy as np
import scipy.sparse as sp

from assume.markets.clearing_algorithms.market_coupling.data import (
    RATIO_TOLERANCE,
    VOLUME_TOLERANCE,
    Dispatch,
    Exchange,
    OrderBook,
)
from assume.markets.clearing_algorithms.market_coupling.solver import (
    Problem,
    data,
    index,
    sparse_dot,
)

logger = logging.getLogger(__name__)

# €/MWh, smaller differences of prices and losses of blocks are ignored
PRICE_TOLERANCE = 1e-3
# €/MWh, for the prices given by single orders and the network. The tolerance above would add up
# over several congested lines, and allow a flow to a lower price.
EXACT_TOLERANCE = 1e-5


class PriceProblem:
    """
    Conditions for prices which support a dispatch.

    The variables are the prices of the price groups and additional shadow prices: of full
    exclusive groups, of links to rejected divisible parents, and of the flow-based region.

    Args:
        book (OrderBook): The orders.
        exchange (Exchange): The network.
        limits (tuple[float, float]): Minimum and maximum price of the market in €/MWh.
        dispatch (Dispatch): The dispatch.
        caps (np.ndarray): 1 or -1 for rows of the flow-based regions whose price is cut off at
            the maximum or minimum, although the critical elements would need a price outside of
            the limits. 0 for all others.
        is_fixed (bool): Whether these rows have the price at the limit. Otherwise they can have
            it, which is only used for ``find_needed_caps``.
        solver_name (str): Name of the solver.
        solver_options (dict): Options of the solver.
    """

    def __init__(
        self,
        book: OrderBook,
        exchange: Exchange,
        limits: tuple[float, float],
        dispatch: Dispatch,
        caps: np.ndarray,
        is_fixed: bool,
        solver_name: str,
        solver_options: dict,
    ):
        self.book, self.exchange, self.limits = book, exchange, limits
        self.dispatch = dispatch
        self.solver_name, self.solver_options = solver_name, solver_options
        self.group = exchange.price_groups(dispatch.flow)
        self.n_groups = self.group.max() + 1
        self.to_group = sp.csr_array(
            (np.ones(book.n_rows), (np.arange(book.n_rows), self.group)),
            shape=(book.n_rows, self.n_groups),
        )
        self.extra_lower: list[float] = []
        self._parts: list[dict] = []
        self._add_steps()
        if book.n_blocks:
            self._add_blocks()
        self._add_lines()
        self._add_flow_based(caps, is_fixed)
        self._join()

    # --------------------------------------------------------- conditions

    def _add_rows(
        self,
        matrix,
        lower,
        upper,
        extra=None,
        strict=False,
        owner=None,
        size=None,
        tolerance=PRICE_TOLERANCE,
    ) -> None:
        """
        Adds conditions ``lower <= matrix @ price + extra @ shadow_price <= upper``.

        Args:
            matrix: Factors of the prices of all rows (zone and product).
            lower (np.ndarray): Lower limits.
            upper (np.ndarray): Upper limits.
            extra (list[tuple]): Factors of additional variables as (row, variable, factor).
            strict (bool): Whether the conditions are not part of the market rules.
            owner (np.ndarray): Binary block whose loss can make the condition impossible.
            size (np.ndarray): Energy in MWh for the losses in €.
            tolerance (float): Accepted error in €/MWh.
        """
        n = matrix.shape[0]
        if n:
            self._parts.append(
                {
                    "matrix": sp.csr_array(matrix) @ self.to_group,
                    "lower": np.asarray(lower, dtype=float),
                    "upper": np.asarray(upper, dtype=float),
                    "extra": extra or [],
                    "strict": np.full(n, strict),
                    "owner": np.full(n, -1) if owner is None else owner,
                    "size": np.zeros(n) if size is None else size,
                    "tolerance": np.full(n, tolerance),
                }
            )

    def _add_variable(self, lower: float = 0.0) -> int:
        self.extra_lower.append(lower)
        return len(self.extra_lower) - 1

    def _add_steps(self) -> None:
        """Accepted supply needs a price of at least its own, rejected supply at most."""
        book, step = self.book, self.dispatch.step
        full = step >= book.step_volume - VOLUME_TOLERANCE
        empty = step <= VOLUME_TOLERANCE
        # steps smaller than the tolerance have no effect on the prices
        relevant = ~(full & empty)
        supply = book.step_sign > 0
        # range of the prices of each row, and of each group of rows with the same price
        low, high = np.full(book.n_rows, -np.inf), np.full(book.n_rows, np.inf)
        lower = relevant & np.where(supply, ~empty, ~full)
        upper = relevant & np.where(supply, ~full, ~empty)
        np.maximum.at(low, book.step_row[lower], book.step_price[lower])
        np.minimum.at(high, book.step_row[upper], book.step_price[upper])
        self.low = np.full(self.n_groups, -np.inf)
        self.high = np.full(self.n_groups, np.inf)
        np.maximum.at(self.low, self.group, low)
        np.minimum.at(self.high, self.group, high)
        self._set_target(low, high)

    def _set_target(self, low: np.ndarray, high: np.ndarray) -> None:
        """
        Sets the wanted price of each group and its weight (EUPHEMIA, annex C.2).

        The wanted price of a zone is the middle between its next single orders which would be
        accepted or rejected, or the limits of the market. This needs orders of both sides.
        Other zones have no influence on the prices, like satellite zones in EUPHEMIA. This also
        holds for virtual hubs. If there is a choice, a zone with only supply or only demand gets
        the price of the zones it is connected with. If it does not trade, its best order sets the
        price, and it is 0 €/MWh without any order.

        Args:
            low (np.ndarray): Lower end of the price range of each row by its single orders.
            high (np.ndarray): Upper end of these ranges.
        """
        book, exchange, (minimum, maximum) = self.book, self.exchange, self.limits

        def add_up(values):
            return np.bincount(self.group, weights=values, minlength=self.n_groups)

        def middle(low, high):
            return (np.maximum(low, minimum) + np.minimum(high, maximum)) / 2

        has_supply, has_demand = np.zeros((2, book.n_rows), dtype=bool)
        has_supply[book.step_row[book.step_sign > 0]] = True
        has_demand[book.step_row[book.step_sign < 0]] = True
        weight = np.where(has_supply & has_demand, book.row_hours, 0.0)
        self.weight = add_up(weight)
        has_both = self.weight > 0
        self.target = middle(self.low, self.high)
        wanted = add_up(weight * middle(low, high))
        self.target[has_both] = wanted[has_both] / self.weight[has_both]

        has_low, has_high = np.isfinite(self.low), np.isfinite(self.high)
        is_one_sided = has_low ^ has_high
        end = np.where(has_low, self.low, self.high)
        steps = np.bincount(book.step_row, self.dispatch.step, minlength=book.n_rows)
        has_steps = add_up(steps) > VOLUME_TOLERANCE
        blocks = add_up(abs(book.block_volume) @ self.dispatch.ratio)
        has_blocks = blocks > VOLUME_TOLERANCE

        # as close as possible to the prices of the connected zones with orders of both sides,
        # or in the middle of all ends if there is no such zone
        capacity = exchange.upper - exchange.lower
        connected = exchange.connected(capacity[: exchange.n_flows] > VOLUME_TOLERANCE)
        area = np.zeros(self.n_groups, dtype=int)
        area[self.group] = connected
        follows = ~has_both & is_one_sided & has_steps & ~has_blocks
        has_middle = np.bincount(area, weights=self.weight)[area] > 0
        ends = np.bincount(area[follows], end[follows], minlength=area.max() + 1)
        number = np.bincount(area[follows], minlength=area.max() + 1)
        mean = (ends / np.maximum(number, 1))[area]
        other = np.where(has_middle, np.where(has_low, maximum, minimum), mean)
        self.target[follows] = other[follows]

        is_idle = ~has_both & ~(has_steps | has_blocks) & ~(has_low & has_high)
        self.target[is_idle] = np.where(is_one_sided, end, 0.0)[is_idle]

    def _add_blocks(self) -> None:
        book, ratio = self.book, self.dispatch.ratio
        divisible = book.min_ratio == 0
        active = np.ones(book.n_blocks, dtype=bool)
        active[book.binary] = self.dispatch.active
        parent_ratio = np.where(book.parent >= 0, ratio[book.parent], 1.0)
        accepted = active & (ratio > RATIO_TOLERANCE)
        full = ratio >= 1 - RATIO_TOLERANCE
        tied = np.zeros(book.n_blocks, dtype=bool)
        tied[book.tied(ratio)] = True
        self._add_losses(accepted)

        # family of each block: the block and all children accepted with the same ratio
        blocks = np.flatnonzero(tied)
        family = book.families(blocks, np.ones(len(blocks)))
        energy = sp.csr_array(family @ book.block_energy.T)
        cost = family @ book.block_cost
        size = family @ book.block_size
        scale = 1 / np.where(size > 0, size, 1.0)

        # shadow prices of exclusive groups which are full
        total = book.groups @ np.where(active, ratio, 0.0)
        full_groups = np.flatnonzero(total >= 1 - RATIO_TOLERANCE)
        variables = {group: self._add_variable() for group in full_groups}
        membership = sp.csr_array(family @ book.groups[full_groups].T)
        in_full_group = membership.sum(axis=1) > 0

        def add(chosen, has_lower, has_upper, terms=()):
            """Compares the prices with the costs of the chosen families."""
            entries = membership[chosen].tocoo()
            terms = list(terms)
            for row, number, n in zip(entries.row, entries.col, entries.data):
                variable = variables[full_groups[number]]
                terms.append((row, variable, -n * scale[chosen[row]]))
            limit = cost[chosen] * scale[chosen]
            self._add_rows(
                sp.diags_array(scale[chosen]) @ energy[chosen],
                limit if has_lower else np.full(len(chosen), -np.inf),
                limit if has_upper else np.full(len(chosen), np.inf),
                terms,
                strict=True,
                size=size[chosen],
            )

        # accepted blocks are at least as good as the others of their group
        at_minimum = ~divisible & (ratio <= book.min_ratio + RATIO_TOLERANCE)
        chosen = accepted & ~at_minimum & in_full_group & (size > 0)
        add(np.flatnonzero(chosen), has_lower=True, has_upper=False)

        # partially accepted blocks are at the money
        chosen = accepted & ~full & ~tied & (size > 0)
        add(np.flatnonzero(chosen), has_lower=False, has_upper=True)

        # rejected divisible blocks are not in the money, together with their children
        rejected = divisible & active & (ratio <= RATIO_TOLERANCE)
        chosen = rejected & (parent_ratio > RATIO_TOLERANCE) & (size > 0)
        children = book.children[rejected[book.children]]
        waiting = children[rejected[book.parent[children]]]
        chosen[waiting] = True
        chosen = np.flatnonzero(chosen)
        position = {block: row for row, block in enumerate(chosen)}
        terms = []
        for block in waiting:
            # the gain of the child is part of the gain of its parent
            gain, parent = self._add_variable(), book.parent[block]
            terms.append((position[block], gain, -scale[block]))
            if parent in position:
                terms.append((position[parent], gain, scale[parent]))
        add(chosen, has_lower=False, has_upper=True, terms=terms)

    def _add_losses(self, accepted: np.ndarray) -> None:
        """
        No accepted block makes a loss, but the surplus of accepted children can cover it.

        Losses of the children do not count for their parent (EUPHEMIA, 5.4.1). This does not need
        another condition, as the children are not allowed to make a loss either.

        Args:
            accepted (np.ndarray): Whether each block is accepted.
        """
        book, ratio = self.book, self.dispatch.ratio
        children = book.children[accepted[book.children]]
        share = book.share_of_parent(children, ratio)
        family = book.families(children, share)
        size = family @ book.block_size
        chosen = np.flatnonzero(accepted & (size > 0))
        scale = 1 / size[chosen]
        # Divisible blocks have no number. They only make a loss if the price limits do not allow
        # other prices.
        number = np.full(book.n_blocks, -1)
        number[book.binary] = np.arange(book.n_binary)
        self._add_rows(
            sp.diags_array(scale) @ sp.csr_array(family @ book.block_energy.T)[chosen],
            (family @ book.block_cost)[chosen] * scale,
            np.full(len(chosen), np.inf),
            owner=number[chosen],
            size=size[chosen],
        )

    def _add_lines(self) -> None:
        """A congested line only leads to a higher price at the end of the flow."""
        exchange = self.exchange
        n = exchange.n_flows
        flow = self.dispatch.flow[:n]
        at_max = flow >= exchange.upper[:n] - VOLUME_TOLERANCE
        at_min = flow <= exchange.lower[:n] + VOLUME_TOLERANCE
        lines = np.flatnonzero(at_max ^ at_min)
        sign = np.where(at_max[lines], 1.0, -1.0)
        rows = np.arange(len(lines))
        matrix = sp.csr_array(
            (
                np.r_[sign, -sign],
                (
                    np.r_[rows, rows],
                    np.r_[exchange.flow_to[lines], exchange.flow_from[lines]],
                ),
            ),
            shape=(len(lines), self.book.n_rows),
        )
        high = np.full(len(lines), np.inf)
        self._add_rows(matrix, np.zeros(len(lines)), high, tolerance=EXACT_TOLERANCE)

    def _add_flow_based(self, caps: np.ndarray, is_fixed: bool) -> None:
        """
        The prices of flow-based zones differ by the use of the critical elements.

        For each balance and product:
        price of zone = common price - sum(PTDF * shadow price of element)

        With caps, some rows have the maximum price instead of a higher price given by this
        equation, or the minimum price instead of a lower one.
        """
        self.caps = caps
        # variable and direction of the part which is cut off, for each group
        self.excess: dict[int, tuple[int, int]] = {}
        for row in np.flatnonzero(caps):
            group, side = int(self.group[row]), int(caps[row])
            if group in self.excess:
                continue
            self.excess[group] = (self._add_variable(), side)
            if is_fixed:
                limit = self.limits[1] if side > 0 else self.limits[0]
                self.low[group] = max(self.low[group], limit)
                self.high[group] = min(self.high[group], limit)
        exchange = self.exchange
        self.element_variable: dict[int, int] = {}
        binding = exchange.binding_elements(self.dispatch.flow)
        n_products = self.book.n_products
        for number in exchange.congested_balances(binding):
            common = self._add_variable(-np.inf)
            positions = np.flatnonzero(exchange.position_balance == number)
            rows, zones = exchange.position_row[positions], positions // n_products
            terms = [(row, common, -1.0) for row in range(len(rows))]
            same = exchange.element_product[binding] == number % n_products
            for element in map(int, binding[same]):
                factors = exchange.ptdf[element, zones]
                if factors.any() and element not in self.element_variable:
                    self.element_variable[element] = self._add_variable()
                terms += [
                    (int(row), self.element_variable[element], factors[row])
                    for row in np.flatnonzero(factors)
                ]
            for row, group in enumerate(self.group[rows]):
                if group in self.excess:
                    variable, side = self.excess[group]
                    terms.append((row, variable, side))
            matrix = sp.csr_array(
                (np.ones(len(rows)), (np.arange(len(rows)), rows)),
                shape=(len(rows), self.book.n_rows),
            )
            zero = np.zeros(len(rows))
            self._add_rows(matrix, zero, zero, terms, tolerance=EXACT_TOLERANCE)

    def _join(self) -> None:
        """Puts all conditions together."""
        self.n_extra = len(self.extra_lower)
        parts = self._parts
        offsets = np.cumsum([0] + [len(part["lower"]) for part in parts])
        terms = [
            (row + offset, variable, factor)
            for part, offset in zip(parts, offsets)
            for row, variable, factor in part["extra"]
        ]
        shape = (offsets[-1], self.n_extra)
        rows, variables, factors = zip(*terms) if terms else ((), (), ())
        self.extra = sp.csr_array(
            (np.array(factors, dtype=float), (rows, variables)), shape=shape
        )
        empty = sp.csr_array((0, self.n_groups))
        matrix = sp.vstack([empty] + [p["matrix"] for p in parts], format="csr")
        matrix.eliminate_zeros()
        self.matrix = matrix

        def join(name, kind):
            return np.concatenate([np.zeros(0, kind)] + [p[name] for p in parts])

        self.lower, self.upper = join("lower", float), join("upper", float)
        self.strict, self.owner = join("strict", bool), join("owner", int)
        self.size, self.tolerance = join("size", float), join("tolerance", float)

        # range of the prices by single orders and the limits of the market
        low, high = (
            np.maximum(self.low, self.limits[0]),
            np.minimum(self.high, self.limits[1]),
        )
        self.is_possible = not (low > high + EXACT_TOLERANCE).any()
        self.lowest, self.highest = np.minimum(low, high), np.maximum(low, high)
        # minimum missed surplus of the conditions for divisible blocks in €
        self.violation_limit: float | None = None

    # ----------------------------------------------------------- problems

    def _model(self, strict: bool, tolerance, with_owner: bool = True):
        """
        Builds a model with the prices and their conditions.

        Args:
            strict (bool): Whether divisible blocks have to follow the prices.
            tolerance (np.ndarray | float): Accepted error of the conditions in €/MWh.
            with_owner (bool): Whether blocks of the search can not make a loss.

        Returns:
            tuple: The model, the prices and the additional variables or None.
        """
        model = linopy.Model(sparse=True)
        price = model.add_variables(
            lower=data(self.lowest, "group"),
            upper=data(self.highest, "group"),
            coords=index(self.n_groups, "group"),
            name="price",
        )
        extra = None
        if self.n_extra:
            extra = model.add_variables(
                lower=data(self.extra_lower, "extra"),
                coords=index(self.n_extra, "extra"),
                name="extra",
            )
        relaxed = strict and self.violation_limit is not None
        used = ((strict and not relaxed) | ~self.strict) & (
            with_owner | (self.owner < 0)
        )
        for name, limit, sign in (
            ("lower", self.lower, 1.0),
            ("upper", self.upper, -1.0),
        ):
            rows = np.flatnonzero(used & np.isfinite(limit))
            if len(rows):
                value = self._value(rows, price, extra, name, sign)
                limit = (sign * limit - tolerance)[rows]
                model.add_constraints(value >= data(limit, name), name=name)
        if relaxed:
            _, total_violation = self._add_relaxed_strict(model, price, extra)
            model.add_constraints(
                total_violation <= self.violation_limit, name="violation_limit"
            )
        return model, price, extra

    def _add_relaxed_strict(self, model, price, extra):
        """Adds slack variables for strict rows and returns their weighted sum in €."""
        rows = np.flatnonzero(self.strict)
        violation = model.add_variables(
            lower=0, coords=index(len(rows), "relaxed"), name="violation"
        )
        for name, limit, sign in (
            ("relaxed_lower", self.lower, 1.0),
            ("relaxed_upper", self.upper, -1.0),
        ):
            chosen = np.flatnonzero(np.isfinite(limit[rows]))
            if len(chosen):
                value = self._value(rows[chosen], price, extra, name, sign)
                needed = (sign * limit)[rows[chosen]]
                part = sparse_dot(
                    sp.eye_array(len(rows), format="csr")[chosen], violation, name
                )
                model.add_constraints(value + part >= data(needed, name), name=name)
        weights = np.maximum(self.size[rows], 1e-9)
        total_violation = (violation * data(weights, "relaxed")).sum()
        return violation, total_violation

    def _value(self, rows, price, extra, name: str, sign: float = 1.0):
        value = sparse_dot(sign * self.matrix[rows], price, name)
        if extra is not None and self.extra[rows].nnz:
            value = value + sparse_dot(sign * self.extra[rows], extra, name)
        return value

    def smallest_losses(self, strict: bool = False) -> np.ndarray | None:
        """
        Returns the smallest losses for all prices which follow the other market rules.

        Args:
            strict (bool): Whether divisible blocks have to follow the prices.

        Returns:
            np.ndarray | None: The loss of each binary block in €, or None if there are no such
            prices.
        """
        if not self.is_possible:
            return None
        result = np.zeros(self.book.n_binary)
        model, price, extra = self._model(strict, self.tolerance, with_owner=False)
        soft = np.flatnonzero(self.owner >= 0)
        if len(soft):
            loss = model.add_variables(
                lower=0, coords=index(len(soft), "soft"), name="loss"
            )
            value = self._value(soft, price, extra, "soft")
            model.add_constraints(
                value + loss >= data(self.lower[soft], "soft"), name="soft"
            )
            size = np.maximum(self.size[soft], 1e-9)
            model.add_objective((loss * data(size, "soft")).sum())
        else:
            model.add_objective((0 * price).sum())
        problem = Problem(model, self.solver_name, self.solver_options)
        if not problem.solve():
            return None
        if len(soft):
            loss = problem.value("loss")
            relevant = loss > PRICE_TOLERANCE
            np.add.at(result, self.owner[soft][relevant], (loss * size)[relevant])
        return result

    def find_needed_caps(self) -> np.ndarray | None:
        """
        Finds the rows without a price which follows all conditions of the network.

        Returns:
            np.ndarray | None: The caps of these rows and 0 for all others, or None if there are
            no prices.
        """
        if not self.is_possible:
            return None
        variables = [variable for variable, _ in self.excess.values()]
        costs = np.zeros(self.n_extra)
        costs[variables] = 1
        # if possible with prices at which no block makes a loss
        for with_owner in (True, False):
            model, _, extra = self._model(False, self.tolerance, with_owner)
            model.add_objective((extra * data(costs, "extra")).sum())
            problem = Problem(model, self.solver_name, self.solver_options)
            if problem.solve():
                is_used = problem.value("extra")[variables] > EXACT_TOLERANCE
                groups = np.array(list(self.excess))[is_used]
                return np.where(np.isin(self.group, groups), self.caps, 0)
        return None

    def solve(self) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Finds the supporting prices which are closest to the middle of their range.

        Returns:
            tuple[np.ndarray, np.ndarray] | None: The price of each row and the shadow price of
            each critical element in €/MWh, or None if there are no supporting prices.
        """
        if not self.is_possible:
            return None
        result = self._solve(strict=True)
        if result is not None or not self.strict.any():
            return result
        if not self._relax():
            return None
        return self._solve(strict=True) or self._solve(strict=False)

    def _relax(self) -> bool:
        """
        Finds the smallest total missed surplus of the conditions for divisible blocks.

        They can contradict the market rules, e.g. if a block only avoids a loss at a price above
        the costs of a rejected divisible block. Without any of them, the prices of all products
        would lose their upper limit. Keeping only the total budget lets the distance-to-target
        objective pick symmetric and target-closest prices.
        """
        if not self.strict.any():
            return False
        model, price, extra = self._model(False, self.tolerance)
        _, total_violation = self._add_relaxed_strict(model, price, extra)
        model.add_objective(total_violation)
        problem = Problem(model, self.solver_name, self.solver_options)
        if not problem.solve():
            return False
        self.violation_limit = max(float(problem.objective), 0.0) * (1 + 1e-7) + 1e-7
        return True

    def _solve(self, strict: bool) -> tuple[np.ndarray, np.ndarray] | None:
        """Finds the prices with or without the additional conditions, see ``solve``."""
        shadow_price = np.zeros(len(self.exchange.ram))
        wanted = np.clip(self.target, self.lowest, self.highest)
        if self._is_fulfilled(wanted, strict):
            return wanted[self.group], shadow_price
        weight = self.weight if self.weight.any() else np.ones(self.n_groups)
        # The linear problem is a fast check, and the result if the solver does not support
        # quadratic ones. Prices which fulfil the conditions exactly are preferred.
        result = self._closest(wanted, weight, strict, self.tolerance)
        if result is None:
            return None
        for tolerance in (0.0, self.tolerance):
            closest = self._closest(wanted, weight, strict, tolerance, quadratic=True)
            if closest is not None:
                result = closest
                break
        price, extra = self._complete(result, wanted, strict)
        for element, variable in self.element_variable.items():
            shadow_price[element] = extra[variable]
        return price[self.group], shadow_price

    def _complete(self, result: tuple, wanted: np.ndarray, strict: bool) -> tuple:
        """
        Selects the prices of the groups which have no influence on the others.

        If the shadow prices of the critical elements are not unique, the smallest ones are used.
        """
        known = self.weight > 0
        if not known.any():
            known[:] = True
        if known.all() and not self.element_variable:
            return result
        fixed = np.where(known, result[0], np.nan)
        for tolerance in (1e-6, self.tolerance):
            weight = (~known).astype(float)
            other = self._closest(wanted, weight, strict, tolerance, fixed=fixed)
            if other is not None:
                return other
        return result

    def _is_fulfilled(self, price: np.ndarray, strict: bool) -> bool:
        """Returns whether prices meet all conditions, False if this can not be checked."""
        used = strict | ~self.strict
        if self.extra[np.flatnonzero(used)].nnz:
            return False
        value = self.matrix @ price
        error = np.maximum(self.lower - value, value - self.upper)[used]
        return not (error > 1e-6).any()

    def _closest(
        self,
        target: np.ndarray,
        weight: np.ndarray,
        strict: bool,
        tolerance,
        quadratic: bool = False,
        fixed: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """
        Finds the prices with the smallest distance to the target.

        Args:
            target (np.ndarray): Wanted price of each group in €/MWh.
            weight (np.ndarray): Weight of each group.
            strict (bool): Whether divisible blocks have to follow the prices.
            tolerance (np.ndarray | float): Accepted error of the conditions in €/MWh.
            quadratic (bool): Whether the distance is squared.
            fixed (np.ndarray | None): Known prices, nan for the other groups.

        Returns:
            tuple[np.ndarray, np.ndarray] | None: The price of each group and the additional
            variables, or None without a solution.
        """
        model, price, extra = self._model(strict, tolerance)
        if fixed is not None:
            known = np.clip(fixed, self.lowest, self.highest)
            price.update(
                lower=data(np.where(np.isnan(fixed), self.lowest, known), "group"),
                upper=data(np.where(np.isnan(fixed), self.highest, known), "group"),
            )
        if quadratic:
            # weight * (price - target)², without the constant part
            linear = data(-2 * weight * target, "group")
            squares = (data(weight, "group") * price * price).sum()
            model.add_objective(squares + (linear * price).sum())
        else:
            distance = model.add_variables(
                lower=0, coords=index(self.n_groups, "group"), name="distance"
            )
            centre = data(target, "group")
            model.add_constraints(distance - price >= -centre, name="above")
            model.add_constraints(distance + price >= centre, name="below")
            objective = (data(weight, "group") * distance).sum()
            if extra is not None:
                # The smallest shadow prices, if they are not unique. The common price of a
                # flow-based region has no limit, and its value has no meaning.
                size = data(np.isfinite(self.extra_lower).astype(float), "extra")
                objective = objective + 1e-6 * (extra * size).sum()
            model.add_objective(objective)
        try:
            problem = Problem(model, self.solver_name, self.solver_options)
            if not problem.solve():
                return None
        except (ValueError, NotImplementedError):
            logger.debug("Quadratic problems are not supported", exc_info=True)
            return None
        extra = problem.value("extra") if self.n_extra else np.zeros(0)
        return problem.value("price"), extra
