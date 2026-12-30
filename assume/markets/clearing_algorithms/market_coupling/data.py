# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

"""Orders and network of the market coupling as arrays and sparse matrices."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

# acceptance ratios closer to a limit are considered to be at the limit
RATIO_TOLERANCE = 1e-6
# MW, volumes and flows closer to a limit are considered to be at the limit
VOLUME_TOLERANCE = 1e-5
# smaller PTDFs, and smaller differences between those of an element, have no effect
PTDF_TOLERANCE = 1e-6
# parents, children, grandchildren etc. of linked blocks, the limit of EPEX SPOT and Nord Pool
MAX_GENERATIONS = 7


@dataclass
class Network:
    """
    Transmission capacities between the zones of the market.

    Zones can be connected by lines with available transfer capacities (ATC) and by flow-based
    regions. There, the net positions of the zones are limited by critical network elements:
    ``ptdf @ net_position <= ram``. The net position only contains the exchange within the
    region, not the one on lines. The net positions of all zones with the same balance add up to
    zero, i.e. of one region or of one synchronous area within a region.

    Args:
        line_from (np.ndarray): Index of the zone where each line starts.
        line_to (np.ndarray): Index of the zone where each line ends.
        cap_forward (np.ndarray): Capacity from start to end in MW, shape (lines, products).
        cap_reverse (np.ndarray): Capacity from end to start in MW, shape (lines, products).
        fb_zones (np.ndarray): Indices of the zones in the flow-based regions.
        fb_balance (np.ndarray): Number of the balance for each of these zones, one for all if
            None.
        fb_product (np.ndarray): Index of the product for each critical element.
        ptdf (np.ndarray): Share of each net position which flows over the element, shape
            (elements, flow-based zones).
        ram (np.ndarray): Remaining available margin of each element in MW.
    """

    line_from: np.ndarray
    line_to: np.ndarray
    cap_forward: np.ndarray
    cap_reverse: np.ndarray
    fb_zones: np.ndarray | None = None
    fb_balance: np.ndarray | None = None
    fb_product: np.ndarray | None = None
    ptdf: np.ndarray | None = None
    ram: np.ndarray | None = None

    @classmethod
    def empty(cls, n_products: int) -> "Network":
        """Returns a network without lines."""
        none = np.zeros(0, dtype=int)
        return cls(none, none, np.zeros((0, n_products)), np.zeros((0, n_products)))


class Exchange:
    """
    The exchange between the zones as linear problem.

    The variables (columns) are the flows on the lines followed by the net positions of the
    flow-based zones, each for all products. ``export`` contains the export of each zone and
    product (row), ``elements`` the load of the critical elements, and ``region`` the sum of the
    net positions for each balance and product, which has to be zero.
    """

    def __init__(self, network: Network, n_zones: int, n_products: int):
        self.n_rows = n_zones * n_products
        n_lines = len(network.line_from)
        zones = network.fb_zones if network.fb_zones is not None else []
        self.fb_zones = np.asarray(zones, dtype=int)
        n_fb = len(self.fb_zones)
        self.n_flows = n_lines * n_products
        self.n_positions = n_fb * n_products
        self.n_columns = self.n_flows + self.n_positions

        product = np.tile(np.arange(n_products), n_lines)
        start = np.repeat(network.line_from, n_products) * n_products + product
        end = np.repeat(network.line_to, n_products) * n_products + product
        self.flow_from, self.flow_to = start.astype(int), end.astype(int)
        self.lower = np.r_[
            -network.cap_reverse.ravel(), np.full(self.n_positions, -np.inf)
        ]
        self.upper = np.r_[
            network.cap_forward.ravel(), np.full(self.n_positions, np.inf)
        ]

        # row of each net position
        product = np.tile(np.arange(n_products), n_fb)
        self.position_row = np.repeat(self.fb_zones, n_products) * n_products + product
        balance = network.fb_balance
        balance = np.zeros(n_fb) if balance is None else balance
        balance = np.repeat(np.asarray(balance, dtype=int), n_products)
        # number of the balance and product, and row of the first zone with the same one
        self.position_balance = balance * n_products + product
        n_balances = (balance.max(initial=-1) + 1) * n_products
        _, first, inverse = np.unique(
            self.position_balance, return_index=True, return_inverse=True
        )
        self.position_first = self.position_row[first][inverse]
        flows = np.arange(self.n_flows)
        positions = self.n_flows + np.arange(self.n_positions)
        self.export = sp.csr_array(
            (
                np.r_[
                    np.ones(self.n_flows),
                    -np.ones(self.n_flows),
                    np.ones(n_fb * n_products),
                ],
                (
                    np.r_[self.flow_from, self.flow_to, self.position_row],
                    np.r_[flows, flows, positions],
                ),
            ),
            shape=(self.n_rows, self.n_columns),
        )
        self.region = sp.csr_array(
            (np.ones(self.n_positions), (self.position_balance, positions)),
            shape=(n_balances, self.n_columns),
        )
        if n_fb:
            self.element_product = np.asarray(network.fb_product, dtype=int)
            # numerical residues of the calculation of the PTDFs would disturb the solver
            self.ptdf = np.where(
                np.abs(network.ptdf) < PTDF_TOLERANCE, 0.0, network.ptdf
            )
            self.ram = np.asarray(network.ram, dtype=float)
            n_elements = len(self.ram)
            element, zone = np.nonzero(self.ptdf)
            column = self.n_flows + zone * n_products + self.element_product[element]
            self.elements = sp.csr_array(
                (self.ptdf[element, zone], (element, column)),
                shape=(n_elements, self.n_columns),
            )
        else:
            self.element_product = np.zeros(0, dtype=int)
            self.ptdf, self.ram = np.zeros((0, 0)), np.zeros(0)
            self.elements = sp.csr_array((0, self.n_columns))

    def connected(self, lines, positions=slice(None)) -> np.ndarray:
        """
        Finds the zones which are connected for each product.

        Args:
            lines (np.ndarray): The flows which connect zones, as mask or numbers.
            positions (np.ndarray): The net positions whose zones are connected with the others of
                their balance, as mask or numbers. All of them by default.

        Returns:
            np.ndarray: The number of the group for each row (zone and product).
        """
        start = np.r_[self.flow_from[lines], self.position_first[positions]]
        end = np.r_[self.flow_to[lines], self.position_row[positions]]
        shape = (self.n_rows, self.n_rows)
        graph = sp.coo_array((np.ones(len(start)), (start, end)), shape=shape)
        return connected_components(graph, directed=False)[1]

    def is_uncongested(self, flow: np.ndarray) -> np.ndarray:
        """Returns the mask of the flows which are not at a limit."""
        flow, lower, upper = (
            values[: self.n_flows] for values in (flow, self.lower, self.upper)
        )
        return (flow < upper - VOLUME_TOLERANCE) & (flow > lower + VOLUME_TOLERANCE)

    def binding_elements(self, flow: np.ndarray) -> np.ndarray:
        """Returns the critical elements which are at their limit."""
        return np.flatnonzero(self.elements @ flow >= self.ram - VOLUME_TOLERANCE)

    def congested_balances(self, elements: np.ndarray) -> np.ndarray:
        """Returns the balances with zones that use at least one of the critical elements."""
        columns = self.elements[elements].indices
        return np.unique(self.position_balance[columns - self.n_flows])

    def price_groups(self, flow: np.ndarray) -> np.ndarray:
        """Returns the number of the group with the same price for each row."""
        congested = self.congested_balances(self.binding_elements(flow))
        positions = ~np.isin(self.position_balance, congested)
        return self.connected(self.is_uncongested(flow), positions)


class OrderBook:
    """
    Orders of one auction as arrays.

    Single orders of the same zone, product, side and price form one step. Orders with a
    minimum acceptance ratio, a parent, children or an exclusive group are blocks.

    A *row* is a combination of zone and product, sorted by zone. Blocks with a minimum
    acceptance ratio are either rejected or accepted with at least this ratio, the others are
    divisible. The search decides on the *binary* blocks. These are all blocks with a minimum
    acceptance ratio and their ancestors, and others added by ``add_binary``: they can be rejected
    although they are in the money.
    """

    def __init__(
        self,
        orders: list[dict],
        products: list,
        hours: np.ndarray,
        zones: list,
        use_min_ratio: bool = True,
    ):
        if len(set(products)) < len(products):
            raise ValueError("Products with the same start are not supported.")
        self.n_products, self.n_zones = len(products), len(zones)
        self.n_rows = self.n_zones * self.n_products
        # length of the product for each row
        self.row_hours = np.tile(np.asarray(hours, dtype=float), self.n_zones)
        product_index = {start: i for i, start in enumerate(products)}
        zone_index = {zone: i for i, zone in enumerate(zones)}
        order_index = {order["bid_id"]: i for i, order in enumerate(orders)}
        parents = {order.get("parent_bid_id") for order in orders} - {None}
        if parents and len(order_index) < len(orders):
            number = Counter(order["bid_id"] for order in orders)
            names = [parent for parent in parents if number[parent] > 1]
            if names:
                raise ValueError(f"Several orders have the bid_id of a parent: {names}")

        steps: dict[tuple, int] = {}
        volumes: list[float] = []
        blocks: list[dict] = []
        rows, columns, values = [], [], []
        # position of each order in the steps or blocks, -1 if it has no volume
        self.order_step = np.full(len(orders), -1)
        self.order_block = np.full(len(orders), -1)
        for i, order in enumerate(orders):
            zone_row = zone_index[order["node"]] * self.n_products
            volume = order["volume"]
            is_block = (
                isinstance(volume, dict)
                or (use_min_ratio and order.get("min_acceptance_ratio"))
                or order.get("parent_bid_id") is not None
                or order.get("exclusive_group_id") is not None
                or order["bid_id"] in parents
            )
            if is_block:
                if not isinstance(volume, dict):
                    volume = {order["start_time"]: volume}
                for start, value in volume.items():
                    rows.append(zone_row + product_index[start])
                    columns.append(len(blocks))
                    values.append(float(value))
                self.order_block[i] = len(blocks)
                blocks.append(order)
            elif volume != 0:
                row = zone_row + product_index[order["start_time"]]
                key = (row, float(order["price"]), volume > 0)
                step = steps.setdefault(key, len(steps))
                if step == len(volumes):
                    volumes.append(0.0)
                volumes[step] += abs(float(volume))
                self.order_step[i] = step

        self._set_steps(steps, volumes)
        self.n_blocks = len(blocks)
        shape = (self.n_rows, self.n_blocks)
        self._set_blocks(
            blocks, sp.csr_array((values, (rows, columns)), shape=shape), use_min_ratio
        )
        self._read_links(blocks, order_index)
        # MWh
        steps_demand = np.minimum(self.step_sign * self.step_volume, 0)
        steps_demand = steps_demand @ self.row_hours[self.step_row]
        self.demand = -steps_demand - np.minimum(self.block_energy.data, 0).sum()

    def _set_steps(self, steps: dict, volumes: list[float]) -> None:
        """Creates the arrays of the steps, given by row, price and side."""
        self.n_steps = len(steps)
        self.step_row = np.array([key[0] for key in steps], dtype=int)
        self.step_price = np.array([key[1] for key in steps], dtype=float)
        self.step_sign = np.array([1.0 if key[2] else -1.0 for key in steps])
        self.step_volume = np.array(volumes, dtype=float)
        # MW which have to be accepted, see set_price_limits
        self.step_minimum = np.zeros(self.n_steps)
        self.takers = np.zeros(0, dtype=int)
        self.supply_takers = np.zeros(0, dtype=int)
        self.step_matrix = sp.csr_array(
            (self.step_sign, (self.step_row, np.arange(self.n_steps))),
            shape=(self.n_rows, self.n_steps),
        )

    def _set_blocks(
        self, blocks: list[dict], volume: sp.csr_array, use_min_ratio: bool
    ) -> None:
        """Creates the arrays of the blocks."""
        self.block_volume = volume
        # MWh per product
        self.block_energy = sp.csr_array(
            sp.diags_array(self.row_hours) @ self.block_volume
        )
        self.block_price = np.array([block["price"] for block in blocks], dtype=float)
        # MWh, negative for demand
        self.net_energy = np.asarray(self.block_energy.sum(axis=0))
        self.block_cost = self.block_price * self.net_energy
        self.block_size = np.asarray(abs(self.block_energy).sum(axis=0))
        self.min_ratio = np.zeros(self.n_blocks)
        if use_min_ratio:
            ratio = np.array(
                [block.get("min_acceptance_ratio") or 0.0 for block in blocks],
                dtype=float,
            )
            # also finds missing values (nan)
            wrong = ~((ratio >= 0) & (ratio <= 1 + RATIO_TOLERANCE))
            if wrong.any():
                names = [blocks[i]["bid_id"] for i in np.flatnonzero(wrong)[:5]]
                raise ValueError(
                    f"min_acceptance_ratio of {names} is not between 0 and 1"
                )
            self.min_ratio = np.minimum(ratio, 1)
        self.is_binary = np.zeros(self.n_blocks, dtype=bool)
        self.add_binary(self.min_ratio > 0)

    def set_price_limits(self, low: float, high: float) -> None:
        """
        Finds the price-taking orders, which are single orders at the price limits of the market.

        If the single orders of the other side in the same zone are sufficient, price-taking
        orders have to be accepted completely (local matching, EUPHEMIA 7.9.1). They are then
        not curtailed because of a block or in favour of another zone.
        """
        supply = self.step_sign > 0
        demand_taker = ~supply & (self.step_price >= high)
        supply_taker = supply & (self.step_price <= low)

        def is_enough(other_side, takers):
            """Compares the volumes in the zone of each step, without rounding errors."""
            weights = self.step_volume * (other_side.astype(float) - takers)
            rest = np.bincount(self.step_row, weights, minlength=self.n_rows)
            return (rest >= -1e-8)[self.step_row]

        matched = np.where(
            supply,
            supply_taker & is_enough(~supply, supply_taker),
            demand_taker & is_enough(supply, demand_taker),
        )
        self.step_minimum = np.where(matched, self.step_volume, 0.0)
        self.takers = np.flatnonzero(demand_taker)
        self.supply_takers = np.flatnonzero(supply_taker)

    def add_binary(self, blocks: np.ndarray) -> None:
        """Adds blocks which the search can reject, given as mask."""
        self.is_binary = self.is_binary | blocks
        self.binary = np.flatnonzero(self.is_binary)
        self.n_binary = len(self.binary)
        self.divisible = self.min_ratio[self.binary] == 0

    def _read_links(self, blocks: list[dict], order_index: dict) -> None:
        """Reads the parents and the exclusive groups of the blocks."""
        self.parent = np.full(self.n_blocks, -1)
        numbers: dict = {}
        group = np.full(self.n_blocks, -1)
        for block, order in enumerate(blocks):
            parent_id = order.get("parent_bid_id")
            if parent_id is not None:
                self.parent[block] = self.order_block[order_index[parent_id]]
            group_id = order.get("exclusive_group_id")
            if group_id is not None:
                group[block] = numbers.setdefault(group_id, len(numbers))
        self.children = np.flatnonzero(self.parent >= 0)
        members = np.flatnonzero(group >= 0)
        self.groups = sp.csr_array(
            (np.ones(len(members)), (group[members], members)),
            shape=(len(numbers), self.n_blocks),
        )

        # level of each block in its family, 0 for blocks without a parent
        self.level = np.zeros(self.n_blocks, dtype=int)
        current, ancestor = self.children, self.parent.copy()
        while len(current):
            self.level[current] += 1
            if self.level.max() >= MAX_GENERATIONS:
                raise ValueError(
                    f"Linked orders have more than {MAX_GENERATIONS} generations or form a "
                    "circle"
                )
            ancestor[current] = self.parent[ancestor[current]]
            current = current[ancestor[current] >= 0]
        self.n_levels = self.level.max(initial=0)
        # A child with a minimum acceptance ratio can force its parent to make a loss, so the
        # search has to be able to reject all blocks above it.
        is_binary = self.is_binary.copy()
        for level in range(self.n_levels, 0, -1):
            blocks = np.flatnonzero(is_binary & (self.level == level))
            is_binary[self.parent[blocks]] = True
        self.add_binary(is_binary)

    def tied(self, ratio: np.ndarray) -> np.ndarray:
        """Returns the children which are accepted with the same ratio as their parent."""
        own, parent = ratio[self.children], ratio[self.parent[self.children]]
        tied = (own > RATIO_TOLERANCE) & (own >= parent - RATIO_TOLERANCE)
        return self.children[tied]

    def family_surplus(self, ratio: np.ndarray, price: np.ndarray) -> np.ndarray:
        """
        Returns the surplus of each block in € for a ratio of 1.

        The surplus of an accepted child is added to the one of its parent, but not its losses.
        """
        surplus = self.block_energy.T @ price - self.block_cost
        accepted = self.children[ratio[self.children] > RATIO_TOLERANCE]
        for level in range(self.n_levels, 0, -1):
            blocks = accepted[self.level[accepted] == level]
            parents = self.parent[blocks]
            gain = np.maximum(surplus[blocks], 0) * self.share_of_parent(blocks, ratio)
            np.add.at(surplus, parents, gain)
        return surplus

    def share_of_parent(self, children: np.ndarray, ratio: np.ndarray) -> np.ndarray:
        """
        Returns the ratio of accepted children compared to the one of their parent.

        It is never above 1. Within the tolerance of the solver, the ratio of the parent can be
        smaller than the one of the child, or even 0.
        """
        own = ratio[children]
        return own / np.maximum(own, ratio[self.parent[children]])

    def families(self, children: np.ndarray, share: np.ndarray) -> sp.csr_array:
        """
        Returns a matrix which adds the children to each block, over all levels.

        Args:
            children (np.ndarray): The children which are added to their parents.
            share (np.ndarray): Factor for each of them.
        """
        shape = (self.n_blocks, self.n_blocks)
        link = sp.csr_array((share, (self.parent[children], children)), shape=shape)
        family = sp.eye_array(self.n_blocks, format="csr")
        power = link
        while power.nnz:
            family = family + power
            power = power @ link
        return sp.csr_array(family)


@dataclass
class Dispatch:
    """
    Solution of the problem with a fixed selection of binary blocks.

    Args:
        active (np.ndarray): Whether each binary block is accepted.
        step (np.ndarray): Accepted volume of each step in MW.
        ratio (np.ndarray): Acceptance ratio of each block.
        flow (np.ndarray): Flows on lines and net positions, see ``Exchange``.
        price (np.ndarray): Shadow price of each row in €/MWh. If the rules for curtailment
            need a price outside of the limits of the market, this is the limit.
        welfare (float): Economic surplus in € minus the penalty for curtailment.
        penalty (float): Penalty for the curtailment of price-taking demand in €.
        step_minimum (np.ndarray): Volume in MW which each step keeps if volumes are shared.
        capped (np.ndarray): 1 for rows whose price is cut off at the maximum, -1 at the minimum.
    """

    active: np.ndarray
    step: np.ndarray
    ratio: np.ndarray
    flow: np.ndarray
    price: np.ndarray
    welfare: float
    penalty: float
    step_minimum: np.ndarray
    capped: np.ndarray

    @classmethod
    def without_trade(cls, book: OrderBook, exchange: Exchange) -> "Dispatch":
        """Returns the dispatch if nothing is accepted."""
        return cls(
            active=np.zeros(book.n_binary, dtype=bool),
            step=np.zeros(book.n_steps),
            ratio=np.zeros(book.n_blocks),
            flow=np.zeros(exchange.n_columns),
            price=np.zeros(book.n_rows),
            welfare=0.0,
            penalty=0.0,
            step_minimum=np.zeros(book.n_steps),
            capped=np.zeros(book.n_rows, dtype=int),
        )
