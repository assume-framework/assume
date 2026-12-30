# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
from datetime import timedelta
from operator import itemgetter

import numpy as np
from mango import AgentAddress

from assume.common.market_objects import MarketConfig, MarketProduct, Orderbook
from assume.common.utils import (
    get_available_products,
    get_supported_solver_linopy,
)
from assume.markets.base_market import MarketRole
from assume.markets.clearing_algorithms.market_coupling.algorithm import (
    CouplingResult,
    MarketCoupling,
)
from assume.markets.clearing_algorithms.market_coupling.data import (
    RATIO_TOLERANCE,
    Network,
)
from assume.markets.clearing_algorithms.market_coupling.network import (
    CouplingNetwork,
    FlowBasedRegion,
    TransferCapacities,
)

logger = logging.getLogger(__name__)


class ComplexClearingRole(MarketRole):
    """
    This class defines an optimization-based market clearing algorithm with support for complex bid types,
    including block bids, linked bids, exclusive groups, minimum acceptance ratios, and profiled volumes. Several zones can be
    coupled with available transfer capacities and flow-based regions.

    The rules follow EUPHEMIA, the algorithm of the European day-ahead market: The selection of blocks maximizes the
    economic surplus, all orders of a zone and product get the same price, and no block is accepted at a loss.
    If no prices within the price limits fit to any selection of blocks (scarcity in a flow-based region), the prices are cut off at the limits and a warning is logged.
    Blocks can be rejected although they are in the money. See :mod:`assume.markets.clearing_algorithms.market_coupling.algorithm`.

    The market clearing algorithm accepts additional arguments via the ``param_dict`` in the market configuration.

    Args:
        marketconfig (MarketConfig): The market configuration object containing all parameters for the market clearing process.

    Attributes:
        marketconfig (MarketConfig): The market configuration.
        nodes (list): The zones of the market.
        network (CouplingNetwork | None): The transfer capacities and flow-based regions between the zones.

    Supported Parameters in ``param_dict``:
        - ``solver_name`` (str): Name of a solver supported by linopy. Default is `'highs'`.
        - ``solver_options`` (dict): Additional options for this solver.
        - ``optimality_gap`` (float): Accepted distance to the highest possible economic surplus in € per MWh of demand. Default is `0.003`.
        - ``max_rounds`` (int): How often blocks are selected again if no prices support them. By default 30 for up to 100 blocks, otherwise 5, and 1 for more than 30,000 orders. The default also stops after five rounds without a better result or 1,000 linear problems.
        - ``log_flows`` (bool): Indicates whether to log the power flows over the borders. Default is `False`.
        - ``pricing_mechanism`` (str): Defines the pricing mechanism to be used. Default is `'pay_as_clear'`, with an alternative option of `'pay_as_bid'`.
        - ``atc_path`` (str): CSV file with the available transfer capacities, relative to the scenario folder.
        - ``flow_based_regions`` (dict): The flow-based regions, see below.
        - ``zones_identifier`` (str): Column of ``buses.csv`` with the zone of each bus, if units are at buses. This needs ``network_path``.
        - ``atc_data`` (pd.DataFrame) and ``flow_based_data`` (dict): The content of these files. The CSV loader reads them, other users can set them directly.

    Example market configuration:

    .. code-block:: yaml

        market_mechanism: complex_clearing
        param_dict:
            solver_name: highs
            log_flows: true
            pricing_mechanism: pay_as_clear
            atc_path: atcs.csv

    Order types:
        - ``SB``: single order for one product.
        - ``BB``: block order with a volume for each product and one acceptance ratio.
        - ``LB``: block order with the additional field ``parent_bid_id``. Its acceptance ratio is not higher than the one of the parent. A family has up to seven generations, as at EPEX SPOT and Nord Pool.

        With the additional field ``min_acceptance_ratio``, orders are rejected or accepted with at least this ratio.
        Blocks with the same ``exclusive_group_id`` share a total acceptance ratio of 1.

    Exchange between zones:
        Zones exchange power within transfer capacities, a flow-based region, or both. The physical lines of a grid (``lines.csv``) are not used, see ``nodal_clearing`` and ``redispatch`` for them.

        - **Transfer capacities** (``atc_path``): One row for each time and one column in MW for each direction of a border, e.g. ``FR->ES`` and ``ES->FR``. A direction without a column has no capacity.
        - **Flow-based regions**: The exchange is limited by critical network elements. For each region, ``flow_based_regions`` contains:
            - ``file_path``: CSV file, relative to the scenario folder. Each row is one element at one time, with its name (``cnec``), the remaining available margin in MW (``ram``) and one PTDF for each zone and virtual hub, in a column with the name of the zone or hub.
            - ``virtual_hubs`` (optional): The ends of borders which are connected to a virtual hub with its own PTDF instead of the zone. ``DE->BE: ALDE`` is the end in DE of the border between DE and BE. This is advanced hybrid coupling for borders to other zones, and is also used for direct current lines within a region like ALEGrO. Without a hub, the border is connected to the zone. This is standard hybrid coupling with margins that already contain the expected flow, like published ones.
            - ``synchronous_areas`` (optional): Name of the area for zones in other synchronous areas, e.g. DK1 in the Nordic region. They can only exchange power over direct current lines.
        - **Time**: Both files have a column ``datetime``. A row is valid for the time step of the file, which can be longer than a product, e.g. one hour for products of 15 minutes. Times without a time zone are UTC. Without this column, the values are constant.
        - Names, values and the coverage of all auctions are checked before the simulation starts, and the resulting coupling of each border is logged (level ``INFO``).
    """

    def __init__(self, marketconfig: MarketConfig):
        super().__init__(marketconfig)
        param_dict = marketconfig.param_dict
        self.solver_name = get_supported_solver_linopy(param_dict.get("solver_name"))
        self.solver_options = param_dict.get("solver_options") or {}
        self.optimality_gap = float(param_dict.get("optimality_gap", 0.003))
        self.max_rounds = param_dict.get("max_rounds")
        if self.max_rounds is not None and self.max_rounds < 1:
            raise ValueError(f"Invalid max_rounds {self.max_rounds}, use at least 1")
        self.log_flows = param_dict.get("log_flows", False)
        self.pricing_mechanism = param_dict.get("pricing_mechanism", "pay_as_clear")
        if self.pricing_mechanism not in ("pay_as_clear", "pay_as_bid"):
            raise ValueError(f"Invalid pricing mechanism {self.pricing_mechanism}")

        # zones of the market, and the zone of each bus
        self.nodes = ["node0"]
        self.node_to_zone: dict = {}
        self.network: CouplingNetwork | None = None
        self._read_grid()

    def _read_grid(self) -> None:
        """
        Reads the zones, transfer capacities and flow-based regions.

        Raises:
            ValueError: If the input is not consistent or does not cover all auctions.
        """
        param_dict = self.marketconfig.param_dict
        market_id = self.marketconfig.market_id
        buses = (self.grid_data or {}).get("buses")
        zones_id = param_dict.get("zones_identifier")
        zones = None
        if buses is not None:
            zone_of_bus = buses[zones_id] if zones_id else buses.index.to_series()
            zones = list(dict.fromkeys(map(str, zone_of_bus)))
            # orders contain either the bus or the zone, names in the files are always text
            names = {zone: zone for zone in zone_of_bus} | zone_of_bus.to_dict()
            self.node_to_zone = {node: str(zone) for node, zone in names.items()}
        capacities = param_dict.get("atc_data")
        tables = param_dict.get("flow_based_data") or {}
        settings = param_dict.get("flow_based_regions") or {}
        if (settings and not tables) or (
            param_dict.get("atc_path") and capacities is None
        ):
            raise ValueError(
                f"Market {market_id}: the files of atc_path and flow_based_regions are only "
                "read by the CSV loader. Set atc_data and flow_based_data"
            )
        if capacities is None and not tables:
            if zones and len(zones) > 1:
                raise ValueError(
                    f"Market {market_id} has several zones, but neither transfer capacities "
                    "(atc_path) nor flow_based_regions. Lines are only used by "
                    "nodal_clearing and redispatch"
                )
            self.nodes = zones or self.nodes
            return
        regions = []
        for name, table in tables.items():
            region = settings.get(name, {})
            hubs, areas = region.get("virtual_hubs"), region.get("synchronous_areas")
            regions.append(FlowBasedRegion(name, table, hubs, areas))
        self.network = CouplingNetwork(
            zones,
            None if capacities is None else TransferCapacities(capacities),
            regions,
        )
        self.nodes = [z for z in self.network.zones if z in self.network.market_zones]
        self.network.check_products(self._get_all_products())
        logger.info("Network of market %s:\n%s", market_id, self.network.describe())

    def _get_all_products(self) -> list[MarketProduct]:
        """Returns the products of all auctions which take place during the simulation."""
        opening_hours = self.marketconfig.opening_hours
        last_time = opening_hours._until - self.marketconfig.opening_duration
        products = {
            (start, end)
            for number, opening in enumerate(opening_hours)
            # the market always opens once
            if opening <= last_time
            and (number == 0 or opening <= self.last_market_opening)
            for start, end, _ in get_available_products(
                self.marketconfig.market_products, opening
            )
        }
        return sorted(products)

    def validate_orderbook(
        self, orderbook: Orderbook, agent_addr: AgentAddress
    ) -> None:
        """
        Checks whether the bid types are valid and whether the prices and volumes are within the limits.

        Args:
            orderbook (Orderbook): The orderbook to be validated.
            agent_addr (AgentAddress): The agent address of the market.

        Raises:
            ValueError: If the bid type is invalid.
        """
        market_id = self.marketconfig.market_id
        max_volume = self.marketconfig.maximum_bid_volume
        max_price = self.marketconfig.maximum_bid_price
        min_price = self.marketconfig.minimum_bid_price

        for order in orderbook:
            # if bid_type is None, set to default bid_type
            if order.get("bid_type") is None:
                order["bid_type"] = "SB"
            # Validate bid_type
            elif order["bid_type"] not in ["SB", "BB", "LB"]:
                logger.warning(
                    f"Market '{market_id}': Invalid bid_type '{order['bid_type']}' in order {order}. Setting to 'SB'."
                )
                order["bid_type"] = "SB"  # Set to default bid_type

        super().validate_orderbook(orderbook, agent_addr)

        for order in orderbook:
            # Validate volumes
            if order["bid_type"] in ["BB", "LB"]:
                # orders with several volumes are only copied for the check above
                order["price"] = min(max(order["price"], min_price), max_price)
                volumes = order.get("volume")
                # a single volume is checked together with the other orders
                volumes = volumes if isinstance(volumes, dict) else {}
                for key, volume in volumes.items():
                    if abs(volume) > max_volume:
                        logger.warning(
                            f"Market '{market_id}': Volume '{volume}' for key '{key}' exceeds max_volume {max_volume} in order {order}. Setting to max_volume."
                        )
                        order["volume"][key] = max_volume if volume > 0 else -max_volume

            # Node validation
            node = order.get("node")
            if node is not None and node != "":
                node = self.node_to_zone.get(node, node)
                order["node"] = node
                if node not in self.nodes:
                    logger.warning(
                        f"Market '{market_id}': Node '{node}' not in nodes list {self.nodes}. Setting to first node '{self.nodes[0]}'. Order details: {order}"
                    )
                    order["node"] = self.nodes[0]
            else:
                if self.network is not None:
                    logger.warning(
                        f"Market '{market_id}': Order without a node, setting node to the first node '{self.nodes[0]}'. Please check the bidding strategy if correct node is set. Order details: {order}"
                    )
                    order["node"] = self.nodes[0]
                else:
                    logger.warning(
                        f"Market '{market_id}': Order without a node and no network, setting node to 'node0'. Order details: {order}"
                    )
                    order["node"] = "node0"

    def clear(
        self, orderbook: Orderbook, market_products: list[MarketProduct]
    ) -> tuple[Orderbook, Orderbook, list[dict], dict]:
        """
        Clears the market with uniform prices or, if configured, with the prices of the bids.

        Args:
            orderbook (Orderbook): The orderbook to be cleared.
            market_products (list[MarketProduct]): The products to be traded.

        Returns:
            tuple[Orderbook, Orderbook, list[dict], dict]: The accepted orders, the rejected
            orders, the market clearing results and the flows over the borders.

        Raises:
            RuntimeError: If the solver finds no solution.
        """
        if len(orderbook) == 0:
            return [], [], [], {}

        orderbook.sort(key=itemgetter("start_time", "end_time", "only_hours"))
        self._prepare_links(orderbook)
        use_min_ratio = "min_acceptance_ratio" in self.marketconfig.additional_fields
        if not use_min_ratio and any(o.get("min_acceptance_ratio") for o in orderbook):
            logger.warning(
                f"Market {self.marketconfig.market_id}: min_acceptance_ratio is ignored, as "
                "it is not part of additional_fields"
            )

        products = [product[0] for product in market_products]
        network, zones = Network.empty(len(products)), list(self.nodes)
        border_ids, element_ids = [], []
        if self.network is not None:
            network, element_ids = self.network.get(market_products)
            zones, border_ids = self.network.zones, self.network.border_ids
        hours = [
            (end - start) / timedelta(hours=1) for start, end, _ in market_products
        ]
        result = MarketCoupling(
            orders=orderbook,
            products=products,
            hours=np.array(hours),
            zones=zones,
            network=network,
            price_min=self.marketconfig.minimum_bid_price,
            price_max=self.marketconfig.maximum_bid_price,
            use_min_ratio=use_min_ratio,
            solver_name=self.solver_name,
            solver_options=self.solver_options,
            gap=self.optimality_gap,
            max_rounds=self.max_rounds,
        ).solve()
        distance = result.bound - result.welfare
        if not result.has_valid_prices:
            logger.warning(
                f"Market {self.marketconfig.market_id}, {products[0]}: No prices within the "
                "limits of the market fit to the volumes, they are cut off at the limits"
            )
        logger.log(
            logging.INFO if distance > result.accepted_distance else logging.DEBUG,
            "Market %s: up to %.0f € below the highest possible surplus, %s",
            self.marketconfig.market_id,
            distance,
            result.stats,
        )
        accepted_orders, rejected_orders, meta = extract_results(
            result,
            orderbook,
            market_products,
            list(self.nodes),
            self.pricing_mechanism,
        )
        flows = {}
        if self.log_flows:
            for border, values in zip(border_ids, result.flow.tolist()):
                flows |= {
                    (start, border): flow for start, flow in zip(products, values)
                }
            # load of the critical elements by the exchange in the flow-based region
            for (number, element), load in zip(
                element_ids, result.element_load.tolist()
            ):
                flows[products[number], element] = load
        return accepted_orders, rejected_orders, meta, flows

    def _prepare_links(self, orderbook: Orderbook) -> None:
        """Removes links to parents which are not part of the orderbook."""
        bid_ids = {order["bid_id"] for order in orderbook}
        for order in orderbook:
            parent = order.get("parent_bid_id")
            if parent is not None and parent not in bid_ids:
                order["parent_bid_id"] = None
                logger.warning(f"Parent bid {parent} not in orderbook")


def extract_results(
    result: CouplingResult,
    orders: Orderbook,
    market_products: list[MarketProduct],
    nodes: list,
    pricing_mechanism: str = "pay_as_clear",
) -> tuple[Orderbook, Orderbook, list[dict]]:
    """
    Writes the result of the market coupling to the orders.

    Args:
        result (CouplingResult): The result of the market coupling.
        orders (Orderbook): The orders in the sequence used for the market coupling.
        market_products (list[MarketProduct]): The products to be traded.
        nodes (list): The nodes or zones of the market.
        pricing_mechanism (str): Either ``pay_as_clear`` or ``pay_as_bid``.

    Returns:
        tuple[Orderbook, Orderbook, list[dict]]: The accepted orders, the rejected orders and
        the meta information.
    """
    starts = [product[0] for product in market_products]
    column = {start: i for i, start in enumerate(starts)}
    row = {node: i for i, node in enumerate(nodes)}
    prices = result.price.tolist()
    supply = np.zeros(result.price.shape)
    demand = np.zeros(result.price.shape)
    accepted_orders: Orderbook = []
    rejected_orders: Orderbook = []

    for order, ratio in zip(orders, result.ratio.tolist()):
        is_single = not isinstance(order["volume"], dict)
        if ratio < RATIO_TOLERANCE:
            zero = 0 if is_single else dict.fromkeys(order["volume"], 0)
            order["accepted_volume"] = zero
            order["accepted_price"] = zero if is_single else dict(zero)
            rejected_orders.append(order)
            continue

        zone = row[order["node"]]
        volumes = (
            {order["start_time"]: order["volume"]} if is_single else order["volume"]
        )
        accepted = {start: ratio * volume for start, volume in volumes.items()}
        for start, volume in accepted.items():
            side = supply if volume > 0 else demand
            side[zone, column[start]] += volume
        if pricing_mechanism == "pay_as_clear":
            price = {start: prices[zone][column[start]] for start in volumes}
        else:
            price = dict.fromkeys(volumes, order["price"])
        if is_single:
            accepted, price = accepted[order["start_time"]], price[order["start_time"]]
        order["accepted_volume"] = accepted
        order["accepted_price"] = price
        accepted_orders.append(order)

    meta = create_meta(result.price, supply, -demand, market_products, nodes)
    return accepted_orders, rejected_orders, meta


def create_meta(
    price: np.ndarray,
    supply: np.ndarray,
    demand: np.ndarray,
    market_products: list[MarketProduct],
    nodes: list,
) -> list[dict]:
    """
    Creates the meta information of each node and product.

    Args:
        price (np.ndarray): Prices in €/MWh, shape (nodes, products) like the other arrays.
        supply (np.ndarray): Accepted supply in MW.
        demand (np.ndarray): Accepted demand in MW.
        market_products (list[MarketProduct]): The products to be traded.
        nodes (list): The nodes or zones of the market.

    Returns:
        list[dict]: The meta information.
    """
    meta = []
    for i, node in enumerate(nodes):
        for j, (start, end, only_hours) in enumerate(market_products):
            hours = (end - start) / timedelta(hours=1)
            supply_volume, demand_volume = float(supply[i, j]), float(demand[i, j])
            node_price = float(price[i, j])
            meta.append(
                {
                    "supply_volume": supply_volume,
                    "demand_volume": demand_volume,
                    "demand_volume_energy": demand_volume * hours,
                    "supply_volume_energy": supply_volume * hours,
                    "price": node_price,
                    "max_price": node_price,
                    "min_price": node_price,
                    "node": node,
                    "product_start": start,
                    "product_end": end,
                    "only_hours": only_hours,
                }
            )
    return meta
