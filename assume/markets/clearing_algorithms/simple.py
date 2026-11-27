# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
from datetime import timedelta
from itertools import groupby
from operator import itemgetter

import numpy as np

from assume.common.market_objects import MarketConfig, MarketProduct, Orderbook
from assume.markets.base_market import MarketRole

logger = logging.getLogger(__name__)


def calculate_meta(
    accepted_supply_orders, accepted_demand_orders, product, clear_price=0
):
    """
    Calculates the clearing meta data of a product. Without accepted supply, nothing is traded
    and the clearing price (the price of the next MWh, see :func:`clear_merit_order`) is used.
    """
    supply_volume = sum(map(itemgetter("accepted_volume"), accepted_supply_orders))
    demand_volume = -sum(map(itemgetter("accepted_volume"), accepted_demand_orders))
    prices = list(map(itemgetter("accepted_price"), accepted_supply_orders)) or [
        clear_price
    ]
    duration_hours = (product[1] - product[0]) / timedelta(hours=1)
    avg_price = clear_price
    if supply_volume:
        weighted_price = [
            order["accepted_volume"] * order["accepted_price"]
            for order in accepted_supply_orders
        ]
        avg_price = sum(weighted_price) / supply_volume
    return {
        "supply_volume": supply_volume,
        "demand_volume": demand_volume,
        "demand_volume_energy": demand_volume * duration_hours,
        "supply_volume_energy": supply_volume * duration_hours,
        "price": avg_price,
        "max_price": max(prices),
        "min_price": min(prices),
        "node": None,
        "product_start": product[0],
        "product_end": product[1],
        "only_hours": product[2],
    }


def clear_merit_order(
    supply_price: np.ndarray,
    supply_volume: np.ndarray,
    demand_price: np.ndarray,
    demand_volume: np.ndarray,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Clears a single product with a uniform (pay-as-clear) price.

    Supply bids are sorted by ascending price, demand bids by descending price. Both are then
    matched against each other as long as the supply price does not exceed the demand price.
    Price ties are traded, so the accepted volume is maximised on horizontal overlaps.

    The last accepted supply bid sets the clearing price. Only if the first demand bid which is
    not fully served would pay more than that, e.g. during supply scarcity, this demand bid sets
    the price.

    If nothing is traded, the price of the next MWh sets the price, like in optimization-based
    clearings: the cheapest supply bid, or the highest demand bid if there is no supply at all
    (scarcity). Without any bids, the price is 0.

    While matching, the cost of the supply volume each demand bid is matched with is summed up,
    i.e. what the demand bid pays under pay-as-bid.

    Args:
        supply_price (np.ndarray): prices of the supply bids
        supply_volume (np.ndarray): positive volumes of the supply bids
        demand_price (np.ndarray): prices of the demand bids
        demand_volume (np.ndarray): positive volumes of the demand bids
        rng (np.random.Generator | None): breaks price ties randomly if given (anything with a
            ``random(size)`` method, e.g. ``np.random``), otherwise ties keep the input order

    Bids with a volume of 0 are ignored.

    Returns:
        tuple[float, np.ndarray, np.ndarray, np.ndarray]: clearing price, accepted supply volumes,
        accepted demand volumes (positive, in input order) and the matched supply cost of each
        demand bid (sum of matched volume times supply price, in input order)
    """
    supply_price = np.asarray(supply_price, dtype=float)
    supply_volume = np.asarray(supply_volume, dtype=float)
    demand_price = np.asarray(demand_price, dtype=float)
    demand_volume = np.asarray(demand_volume, dtype=float)

    # indices of the bids taking part in the clearing, in merit order
    supply_idx = np.flatnonzero(supply_volume > 0)
    supply_idx = supply_idx[_argsort_prices(supply_price[supply_idx], rng)]
    demand_idx = np.flatnonzero(demand_volume > 0)
    demand_idx = demand_idx[_argsort_prices(-demand_price[demand_idx], rng)]

    (
        clear_price,
        sorted_supply_accepted,
        sorted_demand_accepted,
        sorted_demand_cost,
    ) = _match_sorted_bids(
        supply_price[supply_idx].tolist(),
        supply_volume[supply_idx].tolist(),
        demand_price[demand_idx].tolist(),
        demand_volume[demand_idx].tolist(),
    )

    supply_accepted = np.zeros(len(supply_price))
    supply_accepted[supply_idx] = sorted_supply_accepted
    demand_accepted = np.zeros(len(demand_price))
    demand_accepted[demand_idx] = sorted_demand_accepted
    demand_cost = np.zeros(len(demand_price))
    demand_cost[demand_idx] = sorted_demand_cost
    return clear_price, supply_accepted, demand_accepted, demand_cost


def _argsort_prices(price: np.ndarray, rng) -> np.ndarray:
    """Indices sorting the prices ascending, with ties broken randomly if a rng is given."""
    if rng is None:
        return np.argsort(price, kind="stable")
    # lexsort sorts by the last key first, the random key only decides among equal prices
    return np.lexsort((rng.random(len(price)), price))


def _match_sorted_bids(
    supply_price: list[float],
    supply_volume: list[float],
    demand_price: list[float],
    demand_volume: list[float],
) -> tuple[float, list[float], list[float], list[float]]:
    """
    Matches the supply (ascending prices) against the demand (descending prices) bid by bid.

    Returns the clearing price, the accepted volumes and the matched supply cost of each demand
    bid in the given (sorted) order.
    """
    n_supply, n_demand = len(supply_price), len(demand_price)
    # volumes which are not yet traded
    supply_left = list(supply_volume)
    demand_left = list(demand_volume)
    # cost of the supply volume each demand bid is matched with
    demand_cost = [0.0] * n_demand
    clear_price = 0.0

    # i and j point to the current supply and demand bid
    i = j = 0
    while i < n_supply and j < n_demand and supply_price[i] <= demand_price[j]:
        # the smaller bid is fully accepted, its volume left becomes exactly 0
        traded = min(supply_left[i], demand_left[j])
        supply_left[i] -= traded
        demand_left[j] -= traded
        demand_cost[j] += traded * supply_price[i]
        clear_price = supply_price[i]

        # move on to the next bid on each side which is fully accepted
        if supply_left[i] == 0:
            i += 1
        if demand_left[j] == 0:
            j += 1

    # demand bid j is willing to pay more than the last accepted supply bid, but is not fully
    # served, so it is the marginal bid and sets the price, which happens during supply scarcity
    # or if the next supply bid is too expensive (vertical overlap)
    # else: all demand is served or demand bid j would not pay the last accepted supply price,
    # so the last accepted supply bid sets the price
    if i > 0 or j > 0:
        if j < n_demand:
            clear_price = max(clear_price, demand_price[j])
    # nothing is traded: the price of the next MWh, i.e. the cheapest supply bid,
    # without any supply the highest demand bid (scarcity)
    elif n_supply:
        clear_price = supply_price[0]
    elif n_demand:
        clear_price = demand_price[0]

    supply_accepted = [v - left for v, left in zip(supply_volume, supply_left)]
    demand_accepted = [v - left for v, left in zip(demand_volume, demand_left)]
    return clear_price, supply_accepted, demand_accepted, demand_cost


class PayAsClearRole(MarketRole):
    supports_rejecting_out_of_bounds_orders = True

    def __init__(self, marketconfig: MarketConfig):
        super().__init__(marketconfig)

    def clear(
        self, orderbook: Orderbook, market_products
    ) -> tuple[Orderbook, Orderbook, list[dict]]:
        """
        Performs electricity market clearing using a pay-as-clear mechanism. This means that the clearing price is the
        highest supply price that is still accepted. Only if the first demand order which is not fully served would pay
        more than that, e.g. during supply scarcity, this demand order sets the price.
        The clearing price is the same for all accepted orders. See :func:`clear_merit_order` for the clearing itself.

        With ``out_of_bounds_orders: reject``, supply orders with prices outside of the bid price limits are rejected
        and the clearing price is capped at the maximum bid price.

        Args:
            orderbook (Orderbook): the orders to be cleared as an orderbook
            market_products (list[MarketProduct]): the list of products which are cleared in this clearing

        Returns:
            tuple: accepted orderbook, rejected orderbook and clearing meta data
        """
        market_getter = itemgetter("start_time", "end_time", "only_hours")
        reject_out_of_bounds = self.marketconfig.out_of_bounds_orders == "reject"
        min_price, max_price = self.get_price_limits()
        accepted_orders: Orderbook = []
        rejected_orders: Orderbook = []
        meta = []
        orderbook.sort(key=market_getter)
        for product, product_orders in groupby(orderbook, market_getter):
            product_orders = list(product_orders)
            if product not in market_products:
                rejected_orders.extend(product_orders)
                # logger.debug(f'found unwanted bids for {product} should be {market_products}')
                continue

            prices = np.array([x["price"] for x in product_orders], dtype=float)
            volumes = np.array([x["volume"] for x in product_orders], dtype=float)
            supply, demand = volumes > 0, volumes < 0
            # volume 0 is ignored/invalid
            if reject_out_of_bounds:
                # demand orders are kept, so that unserved demand sets the price up to the cap
                supply &= (prices >= min_price) & (prices <= max_price)

            # price ties are broken randomly, np.random is seeded by set_random_seed
            clear_price, supply_accepted, demand_accepted, _ = clear_merit_order(
                supply_price=prices[supply],
                supply_volume=volumes[supply],
                demand_price=prices[demand],
                demand_volume=-volumes[demand],
                rng=np.random,
            )
            if reject_out_of_bounds:
                clear_price = min(clear_price, max_price)
            accepted_volumes = np.zeros(len(product_orders))
            accepted_volumes[supply] = supply_accepted
            # demand volumes are negative
            accepted_volumes[demand] -= demand_accepted

            accepted_supply_orders: Orderbook = []
            accepted_demand_orders: Orderbook = []
            for order, volume in zip(product_orders, accepted_volumes.tolist()):
                order["accepted_volume"] = volume
                order["accepted_price"] = clear_price
                if volume > 0:
                    accepted_supply_orders.append(order)
                elif volume < 0:
                    accepted_demand_orders.append(order)
                else:
                    rejected_orders.append(order)
            accepted_orders.extend(accepted_demand_orders + accepted_supply_orders)

            meta.append(
                calculate_meta(
                    accepted_supply_orders,
                    accepted_demand_orders,
                    product,
                    clear_price,
                )
            )

        # write network flows here if applicable
        flows = []

        return accepted_orders, rejected_orders, meta, flows


class PayAsBidRole(MarketRole):
    def __init__(self, marketconfig: MarketConfig):
        super().__init__(marketconfig)

    def clear(
        self, orderbook: Orderbook, market_products: list[MarketProduct]
    ) -> tuple[Orderbook, Orderbook, list[dict]]:
        """
        Simulates electricity market clearing using a pay-as-bid mechanism.
        The accepted volumes are the same as for pay-as-clear, see :func:`clear_merit_order`.
        Accepted supply orders receive their own bid price. Accepted demand orders pay the prices of the
        supply orders they are matched with in the merit order, i.e. their accepted price is the
        volume-weighted average of these supply prices.

        Args:
            orderbook (Orderbook): the orders to be cleared as an orderbook
            market_products (list[MarketProduct]): the list of products which are cleared in this clearing

        Returns:
            tuple[Orderbook, Orderbook, list[dict]]: accepted orderbook, rejected orderbook and clearing meta data
        """

        market_getter = itemgetter("start_time", "end_time", "only_hours")
        accepted_orders: Orderbook = []
        rejected_orders: Orderbook = []
        meta = []
        orderbook.sort(key=market_getter)
        for product, product_orders in groupby(orderbook, market_getter):
            product_orders = list(product_orders)
            if product not in market_products:
                rejected_orders.extend(product_orders)
                # logger.debug(f'found unwanted bids for {product} should be {market_products}')
                continue

            prices = np.array([order["price"] for order in product_orders], dtype=float)
            volumes = np.array(
                [order["volume"] for order in product_orders], dtype=float
            )
            supply = volumes > 0
            demand = volumes < 0
            # volume 0 is ignored/invalid

            clear_price, supply_accepted, demand_accepted, demand_cost = (
                clear_merit_order(
                    supply_price=prices[supply],
                    supply_volume=volumes[supply],
                    demand_price=prices[demand],
                    demand_volume=-volumes[demand],
                    rng=np.random,
                )
            )
            accepted_volumes = np.zeros(len(product_orders))
            accepted_volumes[supply] = supply_accepted
            # demand volumes are negative
            accepted_volumes[demand] -= demand_accepted

            # supply orders receive their own price, demand orders pay the volume-weighted
            # price of the supply orders they were matched with
            accepted_prices = prices.copy()
            accepted_prices[demand] = np.divide(
                demand_cost,
                demand_accepted,
                out=np.zeros(len(demand_cost)),
                where=demand_accepted > 0,
            )

            accepted_supply_orders: Orderbook = []
            accepted_demand_orders: Orderbook = []
            for order, volume, price in zip(
                product_orders, accepted_volumes.tolist(), accepted_prices.tolist()
            ):
                if volume > 0:
                    accepted_supply_orders.append(order)
                elif volume < 0:
                    accepted_demand_orders.append(order)
                else:
                    rejected_orders.append(order)
                    continue
                order["accepted_volume"] = volume
                order["accepted_price"] = price

            # return the accepted orders in merit order
            accepted_supply_orders.sort(key=itemgetter("price"))
            accepted_demand_orders.sort(key=itemgetter("price"), reverse=True)

            accepted_orders.extend(accepted_demand_orders + accepted_supply_orders)
            meta.append(
                calculate_meta(
                    accepted_supply_orders,
                    accepted_demand_orders,
                    product,
                    clear_price,
                )
            )

        # write network flows here if applicable
        flows = []

        return accepted_orders, rejected_orders, meta, flows
