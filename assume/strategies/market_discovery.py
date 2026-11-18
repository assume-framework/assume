# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
from dataclasses import dataclass, field
from datetime import datetime

from assume.common.market_objects import (
    MarketConfig,
    Product,
    lambda_functions,
)
from assume.common.market_timing import MarketOpening, get_market_openings
from assume.common.utils import get_available_products

logger = logging.getLogger(__name__)


@dataclass
class MarketInfo:
    """
    Everything a multi-market strategy needs to know about one market.

    Contains the market configuration itself plus the chronological
    schedule of its opening windows (gate closures) and the delivery
    windows of its products.

    Args:
        market_config (MarketConfig): The configuration of the market.
        product_type (str): The product type traded at this market
            (e.g. "energy", "capacity_pos", "capacity_neg").
        openings (list[MarketOpening]): The chronological openings of the
            market, each with its bidding window (opening until closing,
            i.e. the gate closure) and the span of the delivered products.
        deliveries (list[tuple[datetime, datetime]]): The chronological
            delivery windows of the products traded at this market.
        gate_closures (dict[tuple[datetime, datetime], datetime]): Maps each
            delivery window (start, end) to the gate closure (i.e. the end of
            the opening window) after which its bid is fixed.
    """

    market_config: MarketConfig
    product_type: str
    openings: list[MarketOpening] = field(default_factory=list)
    deliveries: list[tuple[datetime, datetime]] = field(default_factory=list)
    gate_closures: dict[tuple[datetime, datetime], datetime] = field(
        default_factory=dict
    )

    @property
    def market_id(self) -> str:
        return self.market_config.market_id

    def next_opening(self, now: datetime) -> tuple[datetime, datetime] | None:
        """
        Returns the next opening window (start, gate closure) at or after `now`,
        or None if the market does not open anymore.
        """
        for opening in self.openings:
            if opening.opening >= now:
                return opening.opening, opening.closing
        return None

    def open_at(self, now: datetime) -> bool:
        """
        Returns True if the market is open for bidding at time `now`.
        """
        return any(
            opening.opening <= now < opening.closing for opening in self.openings
        )


def _is_eligible(unit, market_config: MarketConfig) -> bool:
    """
    Checks whether the unit is eligible to participate in the given market.

    Mirrors the checks done in UnitsOperator.participate: the unit must have
    a bidding strategy registered for the market and pass the market's
    eligible_obligations_lambda (either a callable or a named function from
    assume.common.market_objects.lambda_functions).
    """
    if market_config.market_id not in unit.bidding_strategies:
        return False

    if callable(market_config.eligible_obligations_lambda):
        requirement = market_config.eligible_obligations_lambda
    else:
        requirement = lambda_functions.get(
            market_config.eligible_obligations_lambda, lambda u: True
        )

    return requirement(unit.as_dict())


def discover_markets(
    unit,
    available_markets: list[MarketConfig],
    start: datetime,
    end: datetime,
) -> dict[str, MarketInfo]:
    """
    Discovers all markets the given unit can participate in and builds their
    chronological schedules.

    Should be called once at the beginning of the simulation. For each market
    where the unit is eligible, the opening windows (bidding windows ending in
    a gate closure) and the delivery windows of the traded products are
    extracted from the market configuration. The openings and the product
    windows are built with :func:`assume.common.market_timing.get_market_openings`
    and :func:`assume.common.utils.get_available_products` - the same functions
    the markets themselves use - so the discovered schedule matches the
    actual market behavior exactly.

    Args:
        unit (BaseUnit): The unit that wants to bid on the markets.
        available_markets (list[MarketConfig]): All markets available in the world.
        start (datetime.datetime): The start of the simulation horizon.
        end (datetime.datetime): The end of the simulation horizon.

    Returns:
        dict[str, MarketInfo]: Mapping of market_id to the market information,
            sorted by the first gate closure of the market.
    """
    market_infos: dict[str, MarketInfo] = {}

    for market_config in available_markets:
        if not _is_eligible(unit, market_config):
            logger.debug(
                "unit %s not eligible for market %s",
                unit.id,
                market_config.market_id,
            )
            continue

        market_openings = get_market_openings(market_config, start, end)
        if not market_openings:
            logger.debug(
                "market %s has no openings in simulation horizon",
                market_config.market_id,
            )
            continue

        # delivery windows of all products traded at this market, with the
        # gate closure of the opening they are bid in
        deliveries: list[tuple[datetime, datetime]] = []
        gate_closures: dict[tuple[datetime, datetime], datetime] = {}
        for market_opening in market_openings:
            for period_start, period_end, _ in get_available_products(
                market_config.market_products, market_opening.opening
            ):
                deliveries.append((period_start, period_end))
                gate_closures[(period_start, period_end)] = market_opening.closing

        market_infos[market_config.market_id] = MarketInfo(
            market_config=market_config,
            product_type=market_config.product_type,
            openings=market_openings,
            deliveries=deliveries,
            gate_closures=gate_closures,
        )

    # sort markets by their first gate closure so that the strategy
    # commits bids in the chronological order of the markets
    sorted_infos = sorted(
        market_infos.values(),
        key=lambda info: info.openings[0].closing,
    )
    return {info.market_id: info for info in sorted_infos}


def get_market_events(
    market_infos: dict[str, MarketInfo],
) -> list[tuple[datetime, str, str]]:
    """
    Builds a chronological event list over all discovered markets.

    Each event is a tuple of (time, event_type, market_id) where event_type
    is one of "opening", "gate_closure" or "delivery_start". This defines
    the order in which markets open, close and start delivering within the
    foresight window.

    Args:
        market_infos (dict[str, MarketInfo]): The discovered markets.

    Returns:
        list[tuple[datetime, str, str]]: Chronologically sorted market events.
    """
    events: list[tuple[datetime, str, str]] = []
    for info in market_infos.values():
        for opening in info.openings:
            events.append((opening.opening, "opening", info.market_id))
            events.append((opening.closing, "gate_closure", info.market_id))
        for delivery_start, _ in info.deliveries:
            events.append((delivery_start, "delivery_start", info.market_id))

    events.sort(key=lambda event: (event[0], event[1], event[2]))
    return events


def get_products_at_time(
    market_info: MarketInfo,
    now: datetime,
) -> list[Product]:
    """
    Returns the products of a market that can still be bid on at time `now`.

    A product can be bid on if its market opens at `now` and its delivery
    period starts at or after the gate closure of this opening window.

    Args:
        market_info (MarketInfo): The market to get the products for.
        now (datetime.datetime): The current decision time.

    Returns:
        list[Product]: The products available for bidding.
    """
    market_config = market_info.market_config

    # the opening window that starts at now (if any)
    opening = next(
        (o for o in market_info.openings if o.opening == now), None
    )
    if opening is None:
        return []

    products: list[Product] = []
    for period_start, period_end, only_hours in get_available_products(
        market_config.market_products, now
    ):
        if period_start >= opening.closing:
            products.append(
                Product(start=period_start, end=period_end, only_hours=only_hours)
            )
    return products
