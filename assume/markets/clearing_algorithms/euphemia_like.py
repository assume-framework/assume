# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
EUPHEMIA-like market clearing with NTC, FBMC, and hybrid coupling.

Only fixed 15-minute day-ahead market time units (MTUs) are supported. The
model is a simplified re-implementation of the main mechanisms of the
EUPHEMIA public description. It is not a replica (see "Simplifications").

Order types
-----------
- Simple orders (SB): step orders, accepted continuously in [0, 1].
    * in-the-money: fully accepted;
    * out-of-the-money: rejected;
    * at-the-money: accepted, partially accepted, or rejected.
- Block orders (BB, LB): binary activation with a minimum acceptance ratio
  (MAR). One acceptance ratio applies to the whole profile. Linked blocks
  (child acceptance <= parent acceptance) and exclusive groups (sum of
  acceptance ratios <= 1) are supported.
- Storage orders (SO): continuous charge, discharge and state of charge
  (SOC), optimised jointly with the market over the whole horizon.

Clearing workflow (ComplexClearingRole.clear)
---------------------------------------------
0. Preparation
   The order book, market products and storage orders are validated. If a
   flow-based region is set, the FBMC parameters (zonal PTDFs and RAM per
   CNEC) are pre-computed from the PyPSA network (fbmc_utils.py). NTC
   capacities are loaded if supplied. Optionally, the maximum bilateral
   exchange (MaxBEX) is calculated for every MTU and ordered zone pair;
   this is independent of the clearing result.

1. Master problem (MILP)
   Maximises welfare over all MTUs. Decision variables are the acceptance
   of simple and block orders, block activation, storage schedules, zonal
   net positions, FB net exports and NTC flows. Constraints are the block
   logic (MAR, linked blocks, exclusive groups), the storage operation, the
   definition of the net positions from accepted orders, the NTC capacities,
   the FB domain (PTDF * net export <= RAM, FB net exports sum to zero) and
   the zonal balance (net position = FB net export + net NTC export).

2. Price feasibility (LP) and local cuts
   The master solution is fixed (block activation and ratios, simple-order
   acceptance, storage dispatch, NTC flows, FB net exports) and a vector of
   zonal prices is searched that supports it:
    * simple orders: price at or above/below the bid price for fully
      accepted/rejected orders, equal to it for partially accepted ones;
    * accepted blocks: non-negative surplus (linked families jointly);
    * NTC: equal prices on a line strictly inside its limits, price order
      according to the binding limit;
    * FBMC: price = common reference price - sum(PTDF * CNEC shadow price),
      with the shadow price fixed to zero on non-binding CNECs;
    * storage: LP dual feasibility and strong duality, so that the fixed
      dispatch is profit-maximising at the selected prices.
   If no price vector exists, the conflicting accepted blocks are identified
   (Gurobi IIS, or deletion-based reduction as fallback), deeply
   in-the-money blocks (surplus > delta, default 25 EUR/MWh) are removed
   from the conflict, and a local cut "at least one of these blocks must be
   deactivated" is added to the master. Steps 1 and 2 are repeated until
   the prices are feasible.

3. Price determination
   Prices fixed by a partially accepted simple order are taken directly.
   For all other zones and MTUs, the lowest and highest feasible price are
   calculated under all joint pricing constraints. The final price vector
   is the jointly feasible one closest to the interval midpoints (convex
   QP, with an absolute-deviation LP as fallback).

4. Volume tie-break
   With block decisions, storage dispatch, NTC flows, FB net exports and
   prices fixed, the simple-order volumes are determined in three stages:
   (a) re-maximise welfare and check it against the master welfare;
   (b) minimise the rejected volume of price-taking simple orders;
   (c) maximise the accepted volume of at-the-money simple orders.
   No NTC flow minimisation is run, since changing a flow could invalidate
   the selected prices.

5. Result extraction
   Accepted and rejected orders, per-zone and per-MTU market results
   (price, supply and demand volume), storage schedules and surplus, and,
   if requested, NTC flows, FB net exports and CNEC diagnostics (flow, RAM,
   slack, binding flag).

Simplifications compared with EUPHEMIA
--------------------------------------
- Step orders only; no piecewise-linear or hybrid curves, no complex,
  flexible or merit orders, no losses, tariffs or ramping constraints.
- 15-minute products only; no cross-matching of different resolutions.
- Price-conflict handling is a local-cut heuristic. It does not guarantee
  the global optimum over the price-feasible solution space.
- Surplus conditions are enforced for accepted blocks only. Rejected blocks
  are not required to be out-of-the-money, and no paradoxically-rejected-
  block reinsertion is implemented.
- Storage orders are not part of EUPHEMIA. Their model follows the
  assumptions documented in ``_add_storage_constraints``.

Conventions and units
---------------------
- Supply volumes are positive, demand volumes negative. A positive net
  position denotes a net export.
- Physical quantities are in MW: bid volumes, accepted volumes, net
  positions, NTC flows and capacities, FBMC PTDF/RAM constraints, logged
  line flows and storage charge and discharge. Storage SOC is in MWh.
- Prices are in EUR/MWh. Welfare, block surplus and reported energy use the
  fixed 0.25-hour MTU duration to convert MW to MWh.
- ``EPS`` is a general numerical tolerance (1e-6) and applies in the unit
  of the compared expression. ``SIMPLE_BID_VOLUME_TOL_MW`` is used only to
  classify simple-order acceptance for pricing.
"""

import os
import tempfile
import logging
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from time import perf_counter 
from collections.abc import Mapping
from math import isfinite

import pandas as pd
import pyomo.environ as pyo
import pypsa
from mango import AgentAddress
from pyomo.opt import OptSolver, SolverFactory, ProblemFormat

from assume.markets.clearing_algorithms.fbmc_utils import (
    precompute_fbmc_parameters,
    to_clearing_input,
)
from assume.common.market_objects import MarketConfig, MarketProduct, Orderbook
from assume.common.utils import get_supported_solver_pyomo
from assume.markets.base_market import MarketRole

logging.getLogger("pyomo").setLevel(logging.WARNING)
logging.getLogger("gurobipy").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)

def _log_stage_duration(
    stage_name: str,
    start_time: float,
    enabled: bool,
) -> None:
    """
    Log the elapsed wall-clock time of one clearing stage.

    Args:
        stage_name:
            Label printed in the log line.
        start_time:
            Start value taken from ``time.perf_counter()``.
        enabled:
            If False, nothing is logged.
    """
    if not enabled:
        return

    elapsed_seconds = perf_counter() - start_time

    logger.info(
        "EUPHEMIA timing | %-45s %.3f s",
        stage_name,
        elapsed_seconds,
    )

EPS = 1e-6  


# Pricing classification only; not a solver feasibility tolerance.
# 1e-7 MW = 0.1 W.
SIMPLE_BID_VOLUME_TOL_MW = 1e-7


def classify_simple_bid_acceptance(
    volume: float,
    acceptance: float,
    tolerance_mw: float = SIMPLE_BID_VOLUME_TOL_MW,
) -> str:
    """
    Classify a simple bid as zero-volume, rejected, full, or partial.

    The classification decides which price condition applies to the bid:
    rejected (out-of-the-money), full (in-the-money) or partial
    (at-the-money, price equals bid price). It is used for pricing only;
    the acceptance and the physical dispatch are not modified.

    The tolerance is capped at 49 % of the order volume, so that the
    rejected and full classes cannot overlap, even for very small orders.

    Args:
        volume:
            Signed submitted volume in MW (supply positive, demand negative).
        acceptance:
            Accepted fraction in [0, 1].
        tolerance_mw:
            Volume tolerance in MW below which the accepted or the
            unaccepted part is treated as zero.

    Returns:
        One of ``"zero-volume"``, ``"rejected"``, ``"full"``, ``"partial"``.

    Raises:
        ValueError: If an input is non-finite, the tolerance is negative or
            the acceptance lies outside [0, 1].
    """
    volume = float(volume)
    acceptance = float(acceptance)
    tolerance_mw = float(tolerance_mw)

    if not isfinite(volume) or not isfinite(acceptance):
        raise ValueError("Simple bid volume and acceptance must be finite")
    if not isfinite(tolerance_mw) or tolerance_mw < 0:
        raise ValueError("Simple bid volume tolerance must be non-negative")
    if not 0.0 <= acceptance <= 1.0:
        raise ValueError("Simple bid acceptance must be in [0, 1]")

    magnitude = abs(volume)
    if magnitude == 0.0:
        return "zero-volume"

    tolerance = min(tolerance_mw, 0.49 * magnitude)
    accepted_mw = magnitude * acceptance
    unaccepted_mw = magnitude * (1.0 - acceptance)

    if accepted_mw <= tolerance:
        return "rejected"
    if unaccepted_mw <= tolerance:
        return "full"
    return "partial"

def _storage_orders(orders: Orderbook) -> dict[str, dict]:
    """
    Return all Storage Orders (``bid_type == "SO"``) indexed by bid ID.

    Args:
        orders:
            Complete order book.

    Returns:
        Mapping ``bid_id -> order``. Empty if the order book has no storage.
    """
    return {
        order["bid_id"]: order
        for order in orders
        if order.get("bid_type") == "SO"
    }


def _validate_storage_order_static(order: dict) -> None:
    """
    Validate and convert the Storage Order fields that do not depend on the
    MTU horizon.

    Checks that ``node``, ``max_energy``, ``max_input_power``,
    ``max_output_power`` and ``cycling_cost`` exist and that the three
    operating limits are mappings. The scalar fields ``starting_energy``
    (default 0), ``efficiency`` (default 1), ``end_of_day_value`` (default 0)
    and ``cycling_cost`` are converted to finite floats in place.

    Args:
        order:
            Storage Order dictionary. Modified in place.

    Raises:
        ValueError: If a field is missing, null, non-numeric or non-finite,
            ``starting_energy`` or ``cycling_cost`` is negative, or
            ``efficiency`` lies outside [0, 1].
    """
    required_fields = {
        "node",
        "max_energy",
        "max_input_power",
        "max_output_power",
        "cycling_cost",
    }
    missing = [
        field
        for field in required_fields
        if order.get(field) is None
    ]

    if missing:
        raise ValueError(
            f"Storage Order '{order.get('bid_id')}' is missing required "
            f"field(s): {sorted(missing)}."
        )

    for field in (
        "max_energy",
        "max_input_power",
        "max_output_power",
    ):
        if not isinstance(order[field], Mapping):
            raise ValueError(
                f"Storage Order '{order['bid_id']}' field '{field}' "
                "must be a timestamp-to-value mapping."
            )

    for field, default in (
        ("starting_energy", 0.0),
        ("efficiency", 1.0),
        ("end_of_day_value", 0.0),
        ("cycling_cost", None),
    ):
        value = order.get(field, default)

        if value is None:
            raise ValueError(
                f"Storage Order '{order['bid_id']}' field '{field}' "
                "must not be null."
            )

        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Storage Order '{order['bid_id']}' field '{field}' "
                "must be numeric."
            ) from exc

        if not isfinite(value):
            raise ValueError(
                f"Storage Order '{order['bid_id']}' field '{field}' "
                "must be finite."
            )

        order[field] = value

    if order["starting_energy"] < 0:
        raise ValueError(
            f"Storage Order '{order['bid_id']}' has negative "
            "starting_energy."
        )

    if not 0.0 <= order["efficiency"] <= 1.0:
        raise ValueError(
            f"Storage Order '{order['bid_id']}' efficiency must be in "
            "[0, 1]."
        )

    if order["cycling_cost"] < 0:
        raise ValueError(
            f"Storage Order '{order['bid_id']}' cycling_cost must be "
            "non-negative."
        )


def _normalise_storage_series(
    order: dict,
    field: str,
    snapshots: list,
    default: float | None = None,
) -> dict:
    """
    Validate one Storage Order time series and return it as plain floats.

    The series must be a timestamp-to-value mapping that covers exactly the
    market MTUs, with finite, non-negative values.

    Args:
        order:
            Storage Order dictionary.
        field:
            Name of the time series, e.g. ``"max_energy"`` (MWh) or
            ``"max_input_power"`` (MW).
        snapshots:
            Start timestamps of all market products.
        default:
            Constant used if the field is missing or None. If None, a missing
            series raises an error.

    Returns:
        Dictionary ``timestamp -> float`` in the order of ``snapshots``.

    Raises:
        ValueError: If the series is missing without default, is not a
            mapping, misses or adds timestamps, or contains invalid values.
    """
    values = order.get(field)

    if values is None:
        if default is None:
            raise ValueError(
                f"Storage Order '{order['bid_id']}' is missing required "
                f"time series '{field}'."
            )
        values = {timestamp: default for timestamp in snapshots}

    if not isinstance(values, Mapping):
        raise ValueError(
            f"Storage Order '{order['bid_id']}' field '{field}' must be "
            "a timestamp-to-value mapping."
        )

    missing = [timestamp for timestamp in snapshots if timestamp not in values]
    extra = [timestamp for timestamp in values if timestamp not in snapshots]

    if missing or extra:
        raise ValueError(
            f"Storage Order '{order['bid_id']}' field '{field}' must cover "
            "exactly all market MTUs. "
            f"Missing: {missing[:5]}; extra: {extra[:5]}."
        )

    result = {}

    for timestamp in snapshots:
        try:
            value = float(values[timestamp])
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Storage Order '{order['bid_id']}' field '{field}' at "
                f"'{timestamp}' must be numeric."
            ) from exc

        if not isfinite(value):
            raise ValueError(
                f"Storage Order '{order['bid_id']}' field '{field}' at "
                f"'{timestamp}' must be finite."
            )

        if value < 0:
            raise ValueError(
                f"Storage Order '{order['bid_id']}' field '{field}' at "
                f"'{timestamp}' must be non-negative."
            )

        result[timestamp] = value

    return result


def _validate_and_normalise_storage_orders(
    orders: Orderbook,
    snapshots: list,
) -> None:
    """
    Validate and normalise all Storage Orders for the clearing horizon.

    For every SO, the static fields and the four operating series
    (``max_energy``, ``max_input_power``, ``max_output_power``,
    ``min_energy``) are checked and replaced by their normalised versions.
    ``min_energy`` defaults to zero. Also checks
    ``min_energy[t] <= max_energy[t]`` for every MTU.

    Args:
        orders:
            Order book. Storage Orders are modified in place; other orders
            are ignored.
        snapshots:
            Start timestamps of all market products.

    Raises:
        ValueError: If a Storage Order is invalid.
    """
    for order in orders:
        if order.get("bid_type") != "SO":
            continue

        _validate_storage_order_static(order)

        order["max_energy"] = _normalise_storage_series(
            order,
            "max_energy",
            snapshots,
        )
        order["max_input_power"] = _normalise_storage_series(
            order,
            "max_input_power",
            snapshots,
        )
        order["max_output_power"] = _normalise_storage_series(
            order,
            "max_output_power",
            snapshots,
        )
        order["min_energy"] = _normalise_storage_series(
            order,
            "min_energy",
            snapshots,
            default=0.0,
        )

        for timestamp in snapshots:
            if order["min_energy"][timestamp] > order["max_energy"][timestamp]:
                raise ValueError(
                    f"Storage Order '{order['bid_id']}' violates "
                    "0 <= min_energy[t] <= max_energy[t] at "
                    f"'{timestamp}'."
                )


def _add_storage_constraints(
    model: pyo.ConcreteModel,
    storage_orders: dict[str, dict],
    snapshots: list,
) -> None:
    """
    Add the continuous operating constraints of all Storage Orders.

    For every storage order and MTU:

        soc[t] = soc[t-1] + 0.25 * efficiency * charge[t] - 0.25 * discharge[t]
        min_energy[t] <= soc[t] <= max_energy[t]
        charge[t]     <= max_input_power[t]
        discharge[t]  <= max_output_power[t]

    with ``soc[-1] = starting_energy``. The efficiency is applied on
    charging only. Charge and discharge are not mutually exclusive.
    No end-of-day SOC constraint is added; the terminal state only enters
    the objective through ``end_of_day_value``.

    Args:
        model:
            Master model that already contains ``charge``, ``discharge`` and
            ``soc`` variables. Receives ``model.storage_constraints``.
        storage_orders:
            Validated Storage Orders indexed by bid ID.
        snapshots:
            Ordered start timestamps of all market products.
    """
    if not storage_orders:
        return

    model.storage_constraints = pyo.ConstraintList()

    for bid_id, order in storage_orders.items():
        for index, timestamp in enumerate(snapshots):
            previous_soc = (
                order["starting_energy"]
                if index == 0
                else model.soc[bid_id, snapshots[index - 1]]
            )

            model.storage_constraints.add(
                model.soc[bid_id, timestamp]
                == previous_soc
                + model.mtu_hours
                * order["efficiency"]
                * model.charge[bid_id, timestamp]
                - model.mtu_hours
                * model.discharge[bid_id, timestamp]
            )

            model.storage_constraints.add(
                model.soc[bid_id, timestamp]
                >= order["min_energy"][timestamp]
            )
            model.storage_constraints.add(
                model.soc[bid_id, timestamp]
                <= order["max_energy"][timestamp]
            )

            model.storage_constraints.add(
                model.charge[bid_id, timestamp]
                <= order["max_input_power"][timestamp]
            )
            model.storage_constraints.add(
                model.discharge[bid_id, timestamp]
                <= order["max_output_power"][timestamp]
            )
            
def _validate_market_products(
    market_products: list[MarketProduct],
) -> pd.Index:
    """
    Validate a uniform run of 15-minute or hourly market products.

    Product starts must be unique and aligned to the chosen duration.
    Mixed-resolution runs are not supported.
    """
    if not market_products:
        raise ValueError("At least one market product is required.")

    supported = {
        pd.Timedelta(minutes=15),
        pd.Timedelta(hours=1),
    }
    expected_duration = None
    starts = []

    for product in market_products:
        try:
            start = pd.Timestamp(product[0])
            end = pd.Timestamp(product[1])
            duration = end - start
        except (TypeError, ValueError, IndexError) as exc:
            raise ValueError(
                "Market products must contain valid start and end timestamps."
            ) from exc

        if pd.isna(start) or pd.isna(end):
            raise ValueError("Market-product timestamps must not be null.")

        if duration not in supported:
            raise ValueError(
                "Only 15-minute and hourly products are supported; "
                f"product starting at '{start}' has duration '{duration}'."
            )

        if expected_duration is None:
            expected_duration = duration
        elif duration != expected_duration:
            raise ValueError(
                "Mixed-resolution market products are not supported."
            )

        aligned = (
            start.second == 0
            and start.microsecond == 0
            and start.nanosecond == 0
        )
        if duration == pd.Timedelta(hours=1):
            aligned = aligned and start.minute == 0
        else:
            aligned = aligned and start.minute % 15 == 0

        if not aligned:
            raise ValueError(
                f"Product start '{start}' is not aligned to '{duration}'."
            )

        starts.append(product[0])

    snapshots = pd.Index(starts)
    if snapshots.has_duplicates:
        raise ValueError(
            "Market products contain duplicate start timestamps."
        )

    return snapshots


def _market_mtu_hours(market_products: list[MarketProduct]) -> float:
    """Validate the products and return their common duration in hours."""
    _validate_market_products(market_products)
    duration = (
        pd.Timestamp(market_products[0][1])
        - pd.Timestamp(market_products[0][0])
    )
    return float(duration / pd.Timedelta(hours=1))


def _validate_consecutive_products(
    market_products: list[MarketProduct],
) -> None:
    """Require chronological, consecutive products for storage or FBMC."""
    starts = pd.DatetimeIndex(_validate_market_products(market_products))
    duration = (
        pd.Timestamp(market_products[0][1])
        - pd.Timestamp(market_products[0][0])
    )

    if len(starts) > 1 and not ((starts[1:] - starts[:-1]) == duration).all():
        raise ValueError(
            "Storage and FBMC require consecutive market products "
            "in chronological order."
        )


def _validate_order_product_times(
    orders: Orderbook,
    market_products: list[MarketProduct],
) -> None:
    """Ensure simple orders and block profiles reference market products."""
    product_ends = {
        pd.Timestamp(product[0]): pd.Timestamp(product[1])
        for product in market_products
    }

    for order in orders:
        bid_type = order.get("bid_type")

        if bid_type == "SB":
            start = pd.Timestamp(order["start_time"])
            if start not in product_ends:
                raise ValueError(
                    f"Simple order '{order['bid_id']}' starts outside "
                    "the market products."
                )

            end = order.get("end_time")
            if end is not None and pd.Timestamp(end) != product_ends[start]:
                raise ValueError(
                    f"Simple order '{order['bid_id']}' must end at "
                    "the end of its market product."
                )

        elif bid_type in ("BB", "LB"):
            for timestamp in order["volume"]:
                if pd.Timestamp(timestamp) not in product_ends:
                    raise ValueError(
                        f"Block order '{order['bid_id']}' contains a "
                        f"timestamp outside the market products: {timestamp}."
                    )


def get_exclusive_groups(orders: Orderbook) -> dict[object, list[str]]:
    """
    Group block bids by their ``exclusive_group_id``.

    Only block orders (``BB``, ``LB``) are considered. Groups with a single
    member are dropped because they impose no restriction.

    Args:
        orders:
            Order book.

    Returns:
        Mapping ``group_id -> [bid_id, ...]`` for groups with at least two
        members.
    """
    groups: dict[object, list[str]] = defaultdict(list)

    for order in orders:
        if order["bid_type"] in ["BB", "LB"]:
            group_id = order.get("exclusive_group_id")

            if group_id is not None:
                groups[group_id].append(order["bid_id"])

    return {
        group_id: bid_ids
        for group_id, bid_ids in groups.items()
        if len(bid_ids) > 1
    }


def load_ntc_connections(
    ntc_connections: str | Path | pd.DataFrame | None,
    snapshots: pd.Index,
) -> dict:
    """
    Load and validate time-dependent NTC connection data in MW.

    Required columns are ``line_id``, ``from_zone``, ``to_zone``,
    ``timestamp``, ``capacity_up`` and ``capacity_down``. Every line must
    have fixed end zones and one non-negative capacity pair for every
    snapshot. A positive flow runs from ``from_zone`` to ``to_zone``.

    Args:
        ntc_connections:
            DataFrame, CSV path or None.
        snapshots:
            Start timestamps of all market products.

    Returns:
        Dictionary with the keys ``line_ids``, ``zone_ids``, ``from_zone``
        and ``to_zone`` (indexed by line), and ``capacity_up`` and
        ``capacity_down`` (indexed by ``(timestamp, line_id)``). All entries
        are empty if ``ntc_connections`` is None.

    Raises:
        TypeError: If the input type is not supported.
        ValueError: If columns are missing, rows are duplicated or
            incomplete, or capacities are null or negative.
    """
    empty_result = {
        "line_ids": [],
        "zone_ids": [],
        "from_zone": {},
        "to_zone": {},
        "capacity_up": {},
        "capacity_down": {},
    }

    if ntc_connections is None:
        return empty_result

    if isinstance(ntc_connections, (str, Path)):
        ntc_data = pd.read_csv(ntc_connections)
    elif isinstance(ntc_connections, pd.DataFrame):
        ntc_data = ntc_connections.copy()
    else:
        raise TypeError(
            "ntc_connections must be None, a pandas DataFrame, or a CSV path."
        )

    required_columns = {
        "line_id",
        "from_zone",
        "to_zone",
        "timestamp",
        "capacity_up",
        "capacity_down",
    }
    missing_columns = required_columns.difference(ntc_data.columns)

    if missing_columns:
        raise ValueError(
            "NTC data is missing required columns: "
            f"{sorted(missing_columns)}"
        )

    if pd.api.types.is_datetime64_any_dtype(snapshots):
        ntc_data["timestamp"] = pd.to_datetime(ntc_data["timestamp"])

    ntc_data = ntc_data.set_index(["timestamp", "line_id"], drop=False)

    if ntc_data.index.has_duplicates:
        duplicates = ntc_data.index[ntc_data.index.duplicated()].tolist()
        raise ValueError(
            "NTC data contains duplicate (timestamp, line_id) rows. "
            f"Examples: {duplicates[:5]}"
        )

    line_ids = pd.Index(ntc_data["line_id"].unique())
    zone_ids = pd.Index(
        pd.concat([ntc_data["from_zone"], ntc_data["to_zone"]]).unique()
    )

    from_zone = {}
    to_zone = {}
    capacity_up = {}
    capacity_down = {}

    for line_id in line_ids:
        line_data = ntc_data[ntc_data["line_id"] == line_id]
        from_zones = line_data["from_zone"].unique()
        to_zones = line_data["to_zone"].unique()

        if len(from_zones) != 1 or len(to_zones) != 1:
            raise ValueError(
                f"NTC line '{line_id}' must have one fixed from_zone and "
                "one fixed to_zone for all timestamps."
            )

        from_zone[line_id] = from_zones[0]
        to_zone[line_id] = to_zones[0]

        for timestamp in snapshots:
            key = (timestamp, line_id)

            if key not in ntc_data.index:
                raise ValueError(
                    f"NTC data has no capacity row for line '{line_id}' "
                    f"at market-product timestamp '{timestamp}'."
                )

            row = ntc_data.loc[key]

            if pd.isna(row["capacity_up"]) or pd.isna(row["capacity_down"]):
                raise ValueError(
                    f"NTC capacities must not be null for line '{line_id}' "
                    f"at timestamp '{timestamp}'."
                )

            if row["capacity_up"] < 0 or row["capacity_down"] < 0:
                raise ValueError(
                    f"NTC capacities must be non-negative for line '{line_id}' "
                    f"at timestamp '{timestamp}'."
                )

            capacity_up[key] = float(row["capacity_up"])
            capacity_down[key] = float(row["capacity_down"])

    return {
        "line_ids": list(line_ids),
        "zone_ids": list(zone_ids),
        "from_zone": from_zone,
        "to_zone": to_zone,
        "capacity_up": capacity_up,
        "capacity_down": capacity_down,
    }


def _get_order_net_position_expression(
    model: pyo.ConcreteModel,
    orders: Orderbook,
    zone: str,
    timestamp,
):
    """
    Build the accepted supply-minus-demand expression of one zone and MTU.

    Simple orders contribute ``volume * xs``, block orders
    ``volume[t] * xb`` and storage orders ``discharge - charge``.
    Supply is positive, demand negative; all quantities are in MW.

    Args:
        model:
            Master model with the variables ``xs``, ``xb``, ``charge`` and
            ``discharge``.
        orders:
            Order book.
        zone:
            Bidding zone.
        timestamp:
            Start timestamp of the MTU.

    Returns:
        Pyomo expression for the zonal net position in MW (positive = net
        export).
    """
    expression = 0.0

    for order in orders:
        if (
            order["bid_type"] == "SB"
            and order["node"] == zone
            and order["start_time"] == timestamp
        ):
            expression += order["volume"] * model.xs[order["bid_id"]]

        elif (
            order["bid_type"] in ["BB", "LB"]
            and order["node"] == zone
            and timestamp in order["volume"]
        ):
            expression += (
                order["volume"][timestamp] * model.xb[order["bid_id"]]
            )

        elif (
            order["bid_type"] == "SO"
            and order["node"] == zone
        ):
            expression += (
                model.discharge[order["bid_id"], timestamp]
                - model.charge[order["bid_id"], timestamp]
            )

    return expression


def market_clearing_opt_constraints(
    model: pyo.ConcreteModel,
    orders: Orderbook,
    market_products: list[MarketProduct],
    with_linked_bids: bool,
    with_exclusive_groups: bool,
    market_zone_ids: list[str],
    fbmc_params: dict | None = None,
    ntc_params: dict | None = None,
):
    """
    Add all sets, variables and constraints of the master problem.

    Variables:
    - ``xs``: acceptance of simple bids in [0, 1];
    - ``x``: binary activation of block bids;
    - ``xb``: acceptance ratio of block bids in [0, 1];
    - ``net_position[t, zone]``: net position in MW;
    - ``charge``, ``discharge`` (MW) and ``soc`` (MWh) of storage orders;
    - ``net_export_fb[t, zone]`` (FBMC) and ``ntc_flow[t, line]`` (NTC).

    Constraints:
    - minimum acceptance ratio: ``mar * x <= xb <= x``;
    - linked blocks: ``xb[child] <= xb[parent]`` (if enabled);
    - exclusive groups: sum of ``xb`` per group at most one (if enabled);
    - net-position definition from accepted orders;
    - NTC capacities and FB domain (PTDF * net export <= RAM), with FB
      balance summing to zero;
    - zonal balance: net position equals FB net export plus NTC exports
      minus NTC imports;
    - storage operation (see ``_add_storage_constraints``).

    Args:
        model:
            Empty or partially filled Pyomo model. Modified in place.
        orders:
            Order book.
        market_products:
            15-minute market products.
        with_linked_bids:
            Add parent-child constraints.
        with_exclusive_groups:
            Add exclusive-group constraints.
        market_zone_ids:
            All market zones.
        fbmc_params:
            Output of ``to_clearing_input`` or None.
        ntc_params:
            Output of ``load_ntc_connections`` or None.
    """
    snapshots = [product[0] for product in market_products]
    fbmc_params = fbmc_params or {}
    ntc_params = ntc_params or {}

    fbmc_zone_ids = list(fbmc_params.get("fbmc_zone_ids", []))
    cnec_list = list(fbmc_params.get("cnec_list", []))
    ntc_line_ids = list(ntc_params.get("line_ids", []))
    storage_orders = _storage_orders(orders)

    model.T = pyo.Set(initialize=snapshots, ordered=True)
    model.zones = pyo.Set(initialize=market_zone_ids, ordered=True)
    model.fbmc_zones = pyo.Set(initialize=fbmc_zone_ids, ordered=True)
    model.cnecs = pyo.Set(initialize=cnec_list, ordered=True)
    model.ntc_lines = pyo.Set(initialize=ntc_line_ids, ordered=True)

    model.sBids = pyo.Set(
        initialize=[
            order["bid_id"]
            for order in orders
            if order["bid_type"] == "SB"
        ]
    )
    model.bBids = pyo.Set(
        initialize=[
            order["bid_id"]
            for order in orders
            if order["bid_type"] in ["BB", "LB"]
        ]
    )
    model.storage_bids = pyo.Set(
        initialize=list(storage_orders),
        ordered=True,
    )
    model.xs = pyo.Var(
        model.sBids,
        domain=pyo.NonNegativeReals,
        bounds=(0.0, 1.0),
    )
    model.x = pyo.Var(model.bBids, domain=pyo.Binary)
    model.xb = pyo.Var(
        model.bBids,
        domain=pyo.NonNegativeReals,
        bounds=(0.0, 1.0),
    )
    model.net_position = pyo.Var(
        model.T,
        model.zones,
        domain=pyo.Reals,
    )

    if storage_orders:
        model.charge = pyo.Var(
            model.storage_bids,
            model.T,
            domain=pyo.NonNegativeReals,
        )
        model.discharge = pyo.Var(
            model.storage_bids,
            model.T,
            domain=pyo.NonNegativeReals,
        )
        model.soc = pyo.Var(
            model.storage_bids,
            model.T,
            domain=pyo.NonNegativeReals,
        )
        _add_storage_constraints(
            model=model,
            storage_orders=storage_orders,
            snapshots=snapshots,
        )

    if fbmc_zone_ids:
        model.net_export_fb = pyo.Var(
            model.T,
            model.fbmc_zones,
            domain=pyo.Reals,
        )

    if ntc_line_ids:
        model.ntc_flow = pyo.Var(
            model.T,
            model.ntc_lines,
            domain=pyo.Reals,
        )

    model.block_mar_constraints = pyo.ConstraintList()

    for order in orders:
        if order["bid_type"] not in ["BB", "LB"]:
            continue

        mar = order.get("min_acceptance_ratio", 1.0)

        if mar is None:
            mar = 1.0

        bid_id = order["bid_id"]
        model.block_mar_constraints.add(
            model.xb[bid_id] >= mar * model.x[bid_id]
        )
        model.block_mar_constraints.add(
            model.xb[bid_id] <= model.x[bid_id]
        )

    if with_linked_bids:
        model.linked_bid_constraints = pyo.ConstraintList()

        for order in orders:
            parent_bid_id = order.get("parent_bid_id")

            if (
                order["bid_type"] in ["BB", "LB"]
                and parent_bid_id in model.bBids
            ):
                model.linked_bid_constraints.add(
                    model.xb[order["bid_id"]]
                    <= model.xb[parent_bid_id]
                )

    if with_exclusive_groups:
        model.exclusive_group_constraints = pyo.ConstraintList()

        for bid_ids in get_exclusive_groups(orders).values():
            model.exclusive_group_constraints.add(
                sum(model.xb[bid_id] for bid_id in bid_ids) <= 1
            )

    def net_position_rule(model, zone, timestamp):
        """Pyomo rule: net position equals the accepted order volumes."""
        return model.net_position[timestamp, zone] == (
            _get_order_net_position_expression(
                model=model,
                orders=orders,
                zone=zone,
                timestamp=timestamp,
            )
        )

    model.net_position_definition = pyo.Constraint(
        model.zones,
        model.T,
        rule=net_position_rule,
    )

    if ntc_line_ids:
        model.ntc_capacity_constraints = pyo.ConstraintList()

        for timestamp in model.T:
            for line_id in model.ntc_lines:
                model.ntc_capacity_constraints.add(
                    model.ntc_flow[timestamp, line_id]
                    <= ntc_params["capacity_up"][(timestamp, line_id)]
                )
                model.ntc_capacity_constraints.add(
                    model.ntc_flow[timestamp, line_id]
                    >= -ntc_params["capacity_down"][(timestamp, line_id)]
                )

    if fbmc_zone_ids:

        def fb_balance_rule(model, timestamp):
            """Pyomo rule: FB net exports of all FB zones sum to zero."""
            return sum(
                model.net_export_fb[timestamp, zone]
                for zone in model.fbmc_zones
            ) == 0.0

        model.fb_balance = pyo.Constraint(model.T, rule=fb_balance_rule)
        model.fbmc_constraints = pyo.ConstraintList()

        for timestamp in model.T:
            for cnec in model.cnecs:
                model.fbmc_constraints.add(
                    sum(
                        fbmc_params["ptdf_zonal"][(timestamp, cnec, zone)]
                        * model.net_export_fb[timestamp, zone]
                        for zone in model.fbmc_zones
                    )
                    <= fbmc_params["ram"][(timestamp, cnec)]
                )

    def zonal_balance_rule(model, zone, timestamp):
        """Pyomo rule: net position equals FB net export plus net NTC export."""
        ntc_export = sum(
            model.ntc_flow[timestamp, line_id]
            for line_id in model.ntc_lines
            if ntc_params["from_zone"][line_id] == zone
        ) - sum(
            model.ntc_flow[timestamp, line_id]
            for line_id in model.ntc_lines
            if ntc_params["to_zone"][line_id] == zone
        )

        fb_export = (
            model.net_export_fb[timestamp, zone]
            if zone in model.fbmc_zones
            else 0.0
        )

        return model.net_position[timestamp, zone] == fb_export + ntc_export

    model.zonal_balance = pyo.Constraint(
        model.zones,
        model.T,
        rule=zonal_balance_rule,
    )


def _build_welfare_expression(
    model: pyo.ConcreteModel,
    orders: Orderbook,
):
    """
    Build the welfare expression in EUR.

    Prices are in EUR/MWh and accepted volumes in MW; the 0.25 h MTU
    duration converts them to energy. Supply is positive and demand negative,
    so ``-price * volume * 0.25 * acceptance`` is the supply cost (negative)
    or the demand value (positive). Storage orders contribute their cycling
    cost on discharged energy and the terminal value of the last SOC.

    Args:
        model:
            Master model.
        orders:
            Order book.

    Returns:
        Pyomo expression for the welfare in EUR.
    """
    welfare = 0.0

    for order in orders:
        if order["bid_type"] == "SB":
            welfare += (
                -order["price"]
                * order["volume"]
                * model.mtu_hours
                * model.xs[order["bid_id"]]
            )

        elif order["bid_type"] in ["BB", "LB"]:
            welfare += sum(
                -order["price"]
                * volume
                * model.mtu_hours
                * model.xb[order["bid_id"]]
                for volume in order["volume"].values()
            )

        elif order["bid_type"] == "SO":
            last_timestamp = list(model.T)[-1]

            welfare += (
                -sum(
                    model.mtu_hours
                    * order["cycling_cost"]
                    * model.discharge[order["bid_id"], timestamp]
                    for timestamp in model.T
                )
                + order["end_of_day_value"]
                * model.soc[order["bid_id"], last_timestamp]
            )

    return welfare


def market_clearing_opt_objective(
    model: pyo.ConcreteModel,
    orders: Orderbook,
):
    """
    Add the welfare expression and the maximisation objective to the model.

    Creates ``model.welfare`` (Expression) and ``model.objective``.

    Args:
        model:
            Master model. Modified in place.
        orders:
            Order book.
    """
    model.welfare = pyo.Expression(
        expr=_build_welfare_expression(model, orders)
    )
    model.objective = pyo.Objective(
        expr=model.welfare,
        sense=pyo.maximize,
    )


def build_market_clearing_model(
    orders: Orderbook,
    market_products: list[MarketProduct],
    with_linked_bids: bool,
    with_exclusive_groups: bool,
    market_zone_ids: list[str],
    fbmc_params: dict | None = None,
    ntc_params: dict | None = None,
    func_constraints=market_clearing_opt_constraints,
    func_objective=market_clearing_opt_objective,
):
    """
    Build the welfare-maximising master model without solving it.

    Adds an empty ``price_feasibility_cuts`` constraint list that the local
    price-conflict cuts are appended to later.

    Args:
        orders:
            Order book.
        market_products:
            15-minute market products.
        with_linked_bids:
            Add parent-child constraints.
        with_exclusive_groups:
            Add exclusive-group constraints.
        market_zone_ids:
            All market zones.
        fbmc_params:
            FBMC clearing input or None.
        ntc_params:
            NTC clearing input or None.
        func_constraints:
            Function that adds sets, variables and constraints.
        func_objective:
            Function that adds the objective.

    Returns:
        Pyomo ``ConcreteModel``.
    """
    model = pyo.ConcreteModel()
    model.mtu_hours = _market_mtu_hours(market_products)

    func_constraints(
        model=model,
        orders=orders,
        market_products=market_products,
        with_linked_bids=with_linked_bids,
        with_exclusive_groups=with_exclusive_groups,
        market_zone_ids=market_zone_ids,
        fbmc_params=fbmc_params,
        ntc_params=ntc_params,
    )
    func_objective(model=model, orders=orders)
    model.price_feasibility_cuts = pyo.ConstraintList()

    return model


def market_clearing_opt(   # TODO check if this function is still used somewhere or just a legacy artefact
    orders: Orderbook,
    market_products: list[MarketProduct],
    with_linked_bids: bool,
    with_exclusive_groups: bool,
    market_zone_ids: list[str],
    fbmc_params: dict | None = None,
    ntc_params: dict | None = None,
    solver: OptSolver | None = None,
    solver_options: dict | None = None,
    func_constraints=market_clearing_opt_constraints,
    func_objective=market_clearing_opt_objective,
):
    """
    Build and solve one master model without price-feasibility handling.

    Convenience wrapper around ``build_market_clearing_model``. The
    production path in ``ComplexClearingRole.clear`` uses
    ``solve_master_with_price_cuts`` instead.

    Args:
        orders, market_products, with_linked_bids, with_exclusive_groups,
        market_zone_ids, fbmc_params, ntc_params, func_constraints,
        func_objective:
            See ``build_market_clearing_model``.
        solver:
            Pyomo solver instance (required).
        solver_options:
            Solver options.

    Returns:
        Tuple ``(model, results)`` of the solved model and the solver results.

    Raises:
        ValueError: If no solver is given.
    """
    if solver is None:
        raise ValueError("A Pyomo solver instance must be provided.")

    model = build_market_clearing_model(
        orders=orders,
        market_products=market_products,
        with_linked_bids=with_linked_bids,
        with_exclusive_groups=with_exclusive_groups,
        market_zone_ids=market_zone_ids,
        fbmc_params=fbmc_params,
        ntc_params=ntc_params,
        func_constraints=func_constraints,
        func_objective=func_objective,
    )
    results = solver.solve(model, options=solver_options or {})

    return model, results


def _result_is_infeasible(results) -> bool:
    """
    Return True if the solver reports an infeasible or unbounded problem.

    The check is a substring test on the lower-case termination condition.
    """
    termination = str(results.solver.termination_condition).lower()
    return "infeasible" in termination or "unbounded" in termination


def _result_has_solution(results) -> bool:
    """
    Return True if the termination condition contains no failure keyword.

    Failure keywords are ``infeasible``, ``unbounded``, ``invalid`` and
    ``error``. Time-limit or gap terminations therefore count as solutions.   # TODO add time-limit or gap terminations to failures or raise warning?
    """
    termination = str(results.solver.termination_condition).lower()

    return not any(
        failure in termination
        for failure in [
            "infeasible",
            "unbounded",
            "invalid",
            "error",
        ]
    )


def _solve_checked(
    solver: OptSolver,
    model: pyo.ConcreteModel,
    solver_options: dict,
    context: str,
):
    """
    Solve a model and raise if no feasible solution is found.

    Args:
        solver:
            Pyomo solver instance.
        model:
            Model to solve.
        solver_options:
            Solver options.
        context:
            Label used in error messages.

    Returns:
        Solver results.

    Raises:
        Exception: If the solver call fails or the termination condition
            indicates no solution.
    """
    try:
        results = solver.solve(model, options=solver_options)
    except Exception as exc:
        raise Exception(f"{context} failed: {exc}") from exc

    if not _result_has_solution(results):
        raise Exception(
            f"{context} did not produce a feasible solution "
            f"({results.solver.termination_condition})."
        )

    return results


def _collect_master_solution(model: pyo.ConcreteModel) -> dict:
    """
    Extract the primal master solution needed by pricing and tie-breaking.

    Args:
        model:
            Solved master model.

    Returns:
        Dictionary with:
        - ``selected_x``: block activation (0 or 1) per block;
        - ``simple_acceptance`` and ``block_acceptance``: values clipped to
          [0, 1];
        - ``storage_dispatch``: ``charge`` and ``discharge`` (MW) and
          ``soc`` (MWh) per storage order and timestamp;
        - ``ntc_flow``: flows (MW) per ``(timestamp, line)``;
        - ``fb_net_export``: FB net exports (MW) per ``(timestamp, zone)``.
        Entries that do not exist in the model are empty dictionaries.
    """
    selected_x = {
        bid_id: int(pyo.value(model.x[bid_id]) >= 0.5)
        for bid_id in model.bBids
    }
    simple_acceptance = {
        bid_id: min(1.0, max(0.0, float(pyo.value(model.xs[bid_id]))))
        for bid_id in model.sBids
    }
    block_acceptance = {
        bid_id: min(1.0, max(0.0, float(pyo.value(model.xb[bid_id]))))
        for bid_id in model.bBids
    }

    storage_dispatch = {}

    if hasattr(model, "storage_bids") and len(model.storage_bids):
        storage_dispatch = {
            bid_id: {
                "charge": {
                    timestamp: float(
                        pyo.value(model.charge[bid_id, timestamp])
                    )
                    for timestamp in model.T
                },
                "discharge": {
                    timestamp: float(
                        pyo.value(model.discharge[bid_id, timestamp])
                    )
                    for timestamp in model.T
                },
                "soc": {
                    timestamp: float(
                        pyo.value(model.soc[bid_id, timestamp])
                    )
                    for timestamp in model.T
                },
            }
            for bid_id in model.storage_bids
        }

    ntc_flow = {}
    fb_net_export = {}

    if hasattr(model, "ntc_flow"):
        ntc_flow = {
            (timestamp, line_id): float(
                pyo.value(model.ntc_flow[timestamp, line_id])
            )
            for timestamp in model.T
            for line_id in model.ntc_lines
        }

    if hasattr(model, "net_export_fb"):
        fb_net_export = {
            (timestamp, zone): float(
                pyo.value(model.net_export_fb[timestamp, zone])
            )
            for timestamp in model.T
            for zone in model.fbmc_zones
        }

    return {
        "selected_x": selected_x,
        "simple_acceptance": simple_acceptance,
        "block_acceptance": block_acceptance,
        "storage_dispatch": storage_dispatch,
        "ntc_flow": ntc_flow,
        "fb_net_export": fb_net_export,
    }

def _add_storage_price_optimality_conditions(
    model: pyo.ConcreteModel,
    orders: Orderbook,
    master_solution: dict,
) -> None:
    """
    Add LP dual feasibility and strong-duality conditions for Storage Orders.

    The cleared storage dispatch is fixed through ``master_solution``.
    The added constraints require the selected zonal prices to make this
    dispatch profit-maximising among all feasible continuous storage
    schedules:

    - dual variables for the charge, discharge and SOC bounds (non-negative)
      and for the SOC balance (free);
    - stationarity with respect to ``charge``, ``discharge`` and ``soc``;
    - strong duality: the cleared surplus equals the dual objective within
      ``EPS``.

    Args:
        model:
            Price model with ``model.price``. Modified in place.
        orders:
            Order book.
        master_solution:
            Output of ``_collect_master_solution``.
    """
    storage_orders = _storage_orders(orders)

    if not storage_orders:
        return

    snapshots = list(model.T)
    last_timestamp = snapshots[-1]

    model.storage_bids = pyo.Set(
        initialize=list(storage_orders),
        ordered=True,
    )

    # Dual variables for charge upper/lower bounds.
    model.storage_charge_upper_dual = pyo.Var(
        model.storage_bids,
        model.T,
        domain=pyo.NonNegativeReals,
    )
    model.storage_charge_lower_dual = pyo.Var(
        model.storage_bids,
        model.T,
        domain=pyo.NonNegativeReals,
    )

    # Dual variables for discharge upper/lower bounds.
    model.storage_discharge_upper_dual = pyo.Var(
        model.storage_bids,
        model.T,
        domain=pyo.NonNegativeReals,
    )
    model.storage_discharge_lower_dual = pyo.Var(
        model.storage_bids,
        model.T,
        domain=pyo.NonNegativeReals,
    )

    # Dual variables for SOC upper/lower bounds.
    model.storage_soc_upper_dual = pyo.Var(
        model.storage_bids,
        model.T,
        domain=pyo.NonNegativeReals,
    )
    model.storage_soc_lower_dual = pyo.Var(
        model.storage_bids,
        model.T,
        domain=pyo.NonNegativeReals,
    )

    # Free dual variables for SOC transition equalities.
    model.storage_soc_balance_dual = pyo.Var(
        model.storage_bids,
        model.T,
        domain=pyo.Reals,
    )

    model.storage_price_optimality = pyo.ConstraintList()

    for bid_id, order in storage_orders.items():
        dispatch = master_solution["storage_dispatch"][bid_id]

        for index, timestamp in enumerate(snapshots):
            price = model.price[timestamp, order["node"]]
            soc_dual = model.storage_soc_balance_dual[bid_id, timestamp]

            # Stationarity with respect to charge[t].
            model.storage_price_optimality.add(
                -model.mtu_hours * price
                - model.mtu_hours * order["efficiency"] * soc_dual
                - model.storage_charge_upper_dual[bid_id, timestamp]
                + model.storage_charge_lower_dual[bid_id, timestamp]
                == 0.0
            )

            # Stationarity with respect to discharge[t].
            model.storage_price_optimality.add(
                model.mtu_hours
                * (price - order["cycling_cost"])
                + model.mtu_hours * soc_dual
                - model.storage_discharge_upper_dual[bid_id, timestamp]
                + model.storage_discharge_lower_dual[bid_id, timestamp]
                == 0.0
            )

            # Stationarity with respect to SOC[t].
            if timestamp == last_timestamp:
                model.storage_price_optimality.add(
                    order["end_of_day_value"]
                    + soc_dual
                    - model.storage_soc_upper_dual[bid_id, timestamp]
                    + model.storage_soc_lower_dual[bid_id, timestamp]
                    == 0.0
                )
            else:
                next_timestamp = snapshots[index + 1]

                model.storage_price_optimality.add(
                    soc_dual
                    - model.storage_soc_balance_dual[
                        bid_id,
                        next_timestamp,
                    ]
                    - model.storage_soc_upper_dual[bid_id, timestamp]
                    + model.storage_soc_lower_dual[bid_id, timestamp]
                    == 0.0
                )

        cleared_surplus = (
            sum(
                model.mtu_hours
                * (
                    model.price[timestamp, order["node"]]
                    * (
                        dispatch["discharge"][timestamp]
                        - dispatch["charge"][timestamp]
                    )
                    - order["cycling_cost"]
                    * dispatch["discharge"][timestamp]
                )
                for timestamp in snapshots
            )
            + order["end_of_day_value"]
            * dispatch["soc"][last_timestamp]
        )

        dual_objective = (
            sum(
                model.storage_charge_upper_dual[bid_id, timestamp]
                * order["max_input_power"][timestamp]
                + model.storage_discharge_upper_dual[bid_id, timestamp]
                * order["max_output_power"][timestamp]
                + model.storage_soc_upper_dual[bid_id, timestamp]
                * order["max_energy"][timestamp]
                - model.storage_soc_lower_dual[bid_id, timestamp]
                * order["min_energy"][timestamp]
                for timestamp in snapshots
            )
            - model.storage_soc_balance_dual[bid_id, snapshots[0]]
            * order["starting_energy"]
        )

        # Strong duality: the cleared primal storage surplus equals the
        # storage LP dual objective. EPS avoids false infeasibility from
        # master-solution floating-point tolerances.
        model.storage_price_optimality.add(
            cleared_surplus - dual_objective <= EPS
        )
        model.storage_price_optimality.add(
            cleared_surplus - dual_objective >= -EPS
        )

def build_price_feasibility_model(
    orders: Orderbook,
    market_products: list[MarketProduct],
    market_zone_ids: list[str],
    fbmc_params: dict | None,
    ntc_params: dict | None,
    master_solution: dict,
    price_floor: float,
    price_cap: float,
):
    """
    Build the fixed-dispatch price-feasibility model.

    The model contains:

    - simple-order price consistency;
    - accepted block surplus constraints;
    - linked-family block-surplus constraints;
    - NTC flow/price complementarity conditions;
    - FBMC PTDF congestion-price conditions;
    - storage price-optimality conditions.

    Block surplus is represented in EUR:

        (market_price - bid_price) * volume_mw * 0.25 * acceptance

    FBMC price conditions are:

        price[t, z]
        =
        fb_reference_price[t]
        - sum(PTDF[t, cnec, z] * fb_cnec_shadow[t, cnec] for cnec)

    A CNEC shadow price is forced to zero when the corresponding fixed
    master FB flow is strictly below its RAM. This enforces price
    convergence in an uncongested FB domain.

    Block-related constraints are kept in separate lists and mapped to the
    responsible block IDs, so that conflicts can be attributed to blocks.

    Args:
        orders:
            Order book.
        market_products:
            15-minute market products.
        market_zone_ids:
            All market zones.
        fbmc_params, ntc_params:
            Clearing inputs for FBMC and NTC (None if not used).
        master_solution:
            Output of ``_collect_master_solution``.
        price_floor, price_cap:
            Price bounds in EUR/MWh.

    Returns:
        Pyomo model with the price variables ``price[t, zone]`` and a
        zero objective (pure feasibility problem).
    """
    fbmc_params = fbmc_params or {}
    ntc_params = ntc_params or {}
    snapshots = [product[0] for product in market_products]

    fbmc_zone_ids = list(fbmc_params.get("fbmc_zone_ids", []))
    cnec_list = list(fbmc_params.get("cnec_list", []))

    model = pyo.ConcreteModel()
    model.mtu_hours = _market_mtu_hours(market_products)
    model.T = pyo.Set(initialize=snapshots, ordered=True)
    model.zones = pyo.Set(initialize=market_zone_ids, ordered=True)
    model.fbmc_zones = pyo.Set(initialize=fbmc_zone_ids, ordered=True)
    model.cnecs = pyo.Set(initialize=cnec_list, ordered=True)
    model.ntc_lines = pyo.Set(
        initialize=list(ntc_params.get("line_ids", [])),
        ordered=True,
    )

    model.price = pyo.Var(
        model.T,
        model.zones,
        domain=pyo.Reals,
        bounds=(price_floor, price_cap),
    )
    # Non-block pricing constraints remain separate from block-related surplus
    # constraints so that local price-feasibility conflicts can be classified.
    model.price_constraints = pyo.ConstraintList()
    model.block_surplus_constraints = pyo.ConstraintList()
    model.linked_family_surplus_constraints = pyo.ConstraintList()

    # Explicit ConstraintData -> responsible accepted block IDs mappings.
    # They are used by both native Gurobi IIS extraction and the deletion-based
    # conflict fallback.
    model.block_surplus_constraint_to_bid = {}
    model.linked_family_constraint_to_bids = {}

    # ------------------------------------------------------------------
    # Simple bids
    # ------------------------------------------------------------------

    for order in orders:
        if order["bid_type"] != "SB":
            continue

        acceptance = master_solution["simple_acceptance"][order["bid_id"]]
        price = model.price[order["start_time"], order["node"]]
        bid_price = order["price"]
        volume = order["volume"]

        if volume == 0:
            continue
        
        status = classify_simple_bid_acceptance(volume, acceptance)
        rejected = status == "rejected"
        full = status == "full"

        if volume > 0:
            if rejected:
                model.price_constraints.add(price <= bid_price)
            elif full:
                model.price_constraints.add(price >= bid_price)
            else:
                model.price_constraints.add(price == bid_price)
        else:
            if rejected:
                model.price_constraints.add(price >= bid_price)
            elif full:
                model.price_constraints.add(price <= bid_price)
            else:
                model.price_constraints.add(price == bid_price)

    # ------------------------------------------------------------------
    # Block and linked-block surplus
    # ------------------------------------------------------------------
    #
    # These constraints are kept separate and explicitly mapped to their
    # responsible accepted blocks. This supports a simplified EUPHEMIA-like
    # local-cut heuristic inspired by Sections 7.4-7.5 and Annex B of the
    # public EUPHEMIA description.
    # ------------------------------------------------------------------

    block_orders = {
        order["bid_id"]: order
        for order in orders
        if order["bid_type"] in ["BB", "LB"]
    }
    children_by_parent: dict[str, list[str]] = defaultdict(list)

    for bid_id, order in block_orders.items():
        parent_bid_id = order.get("parent_bid_id")

        if parent_bid_id in block_orders:
            children_by_parent[parent_bid_id].append(bid_id)

    block_surplus = {}

    for bid_id, order in block_orders.items():
        acceptance = master_solution["block_acceptance"].get(bid_id, 0.0)

        if acceptance <= EPS:
            continue

        block_surplus[bid_id] = sum(
            (
                model.price[timestamp, order["node"]]
                - order["price"]
            )
            * volume
            * model.mtu_hours
            * acceptance
            for timestamp, volume in order["volume"].items()
        )

    def accepted_descendants(root_bid_id: str) -> list[str]:
        """Return all accepted descendants of one linked block."""
        descendants = []
        stack = list(children_by_parent.get(root_bid_id, []))
        visited = set()

        while stack:
            child_bid_id = stack.pop()

            if child_bid_id in visited:
                continue

            visited.add(child_bid_id)
            stack.extend(children_by_parent.get(child_bid_id, []))

            if child_bid_id in block_surplus:
                descendants.append(child_bid_id)

        return descendants

    for bid_id, own_surplus in block_surplus.items():
        descendants = accepted_descendants(bid_id)

        if descendants:
            family_bid_ids = [bid_id, *descendants]
            constraint_data = (
                model.linked_family_surplus_constraints.add(
                    sum(
                        block_surplus[family_bid_id]
                        for family_bid_id in family_bid_ids
                    )
                    >= -EPS
                )
            )
            model.linked_family_constraint_to_bids[constraint_data] = (
                frozenset(family_bid_ids)
            )
        else:
            constraint_data = model.block_surplus_constraints.add(
                own_surplus >= -EPS
            )
            model.block_surplus_constraint_to_bid[constraint_data] = bid_id

    # ------------------------------------------------------------------
    # NTC price-flow consistency
    # ------------------------------------------------------------------

    for timestamp in model.T:
        for line_id in model.ntc_lines:
            flow = master_solution["ntc_flow"][(timestamp, line_id)]
            upper = ntc_params["capacity_up"][(timestamp, line_id)]
            lower = -ntc_params["capacity_down"][(timestamp, line_id)]

            from_zone = ntc_params["from_zone"][line_id]
            to_zone = ntc_params["to_zone"][line_id]

            from_price = model.price[timestamp, from_zone]
            to_price = model.price[timestamp, to_zone]

            if upper - lower <= EPS:
                pass  # zero-capacity line couples no prices
            elif lower + EPS < flow < upper - EPS:
                model.price_constraints.add(from_price == to_price)
            else:
                if flow >= upper - EPS:
                    model.price_constraints.add(from_price <= to_price)

                if flow <= lower + EPS:
                    model.price_constraints.add(from_price >= to_price)

    # ------------------------------------------------------------------
    # FBMC price-network consistency
    # ------------------------------------------------------------------
    #
    # The primal FB constraint is:
    #
    #   sum(PTDF[cnec, zone] * net_export_fb[zone]) <= RAM[cnec]
    #
    # For a fixed primal dispatch, valid zonal prices satisfy:
    #
    #   price[zone]
    #   =
    #   common_fb_energy_price
    #   - sum(PTDF[cnec, zone] * congestion_price[cnec])
    #
    # where congestion_price[cnec] >= 0 and must be zero if the CNEC
    # is not binding. This is the relevant stationarity/complementarity
    # condition for the simplified FBMC primal model in this file.
    #
    # With all CNECs slack, every FB zone has the same price.
    # ------------------------------------------------------------------

    if fbmc_zone_ids:
        model.fb_reference_price = pyo.Var(
            model.T,
            domain=pyo.Reals,
            bounds=(price_floor, price_cap),
        )
        model.fb_cnec_shadow = pyo.Var(
            model.T,
            model.cnecs,
            domain=pyo.NonNegativeReals,
        )

        for timestamp in model.T:
            for cnec in model.cnecs:
                fb_flow = sum(
                    fbmc_params["ptdf_zonal"][(timestamp, cnec, zone)]
                    * master_solution["fb_net_export"][(timestamp, zone)]
                    for zone in model.fbmc_zones
                )
                ram = fbmc_params["ram"][(timestamp, cnec)]

                if fb_flow < ram - EPS:
                    model.price_constraints.add(
                        model.fb_cnec_shadow[timestamp, cnec] == 0.0
                    )

            for zone in model.fbmc_zones:
                model.price_constraints.add(
                    model.price[timestamp, zone]
                    == model.fb_reference_price[timestamp]
                    - sum(
                        fbmc_params["ptdf_zonal"][(timestamp, cnec, zone)]
                        * model.fb_cnec_shadow[timestamp, cnec]
                        for cnec in model.cnecs
                    )
                )

    # ------------------------------------------------------------------
    # Storage Order price optimality
    # ------------------------------------------------------------------
    #
    # Storage is continuous in the master model. The following LP dual and
    # strong-duality conditions ensure that the final zonal prices support
    # the fixed cleared storage dispatch as profit-maximising.
    # ------------------------------------------------------------------

    _add_storage_price_optimality_conditions(
        model=model,
        orders=orders,
        master_solution=master_solution,
    )

    model.objective = pyo.Objective(expr=0.0, sense=pyo.minimize)

    return model

def _price_conflict_constraint_mapping(
    price_model: pyo.ConcreteModel,
) -> dict:
    """
    Map each block-related price constraint to its accepted block IDs.

    Single-block constraints map to one ID, linked-family constraints to all
    members of the family.

    Returns:
        Dictionary ``constraint -> frozenset(bid_id)``.
    """
    mapping = {
        constraint: frozenset([bid_id])
        for constraint, bid_id in (
            price_model.block_surplus_constraint_to_bid.items()
        )
    }
    mapping.update(price_model.linked_family_constraint_to_bids)
    return mapping


def _solve_price_model(
    solver: OptSolver,
    model: pyo.ConcreteModel,
    solver_options: dict,
):
    """
    Solve a price model and return the raw results.

    Unlike ``_solve_checked``, the termination status is not interpreted, so
    the caller can distinguish infeasible from feasible models.
    """
    return solver.solve(model, options=solver_options)


def _diagnostic_prices_without_block_surplus(
    price_model: pyo.ConcreteModel,
    solver: OptSolver,
    solver_options: dict,
) -> dict[tuple, float]:
    """
    Solve the relaxed diagnostic pricing LP.

    Only block and linked-family surplus constraints are deactivated. Simple
    bids, NTC, FBMC, storage optimality and price bounds remain active. The
    constraints are reactivated before returning.

    Returns:
        Dictionary ``(timestamp, zone) -> price`` in EUR/MWh.

    Raises:
        RuntimeError: If the relaxed LP is still infeasible, i.e. the
            infeasibility cannot be attributed to blocks.
    """
    conflict_mapping = _price_conflict_constraint_mapping(price_model)
    constraints = list(conflict_mapping)

    for constraint in constraints:
        constraint.deactivate()

    try:
        results = _solve_price_model(
            solver=solver,
            model=price_model,
            solver_options=solver_options,
        )

        if not _result_has_solution(results):
            raise RuntimeError(
                "Pricing infeasibility cannot be attributed to block or "
                "linked-family surplus constraints: the diagnostic pricing "
                "LP remains infeasible after all such constraints are "
                "deactivated. The simplified local-cut heuristic cannot "
                "classify this infeasibility."
            )

        return {
            (timestamp, zone): float(
                pyo.value(price_model.price[timestamp, zone])
            )
            for timestamp in price_model.T
            for zone in price_model.zones
        }
    finally:
        for constraint in constraints:
            constraint.activate()


def _try_gurobi_iis_conflict(
    price_model: pyo.ConcreteModel,
) -> set[str] | None:
    """
    Try to identify the conflicting blocks with Gurobi's computeIIS.

    The model is written to a temporary LP file with symbolic labels, read by
    gurobipy and the irreducible infeasible subsystem is mapped back to block
    IDs.

    Returns:
        Set of block IDs in the IIS (empty if none of its constraints maps to
        a block), or None if gurobipy or the IIS extraction is unavailable.
        The caller then uses the deletion-based reduction.
    """
    try:
        import gurobipy as gp
    except ImportError:
        logger.info(
            "Gurobi IIS extraction is unavailable because gurobipy could "
            "not be imported; using deletion-based conflict reduction."
        )
        return None

    conflict_mapping = _price_conflict_constraint_mapping(price_model)

    if not conflict_mapping:
        return set()

    temporary_path = None

    try:
        with tempfile.NamedTemporaryFile(
            suffix=".lp",
            delete=False,
        ) as temporary_file:
            temporary_path = temporary_file.name

        _, symbol_map_id = price_model.write(
            temporary_path,
            format=ProblemFormat.cpxlp,
            io_options={"symbolic_solver_labels": True},
        )
        symbol_map = price_model.solutions.symbol_map[symbol_map_id]

        symbol_to_bid_ids = {}

        for constraint, bid_ids in conflict_mapping.items():
            symbol = symbol_map.getSymbol(constraint)
            symbol_to_bid_ids[symbol] = bid_ids

        gurobi_model = gp.read(temporary_path)
        gurobi_model.Params.OutputFlag = 0
        gurobi_model.computeIIS()

        conflict_bid_ids = set()

        for gurobi_constraint in gurobi_model.getConstrs():
            if not gurobi_constraint.IISConstr:
                continue

            conflict_bid_ids.update(
                symbol_to_bid_ids.get(
                    gurobi_constraint.ConstrName,
                    (),
                )
            )

        if not conflict_bid_ids:
            logger.warning(
                "Gurobi returned an IIS, but none of its constraints mapped "
                "to accepted block or linked-family surplus constraints."
            )
            return set()

        return conflict_bid_ids

    except Exception as exc:
        logger.info(
            "Native Gurobi IIS extraction is unavailable or failed (%s); "
            "using deletion-based conflict reduction.",
            exc,
        )
        return None
    finally:
        if temporary_path is not None:
            try:
                os.remove(temporary_path)
            except OSError:
                pass


def _deletion_based_price_conflict(
    price_model: pyo.ConcreteModel,
    solver: OptSolver,
    solver_options: dict,
) -> set[str]:
    """
    Reduce the block-related constraints to a small infeasible conflict.

    Each candidate constraint is deactivated in turn. If the model stays
    infeasible, the constraint is not part of the conflict and remains
    removed; otherwise it is reactivated. The remaining constraints form the
    conflict. All constraints are reactivated before returning.

    Returns:
        Set of block IDs belonging to the remaining constraints.
    """
    conflict_mapping = _price_conflict_constraint_mapping(price_model)
    candidates = list(conflict_mapping)

    if not candidates:
        return set()

    retained = list(candidates)

    try:
        for constraint in list(candidates):
            constraint.deactivate()

            results = _solve_price_model(
                solver=solver,
                model=price_model,
                solver_options=solver_options,
            )

            if _result_is_infeasible(results):
                # This constraint is not needed for the current conflict.
                retained.remove(constraint)
            else:
                # Removing it restores feasibility, so it is conflict-relevant.
                constraint.activate()

        if not retained:
            return set()

        conflict_bid_ids = set()

        for constraint in retained:
            conflict_bid_ids.update(conflict_mapping[constraint])

        return conflict_bid_ids
    finally:
        for constraint in candidates:
            constraint.activate()


def _reference_block_surplus_per_mwh(
    orders: Orderbook,
    master_solution: dict,
    diagnostic_prices: dict[tuple, float],
    candidate_bid_ids: set[str],
    mtu_hours: float,
) -> dict[str, float]:
    """
    Calculate the surplus per accepted MWh of candidate blocks.

    Signed volumes enter the surplus (numerator), absolute volumes the
    accepted energy (denominator). Prices come from the diagnostic LP.

    Args:
        orders:
            Order book.
        master_solution:
            Output of ``_collect_master_solution``.
        diagnostic_prices:
            Prices in EUR/MWh from the relaxed pricing LP.
        candidate_bid_ids:
            Blocks to evaluate.

    Returns:
        Dictionary ``bid_id -> surplus per MWh`` in EUR/MWh.
    """
    block_orders = {
        order["bid_id"]: order
        for order in orders
        if order["bid_type"] in ["BB", "LB"]
    }
    surplus_per_mwh = {}

    for bid_id in candidate_bid_ids:
        order = block_orders.get(bid_id)

        if order is None:
            continue

        acceptance = master_solution["block_acceptance"].get(bid_id, 0.0)

        if acceptance <= EPS:
            continue

        surplus = sum(
            (
                diagnostic_prices[(timestamp, order["node"])]
                - order["price"]
            )
            * volume
            * mtu_hours
            * acceptance
            for timestamp, volume in order["volume"].items()
        )
        accepted_energy = sum(
            abs(volume) * mtu_hours * acceptance
            for volume in order["volume"].values()
        )

        if accepted_energy <= EPS:
            surplus_per_mwh[bid_id] = 0.0
        else:
            surplus_per_mwh[bid_id] = surplus / accepted_energy

    return surplus_per_mwh


def _build_local_price_conflict(
    price_model: pyo.ConcreteModel,
    orders: Orderbook,
    master_solution: dict,
    solver: OptSolver,
    solver_options: dict,
    price_cut_delta_eur_per_mwh: float,
) -> list[str]:
    """
    Find and delta-filter one local accepted-block pricing conflict.

    Steps: (1) solve the relaxed diagnostic LP, (2) extract the conflict via
    Gurobi IIS or deletion, (3) keep only active accepted blocks, (4) remove
    blocks whose diagnostic surplus exceeds ``delta`` (deeply in-the-money
    protection). If this empties the set, the unfiltered conflict is used.

    This is a simplified EUPHEMIA-like heuristic (Sections 7.4-7.5 and
    Annex B of the public description).

    Args:
        price_cut_delta_eur_per_mwh:
            Delta threshold in EUR/MWh.
        Other arguments:
            See the called helpers.

    Returns:
        Sorted list of block IDs for the cut.

    Raises:
        RuntimeError: If no accepted block can be identified.
    """
    diagnostic_prices = _diagnostic_prices_without_block_surplus(
        price_model=price_model,
        solver=solver,
        solver_options=solver_options,
    )

    conflict_bid_ids = _try_gurobi_iis_conflict(price_model)

    if conflict_bid_ids is None:
        conflict_bid_ids = _deletion_based_price_conflict(
            price_model=price_model,
            solver=solver,
            solver_options=solver_options,
        )

    accepted_active_ids = {
        bid_id
        for bid_id, selected in master_solution["selected_x"].items()
        if selected == 1
        and master_solution["block_acceptance"].get(bid_id, 0.0) > EPS
    }
    conflict_bid_ids = set(conflict_bid_ids).intersection(
        accepted_active_ids
    )

    if not conflict_bid_ids:
        raise RuntimeError(
            "The price-feasibility LP is infeasible, but no accepted block "
            "or linked-block family could be identified as responsible. "
            "The simplified local-cut heuristic cannot classify the "
            "infeasibility."
        )

    logger.info(
        "Pricing conflict accepted block IDs before delta filtering: %s",
        sorted(conflict_bid_ids, key=str),
    )

    surplus_per_mwh = _reference_block_surplus_per_mwh(
        orders=orders,
        master_solution=master_solution,
        diagnostic_prices=diagnostic_prices,
        candidate_bid_ids=conflict_bid_ids,
        mtu_hours=price_model.mtu_hours,
    )

    deeply_in_the_money = {
        bid_id
        for bid_id in conflict_bid_ids
        if surplus_per_mwh.get(bid_id, float("-inf"))
        > price_cut_delta_eur_per_mwh
    }

    if deeply_in_the_money:
        logger.info(
            "Excluding deeply in-the-money blocks from the local price cut "
            "(delta %.3f EUR/MWh): %s; diagnostic surplus/MWh: %s",
            price_cut_delta_eur_per_mwh,
            sorted(deeply_in_the_money, key=str),
            {
                bid_id: surplus_per_mwh[bid_id]
                for bid_id in sorted(deeply_in_the_money, key=str)
            },
        )

    filtered_conflict = conflict_bid_ids.difference(deeply_in_the_money)

    if not filtered_conflict:
        logger.warning(
            "Delta filtering removed every block from the local pricing "
            "conflict. Deeply in-the-money protection is being relaxed and "
            "the unfiltered IIS/conflict set will be used: %s",
            sorted(conflict_bid_ids, key=str),
        )
        filtered_conflict = conflict_bid_ids

    return sorted(filtered_conflict, key=str)

def solve_master_with_price_cuts(
    master_model: pyo.ConcreteModel,
    orders: Orderbook,
    market_products: list[MarketProduct],
    market_zone_ids: list[str],
    fbmc_params: dict | None,
    ntc_params: dict | None,
    price_floor: float,
    price_cap: float,
    solver: OptSolver,
    solver_options: dict,
    price_cut_delta_eur_per_mwh: float = 25.0, 
    timing_enabled: bool = False,
):
    """
    Find a welfare-optimal and price-feasible block selection.

    Loop: solve the master, build the price-feasibility model for its
    solution and solve it. If the prices are infeasible, derive a local
    conflict cut ``sum(1 - x[bid]) >= 1`` over the conflicting accepted
    blocks, add it to ``master_model.price_feasibility_cuts`` and repeat.
    Rejected and unrelated bids never enter a cut. The procedure is a
    heuristic and does not guarantee global optimality over the price-feasible
    solution space.

    Args:
        master_model:
            Model from ``build_market_clearing_model``. Modified in place.
        price_cut_delta_eur_per_mwh:
            Deep-in-the-money threshold in EUR/MWh (non-negative).
        timing_enabled:
            Log the duration of each solve.
        Other arguments:
            See ``build_price_feasibility_model``.

    Returns:
        Tuple ``(master_model, master_solution)`` of the last, price-feasible
        master model and its solution.

    Raises:
        ValueError: If the delta is negative.
        Exception: If the master is infeasible (also after cuts) or a solve
            fails.
        RuntimeError: If a conflict cannot be attributed to blocks.
    """
    cuts_added = 0
    iteration = 0

    if price_cut_delta_eur_per_mwh < 0.0:
        raise ValueError(
            "price_cut_delta_eur_per_mwh must be non-negative."
        )

    while True:
        iteration += 1
        master_solve_start = perf_counter()

        try:
            results = solver.solve(master_model, options=solver_options)
        except Exception as exc:
            raise Exception(f"Market-clearing problem failed: {exc}") from exc
        finally:
            _log_stage_duration(
                stage_name=f"Master solve (iteration {iteration})",
                start_time=master_solve_start,
                enabled=timing_enabled,
            )

        if _result_is_infeasible(results):
            if cuts_added:
                raise Exception(
                    "No price-feasible discrete market-clearing solution "
                    "exists after applying local pricing-conflict cuts."
                )
            raise Exception("Market-clearing problem is infeasible.")

        if not _result_has_solution(results):
            raise Exception(
                "Market-clearing problem did not produce a feasible solution "
                f"({results.solver.termination_condition})."
            )

        master_solution = _collect_master_solution(master_model)

        price_model = build_price_feasibility_model(
            orders=orders,
            market_products=market_products,
            market_zone_ids=market_zone_ids,
            fbmc_params=fbmc_params,
            ntc_params=ntc_params,
            master_solution=master_solution,
            price_floor=price_floor,
            price_cap=price_cap,
        )

        price_feasibility_start = perf_counter()

        try:
            price_results = solver.solve(
                price_model,
                options=solver_options,
            )
        except Exception as exc:
            raise Exception(
                f"Price-feasibility subproblem failed: {exc}"
            ) from exc
        finally:
            _log_stage_duration(
                stage_name=(
                    "Price-feasibility solve within "
                    f"solve_master_with_price_cuts (iteration {iteration})"
                ),
                start_time=price_feasibility_start,
                enabled=timing_enabled,
            )

        if _result_has_solution(price_results):
            return master_model, master_solution

        if not _result_is_infeasible(price_results):
            raise Exception(
                "Price-feasibility subproblem did not produce a valid result "
                f"({price_results.solver.termination_condition})."
            )

        logger.warning(
            "Pricing infeasibility detected in master iteration %s. "
            "Building a local accepted-block conflict cut.",
            iteration,
        )

        if not list(master_model.bBids):
            raise Exception(
                "The price-feasibility LP is infeasible, but the master "
                "contains no block bids. The simplified local-cut heuristic "
                "cannot classify the infeasibility."
            )

        conflict_bid_ids = _build_local_price_conflict(
            price_model=price_model,
            orders=orders,
            master_solution=master_solution,
            solver=solver,
            solver_options=solver_options,
            price_cut_delta_eur_per_mwh=(
                price_cut_delta_eur_per_mwh
            ),
        )

        # Defensive validation: cuts may reference only known, currently
        # accepted block binaries.
        conflict_bid_ids = [
            bid_id
            for bid_id in conflict_bid_ids
            if bid_id in master_model.bBids
            and master_solution["selected_x"].get(bid_id) == 1
            and master_solution["block_acceptance"].get(bid_id, 0.0) > EPS
        ]

        if not conflict_bid_ids:
            raise RuntimeError(
                "Local price-conflict classification produced no known, "
                "active, accepted block bids. No global pattern cut will be "
                "added."
            )

        logger.info(
            "Adding local price-feasibility cut over accepted blocks: %s",
            conflict_bid_ids,
        )

        master_model.price_feasibility_cuts.add(
            sum(
                1 - master_model.x[bid_id]
                for bid_id in conflict_bid_ids
            )
            >= 1
        )
        cuts_added += 1

def _get_directly_fixed_prices(
    orders: Orderbook,
    master_solution: dict,
) -> dict[tuple, float]:
    """
    Return prices that are fixed by partially accepted simple orders.

    A partially accepted simple bid is at-the-money and fixes the price of
    its zone and MTU to its bid price.

    Returns:
        Dictionary ``(timestamp, zone) -> price`` in EUR/MWh.

    Raises:
        ValueError: If two partially accepted bids of the same zone and MTU
            have different prices.
    """
    fixed_prices = {}

    for order in orders:
        if order["bid_type"] != "SB":
            continue

        bid_id = order["bid_id"]
        acceptance = master_solution["simple_acceptance"][bid_id]

        if classify_simple_bid_acceptance(
            order["volume"], acceptance
        ) != "partial":
            continue

        key = (
            order["start_time"],
            order["node"],
        )
        bid_price = float(order["price"])

        existing_price = fixed_prices.get(key)

        if (
            existing_price is not None
            and abs(existing_price - bid_price) > EPS
        ):
            raise ValueError(
                "Inconsistent partially accepted simple bids at "
                f"{key}: {existing_price} and {bid_price}."
            )

        fixed_prices[key] = bid_price

    return fixed_prices

def find_price_bounds(
    orders: Orderbook,
    market_products: list[MarketProduct],
    market_zone_ids: list[str],
    fbmc_params: dict | None,
    ntc_params: dict | None,
    master_solution: dict,
    price_floor: float,
    price_cap: float,
    solver: OptSolver,
    solver_options: dict,
):
    """
    Find the exact feasible lower and upper price of every zone and MTU.

    Prices fixed by a partially accepted simple bid get identical bounds
    without an LP solve. For all other prices, one reusable price model is
    minimised and maximised in turn, retaining all joint pricing constraints.

    Returns:
        Tuple ``(lower_price, upper_price)`` of dictionaries
        ``(timestamp, zone) -> price`` in EUR/MWh.
    """
    lower_price = {}
    upper_price = {}

    fixed_prices = _get_directly_fixed_prices(
        orders=orders,
        master_solution=master_solution,
    )

    all_price_keys = [
        (product[0], zone)
        for product in market_products
        for zone in market_zone_ids
    ]

    unresolved_price_keys = []

    for key in all_price_keys:
        if key in fixed_prices:
            lower_price[key] = fixed_prices[key]
            upper_price[key] = fixed_prices[key]
        else:
            unresolved_price_keys.append(key)

    logger.info(
        "Pricing: %s of %s MCPs are directly fixed by partially accepted "
        "simple bids; %s require interval calculations.",
        len(fixed_prices),
        len(all_price_keys),
        len(unresolved_price_keys),
    )

    if not unresolved_price_keys:
        return lower_price, upper_price

    price_model = build_price_feasibility_model(
        orders=orders,
        market_products=market_products,
        market_zone_ids=market_zone_ids,
        fbmc_params=fbmc_params,
        ntc_params=ntc_params,
        master_solution=master_solution,
        price_floor=price_floor,
        price_cap=price_cap,
    )

    price_model.objective.deactivate()

    price_model.price_bound_objective = pyo.Objective(
        expr=0.0,
        sense=pyo.minimize,
    )

    for timestamp, zone in unresolved_price_keys:
        price_variable = price_model.price[timestamp, zone]

        # Exact lower price bound.
        price_model.price_bound_objective.set_value(price_variable)
        price_model.price_bound_objective.sense = pyo.minimize

        _solve_checked(
            solver=solver,
            model=price_model,
            solver_options=solver_options,
            context="Lower-price subproblem",
        )

        lower_price[(timestamp, zone)] = float(
            pyo.value(price_variable)
        )

        # Exact upper price bound.
        price_model.price_bound_objective.set_value(price_variable)
        price_model.price_bound_objective.sense = pyo.maximize

        _solve_checked(
            solver=solver,
            model=price_model,
            solver_options=solver_options,
            context="Upper-price subproblem",
        )

        upper_price[(timestamp, zone)] = float(
            pyo.value(price_variable)
        )

    return lower_price, upper_price


def select_midpoint_prices(
    orders: Orderbook,
    market_products: list[MarketProduct],
    market_zone_ids: list[str],
    fbmc_params: dict | None,
    ntc_params: dict | None,
    master_solution: dict,
    price_floor: float,
    price_cap: float,
    solver: OptSolver,
    solver_options: dict,
):
    """
    Select the jointly feasible price vector closest to the interval midpoints.

    The midpoint of each price interval (see ``find_price_bounds``) is the
    target. As the midpoints are not necessarily jointly feasible, a convex
    quadratic problem minimises the squared deviation. If the solver cannot
    handle it, an LP with absolute deviations is solved instead.

    Returns:
        Nested dictionary ``zone -> timestamp -> price`` in EUR/MWh.
    """
    lower_price, upper_price = find_price_bounds(
        orders=orders,
        market_products=market_products,
        market_zone_ids=market_zone_ids,
        fbmc_params=fbmc_params,
        ntc_params=ntc_params,
        master_solution=master_solution,
        price_floor=price_floor,
        price_cap=price_cap,
        solver=solver,
        solver_options=solver_options,
    )
    midpoint = {
        key: 0.5 * (lower_price[key] + upper_price[key])
        for key in lower_price
    }

    price_model = build_price_feasibility_model(
        orders=orders,
        market_products=market_products,
        market_zone_ids=market_zone_ids,
        fbmc_params=fbmc_params,
        ntc_params=ntc_params,
        master_solution=master_solution,
        price_floor=price_floor,
        price_cap=price_cap,
    )
    price_model.objective.deactivate()
    price_model.midpoint_objective = pyo.Objective(
        expr=sum(
            (
                price_model.price[timestamp, zone]
                - midpoint[(timestamp, zone)]
            )
            ** 2
            for timestamp in price_model.T
            for zone in price_model.zones
        ),
        sense=pyo.minimize,
    )

    quadratic_solution_found = False

    try:
        results = solver.solve(price_model, options=solver_options)
        quadratic_solution_found = _result_has_solution(results)
    except Exception:
        quadratic_solution_found = False

    if not quadratic_solution_found:
        price_model = build_price_feasibility_model(
            orders=orders,
            market_products=market_products,
            market_zone_ids=market_zone_ids,
            fbmc_params=fbmc_params,
            ntc_params=ntc_params,
            master_solution=master_solution,
            price_floor=price_floor,
            price_cap=price_cap,
        )
        price_model.objective.deactivate()
        price_model.abs_deviation = pyo.Var(
            price_model.T,
            price_model.zones,
            domain=pyo.NonNegativeReals,
        )
        price_model.abs_deviation_constraints = pyo.ConstraintList()

        for timestamp in price_model.T:
            for zone in price_model.zones:
                price_model.abs_deviation_constraints.add(
                    price_model.abs_deviation[timestamp, zone]
                    >= price_model.price[timestamp, zone]
                    - midpoint[(timestamp, zone)]
                )
                price_model.abs_deviation_constraints.add(
                    price_model.abs_deviation[timestamp, zone]
                    >= midpoint[(timestamp, zone)]
                    - price_model.price[timestamp, zone]
                )

        price_model.midpoint_objective = pyo.Objective(
            expr=sum(
                price_model.abs_deviation[timestamp, zone]
                for timestamp in price_model.T
                for zone in price_model.zones
            ),
            sense=pyo.minimize,
        )
        _solve_checked(
            solver=solver,
            model=price_model,
            solver_options=solver_options,
            context="Deterministic LP price-selection subproblem",
        )

    return {
        zone: {
            timestamp: float(pyo.value(price_model.price[timestamp, zone]))
            for timestamp in price_model.T
        }
        for zone in price_model.zones
    }


def _replace_objective(
    model: pyo.ConcreteModel,
    name: str,
    expression,
    sense,
):
    """
    Deactivate all active objectives and add a replacement objective.

    Args:
        model:
            Model. Modified in place.
        name:
            Attribute name of the new objective.
        expression:
            Objective expression.
        sense:
            ``pyo.minimize`` or ``pyo.maximize``.
    """
    for objective in model.component_objects(pyo.Objective, active=True):
        objective.deactivate()

    setattr(
        model,
        name,
        pyo.Objective(expr=expression, sense=sense),
    )


def solve_volume_flow_tiebreak(
    orders: Orderbook,
    market_products: list[MarketProduct],
    with_linked_bids: bool,
    with_exclusive_groups: bool,
    market_zone_ids: list[str],
    fbmc_params: dict | None,
    ntc_params: dict | None,
    master_solution: dict,
    master_welfare: float,
    market_clearing_prices: dict,
    price_floor: float,
    price_cap: float,
    solver: OptSolver,
    solver_options: dict,
):
    """
    Resolve the remaining simple-bid volume indeterminacy deterministically.

    Block activations and ratios, storage dispatch, NTC flows and FB net
    exports are fixed to the values used by price feasibility, because the
    price conditions are only valid for that network state. Simple bids that
    are in-the-money or out-of-the-money at the final prices are fixed to
    full or zero acceptance. Then three stages follow:

    1. re-maximise welfare and check it against ``master_welfare``;
    2. minimise the rejected volume of price-taking simple bids (at the price
       floor for supply, at the price cap for demand);
    3. maximise the accepted volume of at-the-money simple bids.

    A separate NTC minimum-norm flow stage is deliberately omitted, as
    changing a flow could invalidate the selected prices.

    Args:
        master_welfare:
            Welfare of the price-feasible master solution in EUR.
        market_clearing_prices:
            Final prices, ``zone -> timestamp -> EUR/MWh``.
        Other arguments:
            See ``build_price_feasibility_model``.

    Returns:
        Solved Pyomo model of the last stage, used by ``extract_results``.

    Raises:
        Exception: If the price-consistent welfare falls below the master
            welfare by more than the tolerance.
    """
    model = build_market_clearing_model(
        orders=orders,
        market_products=market_products,
        with_linked_bids=with_linked_bids,
        with_exclusive_groups=with_exclusive_groups,
        market_zone_ids=market_zone_ids,
        fbmc_params=fbmc_params,
        ntc_params=ntc_params,
    )
    model.objective.deactivate()

    for bid_id in model.bBids:
        model.x[bid_id].fix(master_solution["selected_x"][bid_id])
        model.xb[bid_id].fix(master_solution["block_acceptance"][bid_id])

    # Keep the storage dispatch used by price feasibility fixed. Otherwise,
    # the volume tie-break could alter a price-supported storage schedule.
    if hasattr(model, "storage_bids") and len(model.storage_bids):
        for bid_id in model.storage_bids:
            for timestamp in model.T:
                model.charge[bid_id, timestamp].fix(
                    master_solution["storage_dispatch"][bid_id]["charge"][timestamp]
                )
                model.discharge[bid_id, timestamp].fix(
                    master_solution["storage_dispatch"][bid_id]["discharge"][timestamp]
                )
                model.soc[bid_id, timestamp].fix(
                    master_solution["storage_dispatch"][bid_id]["soc"][timestamp]
                )

    # Keep the NTC flow state used by the NTC price-feasibility rules.
    if hasattr(model, "ntc_flow"):
        for timestamp in model.T:
            for line_id in model.ntc_lines:
                model.ntc_flow[timestamp, line_id].fix(
                    master_solution["ntc_flow"][(timestamp, line_id)]
                )

    # Keep the FB net-export state used to determine binding CNECs and
    # therefore FB congestion-price feasibility.
    if hasattr(model, "net_export_fb"):
        for timestamp in model.T:
            for zone in model.fbmc_zones:
                model.net_export_fb[timestamp, zone].fix(
                    master_solution["fb_net_export"][(timestamp, zone)]
                )

    model.simple_price_consistency = pyo.ConstraintList()
    price_taking_terms = []
    at_money_terms = []

    for order in orders:
        if order["bid_type"] != "SB":
            continue

        bid_id = order["bid_id"]
        bid_price = order["price"]
        volume = order["volume"]
        final_price = market_clearing_prices[order["node"]][
            order["start_time"]
        ]

        if volume > 0:
            if final_price > bid_price + EPS:
                model.simple_price_consistency.add(model.xs[bid_id] == 1.0)
            elif final_price < bid_price - EPS:
                model.simple_price_consistency.add(model.xs[bid_id] == 0.0)

            if abs(bid_price - price_floor) <= EPS:
                price_taking_terms.append(
                    abs(volume) * (1.0 - model.xs[bid_id])
                )

        elif volume < 0:
            if final_price < bid_price - EPS:
                model.simple_price_consistency.add(model.xs[bid_id] == 1.0)
            elif final_price > bid_price + EPS:
                model.simple_price_consistency.add(model.xs[bid_id] == 0.0)

            if abs(bid_price - price_cap) <= EPS:
                price_taking_terms.append(
                    abs(volume) * (1.0 - model.xs[bid_id])
                )

        if abs(bid_price - final_price) <= EPS:
            at_money_terms.append(abs(volume) * model.xs[bid_id])

    # Re-establish welfare-maximising simple-bid volumes under:
    #
    # - fixed block activations and ratios;
    # - fixed NTC flows;
    # - fixed FB net exports;
    # - fixed final prices;
    # - official simple-order acceptance rules.
    _replace_objective(
        model=model,
        name="price_consistent_welfare_objective",
        expression=model.welfare,
        sense=pyo.maximize,
    )
    _solve_checked(
        solver=solver,
        model=model,
        solver_options=solver_options,
        context="Price-consistent welfare tie-break",
    )

    price_consistent_welfare = float(pyo.value(model.welfare))
    welfare_tolerance = max(
        EPS,
        1e-6,
        abs(master_welfare) * 1e-7,
    )

    if price_consistent_welfare < master_welfare - welfare_tolerance:
        raise Exception(
            "Selected prices are not compatible with the welfare-optimal "
            "master dispatch."
        )

    model.primary_welfare_lower = pyo.Constraint(
        expr=model.welfare >= price_consistent_welfare - welfare_tolerance
    )
    model.primary_welfare_upper = pyo.Constraint(
        expr=model.welfare <= price_consistent_welfare + welfare_tolerance
    )

    # Stage 5a: minimise rejected price-taking simple-order volume.
    model.curtailment = pyo.Expression(expr=sum(price_taking_terms))
    _replace_objective(
        model=model,
        name="curtailment_objective",
        expression=model.curtailment,
        sense=pyo.minimize,
    )
    _solve_checked(
        solver=solver,
        model=model,
        solver_options=solver_options,
        context="Price-taking curtailment tie-break",
    )

    curtailment_optimum = float(pyo.value(model.curtailment))
    model.curtailment_fix = pyo.Constraint(
        expr=model.curtailment <= curtailment_optimum + EPS
    )

    # Stage 5b: maximise accepted at-the-money simple-bid volume.
    model.at_money_volume = pyo.Expression(expr=sum(at_money_terms))
    _replace_objective(
        model=model,
        name="at_money_volume_objective",
        expression=model.at_money_volume,
        sense=pyo.maximize,
    )
    _solve_checked(
        solver=solver,
        model=model,
        solver_options=solver_options,
        context="At-the-money volume tie-break",
    )

    at_money_optimum = float(pyo.value(model.at_money_volume))
    model.at_money_volume_fix = pyo.Constraint(
        expr=model.at_money_volume >= at_money_optimum - EPS
    )

    # NTC flows and FB net exports intentionally remain fixed. See docstring.
    return model

def build_maxbex_model(
    timestamp,
    source_zone: str,
    sink_zone: str,
    market_zone_ids: list[str],
    fbmc_params: dict | None,
    ntc_params: dict | None,
) -> pyo.ConcreteModel:
    """
    Build one MaxBEX LP for one MTU and one directed zone pair.

    ``source_zone -> sink_zone`` means:

        NP[source_zone] = +q
        NP[sink_zone]   = -q
        NP[other zones] = 0

    and ``q`` is maximised subject to the same NTC capacities, FB domain and
    zonal balances as in the market clearing.

    Args:
        timestamp:
            Start timestamp of the MTU.
        source_zone, sink_zone:
            Exporting and importing zone.
        market_zone_ids:
            All market zones.
        fbmc_params, ntc_params:
            Clearing inputs for FBMC and NTC (None if not used).

    Returns:
        Pyomo model whose ``maxbex`` variable (MW) is maximised.
    """
    fbmc_params = fbmc_params or {}
    ntc_params = ntc_params or {}

    fbmc_zone_ids = list(fbmc_params.get("fbmc_zone_ids", []))
    cnec_list = list(fbmc_params.get("cnec_list", []))
    ntc_line_ids = list(ntc_params.get("line_ids", []))

    model = pyo.ConcreteModel()

    model.zones = pyo.Set(initialize=market_zone_ids, ordered=True)
    model.fbmc_zones = pyo.Set(initialize=fbmc_zone_ids, ordered=True)
    model.cnecs = pyo.Set(initialize=cnec_list, ordered=True)
    model.ntc_lines = pyo.Set(initialize=ntc_line_ids, ordered=True)

    # Net position convention in the existing code:
    # positive = net export; negative = net import.
    model.net_position = pyo.Var(model.zones, domain=pyo.Reals)

    # MaxBex value in MW.
    model.maxbex = pyo.Var(domain=pyo.NonNegativeReals)

    if fbmc_zone_ids:
        model.net_export_fb = pyo.Var(
            model.fbmc_zones,
            domain=pyo.Reals,
        )

    if ntc_line_ids:
        model.ntc_flow = pyo.Var(
            model.ntc_lines,
            domain=pyo.Reals,
        )

    model.constraints = pyo.ConstraintList()

    # -----------------------------------------------------------------
    # Pair-specific net-position restrictions from the JAO definition.
    # -----------------------------------------------------------------
    for zone in market_zone_ids:
        if zone == source_zone:
            model.constraints.add(
                model.net_position[zone] == model.maxbex
            )
        elif zone == sink_zone:
            model.constraints.add(
                model.net_position[zone] == -model.maxbex
            )
        else:
            model.constraints.add(
                model.net_position[zone] == 0.0
            )

    # -----------------------------------------------------------------
    # NTC capacity constraints.
    # -----------------------------------------------------------------
    for line_id in ntc_line_ids:
        model.constraints.add(
            model.ntc_flow[line_id]
            <= ntc_params["capacity_up"][(timestamp, line_id)]
        )
        model.constraints.add(
            model.ntc_flow[line_id]
            >= -ntc_params["capacity_down"][(timestamp, line_id)]
        )

    # -----------------------------------------------------------------
    # FB domain: PTDF × FB net exports <= RAM.
    # -----------------------------------------------------------------
    if fbmc_zone_ids:
        model.constraints.add(
            sum(model.net_export_fb[zone] for zone in model.fbmc_zones)
            == 0.0
        )

        for cnec in cnec_list:
            model.constraints.add(
                sum(
                    fbmc_params["ptdf_zonal"][
                        (timestamp, cnec, zone)
                    ]
                    * model.net_export_fb[zone]
                    for zone in model.fbmc_zones
                )
                <= fbmc_params["ram"][(timestamp, cnec)]
            )

    # -----------------------------------------------------------------
    # Same zonal-balance logic as in market_clearing_opt_constraints().
    # -----------------------------------------------------------------
    for zone in market_zone_ids:
        ntc_export = sum(
            model.ntc_flow[line_id]
            for line_id in ntc_line_ids
            if ntc_params["from_zone"][line_id] == zone
        ) - sum(
            model.ntc_flow[line_id]
            for line_id in ntc_line_ids
            if ntc_params["to_zone"][line_id] == zone
        )

        fb_export = (
            model.net_export_fb[zone]
            if zone in fbmc_zone_ids
            else 0.0
        )

        model.constraints.add(
            model.net_position[zone] == fb_export + ntc_export
        )

    model.objective = pyo.Objective(
        expr=model.maxbex,
        sense=pyo.maximize,
    )

    return model

def calculate_maxbex(
    snapshots,
    market_zone_ids: list[str],
    fbmc_params: dict | None,
    ntc_params: dict | None,
    solver: OptSolver,
    solver_options: dict,
) -> list[dict]:
    """
    Calculate directed MaxBEX values in MW for all MTUs and zone pairs.

    Solves one LP per MTU and ordered zone pair (see ``build_maxbex_model``).

    Returns:
        List of dictionaries with the keys ``product_start``, ``from_zone``,
        ``to_zone`` and ``maxbex_mw``.
    """
    results = []

    for timestamp in snapshots:
        for source_zone in market_zone_ids:
            for sink_zone in market_zone_ids:
                if source_zone == sink_zone:
                    continue

                model = build_maxbex_model(
                    timestamp=timestamp,
                    source_zone=source_zone,
                    sink_zone=sink_zone,
                    market_zone_ids=market_zone_ids,
                    fbmc_params=fbmc_params,
                    ntc_params=ntc_params,
                )

                _solve_checked(
                    solver=solver,
                    model=model,
                    solver_options=solver_options,
                    context=(
                        f"MaxBex {source_zone}->{sink_zone} "
                        f"at {timestamp}"
                    ),
                )

                results.append(
                    {
                        "product_start": timestamp,
                        "from_zone": source_zone,
                        "to_zone": sink_zone,
                        "maxbex_mw": float(pyo.value(model.maxbex)),
                    }
                )

    return results

class ComplexClearingRole(MarketRole):
    """
    EUPHEMIA-like market clearing with NTC, FBMC, or hybrid coupling.

    ``clear`` runs the full chain: optional FBMC pre-computation and MaxBEX,
    master problem with price-feasibility cuts, midpoint price selection,
    volume tie-break and result extraction.

    Settings are read from ``marketconfig.param_dict``:
    ``solver_name``, ``log_performance``, ``log_flows``, ``pricing_mechanism``,
    ``price_cut_delta_eur_per_mwh``, ``zones_identifier``, ``network``,
    ``flowbased_region``, ``ntc_connections``, ``fbmc_solver_name``,
    ``fbmc_kwargs``, ``calculate_maxbex``, ``price_floor`` and ``price_cap``.
    """

    def __init__(self, marketconfig: MarketConfig):
        """
        Set up solver, options and the zone mapping of the network.

        Reads the ``param_dict`` settings listed in the class docstring,
        derives the market zones and the bus-to-zone mapping from the
        network, and validates the FB region.

        Args:
            marketconfig:
                Market configuration.

        Raises:
            ValueError: If the delta is negative, the zone column is missing
                in the network, the FB region is set without a network or
                contains unknown zones.
        """
        super().__init__(marketconfig)

        self.solver_name = get_supported_solver_pyomo(
            marketconfig.param_dict.get("solver_name", "gurobi") # changed default to gurobi
        )
        self.solver = SolverFactory(self.solver_name)
        self.solver_options = {}

        if self.solver_name == "gurobi":
            self.solver_options = {
                #"cutoff": -1.0,
                "MIPGap": 1e-9,
                "MIPGapAbs": 1e-9,
                "Threads": 8,
            }

        self.log_performance = self.marketconfig.param_dict.get(
            "log_performance",
            True,
        )

        self.log_flows = self.marketconfig.param_dict.get(
            "log_flows",
            False,
        )
        self.pricing_mechanism = self.marketconfig.param_dict.get(
            "pricing_mechanism",
            "pay_as_clear",
        )
        # Simplified EUPHEMIA-like delta protection for deeply
        # in-the-money blocks in local price-feasibility cuts.
        # Default: 25.0 EUR/MWh.
        self.price_cut_delta_eur_per_mwh = float(
            self.marketconfig.param_dict.get(
                "price_cut_delta_eur_per_mwh",
                25.0,
            )
        )

        if self.price_cut_delta_eur_per_mwh < 0.0:
            raise ValueError(
                "price_cut_delta_eur_per_mwh must be non-negative."
            )        
        self.zone_column = self.marketconfig.param_dict.get(
            "zones_identifier",
            "zone_id",
        )
        self.network: pypsa.Network | None = self.marketconfig.param_dict.get(
            "network"
        )
        self.flowbased_region = list(
            self.marketconfig.param_dict.get("flowbased_region", [])
        )
        self.ntc_connections = self.marketconfig.param_dict.get(
            "ntc_connections"
        )

        self.market_zone_ids = []
        self.node_to_zone = {}

        if self.network is not None:
            if self.zone_column not in self.network.buses.columns:
                raise ValueError(
                    f"The PyPSA network does not contain zone column "
                    f"'{self.zone_column}'."
                )

            self.market_zone_ids = [
                str(zone)
                for zone in self.network.buses[self.zone_column]
                .dropna()
                .unique()
            ]

            self.node_to_zone = {
                str(bus_id): str(zone)
                for bus_id, zone in self.network.buses[
                    self.zone_column
                ].dropna().items()
            }

        if self.flowbased_region and self.network is None:
            raise ValueError(
                "A pypsa.Network is required when flowbased_region is non-empty."
            )

        if self.flowbased_region:
            unknown_zones = set(self.flowbased_region).difference(
                self.market_zone_ids
            )

            if unknown_zones:
                raise ValueError(
                    "flowbased_region contains zones not present in "
                    f"network.buses['{self.zone_column}']: "
                    f"{sorted(unknown_zones)}"
                )

        self.line_results = []
        self.all_orders = []

    def _validate_market_product_snapshots(
        self,
        market_products: list[MarketProduct],
    ) -> pd.Index:
        """
        Validate the 15-minute products and their coverage by the network.

        If a PyPSA network is configured, every product start must exist in
        ``network.snapshots``.

        Returns:
            Index of the product start timestamps.

        Raises:
            ValueError: If a product is invalid or a snapshot is missing.
        """
        snapshots = _validate_market_products(market_products)

        if self.network is not None:
            network_snapshots = pd.Index(self.network.snapshots)
            missing_snapshots = snapshots.difference(network_snapshots)

            if not missing_snapshots.empty:
                raise ValueError(
                    "All 15-minute market-product start times must be "
                    "contained in network.snapshots. Missing timestamps: "
                    f"{list(missing_snapshots)}"
                )

        return snapshots

    def _determine_market_zones(
        self,
        orderbook: Orderbook,
        ntc_params: dict,
    ) -> list[str]:
        """
        Determine all market zones used by the clearing.

        Union of the network zones, the NTC zones and the zones of all
        orders, in this order. Falls back to ``["node0"]`` if empty.

        Returns:
            List of zone labels.
        """
        zones = list(self.market_zone_ids)

        for zone in ntc_params["zone_ids"]:
            if zone not in zones:
                zones.append(zone)

        for order in orderbook:
            zone = order.get("node")

            if zone is not None and zone not in zones:
                zones.append(zone)

        if not zones:
            zones = ["node0"]

        return zones

    def validate_orderbook(
        self,
        orderbook: Orderbook,
        agent_addr: AgentAddress,
    ) -> None:
        """
        Validate order types, volumes, exclusive groups and zones in place.

        - Missing bid types become ``SB``; unknown types are replaced by
          ``SB`` with a warning.
        - Storage Orders are validated separately, since the base validator
          cannot handle their timestamp-mapping fields. All other orders are
          passed to ``MarketRole.validate_orderbook``.
        - Block volumes above ``maximum_bid_volume`` are clipped.
        - Simple orders lose their exclusive group; storage orders must have
          neither group nor parent.
        - ``node`` is resolved to a zone label (zone labels take priority
          over bus IDs); missing nodes get the first zone.

        Args:
            orderbook:
                Orders to validate. Modified in place.
            agent_addr:
                Address of the submitting agent.

        Raises:
            ValueError: If a storage order is invalid or an order refers to
                an unknown zone or bus.
        """
        market_id = self.marketconfig.market_id
        max_volume = self.marketconfig.maximum_bid_volume

        with_exclusive_groups = (
            "exclusive_group_id" in self.marketconfig.additional_fields
        )

        regular_orders = []

        for order in orderbook:
            if order.get("bid_type") is None:
                order["bid_type"] = "SB"
            elif order["bid_type"] not in ["SB", "BB", "LB", "SO"]:
                logger.warning(
                    "Market '%s': invalid bid_type '%s' in order '%s'. "
                    "Using SB.",
                    market_id,
                    order["bid_type"],
                    order.get("bid_id"),
                )
                order["bid_type"] = "SB"

            if order["bid_type"] == "SO":
                # Do not pass Storage Orders to the base validator.
                #
                # The base validator calls separate_orders(), which assumes
                # dictionary-valued fields are ordinary profile-order fields.
                # A Storage Order instead has an empty `volume` mapping and
                # separate timestamp mappings for its operating limits.
                _validate_storage_order_static(order)
            else:
                regular_orders.append(order)

        if regular_orders:
            super().validate_orderbook(regular_orders, agent_addr)

        for order in orderbook:
            if order["bid_type"] in ["BB", "LB"]:
                for timestamp, volume in order.get("volume", {}).items():
                    if abs(volume) > max_volume:
                        logger.warning(
                            "Market '%s': volume '%s' at '%s' exceeds "
                            "maximum_bid_volume '%s'. Clipping it.",
                            market_id,
                            volume,
                            timestamp,
                            max_volume,
                        )
                        order["volume"][timestamp] = (
                            max_volume if volume > 0 else -max_volume
                        )

            if with_exclusive_groups:
                if order.get("exclusive_group_id") is None:
                    order["exclusive_group_id"] = None
                elif order["bid_type"] == "SB":
                    logger.warning(
                        "Market '%s': simple order '%s' cannot belong to "
                        "an exclusive group. Removing exclusive_group_id.",
                        market_id,
                        order["bid_id"],
                    )
                    order["exclusive_group_id"] = None

            if order["bid_type"] == "SO":
                if order.get("exclusive_group_id") is not None:
                    raise ValueError(
                        f"Storage Order '{order['bid_id']}' cannot belong to "
                        "an exclusive group."
                    )

                if order.get("parent_bid_id") is not None:
                    raise ValueError(
                        f"Storage Order '{order['bid_id']}' cannot be linked "
                        "to another bid."
                    )

            node = order.get("node")

            if node is None:
                order["node"] = (
                    self.market_zone_ids[0]
                    if self.market_zone_ids
                    else "node0"
                )
                logger.warning(
                    "Market '%s': order '%s' has no node. Assigned '%s'.",
                    market_id,
                    order["bid_id"],
                    order["node"],
                )
                continue

            node = str(node).strip()
            order["node"] = node

            if node in self.market_zone_ids:
                # Zone labels have priority over bus IDs.
                continue

            if node in self.node_to_zone:
                order["node"] = self.node_to_zone[node]
                continue

            if self.network is not None:
                raise ValueError(
                    f"Order '{order['bid_id']}' refers to unknown zone or bus "
                    f"'{node}'. Known zones: {sorted(self.market_zone_ids)}"
                )

    def clear(
        self,
        orderbook: Orderbook,
        market_products,
    ) -> tuple[Orderbook, Orderbook, list[dict], dict]:
        """
        Clear the market through master, price and tie-break stages.

        Steps: validate products and storage orders, pre-compute FBMC
        parameters (if an FB region is set), load NTC data, determine zones,
        calculate MaxBEX (if enabled), solve the master with price cuts,
        select midpoint prices, run the volume tie-break and extract the
        results. Linked orders with unknown parents are converted to
        independent orders.

        Args:
            orderbook:
                Validated orders (modified in place: accepted fields and
                sorting).
            market_products:
                15-minute products as ``(start, end, only_hours)``.

        Returns:
            Tuple ``(accepted_orders, rejected_orders, meta, flows)``:
            order lists with accepted volumes in MW, per-zone and MTU market
            results, and the flow dictionary (``ntc_flows``,
            ``fb_net_exports``, ``net_positions``, ``cnec_diagnostics`` if
            ``log_flows`` is set, always ``maxbex``). Line and CNEC records
            are stored in ``self.line_results``.
        """
        if len(orderbook) == 0:
            return [], [], [], {}

        snapshots = list(
            self._validate_market_product_snapshots(market_products)
        )
        _validate_order_product_times(orderbook, market_products)
        if self.flowbased_region or _storage_orders(orderbook):
            _validate_consecutive_products(market_products)

        _validate_and_normalise_storage_orders(
            orders=orderbook,
            snapshots=snapshots,
        )

        orderbook.sort(
            key=lambda order: (
                str(order.get("start_time", snapshots[0])),
                str(order.get("end_time", market_products[-1][1])),
                str(order.get("only_hours", "")),
            )
        )

        fbmc_params = None
        raw_fbmc_parameters = None

        if self.flowbased_region:
            logger.info(
                "Precomputing FBMC parameters for region %s.",
                self.flowbased_region,
            )

            fbmc_precompute_start = perf_counter()

            raw_fbmc_parameters = precompute_fbmc_parameters(
                network=self.network,
                flowbased_region=self.flowbased_region,
                zone_column=self.zone_column,
                snapshots=snapshots,
                mtu_duration=(
                    pd.Timestamp(market_products[0][1])
                    - pd.Timestamp(market_products[0][0])
                ),
                solver_name=self.marketconfig.param_dict.get(
                    "fbmc_solver_name"
                ),
                **self.marketconfig.param_dict.get("fbmc_kwargs", {}),
            )

            _log_stage_duration(
                stage_name="precompute_fbmc_parameters",
                start_time=fbmc_precompute_start,
                enabled=self.log_performance,
            )

            fbmc_params = to_clearing_input(raw_fbmc_parameters)

        ntc_params = load_ntc_connections(
            ntc_connections=self.ntc_connections,
            snapshots=snapshots,
        )
        market_zone_ids = self._determine_market_zones(
            orderbook=orderbook,
            ntc_params=ntc_params,
        )

        if fbmc_params is not None:
            for zone in fbmc_params["fbmc_zone_ids"]:
                if zone not in market_zone_ids:
                    market_zone_ids.append(zone)

        self.market_zone_ids = market_zone_ids

        calculate_maxbex_enabled = self.marketconfig.param_dict.get(
            "calculate_maxbex",
            False,
        )

        maxbex_results = []

        if calculate_maxbex_enabled:
            logger.info("Calculating MaxBex for all MTUs and directed zone pairs.")

            maxbex_results = calculate_maxbex(
                snapshots=snapshots,
                market_zone_ids=market_zone_ids,
                fbmc_params=fbmc_params,
                ntc_params=ntc_params,
                solver=self.solver,
                solver_options=self.solver_options,
            )
            
        child_orders = []

        for order in orderbook:
            order["accepted_price"] = {}
            order["accepted_volume"] = {}

            parent_bid_id = order.get("parent_bid_id")

            if parent_bid_id is None:
                continue

            parent_bid = next(
                (
                    bid
                    for bid in orderbook
                    if bid["bid_id"] == parent_bid_id
                ),
                None,
            )

            if parent_bid is None:
                order["parent_bid_id"] = None
                logger.warning(
                    "Parent bid '%s' is not in the orderbook.",
                    parent_bid_id,
                )
            else:
                child_orders.append(order)

        with_linked_bids = bool(child_orders)
        with_exclusive_groups = bool(get_exclusive_groups(orderbook))

        price_floor = self.marketconfig.param_dict.get(
            "price_floor",
            -600.0,
        )
        price_cap = self.marketconfig.param_dict.get(
            "price_cap",
            4000.0,
        )

        master_pipeline_start = perf_counter()

        master_model = build_market_clearing_model(
            orders=orderbook,
            market_products=market_products,
            with_linked_bids=with_linked_bids,
            with_exclusive_groups=with_exclusive_groups,
            market_zone_ids=market_zone_ids,
            fbmc_params=fbmc_params,
            ntc_params=ntc_params,
        )

        master_model, master_solution = solve_master_with_price_cuts(
            master_model=master_model,
            orders=orderbook,
            market_products=market_products,
            market_zone_ids=market_zone_ids,
            fbmc_params=fbmc_params,
            ntc_params=ntc_params,
            price_floor=price_floor,
            price_cap=price_cap,
            solver=self.solver,
            solver_options=self.solver_options,
            price_cut_delta_eur_per_mwh=self.price_cut_delta_eur_per_mwh,
            timing_enabled=self.log_performance,
        )

        _log_stage_duration(
            stage_name="solve_master_with_price_cuts (total)",
            start_time=master_pipeline_start,
            enabled=self.log_performance,
        )

        master_welfare = float(pyo.value(master_model.welfare))

        midpoint_price_start = perf_counter()

        market_clearing_prices = select_midpoint_prices(
            orders=orderbook,
            market_products=market_products,
            market_zone_ids=market_zone_ids,
            fbmc_params=fbmc_params,
            ntc_params=ntc_params,
            master_solution=master_solution,
            price_floor=price_floor,
            price_cap=price_cap,
            solver=self.solver,
            solver_options=self.solver_options,
        )

        _log_stage_duration(
            stage_name="select_midpoint_prices",
            start_time=midpoint_price_start,
            enabled=self.log_performance,
        )
        
        volume_flow_tiebreak_start = perf_counter()

        final_model = solve_volume_flow_tiebreak(
            orders=orderbook,
            market_products=market_products,
            with_linked_bids=with_linked_bids,
            with_exclusive_groups=with_exclusive_groups,
            market_zone_ids=market_zone_ids,
            fbmc_params=fbmc_params,
            ntc_params=ntc_params,
            master_solution=master_solution,
            master_welfare=master_welfare,
            market_clearing_prices=market_clearing_prices,
            price_floor=price_floor,
            price_cap=price_cap,
            solver=self.solver,
            solver_options=self.solver_options,
        )

        _log_stage_duration(
            stage_name="solve_volume_flow_tiebreak",
            start_time=volume_flow_tiebreak_start,
            enabled=self.log_performance,
        )

        (
            accepted_orders,
            rejected_orders,
            meta,
            flows,
            line_results,
        ) = extract_results(
            model=final_model,
            orders=orderbook,
            rejected_orders=[],
            market_products=market_products,
            market_clearing_prices=market_clearing_prices,
            pricing_mechanism=self.pricing_mechanism,
            log_flows=self.log_flows,
            fbmc_parameters=raw_fbmc_parameters,
        )

        self.line_results = line_results
        self.all_orders = []

        # attach maxbex results to existing result dictionary for later extraction
        flows["maxbex"] = maxbex_results

        return accepted_orders, rejected_orders, meta, flows


def extract_results(
    model: pyo.ConcreteModel,
    orders: Orderbook,
    rejected_orders: Orderbook,
    market_products: list[MarketProduct],
    market_clearing_prices: dict,
    pricing_mechanism: str = "pay_as_clear",
    log_flows: bool = False,
    fbmc_parameters: dict | None = None,
):
    """
    Extract accepted and rejected orders, market results and flow diagnostics.

    Accepted volumes of simple and block orders are acceptance times
    submitted volume (MW). Storage orders are always accepted; they receive
    ``charge`` and ``discharge`` (MW), ``soc`` (MWh), cycling cost, terminal
    value and surplus (EUR), and an accepted net volume of
    ``discharge - charge``. The accepted price is the zonal MCP
    (``pay_as_clear``) or the bid price (``pay_as_bid``).

    Per zone and MTU, ``meta`` holds supply and demand volume (MW, demand
    positive), the matched volume, the corresponding energies (MWh) and the
    price. If ``log_flows`` is set, NTC flows, FB net exports, net positions
    and per-CNEC diagnostics (flow, RAM, slack, binding flag, utilisation)
    are returned.

    Args:
        model:
            Solved final model of the volume tie-break.
        orders:
            Order book. Modified in place.
        rejected_orders:
            List that receives the rejected orders.
        market_products:
            15-minute products.
        market_clearing_prices:
            ``zone -> timestamp -> price`` in EUR/MWh.
        pricing_mechanism:
            ``"pay_as_clear"`` or ``"pay_as_bid"``.
        log_flows:
            Also return flow and CNEC diagnostics.
        fbmc_parameters:
            Raw output of ``precompute_fbmc_parameters`` for the CNEC
            diagnostics.

    Returns:
        Tuple ``(accepted_orders, rejected_orders, meta, flows,
        line_results)``.

    Raises:
        ValueError: If the pricing mechanism is invalid.
    """
    if pricing_mechanism not in ["pay_as_clear", "pay_as_bid"]:
        raise ValueError(f"Invalid pricing mechanism '{pricing_mechanism}'.")

    _validate_market_products(market_products)

    accepted_orders: Orderbook = []
    meta = []

    supply_volume_dict = {
        zone: {timestamp: 0.0 for timestamp in model.T}
        for zone in model.zones
    }
    demand_volume_dict = {
        zone: {timestamp: 0.0 for timestamp in model.T}
        for zone in model.zones
    }

    for order in orders:
        if order["bid_type"] == "SB":
            acceptance = float(pyo.value(model.xs[order["bid_id"]]))

            order["accepted_volume"] = acceptance * order["volume"]

            if pricing_mechanism == "pay_as_clear":
                order["accepted_price"] = market_clearing_prices[
                    order["node"]
                ][order["start_time"]]
            else:
                order["accepted_price"] = order["price"]

            if order["accepted_volume"] > 0:
                supply_volume_dict[order["node"]][
                    order["start_time"]
                ] += order["accepted_volume"]
            else:
                demand_volume_dict[order["node"]][
                    order["start_time"]
                ] += order["accepted_volume"]

        elif order["bid_type"] in ["BB", "LB"]:
            acceptance = pyo.value(model.xb[order["bid_id"]])
            acceptance = 0.0 if acceptance < EPS else acceptance

            for timestamp, volume in order["volume"].items():
                order["accepted_volume"][timestamp] = acceptance * volume

                if pricing_mechanism == "pay_as_clear":
                    order["accepted_price"][timestamp] = (
                        market_clearing_prices[order["node"]][timestamp]
                    )
                else:
                    order["accepted_price"][timestamp] = order["price"]

                if order["accepted_volume"][timestamp] > 0:
                    supply_volume_dict[order["node"]][timestamp] += (
                        order["accepted_volume"][timestamp]
                    )
                else:
                    demand_volume_dict[order["node"]][timestamp] += (
                        order["accepted_volume"][timestamp]
                    )

        elif order["bid_type"] == "SO":
            last_timestamp = list(model.T)[-1]

            charge = {
                timestamp: float(
                    pyo.value(model.charge[order["bid_id"], timestamp])
                )
                for timestamp in model.T
            }
            discharge = {
                timestamp: float(
                    pyo.value(model.discharge[order["bid_id"], timestamp])
                )
                for timestamp in model.T
            }
            soc = {
                timestamp: float(
                    pyo.value(model.soc[order["bid_id"], timestamp])
                )
                for timestamp in model.T
            }
            
            discharged_energy = {
                timestamp: model.mtu_hours * discharge[timestamp]
                for timestamp in model.T
            }
            cycling_cost_eur = {
                timestamp: (
                    model.mtu_hours
                    * order["cycling_cost"]
                    * discharge[timestamp]
                )
                for timestamp in model.T
            }
            terminal_value_eur = {
                timestamp: (
                    order["end_of_day_value"] * soc[timestamp]
                    if timestamp == last_timestamp
                    else 0.0
                )
                for timestamp in model.T
            }
            storage_surplus_eur = {
                timestamp: (
                    model.mtu_hours
                    * market_clearing_prices[order["node"]][timestamp]
                    * (discharge[timestamp] - charge[timestamp])
                    - cycling_cost_eur[timestamp]
                    + terminal_value_eur[timestamp]
                )
                for timestamp in model.T
            }

            order["charge"] = charge
            order["discharge"] = discharge
            order["soc"] = soc
            order["discharged_energy"] = discharged_energy
            order["cycling_cost_eur"] = cycling_cost_eur
            order["terminal_value_eur"] = terminal_value_eur
            order["storage_surplus_eur"] = storage_surplus_eur
            order["total_discharged_energy"] = sum(discharged_energy.values())
            order["total_cycling_cost_eur"] = sum(cycling_cost_eur.values())
            order["total_terminal_value_eur"] = sum(
                terminal_value_eur.values()
            )
            order["total_storage_surplus_eur"] = sum(
                storage_surplus_eur.values()
            )

            order["accepted_volume"] = {
                timestamp: discharge[timestamp] - charge[timestamp]
                for timestamp in model.T
            }
            order["accepted_price"] = market_clearing_prices[
                order["node"]
            ].copy()

            for timestamp in model.T:
                supply_volume_dict[order["node"]][timestamp] += (
                    discharge[timestamp]
                )
                demand_volume_dict[order["node"]][timestamp] -= (
                    charge[timestamp]
                )

            accepted_orders.append(order)
            continue

        if acceptance > 0:
            accepted_orders.append(order)
        else:
            rejected_orders.append(order)

    for order in rejected_orders:
        if order["bid_type"] == "SB":
            order["accepted_volume"] = 0.0
            order["accepted_price"] = 0.0

        elif order["bid_type"] in ["BB", "LB"]:
            order["accepted_volume"] = {
                timestamp: 0.0
                for timestamp in order["volume"]
            }
            order["accepted_price"] = {
                timestamp: 0.0
                for timestamp in order["volume"]
            }

    for zone in market_clearing_prices:
        for product in market_products:
            timestamp = product[0]

            clear_price = market_clearing_prices[zone][timestamp]
            supply_volume = supply_volume_dict[zone][timestamp]
            demand_volume = demand_volume_dict[zone][timestamp]

            meta.append(
                {
                    "supply_volume": supply_volume,
                    "demand_volume": -demand_volume,
                    "matched_volume": max(supply_volume, -demand_volume),
                    "demand_volume_energy": (
                        -demand_volume * model.mtu_hours
                    ),
                    "supply_volume_energy": (
                        supply_volume * model.mtu_hours
                    ),
                    "price": clear_price,
                    "max_price": clear_price,
                    "min_price": clear_price,
                    "zone": zone,
                    "product_start": product[0],
                    "product_end": product[1],
                    "only_hours": product[2],
                }
            )

    flows = {}
    line_results = []

    if log_flows:
        ntc_flows = {}
        fb_net_exports = {}
        net_positions = {}

        if hasattr(model, "ntc_flow"):
            ntc_flows = {
                (timestamp, line_id): pyo.value(
                    model.ntc_flow[timestamp, line_id]
                )
                for timestamp in model.T
                for line_id in model.ntc_lines
            }

            line_results.extend(
                {
                    "time": timestamp,
                    "line": line_id,
                    "flow": flow,
                    "network_type": "NTC",
                }
                for (timestamp, line_id), flow in ntc_flows.items()
            )

        if hasattr(model, "net_export_fb"):
            fb_net_exports = {
                (timestamp, zone): pyo.value(
                    model.net_export_fb[timestamp, zone]
                )
                for timestamp in model.T
                for zone in model.fbmc_zones
            }

            line_results.extend(
                {
                    "time": timestamp,
                    "line": zone,
                    "flow": flow,
                    "network_type": "FBMC_NET_EXPORT",
                }
                for (timestamp, zone), flow in fb_net_exports.items()
            )

        net_positions = {
            (timestamp, zone): pyo.value(
                model.net_position[timestamp, zone]
            )
            for timestamp in model.T
            for zone in model.zones
        }

        cnec_diagnostics = []

        if (
            fbmc_parameters is not None
            and hasattr(model, "net_export_fb")
            and "cnec_info" in fbmc_parameters
            and "zonal_ptdf" in fbmc_parameters
            and "ram" in fbmc_parameters
        ):
            cnec_info = fbmc_parameters["cnec_info"]
            fb_zones = list(fbmc_parameters["flowbased_region"])

            for timestamp in model.T:
                ptdf = fbmc_parameters["zonal_ptdf"][timestamp]
                ram_values = fbmc_parameters["ram"].loc[timestamp]

                for cnec in model.cnecs:
                    fb_flow = sum(
                        float(ptdf.at[cnec, zone])
                        * pyo.value(
                            model.net_export_fb[timestamp, zone]
                        )
                        for zone in fb_zones
                    )
                    ram = float(ram_values.at[cnec])
                    slack = ram - fb_flow
                    cnec_metadata = cnec_info.loc[cnec]

                    cnec_diagnostics.append(
                        {
                            "time": timestamp,
                            "line": cnec,
                            "flow": fb_flow,
                            "network_type": "FBMC_CNEC",
                            "cnec": cnec,
                            "cne": cnec_metadata["cne"],
                            "contingency": cnec_metadata["contingency"],
                            "direction": cnec_metadata["direction"],
                            "ram": ram,
                            "fb_flow": fb_flow,
                            "slack": slack,
                            "binding": abs(slack) <= EPS,
                            "utilization": (
                                fb_flow / ram
                                if abs(ram) > EPS
                                else None
                            ),
                        }
                    )

            line_results.extend(cnec_diagnostics)

        flows = {
            "ntc_flows": ntc_flows,
            "fb_net_exports": fb_net_exports,
            "net_positions": net_positions,
            "cnec_diagnostics": cnec_diagnostics,
        }

    return (
        accepted_orders,
        rejected_orders,
        meta,
        flows,
        line_results,
    )