# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import logging
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from assume.common.fast_pandas import FastIndex, FastSeries
from assume.common.forecaster import ForecastIndex, ForecastSeries
from assume.common.market_objects import MarketConfig, is_renewable
from assume.common.utils import get_available_products
from assume.markets.clearing_algorithms.complex_clearing import ComplexClearingRole
from assume.markets.clearing_algorithms.simple import PayAsBidRole, PayAsClearRole
from assume.strategies import EnergyHeuristicElasticStrategy
from assume.strategies.grid_tariff import ANNOUNCED_FLAG as GRID_FEE_ANNOUNCED_FLAG
from assume.units.demand import Demand
from assume.units.dsm_load_shift import DSMFlex
from assume.units.exchange import Exchange
from assume.units.powerplant import PowerPlant
from assume.units.storage import Storage

if TYPE_CHECKING:
    from assume.common.base import BaseUnit

log = logging.getLogger(__name__)


def is_elastic_demand(unit, market_config=None) -> bool:
    """
    Checks whether a unit as an elastic demand.

    .. note::
        There is currently not a clear flag whether some demand is elastic.
        Until then, it is defined via its bidding strategy on a given market.
        If no market given we use the same criterion the Demand class uses itself:
        ``unit.elasticity_model != 0``
    """
    if market_config is not None:
        return isinstance(
            unit.bidding_strategies[market_config.market_id],
            EnergyHeuristicElasticStrategy,
        )

    if isinstance(unit, Demand):
        return unit.elasticity_model != 0

    return False


def calculate_max_power(units, index=None):
    """
    Returns: max available power: shape (num_units, forecast_len)
    """
    return pd.DataFrame(
        [unit.max_power * unit.forecaster.availability for unit in units], index=index
    )


@lru_cache
def sort_units(units: list[BaseUnit], market_id: str | None = None):
    """
    Classify units into powerplants, demands, exchanges, storages, and DSM units.

    If *market_id* is given, only units with a bidding strategy for that market are included.
    """
    pps: list[PowerPlant] = []
    demands: list[Demand] = []
    storages: list[Storage] = []
    exchanges: list[Exchange] = []
    dsm_units: list[DSMFlex] = []

    for unit in units:
        if market_id is not None and market_id not in unit.bidding_strategies:
            continue
        if isinstance(unit, PowerPlant):
            pps.append(unit)
        elif isinstance(unit, Demand):
            demands.append(unit)
        elif isinstance(unit, Storage):
            storages.append(unit)
        elif isinstance(unit, Exchange):
            exchanges.append(unit)
        elif isinstance(unit, DSMFlex):
            dsm_units.append(unit)

    return pps, demands, exchanges, storages, dsm_units


def calculate_sum_demand(
    demand_units: list[Demand],
    exchange_units: list[Exchange],
):
    """
    Returns summed demand at every timestep (incl. imports and exports)
    Shape: (num_timesteps,)
    """
    sum_demand = np.zeros(len(demand_units[0].forecaster.index))

    sum_demand += abs(
        np.array(
            [
                unit.forecaster.demand
                for unit in demand_units
                if not is_elastic_demand(unit)
            ]
        )
    ).sum(axis=0)

    return sum_demand + calculate_exchange_volume(exchange_units)


def calculate_exchange_volume(exchange_units: list[Exchange]):
    """Returns summed exchange volume at every timestep (imports - exports)"""
    sum_demand = 0

    # get exchanges if exchange_units are available
    if exchange_units:  # if not empty
        # get sum of imports as name of exchange_unit_import
        sum_imports = abs(
            np.array([unit.forecaster.volume_import for unit in exchange_units])
        ).sum(axis=0)

        sum_exports = abs(
            np.array([unit.forecaster.volume_export for unit in exchange_units])
        ).sum(axis=0)
        # add imports and exports to the sum_demand
        sum_demand += sum_imports - sum_exports

    return sum_demand


@lru_cache
def calculate_naive_price_inelastic(
    index: ForecastIndex,
    units: list[BaseUnit],
    config: MarketConfig,
) -> dict[str, ForecastSeries]:
    """
    Forecast market clearing prices using a merit-order stack against inelastic demand.

    Storages and DSM units are ignored in this calculation.

    Steps:
        1. **Sort units** by type, keeping only those with a bidding strategy for the market.
        2. **Build supply and demand curves** — compute per-unit marginal costs and
           available power, then sum demand (including exchange volumes) for each timestep.
        3. **Merit-order dispatch** — sort supply by ascending marginal cost, stack capacity
           until demand is met, and set the clearing price to the marginal unit's cost
           (defaults to 1000 if capacity is insufficient).
    """
    if isinstance(index, FastIndex):
        index = index.as_datetimeindex()

    # 1. Sort units by type and filter for units with bidding strategy for the given market_id
    powerplants_units, demand_units, exchange_units, _, _ = sort_units(
        units, config.market_id
    )

    # 2. Build supply and demand curves
    # Calculate marginal costs for each unit and time step.
    # The resulting DataFrame has rows = time steps and columns = units.
    # shape: (index_len, num_pp_units)
    marginal_costs = pd.DataFrame(
        [unit.marginal_cost for unit in powerplants_units]
    ).T.set_index(index)

    # Compute available power for each unit at each time step.
    # shape: (index_len, num_pp_units)
    power = calculate_max_power(powerplants_units).T.set_index(index)

    # Process the demand.
    # Filter demand units with a bidding strategy and sum their forecasts for each time step.
    sum_demand = pd.DataFrame(
        calculate_sum_demand(demand_units, exchange_units), index=index
    )

    # 3. Merit-order dispatch
    # Initialize the price forecast series.
    price_forecast = pd.Series(index=index, data=0.0)

    # Loop over each time step
    for t in index:
        # Get marginal costs and available power for time t (both are Series indexed by unit)
        mc_t = marginal_costs.loc[t]
        power_t = power.loc[t]
        demand_t = sum_demand.loc[t].item()

        # Sort units by their marginal cost in ascending order for time t.
        sorted_units = mc_t.sort_values().index
        sorted_mc = mc_t.loc[sorted_units]
        sorted_power = power_t.loc[sorted_units]

        # Compute the cumulative sum of available power in the sorted order.
        cumsum_power = sorted_power.cumsum()
        # Find the first unit where the cumulative available power meets or exceeds demand.
        matching_units = cumsum_power[cumsum_power >= demand_t]
        if matching_units.empty:
            # If available capacity is insufficient, set the price to max willingnes to pay.
            price = max([unit.price[t] for unit in demand_units])
        else:
            # The marginal cost of the first unit that meets demand becomes the price.
            price = sorted_mc.loc[matching_units.index[0]]

        price_forecast.loc[t] = price

    return price_forecast


@lru_cache
def calculate_naive_price_elastic(
    index: ForecastIndex,
    units: list[BaseUnit],
    config: MarketConfig,
    elastic_demand_units: list[Demand],
) -> dict[str, ForecastSeries]:
    """
    Forecast market clearing prices with price-elastic demand via pay-as-clear matching.

    Storages and DSM units are ignored in this calculation.

    Steps:
        1. **Sort units and collect elastic bids** — classify units by type and compute
           demand bids from elastic demand units for the first product interval.
        2. **Build supply and demand curves** — compute per-unit marginal costs and
           available power, then sum inelastic demand (including exchange volumes).
        3. **Pay-as-clear dispatch** — for each timestep, assemble an orderbook from
           supply offers, elastic demand bids, and the inelastic demand block, then
           clear via ``PayAsClearRole`` to obtain the equilibrium price.
    """
    if isinstance(index, FastIndex):
        index = index.as_datetimeindex()

    market_id = config.market_id

    elastic_demand_bids = []
    # 1. Sort units by type and filter for units with bidding strategy for the given market_id
    powerplants_units, demand_units, exchange_units, _, _ = sort_units(units, market_id)
    inelastic_demand_units = [
        unit for unit in demand_units if unit not in elastic_demand_units
    ]

    start = config.opening_hours[0]
    end = start + config.market_products[0].duration

    product_tuples = {(start, end, None)}

    for unit in elastic_demand_units:
        elastic_demand_bids.extend(
            unit.bidding_strategies[market_id].calculate_bids(
                unit,
                config,
                product_tuples=product_tuples,
            )
        )

    # sort all bids by price descending
    all_bids = (
        pd.DataFrame(elastic_demand_bids)
        .sort_values(by="price", ascending=False)
        .reset_index(drop=True)
    )

    elastic_demand_prices = all_bids["price"]
    elastic_demand_volumes = all_bids["volume"]

    # 2. Build supply and demand curves
    # Calculate marginal costs for each unit and time step.
    # The resulting DataFrame has rows = time steps and columns = units.
    # shape: (index_len, num_pp_units)
    marginal_costs = pd.DataFrame(
        [unit.marginal_cost for unit in powerplants_units]
    ).T.set_index(index)

    # Compute available power for each unit at each time step.
    # shape: (index_len, num_pp_units)
    power = calculate_max_power(powerplants_units).T.set_index(index)

    # Process the inelastic demand.
    # Filter demand units with a bidding strategy and sum their forecasts for each time step.
    sum_demand = pd.DataFrame(
        calculate_sum_demand(demand_units, exchange_units), index=index
    )

    # 3. Pay-as-clear dispatch
    # Initialize the price forecast series.
    price_forecast = pd.Series(index=index, data=0.0)

    # clear the market forecast including elastic demand bids using the PayAsClearRole
    for t in index:
        # get the supply offers (marginal cost and available power) for time t
        mc_t = marginal_costs.loc[t]
        power_t = power.loc[t]
        start = t
        end = start + pd.Timedelta(config.market_products[0].duration)

        supply_offers = pd.DataFrame(
            {
                "start_time": start,
                "end_time": end,
                "only_hours": None,
                "node": "node0",
                "price": mc_t,
                "volume": power_t,
                "bid_type": "SB",
                "bid_id": [f"{unit.id}_{t}" for unit in powerplants_units],
            }
        )

        # shape of sum_demand: (time_steps, 1)
        demand_t = sum_demand.loc[t][0]

        # get the demand bids
        demand_bids = pd.DataFrame(
            {
                "start_time": start,
                "end_time": end,
                "only_hours": None,
                "node": "node0",
                "price": elastic_demand_prices,
                "volume": elastic_demand_volumes,
                "bid_type": "SB",
                "bid_id": [
                    f"elastic_demand_{t}_{i}" for i in range(len(elastic_demand_prices))
                ],
            }
        )

        # create an orderbook containing all supply offers and demand bids
        orderbook = []
        orderbook.extend(supply_offers.to_dict("records"))
        orderbook.extend(demand_bids.to_dict("records"))
        if demand_t > 0 and len(inelastic_demand_units) > 0:
            inelastic_price_bid = max(
                [unit.price[t] for unit in inelastic_demand_units]
            )
            orderbook.append(
                {
                    "start_time": start,
                    "end_time": end,
                    "only_hours": None,
                    "node": "node0",
                    "price": inelastic_price_bid,
                    "volume": -demand_t,
                    "bid_type": "SB",
                    "bid_id": f"{inelastic_demand_units[0].id}_{t}",
                }
            )

        cleaned_orderbook = []
        for bid in orderbook:
            if isinstance(bid["volume"], dict):
                if all(volume == 0 for volume in bid["volume"].values()):
                    continue
            elif bid["volume"] == 0:
                continue
            cleaned_orderbook.append(bid)

        mps = get_available_products(
            config.market_products, pd.Timestamp(start) - pd.Timedelta("1h")
        )

        if config.market_mechanism == "pay_as_bid":
            # the forecast price is the volume-weighted average price of matched orders of each timestep
            mechanism = PayAsBidRole(config)
        elif config.market_mechanism == "pay_as_clear":
            mechanism = PayAsClearRole(config)
        elif config.market_mechanism == "complex_clearing":
            mechanism = ComplexClearingRole(config)
        else:
            raise ValueError(
                f"Invalid market mechanism {config.param_dict.get('market_mechanism')}."
            )

        _, _, meta, _ = mechanism.clear(cleaned_orderbook, mps)
        price_forecast.loc[t] = meta[0]["price"]

    return price_forecast


@lru_cache
def calculate_naive_price(
    index: ForecastIndex,
    units: list[BaseUnit],
    config: MarketConfig,
    preprocess_information=None,
):
    """Calculates elastic or inelastic naive price forecast depending on demand unit types."""
    # 1. Sort units by type and filter for units with bidding strategy for the given market_id
    _, demand_units, _, _, _ = sort_units(units, config.market_id)

    elastic_demand_units = {
        unit.id: unit for unit in demand_units if is_elastic_demand(unit, config)
    }

    if len(elastic_demand_units) > 0:
        return calculate_naive_price_elastic(
            index, units, config, elastic_demand_units.values()
        )

    return calculate_naive_price_inelastic(index, units, config)


@lru_cache
def calculate_naive_residual_load(
    index: ForecastIndex,
    units: list[BaseUnit],
    config: MarketConfig,
    preprocess_information=None,
) -> dict[str, ForecastSeries]:
    """Compute residual load as total demand minus renewable generation for each timestep.

    NOTE: Elastic demands are ignored in this forecast.
          This will underestimate the residual load if there are elastic demands present.
    """
    powerplants_units, demand_units, exchange_units, _, _ = sort_units(
        units, config.market_id
    )

    sum_demand = calculate_sum_demand(demand_units, exchange_units)

    # shape: (num_pp_units, index_len) -> (index_len)
    renewable_units = [
        unit for unit in powerplants_units if is_renewable(unit.technology)
    ]
    vre_feed_in_df = calculate_max_power(renewable_units).sum(axis=0)

    if vre_feed_in_df.empty:
        vre_feed_in_df = 0
    res_demand_df = sum_demand - vre_feed_in_df

    return res_demand_df


def extract_buses_and_lines(market_configs: list[MarketConfig]):
    """
    Extract bus and line DataFrames from the first market config that carries grid data.
    NOTE: Currently all scenario loaders give grid data to all markets so this is maybe overkill
    """
    buses, lines = None, None

    for market_config in market_configs:
        grid_data = market_config.param_dict.get("grid_data")

        if grid_data is None:
            continue

        buses = grid_data.get("buses")
        lines = grid_data.get("lines")
        if buses is not None and lines is not None:
            break

    return buses, lines


@lru_cache
def calculate_naive_congestion_signal(
    index: ForecastIndex,
    units: list[BaseUnit],
    market_configs: list[MarketConfig],
    preprocess_information=None,
) -> dict[str, ForecastSeries]:
    """
    Compute per-node congestion severity signals from net load and line capacities.
    Node congestion forecast resembles::
        max(line congestion of connected lines)
        with line congestion = (demand - supply) / line capacity

    Steps:
        1. **Net load per node** — for each demand node, subtract local generation from
           local demand to obtain the net load timeseries.
        2. **Line congestion severity** — for each transmission line, divide the combined
           net load of its two endpoint nodes by the line's thermal capacity.
        3. **Node aggregation** — for each node, take the maximum congestion severity
           across all connected lines as the node's congestion signal.

    Returns an empty dict if grid data (buses/lines) is unavailable.

    .. note::
        Elastic demands are ignored currently.
    """
    if isinstance(index, FastIndex):
        index = index.as_datetimeindex()

    # Lines and buses should be everywhere the same
    buses, lines = extract_buses_and_lines(market_configs)

    if buses is None or lines is None:
        return {}

    powerplants_units, demand_units, _, _, _ = sort_units(units)

    demand_unit_nodes = {demand.node for demand in demand_units}
    if not all(node in buses.index for node in demand_unit_nodes):
        log.warning(
            "Node-specific congestion signals forecast could not be calculated. "
            "Not all unit nodes are available in buses."
        )
        return {}

    # Go on if only elastic demand (as they are ignored)
    if all([is_elastic_demand(unit) for unit in demand_units]):
        return {}

    # Step 1: Calculate load for each powerplant based on availability factor and max power
    # shape: (forecast_len, num_units)
    power = calculate_max_power(
        powerplants_units, index=[pp.id for pp in powerplants_units]
    ).T

    # Step 2: Calculate net load for each node (demand - generation)
    net_load_by_node = {}

    for node in demand_unit_nodes:
        # Calculate total demand for this node
        node_demand_units = [unit for unit in demand_units if unit.node == node]
        node_demand = calculate_sum_demand(
            node_demand_units,
            [],
        )

        # Calculate total generation for this node by summing powerplant loads
        node_powerplants_units = [
            unit.id for unit in powerplants_units if unit.node == node
        ]
        node_generation = power[node_powerplants_units].sum(axis=1)

        # Calculate net load (demand - generation)
        net_load_by_node[node] = node_demand - node_generation

    # Step 3: Calculate line-specific congestion severity
    line_congestion_severity = pd.DataFrame(index=index)

    for line_id, line_data in lines.iterrows():
        node1, node2 = line_data["bus0"], line_data["bus1"]
        s_max_pu = (
            lines.at[line_id, "s_max_pu"]
            if "s_max_pu" in lines.columns
            and not pd.isna(lines.at[line_id, "s_max_pu"])
            else 1.0
        )
        line_capacity = line_data["s_nom"] * s_max_pu

        # Calculate net load for the line as the sum of net loads from both connected nodes
        line_net_load = net_load_by_node[node1] + net_load_by_node[node2]

        # Store the line-specific congestion severity in DataFrame
        line_congestion_severity[f"{line_id}_congestion_severity"] = (
            line_net_load.values / line_capacity
        )

    # Step 4: Calculate node-specific congestion signal by aggregating connected lines
    node_congestion_signal = pd.DataFrame(index=index)

    for node in demand_unit_nodes:
        # Find all lines connected to this node
        connected_lines = lines[(lines["bus0"] == node) | (lines["bus1"] == node)].index

        # Collect all relevant line congestion severities
        relevant_lines = [
            f"{line_id}_congestion_severity" for line_id in connected_lines
        ]

        # Ensure only existing columns are used to avoid KeyError
        relevant_lines = [
            line for line in relevant_lines if line in line_congestion_severity.columns
        ]

        # Aggregate congestion severities for this node (use max or mean)
        if relevant_lines:
            node_congestion_signal[f"{node}_congestion_severity"] = (
                line_congestion_severity[relevant_lines].max(axis=1)
            )

    return node_congestion_signal


@lru_cache
def calculate_naive_renewable_utilisation(
    index: ForecastIndex,
    units: list[BaseUnit],
    market_configs: list[MarketConfig],
    preprocess_information=None,
) -> dict[str, ForecastSeries]:
    """
    Compute per-node renewable generation (availability * max_power) and an all-nodes total.

    Returns a DataFrame with columns ``{node}_renewable_utilisation`` for each demand node
    and ``all_nodes_renewable_utilisation`` for the aggregate. Returns an empty dict if
    grid data is unavailable.
    """
    if isinstance(index, FastIndex):
        index = index.as_datetimeindex()

    # Lines and buses should be everywhere the same
    buses, lines = extract_buses_and_lines(market_configs)

    if buses is None or lines is None:
        return {}

    powerplants_units, demand_units, _, _, _ = sort_units(units)

    demand_unit_nodes = {demand.node for demand in demand_units}
    if not all(node in buses.index for node in demand_unit_nodes):
        log.warning(
            "Node-specific renewable utilisation forecasts could not be calculated. "
            "Not all unit nodes are available in buses."
        )
        return {}

    # Calculate load for each renewable powerplant based on availability factor and max power
    # shape: (forecast_len, num_pps)
    renewable_units = [
        unit for unit in powerplants_units if is_renewable(unit.technology)
    ]

    if len(renewable_units) == 0:
        return {}

    power = calculate_max_power(
        renewable_units, index=[pp.id for pp in renewable_units]
    ).T

    renewable_utilisation = pd.DataFrame(index=index)

    # Calculate utilisation based on availability and max power for each node
    for node in demand_unit_nodes:
        node_renewable_units = [
            unit.id for unit in renewable_units if unit.node == node
        ]
        utilisation = power[node_renewable_units].sum(axis=1)
        renewable_utilisation[f"{node}_renewable_utilisation"] = utilisation.values

    # Calculate the total renewable utilisation across all nodes
    all_node_utilisation = renewable_utilisation.sum(axis=1)
    renewable_utilisation["all_nodes_renewable_utilisation"] = (
        all_node_utilisation.values
    )

    return renewable_utilisation


@lru_cache
def calculate_naive_transformer_utilisation(
    index: ForecastIndex,
    units: list[BaseUnit],
    market_configs: list[MarketConfig],
    preprocess_information=None,
) -> dict[str, ForecastSeries]:
    """
    Compute per-node transformer loading as a fraction of the transformer rating.

    Returns a DataFrame with columns ``{node}_transformer_utilisation``, one per node
    that carries demand, holding ``(demand - generation) / rating``.  A value of 1.0
    means the forecast load exactly fills the transformer.

    The rating in MW is supplied through *preprocess_information* - see
    ``transformer_rating_from_unit``. An absent rating yields an empty dict.

    Unlike :func:`calculate_naive_congestion_signal` this needs no grid data, since
    it is a node-local quantity. Storages and elastic demands are not counted.
    """
    if isinstance(index, FastIndex):
        index = index.as_datetimeindex()

    rating = preprocess_information
    if rating is None:
        return {}
    rating = float(rating)
    if not np.isfinite(rating) or rating <= 0:
        raise ValueError("Transformer rating must be finite and positive")

    powerplants_units, demand_units, _, _, _ = sort_units(units)

    # Grid operators are modelled as powerplants but generate nothing, so they must
    # not offset the load being measured.
    powerplants_units = [
        unit for unit in powerplants_units if unit.technology != "grid_operator"
    ]

    power = None
    if powerplants_units:
        power = calculate_max_power(
            powerplants_units, index=[pp.id for pp in powerplants_units]
        ).T

    utilisation = pd.DataFrame(index=index)

    for node in {demand.node for demand in demand_units}:
        node_demand_units = [
            unit
            for unit in demand_units
            if unit.node == node and not is_elastic_demand(unit)
        ]
        if not node_demand_units:
            continue
        node_demand = calculate_sum_demand(node_demand_units, [])

        node_generation = 0.0
        if power is not None:
            node_powerplants = [
                unit.id for unit in powerplants_units if unit.node == node
            ]
            if node_powerplants:
                node_generation = power[node_powerplants].sum(axis=1).values

        utilisation[f"{node}_transformer_utilisation"] = (
            node_demand - node_generation
        ) / rating

    return utilisation


forecast_algorithms = {
    "price_naive_forecast": calculate_naive_price,
    "price_default_test": lambda index, *args: {
        "EOM": FastSeries(index=index, value=50)
    },
    "price_keep_given": None,
    "residual_load_naive_forecast": calculate_naive_residual_load,
    "residual_load_default_test": lambda *args: {},
    "residual_load_keep_given": None,
    "congestion_signal_naive_forecast": calculate_naive_congestion_signal,
    "congestion_signal_default_test": lambda index, *args: FastSeries(
        index=index, value=0.0
    ),
    "congestion_signal_keep_given": None,
    "renewable_utilisation_naive_forecast": calculate_naive_renewable_utilisation,
    "renewable_utilisation_default_test": lambda index, *args: FastSeries(
        index=index, value=0.0
    ),
    "renewable_utilisation_keep_given": None,
    "transformer_utilisation_naive_forecast": calculate_naive_transformer_utilisation,
    "transformer_utilisation_default_test": lambda index, *args: FastSeries(
        index=index, value=0.0
    ),
    "transformer_utilisation_keep_given": None,
}


def default_preprocess(*args, **kwargs):
    return None


def prepare_unit_specific_residual_load_forecasts(
    index: ForecastIndex,
    units: list[BaseUnit],
    market_configs: list[MarketConfig],
    forecast_df: ForecastSeries = None,
    initializing_unit: BaseUnit = None,
):
    unit_name = initializing_unit.id
    preprocess_information = {
        key: forecast_df[key]
        for key in forecast_df.columns
        if unit_name in key and "residual_load" in key
    }

    return preprocess_information


def transformer_rating_from_unit(
    index: ForecastIndex,
    units: list[BaseUnit],
    market_configs: list[MarketConfig],
    forecast_df: ForecastSeries = None,
    initializing_unit: BaseUnit = None,
):
    """Read the transformer rating in MW off the initializing unit's forecaster.

    Returned as a plain float so it stays hashable for the ``lru_cache``d forecast.
    """
    forecaster = getattr(initializing_unit, "forecaster", None)
    rating = getattr(forecaster, "trafo_rating", None)
    return None if rating is None else float(rating)


forecast_preprocess_algorithms = {
    "price_default": default_preprocess,
    "residual_load_default": default_preprocess,
    "residual_load_prepare_multiple": prepare_unit_specific_residual_load_forecasts,
    "congestion_signal_default": default_preprocess,
    "renewable_utilisation_default": default_preprocess,
    "transformer_utilisation_default": default_preprocess,
    "transformer_utilisation_rating": transformer_rating_from_unit,
}


def default_update(current_forecast, preprocess_information, *args, **kwargs):
    return current_forecast


def effective_grid_fee(outputs, default_fee: float = 0.0) -> np.ndarray:
    """Per-timestep grid fee a unit should optimise against.

    Hours for which the grid-fee market has already cleared carry the announced
    fee.  Hours further out in the optimisation horizon - the tariff is only
    published a few steps ahead, while the look-ahead window is much longer -
    carry a naive persistence forecast: the most recently announced fee.  Before
    the very first announcement *default_fee* is used.

    Args:
        outputs: The unit's ``outputs`` mapping.
        default_fee: Fee assumed before any announcement has been received.

    Returns:
        np.ndarray: The fee series over the full simulation horizon.
    """
    announced = np.asarray(outputs[GRID_FEE_ANNOUNCED_FLAG].data, dtype=float) > 0
    fee = np.asarray(outputs["grid_fee_accepted_price"].data, dtype=float)

    if not announced.any():
        return np.full_like(fee, float(default_fee))

    # forward-fill the announced values over the not-yet-announced hours
    positions = np.where(announced, np.arange(len(fee)), 0)
    np.maximum.accumulate(positions, out=positions)
    filled = fee[positions]
    # hours before the first announcement fall back to the default
    filled[: int(np.argmax(announced))] = float(default_fee)
    return filled


def price_plus_grid_fee(
    current_forecast, preprocess_information, *args, **kwargs
) -> dict:
    """Fold the published grid fee into the unit's electricity price forecast.

    Registered as an ``update_price`` algorithm, so it runs inside
    ``UnitForecaster.update()``.  ``DsmUnitForecaster.update()`` re-derives
    ``electricity_price`` from ``price["EOM"]`` afterwards, which is the series
    the DSM Pyomo model reads in ``define_parameters`` - so writing the sum here
    is what makes the tariff enter the optimisation objective.

    The algorithm is a no-op for units that do not participate in a grid-fee
    market (the flag output is absent), which lets it be configured globally in
    ``config.yaml``.  It is idempotent: the untouched price forecast is stashed
    on first use and the sum is always recomputed from it, never accumulated.

    Configuration (``kwargs`` on the forecaster, optional):
        - ``grid_fee_price_key``: market id in ``price`` to adjust (default ``EOM``).
        - ``default_grid_fee``: fee assumed before the first announcement.
    """
    unit = kwargs.get("unit")
    if unit is None:
        return current_forecast

    outputs = getattr(unit, "outputs", None)
    if outputs is None or GRID_FEE_ANNOUNCED_FLAG not in outputs:
        # unit does not take part in a grid-fee market
        return current_forecast

    forecaster = unit.forecaster
    market_id = getattr(forecaster, "grid_fee_price_key", "EOM")
    if market_id not in current_forecast:
        return current_forecast

    base = getattr(forecaster, "_grid_fee_base_price", None)
    if base is None:
        base = current_forecast[market_id].copy(deep=True)
        forecaster._grid_fee_base_price = base

    fee = effective_grid_fee(
        outputs, default_fee=getattr(forecaster, "default_grid_fee", 0.0)
    )
    current_forecast[market_id] = base + fee
    return current_forecast


def grid_fee_free_price(forecaster, market_id: str = "EOM"):
    """Price forecast for *market_id* with any folded-in grid fee removed.

    :func:`price_plus_grid_fee` rewrites ``forecaster.price[market_id]`` to
    ``base + fee``, which is the right thing for optimisers that treat the
    tariff as part of the energy price - it then applies symmetrically to
    consumption and to feed-in.  A volumetric grid fee is levied on *withdrawal*
    only, so an optimiser that models the fee explicitly on net import (as
    :class:`~assume.strategies.ev_aggregator.EVPortfolioStrategy` does) must
    charge it once, on the import side, and read the untouched price here
    instead - otherwise feed-in earns a fee credit that no tariff pays.

    Returns the stashed pre-fee series when the fee has been folded in, and the
    current forecast unchanged otherwise, so it is safe to call either way.

    Args:
        forecaster: The unit's forecaster.
        market_id: Market id in ``price`` to read.

    Returns:
        The price series without the grid fee.
    """
    base = getattr(forecaster, "_grid_fee_base_price", None)
    stashed_for = getattr(forecaster, "grid_fee_price_key", "EOM")
    if base is not None and stashed_for == market_id:
        return base
    return forecaster.price[market_id]


def set_preloaded_forecast_by_name(
    current_forecast, preprocess_information, new_forecast_name: str
):
    return preprocess_information[new_forecast_name]


forecast_update_algorithms = {
    "price_default": default_update,
    "residual_load_default": default_update,
    "residual_load_set_preloaded": set_preloaded_forecast_by_name,
    "price_plus_grid_fee": price_plus_grid_fee,
    "congestion_signal_default": default_update,
    "renewable_utilisation_default": default_update,
}


def get_forecast_registries() -> dict[str, dict]:
    """Returns the three algorithm registry dicts bundled for injection into forecasters."""
    return {
        "init": forecast_algorithms,
        "preprocess": forecast_preprocess_algorithms,
        "update": forecast_update_algorithms,
    }
