# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging

import numpy as np
import pandas as pd
import pypsa

from assume.common.grid_utils import (
    add_redispatch_generators,
    add_redispatch_loads,
    add_redispatch_storages,
    calculate_network_meta,
    get_supported_solver_linopy,
    read_pypsa_grid,
)
from assume.common.market_objects import MarketConfig, Orderbook
from assume.markets.base_market import MarketRole
from assume.units.storage import Storage

logger = logging.getLogger(__name__)

logging.getLogger("linopy").setLevel(logging.WARNING)
logging.getLogger("pypsa").setLevel(logging.WARNING)


class RedispatchMarketRole(MarketRole):
    """
    A market role that performs redispatch to resolve congestion in the electricity market.
    It uses PyPSA to model the electricity network and perform the redispatch.
    The redispatched is based on the price the units submit in their orders.
    This allows this to be a cost based redispatch if units submit their marginal costs as prices.
    Or it can be a price based redispatch if units submit actual bid prices.

    Args:
        marketconfig (MarketConfig): The market configuration.

    Note:
        Users can also configure the path to the network data, the name of the solver to be used,
        and the backup marginal cost in the param_dict of the market configuration.

    """

    required_fields = ["node", "max_power", "min_power"]

    def __init__(self, marketconfig: MarketConfig):
        super().__init__(marketconfig)

        self.network = pypsa.Network()
        # set snapshots as list from the value marketconfig.producs.count converted to list
        self.network.snapshots = range(marketconfig.market_products[0].count)

        if not self.grid_data:
            logger.error(f"Market '{marketconfig.market_id}': grid_data is missing.")
            raise ValueError("grid_data is missing.")

        read_pypsa_grid(
            network=self.network,
            grid_dict=self.grid_data,
        )
        add_redispatch_generators(
            network=self.network,
            generators=self.grid_data["generators"],
            backup_marginal_cost=marketconfig.param_dict.get(
                "backup_marginal_cost", 10e4
            ),
        )
        add_redispatch_loads(
            network=self.network,
            loads=self.grid_data["loads"],
        )

        # storage units are optional; they participate in redispatch as PyPSA
        # StorageUnits with their own state of charge
        self.storage_units = self.grid_data.get("storage_units")
        if self.storage_units is not None and not self.storage_units.empty:
            add_redispatch_storages(
                network=self.network,
                storages=self.storage_units,
            )

        self.generator_names = self.grid_data["generators"].index
        self.load_names = self.grid_data["loads"].index
        self.storage_names = (
            self.storage_units.index if self.storage_units is not None else pd.Index([])
        )

        self.solver_name = get_supported_solver_linopy(
            marketconfig.param_dict.get("solver_name", "highs")
        )

        self.log_flows = self.marketconfig.param_dict.get("log_flows", False)

        # set the market clearing principle
        # as pay as bid or pay as clear
        self.payment_mechanism = marketconfig.param_dict.get(
            "payment_mechanism", "pay_as_bid"
        )

        if self.payment_mechanism not in ["pay_as_bid", "pay_as_clear"]:
            logger.error(
                f"Market '{marketconfig.market_id}': Invalid payment mechanism '{self.payment_mechanism}'."
            )
            raise ValueError("Invalid payment mechanism.")

    def setup(self):
        super().setup()

    def clear(
        self, orderbook: Orderbook, market_products
    ) -> tuple[Orderbook, Orderbook, list[dict], dict[tuple, float]]:
        """
        Performs redispatch to resolve congestion in the electricity market.
        It first checks for congestion in the network and if it finds any, it performs redispatch to resolve it.
        The returned orderbook contains accepted orders with the redispatched volumes and prices.
        The prices are positive for upward redispatch and negative for downward redispatch.

        Args:
            orderbook (Orderbook): The orderbook to be cleared.
            market_products (list[MarketProduct]): The products for which clearing happens.

        Returns:
            Tuple[Orderbook, Orderbook, List[dict]]: The accepted orderbook, rejected orderbook and market metadata.
        """

        if len(orderbook) == 0:
            return super().clear(orderbook, market_products)
        orderbook_df = pd.DataFrame(orderbook)
        orderbook_df["accepted_volume"] = 0.0
        orderbook_df["accepted_price"] = 0.0

        # Now you can pivot the DataFrame
        volume_pivot = orderbook_df.pivot(
            index="start_time", columns="unit_id", values="volume"
        )
        max_power_pivot = orderbook_df.pivot(
            index="start_time", columns="unit_id", values="max_power"
        )
        min_power_pivot = orderbook_df.pivot(
            index="start_time", columns="unit_id", values="min_power"
        )
        price_pivot = orderbook_df.pivot(
            index="start_time", columns="unit_id", values="price"
        )
        p_nom_pivot = orderbook_df.pivot(
            index="start_time", columns="unit_id", values="p_nom"
        )

        # Update the network parameters
        redispatch_network = self.network.copy()

        # Final market dispatch from orderbook
        p_set = volume_pivot.copy()

        # Reset all pivot indices to match redispatch_network.snapshots = range(...)
        p_set.reset_index(inplace=True, drop=True)
        max_power_pivot.reset_index(inplace=True, drop=True)
        min_power_pivot.reset_index(inplace=True, drop=True)
        price_pivot.reset_index(inplace=True, drop=True)
        p_nom_pivot.reset_index(inplace=True, drop=True)

        # Generators, loads and storage units from the grid data
        bidders = p_set.columns
        is_gen = bidders.isin(self.generator_names)
        is_load = bidders.isin(self.load_names)
        is_storage = bidders.isin(self.storage_names)

        gen_cols = bidders[is_gen]
        load_cols = bidders[is_load]
        storage_cols = bidders[is_storage]

        unknown = bidders[~(is_gen | is_load | is_storage)]
        if len(unknown) > 0:
            logger.warning(
                f"Market '{self.marketconfig.market_id}': ignoring bids from units not in the grid data: {unknown.tolist()}"
            )

        # duration of every snapshot (products may differ in length); it weights the
        # costs and the state of charge of the storage units
        snapshot_starts = volume_pivot.index
        ends = orderbook_df.groupby("start_time")["end_time"].max()
        duration_hours = [
            (ends[start] - start).total_seconds() / 3600 for start in snapshot_starts
        ]
        redispatch_network.snapshot_weightings.loc[:, "objective"] = duration_hours
        redispatch_network.snapshot_weightings.loc[:, "stores"] = duration_hours

        # 1. Fixed dispatch of the power plants: a fixed baseline (the cleared
        # dispatch) plus "_up" and "_down" generators
        flex_p_set = p_set[gen_cols].copy()
        redispatch_network.generators_t.p_set = flex_p_set.reindex(
            index=redispatch_network.snapshots, columns=gen_cols, fill_value=0.0
        )
        p_nom = p_nom_pivot[gen_cols].where(p_nom_pivot[gen_cols] != 0, np.inf)
        p_set_pu = flex_p_set.div(p_nom).clip(lower=0, upper=1)
        redispatch_network.generators_t.p_min_pu.update(p_set_pu)
        redispatch_network.generators_t.p_max_pu.update(p_set_pu)

        # 2. Fixed demand/load profile
        # PyPSA p_set values to positive values since the sign of the p_set values is usually positive
        load_p_set = p_set[load_cols].copy().abs()

        redispatch_network.loads_t.p_set = load_p_set.reindex(
            index=redispatch_network.snapshots,
            columns=redispatch_network.loads.index,
            fill_value=0.0,
        )

        # 3. Redispatch flexibility of the power plants (no ramping constraints yet)
        # up: max_power - cleared dispatch; down: cleared dispatch - min_power
        max_power = max_power_pivot[gen_cols]
        min_power = min_power_pivot[gen_cols]
        p_max_pu_up = (max_power - flex_p_set).div(p_nom).clip(lower=0, upper=1)
        p_max_pu_down = (flex_p_set - min_power).div(p_nom).clip(lower=0, upper=1)
        redispatch_network.generators_t.p_max_pu.update(p_max_pu_up.add_suffix("_up"))
        redispatch_network.generators_t.p_max_pu.update(
            p_max_pu_down.add_suffix("_down")
        )

        # Reducing a power plant's output refunds its costs (-price)
        costs = price_pivot[gen_cols]
        redispatch_network.generators_t.marginal_cost.update(costs.add_suffix("_up"))
        redispatch_network.generators_t.marginal_cost.update(
            (-costs).add_suffix("_down")
        )

        # 4. Storage units: PyPSA StorageUnits around their schedule. p_nom,
        # max_hours (capacity * max_soc) and the efficiencies are already set from
        # the grid data (add_redispatch_storages); the bids add the schedule, the
        # power range, the SOC at the start and the four prices of the moves.
        storage_callback = None
        storage_prices = None
        if len(storage_cols) > 0:
            storage_bids = orderbook_df[orderbook_df["unit_id"].isin(storage_cols)]
            if (
                "initial_soc" not in storage_bids
                or storage_bids["initial_soc"].isna().any()
            ):
                raise ValueError(
                    f"Market '{self.marketconfig.market_id}': every storage bid "
                    "needs 'initial_soc' (see StorageEnergyHeuristicRedispatchStrategy)."
                )
            # a storage that takes part in redispatch is obliged to bid every
            # product (an idle one with volume 0): its state of charge runs
            # through all snapshots, and a gap would leave the schedule unknown
            n_products = orderbook_df["start_time"].nunique()
            n_bids = storage_bids.groupby("unit_id")["start_time"].nunique()
            incomplete = n_bids.index[n_bids < n_products].tolist()
            if incomplete:
                raise ValueError(
                    f"Market '{self.marketconfig.market_id}': storage units "
                    f"{incomplete} did not bid every product; a storage taking "
                    "part in redispatch is obliged to bid all of them (volume 0 "
                    "when idle)."
                )
            initial_soc_pivot = orderbook_df.pivot(
                index="start_time", columns="unit_id", values="initial_soc"
            ).reset_index(drop=True)
            # a price the strategy does not send falls back to its single price;
            # without a reference price, downward moves save nothing
            defaults = {
                "price_discharge": "price",
                "price_discharge_less": "price",
                "price_charge": "price",
                "price_charge_less": "price_charge",
                "reference_price": None,
            }
            filled = {"price": orderbook_df["price"]}
            storage_prices = {}
            for field, fallback in defaults.items():
                values = orderbook_df.get(field, pd.Series(np.nan, orderbook_df.index))
                values = values.fillna(filled[fallback] if fallback else 0.0)
                filled[field] = values
                storage_prices[field] = (
                    orderbook_df.assign(**{field: values})
                    .pivot(index="start_time", columns="unit_id", values=field)
                    .reset_index(drop=True)[storage_cols]
                )
            # upward moves cost at least the EOM price, downward moves save at most
            # the EOM price (merit-order consistent with the power plants). The
            # optimisation and the settlement use these same prices.
            reference = storage_prices["reference_price"]
            for field in ("price_discharge", "price_charge_less"):
                storage_prices[field] = np.maximum(storage_prices[field], reference)
            for field in ("price_discharge_less", "price_charge"):
                storage_prices[field] = np.minimum(storage_prices[field], reference)

            schedule = p_set[storage_cols].fillna(0.0)
            storage_p_nom = redispatch_network.storage_units.loc[storage_cols, "p_nom"]
            redispatch_network.storage_units_t.p_set = schedule
            # the bid's power range, within the storage's limits from the grid data
            max_discharge = self.storage_units.loc[storage_cols, "max_power_discharge"]
            max_charge = self.storage_units.loc[storage_cols, "max_power_charge"]
            redispatch_network.storage_units_t.p_max_pu = (
                max_power_pivot[storage_cols]
                .clip(lower=0, upper=max_discharge, axis=1)
                .div(storage_p_nom)
            )
            redispatch_network.storage_units_t.p_min_pu = (
                min_power_pivot[storage_cols]
                .clip(lower=max_charge, upper=0, axis=1)
                .div(storage_p_nom)
            )

            capacity = (
                self.storage_units.loc[storage_cols, "capacity"].fillna(0.0)
                if "capacity" in self.storage_units
                else 0.0
            )
            min_soc = (
                self.storage_units.loc[storage_cols, "min_soc"].fillna(0.0)
                if "min_soc" in self.storage_units
                else 0.0
            )
            initial_energy = initial_soc_pivot[storage_cols].iloc[0] * capacity
            redispatch_network.storage_units.loc[
                storage_cols, "state_of_charge_initial"
            ] = initial_energy
            # a storage already outside its SOC limits (e.g. from its initial SOC)
            # keeps its energy: the limits apply from where it is, so that the
            # optimisation stays feasible
            max_energy = (
                redispatch_network.storage_units.loc[storage_cols, "max_hours"]
                * storage_p_nom
            )
            redispatch_network.storage_units.loc[storage_cols, "max_hours"] = (
                np.maximum(max_energy, initial_energy) / storage_p_nom
            )
            min_energy = np.minimum(capacity * min_soc, initial_energy)

            storage_callback = Storage.redispatch_storage_callback(
                storage_ids=storage_cols,
                min_energy=min_energy.to_dict(),
                prices=storage_prices,
                scheduled_dispatch=schedule.clip(lower=0),
                scheduled_store=(-schedule).clip(lower=0),
            )

        # run linear powerflow
        redispatch_network.lpf()

        # check lines for congestion where power flow is larger than s_nom * s_max_pu
        line_loading = redispatch_network.lines_t.p0.abs() / (
            redispatch_network.lines.s_nom * redispatch_network.lines.s_max_pu
        )

        # if any line is congested, perform redispatch
        if line_loading.max().max() > 1:
            logger.debug("Congestion detected")

            # the storage schedule is only needed for the power flow check: a
            # StorageUnit p_set would fix the storage in the optimisation
            storage_schedule = redispatch_network.storage_units_t.p_set.copy()
            redispatch_network.storage_units_t.p_set = pd.DataFrame(
                index=redispatch_network.snapshots
            )

            status, termination_condition = redispatch_network.optimize(
                solver_name=self.solver_name,
                log_to_console=False,
                # do not show tqdm progress bars for large grids
                # https://github.com/PyPSA/linopy/pull/375
                progress=False,
                extra_functionality=storage_callback,
                # Constant objective terms do not affect dispatch or nodal prices; omit for speed/stability.
                include_objective_constant=False,
            )

            if status != "ok":
                logger.error(f"Solver exited with {termination_condition}")
                raise Exception("Solver in redispatch market did not converge")

            # restore the schedule: redispatch = dispatch - schedule
            redispatch_network.storage_units_t.p_set = storage_schedule

        # if no congestion is detected set accepted volume and price to 0
        else:
            logger.debug("No congestion detected")

        # process dispatch data
        self.process_dispatch_data(
            network=redispatch_network,
            orderbook_df=orderbook_df,
            storage_cols=storage_cols,
            storage_prices=storage_prices,
        )

        # return orderbook_df back to orderbook format as list of dicts
        accepted_orders = orderbook_df[orderbook_df["accepted_volume"] != 0].to_dict(
            "records"
        )
        rejected_orders = orderbook_df[orderbook_df["accepted_volume"] == 0].to_dict(
            "records"
        )
        meta = []

        # calculate meta data such as total upwared and downward redispatch, total backup dispatch
        # and total redispatch cost
        for i, product in enumerate(market_products):
            meta.extend(
                calculate_network_meta(network=redispatch_network, product=product, i=i)
            )

        flows = {}
        if self.log_flows:
            # extract flows
            flows = redispatch_network.lines_t.p0.stack(future_stack=True).to_dict()

        return accepted_orders, rejected_orders, meta, flows

    def process_dispatch_data(
        self,
        network: pypsa.Network,
        orderbook_df: pd.DataFrame,
        storage_cols: pd.Index | None = None,
        storage_prices: dict | None = None,
    ):
        """
        This function processes the dispatch data to calculate the redispatch volumes and prices
        and update the orderbook with the accepted volumes and prices.

        Power plants: the volume comes from their ``_up`` / ``_down`` generators
        and is settled at the bid price.

        Storage units: the volume is the dispatch after the clearing minus the
        schedule (``storage_units_t.p - p_set``, 0 if no optimisation ran). With
        ``pay_as_bid`` every direction is settled at its own price, the same one
        the optimisation used::

            cashflow = price_discharge * discharged more
                       - price_discharge_less * discharged less
                       + price_charge_less * charged less
                       - price_charge * charged more

        and ``accepted_price`` = cashflow / ``accepted_volume``, so that the usual
        cashflow ``accepted_price * accepted_volume`` stays correct. With
        ``pay_as_clear`` storage units get the nodal price like power plants.

        Args:
            network (pypsa.Network): The solved redispatch network.
            orderbook_df (pd.DataFrame): The orderbook to be cleared.
            storage_cols (pd.Index, optional): The storage units.
            storage_prices (dict[str, pd.DataFrame], optional): ``price_discharge``,
                ``price_discharge_less``, ``price_charge_less`` and
                ``price_charge`` per snapshot and storage.
        """

        # Get all generators except for _backup generators
        generators_t_p = network.generators_t.p.filter(regex="^(?!.*_backup)")

        # Use regex in a single call to filter and rename columns simultaneously for efficiency
        upward_redispatch = generators_t_p.filter(regex="_up$")
        downward_redispatch = generators_t_p.filter(regex="_down$")

        # storage: redispatch = dispatch after the clearing - schedule
        if storage_cols is None:
            storage_cols = pd.Index([])
        if len(storage_cols) > 0:
            schedule = network.storage_units_t.p_set[storage_cols]
            if network.storage_units_t.p_dispatch.empty:  # no optimisation ran
                storage_volume = 0.0 * schedule
                storage_cashflow = 0.0 * schedule
            else:
                storage_volume = (
                    network.storage_units_t.p[storage_cols] - schedule
                ).round(6)
                dispatch_change = network.storage_units_t.p_dispatch[
                    storage_cols
                ] - schedule.clip(lower=0)
                store_change = network.storage_units_t.p_store[storage_cols] - (
                    -schedule
                ).clip(lower=0)
                price = {
                    k: v.set_axis(schedule.index) for k, v in storage_prices.items()
                }
                storage_cashflow = (
                    price["price_discharge"] * dispatch_change.clip(lower=0)
                    + price["price_discharge_less"] * dispatch_change.clip(upper=0)
                    - price["price_charge"] * store_change.clip(lower=0)
                    - price["price_charge_less"] * store_change.clip(upper=0)
                )
            # snapshot of every order (the snapshots are the sorted start times)
            snapshot_of = {
                t: i for i, t in enumerate(sorted(orderbook_df["start_time"].unique()))
            }

        # Find intersection of unit_ids in orderbook_df and columns in redispatch_volumes for direct mapping
        valid_units = orderbook_df["unit_id"].unique()

        for unit in valid_units:
            unit_orders = orderbook_df["unit_id"] == unit

            if unit in storage_cols:
                hours = orderbook_df.loc[unit_orders, "start_time"].map(snapshot_of)
                orderbook_df.loc[unit_orders, "accepted_volume"] = storage_volume[
                    unit
                ].to_numpy()[hours]

            if f"{unit}_up" in upward_redispatch.columns:
                orderbook_df.loc[unit_orders, "accepted_volume"] += upward_redispatch[
                    f"{unit}_up"
                ].values

            if f"{unit}_down" in downward_redispatch.columns:
                orderbook_df.loc[unit_orders, "accepted_volume"] -= downward_redispatch[
                    f"{unit}_down"
                ].values

            if self.payment_mechanism == "pay_as_bid" and unit in storage_cols:
                # each move at its own price: accepted_price = cashflow / volume
                volume = orderbook_df.loc[unit_orders, "accepted_volume"].to_numpy()
                cashflow = storage_cashflow[unit].to_numpy()[hours]
                orderbook_df.loc[unit_orders, "accepted_price"] = np.divide(
                    cashflow, volume, out=np.zeros_like(volume), where=volume != 0
                )

            elif self.payment_mechanism == "pay_as_bid":
                # set accepted price as the price bid price from the orderbook
                orderbook_df.loc[unit_orders, "accepted_price"] = np.where(
                    orderbook_df.loc[unit_orders, "accepted_volume"] > 0,
                    orderbook_df.loc[unit_orders, "price"],
                    np.where(
                        orderbook_df.loc[unit_orders, "accepted_volume"] < 0,
                        orderbook_df.loc[unit_orders, "price"],
                        0,  # This sets accepted_price to 0 when redispatch_volume is exactly 0
                    ),
                )

            elif self.payment_mechanism == "pay_as_clear":
                # set accepted price as the nodal marginal price
                nodal_marginal_prices = -network.buses_t.marginal_price
                unit_node = orderbook_df.loc[unit_orders, "node"].values[0]

                orderbook_df.loc[unit_orders, "accepted_price"] = np.where(
                    orderbook_df.loc[unit_orders, "accepted_volume"] != 0,
                    nodal_marginal_prices[unit_node],
                    0,
                )
