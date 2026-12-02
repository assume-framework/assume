# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np
import pandas as pd

from assume.common.base import SupportsMinMaxCharge
from assume.common.exceptions import ValidationError
from assume.common.fast_pandas import FastSeries
from assume.common.forecaster import UnitForecaster
from assume.common.market_objects import MarketConfig, Orderbook
from assume.common.utils import convert_ramp_to_timestep

logger = logging.getLogger(__name__)

# EUR/MWh on every storage redispatch move, to pick the smallest moves on ties
TIE_BREAK_COST = 0.01
EPS = 1e-4


class Storage(SupportsMinMaxCharge):
    """
    A class for a storage unit.

    Args:
        id (str): The ID of the storage unit.
        technology (str): The technology of the storage unit.
        node (str): The node of the storage unit.
        max_power_charge (float): The maximum power input of the storage unit in MW (negative value).
        min_power_charge (float): The minimum power input of the storage unit in MW (negative value).
        max_power_discharge (float): The maximum power output of the storage unit in MW.
        min_power_discharge (float): The minimum power output of the storage unit in MW.
        capacity (float): The capacity of the storage unit in MWh.
        max_soc (float): The maximum state of charge of the storage unit as a fraction (typically 1).
        min_soc (float): The minimum state of charge of the storage unit as a fraction (typically 0).
        initial_soc (float): The state of charge at the beginning of the first time step as a fraction (between 0 and 1).
        efficiency_charge (float): The efficiency of the storage unit while charging.
        efficiency_discharge (float): The efficiency of the storage unit while discharging.
        additional_cost_charge (float, optional): Additional costs associated with power consumption, in EUR/MWh. Defaults to 0.
        additional_cost_discharge (float, optional): Additional costs associated with power generation, in EUR/MWh. Defaults to 0.
        ramp_up_charge (float): The ramp up rate of charging the storage unit in MW/min (negative value).
        ramp_down_charge (float): The ramp down rate of charging the storage unit in MW/min (negative value).
        ramp_up_discharge (float): The ramp up rate of discharging the storage unit in MW/min.
        ramp_down_discharge (float): The ramp down rate of discharging the storage unit in MW/min.
        simultaneous_charge_discharge_ramping (bool): Defines if ramping limits can be used on both sides simultaneously. Defaults to False.
        hot_start_cost (float): The hot start cost of the storage unit in €/MW.
        warm_start_cost (float): The warm start cost of the storage unit in €/MW.
        cold_start_cost (float): The cold start cost of the storage unit in €/MW.
        downtime_hot_start (float): Definition of downtime before hot start in h.
        downtime_warm_start (float): Definition of downtime before warm start in h.
        min_operating_time (float): The minimum operating time of the storage unit in hours.
        min_down_time (float): The minimum down time of the storage unit in hours.
        is_active (bool): Defines whether or not the unit bids itself or is portfolio optimized.
        bidding_startegy (str): In case the unit is active it has to be defined which bidding strategy should be used

    """

    def __init__(
        self,
        id: str,
        unit_operator: str,
        technology: str,
        bidding_strategies: dict,
        forecaster: UnitForecaster,
        max_power_charge: float,
        max_power_discharge: float,
        capacity: float,
        min_power_charge: float = 0.0,
        min_power_discharge: float = 0.0,
        min_soc: float = 0.0,
        max_soc: float = 1.0,
        initial_soc: float | None = 0.5,
        soc_tick: float = 0.01,
        efficiency_charge: float = 1,
        efficiency_discharge: float = 1,
        additional_cost_charge: float = 0.0,
        additional_cost_discharge: float = 0.0,
        ramp_up_charge: float | None = None,
        ramp_down_charge: float | None = None,
        ramp_up_discharge: float | None = None,
        ramp_down_discharge: float | None = None,
        simultaneous_charge_discharge_ramping: bool = False,
        hot_start_cost: float = 0,
        warm_start_cost: float = 0,
        cold_start_cost: float = 0,
        min_operating_time: float = 0,  # hours
        min_down_time: float = 0,  # hours
        downtime_hot_start: int = 8,  # hours
        downtime_warm_start: int = 48,  # hours
        location: tuple[float, float] = (0, 0),
        node: str = "node0",
        **kwargs,
    ):
        super().__init__(
            id=id,
            unit_operator=unit_operator,
            technology=technology,
            bidding_strategies=bidding_strategies,
            forecaster=forecaster,
            node=node,
            simultaneous_charge_discharge_ramping=simultaneous_charge_discharge_ramping,
            location=location,
            **kwargs,
        )
        if capacity < 0:
            raise ValidationError(
                message=f"{capacity=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="",
            )
        if not 0 <= min_soc <= 1:
            raise ValidationError(
                message=f"{min_soc=} must be between 0 and 1 for unit {self.id}",
                id=self.id,
                field="",
            )
        if not 0 <= max_soc <= 1:
            raise ValidationError(
                message=f"{max_soc=} must be between 0 and 1 for unit {self.id}",
                id=self.id,
                field="",
            )
        if max_soc < min_soc:
            raise ValidationError(
                message=f"{max_soc=} must be >= {min_soc=} for unit {self.id}",
                id=self.id,
                field="",
            )
        self.capacity = capacity
        self.max_soc = max_soc
        self.min_soc = min_soc
        if initial_soc is None:
            initial_soc = 0.5
        if not 0 <= initial_soc <= 1:
            raise ValidationError(
                f"{initial_soc=} must be between 0 and 1 for unit {self.id}",
                id=self.id,
                field="initial_soc",
            )
        self.initial_soc = initial_soc

        if max_power_charge > 0:
            raise ValidationError(
                message=f"{max_power_charge=} must be <= 0 for unit {self.id}",
                id=self.id,
                field="max_power_charge",
            )
        if min_power_charge > 0:
            raise ValidationError(
                message=f"{min_power_charge=} must be <= 0 for unit {self.id}",
                id=self.id,
                field="min_power_charge",
            )
        if max_power_charge > min_power_charge:
            raise ValidationError(
                f"{max_power_charge=} must be <= {min_power_charge=} for unit {self.id}",
                id=self.id,
                field="max_power_charge",
            )
        if max_power_discharge < 0:
            raise ValidationError(
                message=f"{max_power_discharge=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="max_power_discharge",
            )
        if min_power_discharge < 0:
            raise ValidationError(
                message=f"{min_power_discharge=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="min_power_discharge",
            )
        if max_power_discharge < min_power_discharge:
            raise ValueError(
                f"{max_power_discharge=} must be >= {min_power_discharge=} for unit {self.id}"
            )
        self.max_power_charge = max_power_charge
        self.min_power_charge = min_power_charge
        self.max_power_discharge = max_power_discharge
        self.min_power_discharge = min_power_discharge

        self.outputs["soc"] = FastSeries(value=self.initial_soc, index=self.index)
        self.outputs["cost_stored_energy"] = FastSeries(value=0.0, index=self.index)

        if soc_tick < 0:
            raise ValidationError(
                message=f"{soc_tick=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="soc_tick",
            )
        self.soc_tick = soc_tick

        if not 0 <= efficiency_charge <= 1:
            raise ValidationError(
                f"{efficiency_charge=} must be between 0 and 1 for unit {self.id}",
                id=self.id,
                field="efficiency_charge",
            )
        if not 0 <= efficiency_discharge <= 1:
            raise ValidationError(
                f"{efficiency_discharge=} must be between 0 and 1 for unit {self.id}",
                id=self.id,
                field="efficiency_discharge",
            )
        # The efficiency of the storage unit while charging.
        self.efficiency_charge = efficiency_charge
        self.efficiency_discharge = efficiency_discharge

        # The variable costs to charge/discharge the storage unit.
        self.additional_cost_charge = additional_cost_charge
        self.additional_cost_discharge = additional_cost_discharge

        # The ramp up/down rate of charging/discharging the storage unit.
        # if ramp_up_charge == 0, the ramp_up_charge is set to enable ramping between full charge and discharge power
        # else the ramp_up_charge is set to the negative value of the ramp_up_charge
        if ramp_up_charge is not None and ramp_up_charge > 0:
            raise ValidationError(
                message=f"{ramp_up_charge=} must be <= 0 for unit {self.id}",
                id=self.id,
                field="ramp_up_charge",
            )
        if ramp_down_charge is not None and ramp_down_charge > 0:
            raise ValidationError(
                message=f"{ramp_down_charge=} must be <= 0 for unit {self.id}",
                id=self.id,
                field="ramp_down_charge",
            )
        if ramp_up_discharge is not None and ramp_up_discharge < 0:
            raise ValidationError(
                message=f"{ramp_up_discharge=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="ramp_up_discharge",
            )
        if ramp_down_discharge is not None and ramp_down_discharge < 0:
            raise ValidationError(
                message=f"{ramp_down_discharge=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="ramp_down_discharge",
            )

        self.ramp_up_charge = convert_ramp_to_timestep(ramp_up_charge, self.index.freq)
        self.ramp_down_charge = convert_ramp_to_timestep(
            ramp_down_charge, self.index.freq
        )
        self.ramp_up_discharge = convert_ramp_to_timestep(
            ramp_up_discharge, self.index.freq
        )
        self.ramp_down_discharge = convert_ramp_to_timestep(
            ramp_down_discharge, self.index.freq
        )
        self.simultaneous_charge_discharge_ramping = (
            simultaneous_charge_discharge_ramping
        )

        # How long the storage unit has to be in operation before it can be shut down.
        if min_operating_time < 0:
            raise ValidationError(
                message=f"{min_operating_time=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="min_operating_time",
            )
        self.min_operating_time = min_operating_time
        # How long the storage unit has to be shut down before it can be started.
        if min_down_time < 0:
            raise ValidationError(
                message=f"{min_down_time=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="min_down_time",
            )
        self.min_down_time = min_down_time
        # The downtime before hot start of the storage unit.
        if downtime_hot_start < 0:
            raise ValidationError(
                message=f"{downtime_hot_start=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="downtime_hot_start",
            )
        self.downtime_hot_start = downtime_hot_start
        # The downtime before warm start of the storage unit.
        if downtime_warm_start < 0:
            raise ValidationError(
                message=f"{downtime_warm_start=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="downtime_warm_start",
            )
        self.downtime_warm_start = downtime_warm_start

        self.hot_start_cost = hot_start_cost * max_power_discharge
        self.warm_start_cost = warm_start_cost * max_power_discharge
        self.cold_start_cost = cold_start_cost * max_power_discharge

        if self.hot_start_cost or self.warm_start_cost or self.cold_start_cost:
            logger.warning(
                f"Unit {self.id} has starting costs defined, but storages do not "
                "track operation time yet, so starting costs are currently always "
                "neglected (get_starting_costs always returns 0)."
            )

    def execute_current_dispatch(self, start: datetime, end: datetime) -> np.ndarray:
        """
        Executes the current dispatch of the unit based on the provided timestamps.

        The committed plan in ``outputs["energy"]`` is clipped to what the unit
        can run at, and the SOC is derived from the result.

        Args:
            start (datetime.datetime): The start time of the dispatch.
            end (datetime.datetime): The end time of the dispatch.

        Returns:
            np.ndarray: The volume of the unit within the given time range.
        """
        last = self.index[-1]
        start = self.index.align_up(max(start, self.index[0]))
        if start > last:
            # nothing left to execute, the returned range is empty
            return self.outputs["energy"].loc[start:end]

        # the SOC has to be valid at `start`, everything after it is replaced
        self.ensure_soc(start)
        self._soc_valid_until = start

        last_executed = None
        for t in self.index[start:end]:
            last_executed = t
            soc = self.outputs["soc"].at[t]
            current_power = self.calculate_feasible_power(
                self.outputs["energy"].at[t], soc
            )
            self.outputs["energy"].at[t] = current_power
            if t != last:
                self.outputs["soc"].at[t + self.index.freq] = (
                    soc + self.calculate_delta_soc(current_power)
                )

        if last_executed is not None:
            self._soc_valid_until = min(last_executed + self.index.freq, last)

        return self.outputs["energy"].loc[start:end]

    @lru_cache(maxsize=256)
    def calculate_marginal_cost(
        self,
        start: datetime,
        power: float,
    ) -> float:
        """
        Calculates the marginal cost of the unit based on the provided start time and power output and returns it.
        Returns the marginal cost of the unit.

        Args:
            start (datetime.datetime): The start time of the dispatch.
            power (float): The power output of the unit.

        Returns:
            float: The marginal cost of the unit.
        """

        if power > 0:
            additional_cost = self.additional_cost_discharge
        else:
            additional_cost = self.additional_cost_charge

        marginal_cost = additional_cost

        return marginal_cost

    def set_dispatch_plan(
        self, marketconfig: MarketConfig, orderbook: Orderbook
    ) -> None:
        """
        Adds the accepted volumes (see ``SupportsMinMaxCharge.set_dispatch_plan``)
        and, for redispatch, records them in ``outputs["redispatch_energy"]``.

        ``outputs["energy"]`` keeps the committed plan; it is only corrected to what
        the storage can run at delivery (:meth:`execute_current_dispatch`). The one
        exception are time steps with an accepted redispatch volume: the clearing
        moved the storage around the baseline of its bid (``volume``, what it can
        run of the plan), so the plan there becomes baseline + redispatch, which is
        what the clearing solved for. Otherwise a plan the storage cannot run would
        be clipped again at delivery and the redispatch would not be delivered.

        These time steps are locked (:meth:`is_redispatch_called`): strategies for
        markets that clear after redispatch (e.g. intraday) must not bid for them,
        so no later market relies on the committed plan there.

        Args:
            marketconfig (MarketConfig): The market configuration.
            orderbook (Orderbook): The orderbook.
        """
        super().set_dispatch_plan(marketconfig, orderbook)

        if (
            marketconfig.product_type == "energy"
            and getattr(marketconfig, "market_mechanism", None) == "redispatch"
        ):
            for order in orderbook:
                span = slice(order["start_time"], order["end_time"] - self.index.freq)
                accepted = order["accepted_volume"]
                self.outputs["redispatch_energy"].loc[span] += accepted
                if accepted and "volume" in order:
                    # deliver what the clearing solved for: bid baseline + redispatch
                    self.outputs["energy"].loc[span] = order["volume"] + accepted

    def is_redispatch_called(self, start: datetime) -> bool:
        """
        Whether the storage was called for redispatch (accepted volume != 0) in the
        time step starting at ``start``. Those time steps are locked for markets
        that clear after redispatch.

        Args:
            start (datetime.datetime): Start of the time step.

        Returns:
            bool: True if the time step is locked.
        """
        return self.outputs["redispatch_energy"].at[start] != 0

    def calculate_redispatch_power_limits(self, start: datetime) -> tuple[float, float]:
        """
        Calculates the absolute power range (MW) the storage can offer to redispatch
        in the time step starting at ``start``.

        Only the nameplate power and the capacity reserved on other markets (CRM)
        limit it: reserved positive capacity reduces the discharge range, reserved
        negative capacity the charge range. The reserved capacities are taken as
        amounts (``abs``), since strategies record negative capacity with either
        sign. The state of charge is NOT applied
        here: the redispatch clearing models the storage as a PyPSA ``StorageUnit``
        with its own state of charge (see :meth:`redispatch_storage_callback`).

        Args:
            start (datetime.datetime): Start of the time step.

        Returns:
            tuple[float, float]: Lowest (charging, <= 0) and highest (discharging,
            >= 0) absolute power in MW.
        """
        capacity_pos = abs(self.outputs["capacity_pos"].at[start])
        capacity_neg = abs(self.outputs["capacity_neg"].at[start])
        max_power = self.max_power_discharge - capacity_pos
        min_power = self.max_power_charge + capacity_neg
        return min(min_power, 0.0), max(max_power, 0.0)

    @staticmethod
    def redispatch_storage_callback(
        storage_ids,
        min_energy: dict,
        prices: dict,
        scheduled_dispatch: pd.DataFrame,
        scheduled_store: pd.DataFrame,
    ):
        """
        Builds the ``extra_functionality`` hook that PyPSA calls in the redispatch
        clearing after building the model and before solving it.

        Redispatch models every storage as a PyPSA ``StorageUnit``: ``p_dispatch``
        and ``p_store`` are free around the schedule and the state of charge follows
        them with the exact efficiencies; PyPSA limits it to ``max_soc`` via
        ``max_hours``. This hook adds the lower SOC limit (``min_soc``) and the
        redispatch costs.

        Costs. The change from the schedule is split into discharge more / less and
        charge more / less. With ``P`` the ``reference_price`` (EOM price):

        - upward moves cost their price, at least ``P``: discharge more
          ``max(price_discharge, P)``, charge less ``max(price_charge, P)``,
        - downward moves save their price, at most ``P``: discharge less
          ``min(price_discharge_less, P)``, charge more ``min(price_charge, P)``.

        Like the marginal costs of power plants in a merit-order dispatch, an
        upward move then never costs less than a downward move saves, so the
        optimiser cannot earn money by moving storage and plants against each other
        beyond what the congestion needs. Every move also costs
        ``TIE_BREAK_COST`` (EUR/MWh, twice for "more" moves): no energy is shifted
        between hours when that costs exactly as much as it saves, and an
        existing flow is reduced before the opposite one is added. The settlement uses the prices
        without floor, cap and tie-break cost.

        Args:
            storage_ids (pandas.Index): Storage units in the redispatch network.
            min_energy (dict): Lowest state of charge per storage (MWh).
            prices (dict[str, pandas.DataFrame]): ``price_discharge``,
                ``price_discharge_less``, ``price_charge`` and ``reference_price``
                (EUR/MWh), one row per snapshot and one column per storage.
            scheduled_dispatch (pandas.DataFrame): Scheduled discharge (MW, >= 0).
            scheduled_store (pandas.DataFrame): Scheduled charge (MW, >= 0).

        Returns:
            Callable or None: The hook, or None if there is no storage.
        """
        storage_ids = pd.Index(storage_ids)
        if len(storage_ids) == 0:
            return None

        def add_storage_terms(n, snapshots):
            m = n.model
            p_store = m["StorageUnit-p_store"]
            p_dispatch = m["StorageUnit-p_dispatch"]
            soc = m["StorageUnit-state_of_charge"]
            # component dimension: "StorageUnit" in older, "name" in newer PyPSA
            (dim,) = (d for d in p_store.dims if d != "snapshot")
            index = pd.Index(snapshots, name="snapshot")
            columns = pd.Index(storage_ids, name=dim)
            weights = n.snapshot_weightings.objective.loc[snapshots].to_numpy()

            def frame(values):
                return pd.DataFrame(
                    np.asarray(values, dtype=float), index=index, columns=columns
                )

            def weighted(name):
                return (
                    prices[name][storage_ids].to_numpy(dtype=float) * weights[:, None]
                )

            for u in storage_ids:
                m.add_constraints(
                    soc.sel({dim: u}, drop=True) >= float(min_energy[u]),
                    name=f"{u}-redispatch-soc-min",
                )

            # change from the schedule = more - less, per direction
            dispatch = p_dispatch.sel({dim: storage_ids})
            store = p_store.sel({dim: storage_ids})
            moves = {}
            for name, flow, schedule in [
                ("discharge", dispatch, scheduled_dispatch),
                ("charge", store, scheduled_store),
            ]:
                scheduled = frame(schedule[storage_ids])
                moves[f"{name}_more"] = m.add_variables(
                    lower=0, coords=flow.coords, name=f"StorageUnit-{name}_more"
                )
                # at most down to zero, keeps more + less bounded at equal prices
                moves[f"{name}_less"] = m.add_variables(
                    lower=0, upper=scheduled, name=f"StorageUnit-{name}_less"
                )
                m.add_constraints(
                    flow - moves[f"{name}_more"] + moves[f"{name}_less"] == scheduled,
                    name=f"StorageUnit-{name}-change",
                )

            # upward moves cost at least P, downward moves save at most P. Every
            # move also costs a tiny amount, so that ties pick the smallest moves,
            # and "less" before "more" (no charging and discharging at once)
            reference = weighted("reference_price")
            up = np.maximum(weighted("price_discharge"), reference)
            charge_up = np.maximum(weighted("price_charge"), reference)
            down = np.minimum(weighted("price_discharge_less"), reference)
            charge_down = np.minimum(weighted("price_charge"), reference)
            tie = TIE_BREAK_COST * weights[:, None]
            cost = (
                (moves["discharge_more"] * frame(up + 2 * tie)).sum()
                + (moves["charge_less"] * frame(charge_up + tie)).sum()
                - (moves["discharge_less"] * frame(down - tie)).sum()
                - (moves["charge_more"] * frame(charge_down - 2 * tie)).sum()
            )
            m.add_objective(m.objective.expression + cost, overwrite=True)

        return add_storage_terms

    def calculate_soc_max_discharge(self, soc) -> float:
        """
        Calculates the maximum discharge power depending on the current state of charge.

        Args:
            soc (float): The current state of charge (between 0 and 1).

        Returns:
            float: The maximum discharge power in MW.
        """
        duration = self.index.freq / timedelta(hours=1)
        power = max(
            0,
            (
                (soc - self.min_soc)
                * self.capacity
                * self.efficiency_discharge
                / duration
            ),
        )
        return power

    def calculate_soc_max_charge(
        self,
        soc,
    ) -> float:
        """
        Calculates the maximum charge power depending on the current state of charge.

        Args:
            soc (float): The current state of charge (between 0 and 1).

        Returns:
            float: The maximum charge power in MW.
        """
        duration = self.index.freq / timedelta(hours=1)
        power = min(
            0,
            ((soc - self.max_soc) * self.capacity / self.efficiency_charge / duration),
        )
        return power

    def calculate_min_max_charge(
        self, start: datetime, end: datetime, soc: float = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculates the min and max charging power for the given time period.
        This is relative to the already sold output on other markets for the same period.
        It also adheres to reserved positive and negative capacities reserved for other markets.

        Args:
            start (datetime.datetime): The start of the current dispatch.
            end (datetime.datetime): The end of the current dispatch.
            soc (float): The current state-of-charge (between 0 and 1). Defaults to None, then using soc at given start time.

        Returns:
            tuple[np.ndarray, np.ndarray]: The minimum and maximum charge power levels of the storage unit in MW.
        """
        # end includes the end of the last product, to get the last products' start time we deduct the frequency once
        end_excl = end - self.index.freq

        # consider already made commitments on other markets and reserved capacities
        current_power = self.outputs["energy"].loc[start:end_excl]
        capacity_pos = self.outputs["capacity_pos"].loc[start:end_excl]
        capacity_neg = self.outputs["capacity_neg"].loc[start:end_excl]

        min_power_charge = self.min_power_charge - (current_power + capacity_pos)
        min_power_charge = min_power_charge.clip(max=0)

        max_power_charge = self.max_power_charge - (current_power + capacity_neg)

        # restrict charging according to max_soc, which also covers the current power and reserved capacity
        if soc is None:
            # soc at beginning of the hour without commitment of current power or capacity
            soc = self.get_soc(start)
        max_soc_charge = self.calculate_soc_max_charge(soc)
        max_power_charge = max_power_charge.clip(
            min=np.minimum(max_soc_charge - (current_power + capacity_neg), 0)
        )

        # check feasibility of min and max power charge, needs to be last to ensure soc clipping does not violate this
        max_power_charge = np.where(
            max_power_charge <= min_power_charge, max_power_charge, 0
        )
        min_power_charge = np.where(
            min_power_charge >= max_power_charge, min_power_charge, 0
        )

        return min_power_charge, max_power_charge

    def calculate_min_max_discharge(
        self, start: datetime, end: datetime, soc: float = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculates the min and max discharging power for the given time period.
        This is relative to the already sold output on other markets for the same period.
        It also adheres to reserved positive and negative capacities.

        Args:
            start (datetime.datetime): The start of the current dispatch.
            end (datetime.datetime): The end of the current dispatch.
            soc (float): The current state-of-charge (between 0 and 1). Defaults to None, then using soc at given start time.

        Returns:
            tuple[np.ndarray, np.ndarray]: The minimum and maximum discharge power levels of the storage unit in MW.
        """
        # end includes the end of the last product, to get the last products' start time we deduct the frequency once
        end_excl = end - self.index.freq

        current_power = self.outputs["energy"].loc[start:end_excl]
        capacity_pos = self.outputs["capacity_pos"].loc[start:end_excl]
        capacity_neg = self.outputs["capacity_neg"].loc[start:end_excl]

        min_power_discharge = self.min_power_discharge - (current_power + capacity_neg)
        min_power_discharge = min_power_discharge.clip(min=0)

        max_power_discharge = self.max_power_discharge - (current_power + capacity_pos)

        # restrict according to min_soc, which also covers the current power and reserved capacity
        if soc is None:
            soc = self.get_soc(start)
        max_soc_discharge = self.calculate_soc_max_discharge(soc)
        max_power_discharge = max_power_discharge.clip(
            max=np.maximum(max_soc_discharge - (current_power + capacity_pos), 0)
        )

        # check feasibility of min and max power discharge, needs to be last to ensure soc clipping does not violate this
        max_power_discharge = np.where(
            max_power_discharge >= min_power_discharge, max_power_discharge, 0
        )

        min_power_discharge = np.where(
            min_power_discharge <= max_power_discharge, min_power_discharge, 0
        )

        return min_power_discharge, max_power_discharge

    def calculate_ramp_discharge(
        self,
        soc: float,
        previous_power: float,
        requested_power_discharge: float,
        current_power: float = 0,
        min_power_discharge: float = 0,
    ) -> float:
        """
        Adjusts the discharging power to the ramping constraints.

        Args:
            soc (float): The current state of charge (between 0 and 1).
            previous_power (float): The previous power output of the unit.
            requested_power_discharge (float): The requested discharging power of the unit (positive or zero).
            current_power (float, optional): The current power output of the unit. Defaults to 0.
            min_power_discharge (float, optional): The minimum discharging power output of the unit. Defaults to 0.

        Returns:
            float: The discharging power adjusted to the ramping constraints.
        """
        power_discharge = super().calculate_ramp_discharge(
            previous_power,
            requested_power_discharge,
            current_power,
        )
        # restrict according to min_SOC

        max_soc_discharge = self.calculate_soc_max_discharge(soc)
        power_discharge = min(power_discharge, max_soc_discharge - current_power)
        if power_discharge < min_power_discharge:
            power_discharge = 0

        return power_discharge

    def calculate_ramp_charge(
        self,
        soc: float,
        previous_power: float,
        requested_power_charge: float,
        current_power: float = 0,
        min_power_charge: float = 0,
    ) -> float:
        """
        Adjusts the charging power to the ramping constraints.

        Args:
            soc (float): The current state of charge (between 0 and 1).
            previous_power (float): The previous power output of the unit.
            requested_power_charge (float): The requested charging power of the unit (negative or zero).
            current_power (float, optional): The current power output of the unit. Defaults to 0.
            min_power_charge (float, optional): The minimum charging power output of the unit. Defaults to 0.

        Returns:
            float: The charging power adjusted to the ramping constraints.
        """
        power_charge = super().calculate_ramp_charge(
            previous_power,
            requested_power_charge,
            current_power,
        )

        # restrict charging according to max_SOC
        max_soc_charge = self.calculate_soc_max_charge(soc)

        power_charge = max(power_charge, max_soc_charge - current_power)
        if power_charge > min_power_charge:
            power_charge = 0

        return power_charge

    def get_starting_costs(self, op_time):
        """
        Should calculate the starting costs of the storage depending on how long it
        was shut down. Storages do not track operation time yet (see the warning in
        ``__init__``), so ``op_time`` is never negative here and this always
        returns 0.

        Args:
            op_time (float): The time the unit was shut down in hours.

        Returns:
            float: The starting costs of the unit, currently always 0.
        """
        if op_time > 0:
            # unit is running
            return 0

        if -op_time < self.downtime_hot_start:
            return self.hot_start_cost
        elif -op_time < self.downtime_warm_start:
            return self.warm_start_cost
        else:
            return self.cold_start_cost

    def as_dict(self) -> dict:
        """
        Return the storage unit's attributes as a dictionary, including specific attributes.

        Returns:
            dict: The storage unit's attributes as a dictionary.
        """
        unit_dict = super().as_dict()
        unit_dict.update(
            {
                "capacity": self.capacity,
                "max_soc": self.max_soc,
                "min_soc": self.min_soc,
                "max_power_charge": self.max_power_charge,
                "max_power_discharge": self.max_power_discharge,
                "min_power_charge": self.min_power_charge,
                "min_power_discharge": self.min_power_discharge,
                "efficiency_charge": self.efficiency_charge,
                "efficiency_discharge": self.efficiency_discharge,
                "unit_type": "storage",
            }
        )

        return unit_dict
