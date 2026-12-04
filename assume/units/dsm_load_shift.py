# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import copy
import logging
from collections.abc import Callable
from datetime import datetime

import pandas as pd
import pyomo.environ as pyo
from pyomo.opt import (
    SolverFactory,
    SolverStatus,
    TerminationCondition,
)

from assume.common.fast_pandas import FastIndex, FastSeries
from assume.common.utils import get_supported_solver_pyomo
from assume.units.dst_components import demand_side_technologies

logger = logging.getLogger(__name__)


class DSMFlex:
    # Mapping of flexibility measures to their respective functions
    flexibility_map: dict[str, Callable[[pyo.ConcreteModel], None]] = {
        "electricity_price_signal": lambda self, model: self.electricity_price_signal(
            model
        ),
        "cost_based_load_shift": lambda self, model: self.cost_based_flexibility(model),
        "congestion_management_flexibility": lambda self, model: (
            self.grid_congestion_management(model)
        ),
        "symmetric_flexible_block": lambda self, model: self.symmetric_flexible_block(
            model
        ),
        "peak_load_shifting": lambda self, model: self.peak_load_shifting_flexibility(
            model
        ),
        "renewable_utilisation": lambda self, model: self.renewable_utilisation(
            model,
        ),
    }
    big_M = 10000000

    # Rolling-horizon extensibility hooks (override in subclasses)
    # Set _demand_attr_suffix to the instance attribute that holds total demand
    # (e.g. "steel_demand" → self.steel_demand).  None means no demand tracking.
    _demand_attr_suffix: str | None = None
    # Per-block extraction schema used by _extract_component_operations.
    # Format: {block_name: (pwr_attr, out_attr, pwr_col_name, out_col_name)}
    _component_schema: dict = {}
    # Additional time-series attributes (full-horizon length) that must be
    # saved and sliced to the window during _solve_rolling_horizon_next_window.
    _extra_price_attrs: list = []

    def _values_for_model(self, series):
        """Return values aligned to the current model index for Pyomo params.

        During rolling-horizon window solves the unit index is shortened while
        forecaster series keep the full horizon length; slice those here instead
        of mutating the forecaster.
        """
        if isinstance(series, FastSeries):
            data = series.data
        else:
            data = series

        full_len = self._rh_full_horizon_len
        window_start = self._rh_window_start
        if (
            full_len is not None
            and window_start is not None
            and len(data) == full_len
            and len(data) != len(self.index)
        ):
            return data[window_start : window_start + len(self.index)]
        return data

    def __init__(self, components, **kwargs):
        # Extract rolling-horizon optimisation config before passing **kwargs up the MRO.
        dsm_opt = kwargs.pop("dsm_optimisation_config", None)
        if not isinstance(dsm_opt, dict):
            dsm_opt = {}

        super().__init__(**kwargs)

        self.components = components
        self.solver = SolverFactory(get_supported_solver_pyomo())

        # Rolling-horizon settings (populated from config; default is full horizon)
        self.horizon_mode = dsm_opt.get("horizon_mode", "full_horizon")
        self._rh_look_ahead = dsm_opt.get("look_ahead_horizon")  # e.g. "72h"
        self._rh_commit = dsm_opt.get("commit_horizon")  # e.g. "24h"
        self._rh_step = dsm_opt.get("rolling_step")  # e.g. "24h"

        # Rolling-horizon state tracking (for per-market-round re-optimization)
        self._rh_optimized_until_step = (
            0  # How far we've optimized (in full horizon steps)
        )
        self._rh_window_remaining_demand = (
            None  # Remaining demand in current rolling-horizon window
        )
        # Carried initial states (SoC / operational_status) between windows. Seeded
        # once from the original config on the first window, then advanced in place by
        # _update_init_states so each window starts from the previous window's end state.
        self._rh_init_states = None
        # Set during _solve_rolling_horizon_next_window while slicing forecaster series.
        self._rh_window_start = None
        self._rh_full_horizon_len = None

        if self.horizon_mode == "rolling_horizon":
            if not all([self._rh_look_ahead, self._rh_commit, self._rh_step]):
                raise ValueError(
                    "Rolling horizon mode requires look_ahead_horizon, "
                    "commit_horizon, and rolling_step to be specified."
                )

    def _component_power_expr(self, m, t):
        """Electric load of all component blocks at step *t*.

        Used by the flexibility measures as the technology-agnostic counterpart of
        ``total_power_input``: every block that draws power contributes its ``power_in``.
        Units whose load also contains generation or bidirectional terms (e.g. PV or
        batteries in a building) handle that in their own branch of the measure.
        """
        return pyo.quicksum(
            m.dsm_blocks[block].power_in[t]
            for block in m.dsm_blocks
            if hasattr(m.dsm_blocks[block], "power_in")
        )

    def initialize_components(self):
        """
        Initializes the DSM components by creating and adding blocks to the model.

        Supports component names with suffixes, e.g.
        - electric_vehicle_1
        - charging_station_2
        by resolving the base technology from the prefix.
        """
        components = self.components.copy()
        self.model.dsm_blocks = pyo.Block(list(components.keys()))

        for technology, component_data in components.items():
            base_technology = next(
                (
                    tech
                    for tech in demand_side_technologies
                    if technology.startswith(tech)
                ),
                None,
            )

            if base_technology is None:
                raise ValueError(f"Unknown DSM component technology: {technology}")

            component_class = demand_side_technologies[base_technology]

            component_instance = component_class(
                time_steps=self.model.time_steps,
                simulation_timestep=self.index.freq,
                **component_data,
            )

            # store instantiated component back
            self.components[technology] = component_instance

            # EVs may need external trip distance or trip energy consumption input
            if technology.startswith("electric_vehicle"):
                external_trip_distance = getattr(
                    self.model, f"{technology}_trip_distance", None
                )
                external_trip_energy_consumption = getattr(
                    self.model, f"{technology}_trip_energy_consumption", None
                )
                component_instance.add_to_model(
                    self.model,
                    self.model.dsm_blocks[technology],
                    external_trip_distance=external_trip_distance,
                    external_trip_energy_consumption=external_trip_energy_consumption,
                )
            else:
                component_instance.add_to_model(
                    self.model,
                    self.model.dsm_blocks[technology],
                )

    def setup_model(self, presolve=True):
        # Initialize the Pyomo model
        # along with optimal and flexibility constraints
        # and the objective functions

        self.optimisation_counter = 0

        # Snapshot the component *dicts* (including any time-series injected by the
        # subclass __init__, e.g. pv_profile) before initialize_components() replaces
        # them with Pyomo component instances.  This snapshot is used by the rolling-
        # horizon solver to rebuild a fresh model for each look-ahead window.
        self._orig_components_dict = copy.deepcopy(self.components)

        # Re-seed carried rolling-horizon state on (re)setup so a fresh simulation
        # starts from the true configured initial conditions.
        self._rh_init_states = None

        self.model = pyo.ConcreteModel()
        self.define_sets()
        self.define_parameters()
        self.define_variables()

        self.initialize_components()
        self.initialize_process_sequence()

        self.define_constraints()
        self.define_objective_opt()

        # Solve the model to determine the optimal operation without flexibility
        # and store the results to be used in the flexibility mode later
        if presolve:
            self.determine_optimal_operation_without_flex(switch_flex_off=False)

        # Modify the model to include the flexibility measure constraints
        # as well as add a new objective function to the model
        # to maximize the flexibility measure
        if self.flexibility_measure in DSMFlex.flexibility_map:
            DSMFlex.flexibility_map[self.flexibility_measure](self, self.model)
        else:
            raise ValueError(f"Unknown flexibility measure: {self.flexibility_measure}")

    def define_sets(self) -> None:
        """
        Defines the sets for the Pyomo model.
        """
        self.model.time_steps = pyo.Set(
            initialize=[idx for idx, _ in enumerate(self.index)]
        )

    def define_objective_opt(self):
        """
        Defines the objective for the optimization model.

        Args:
            model (pyomo.ConcreteModel): The Pyomo model.
        """
        if self.objective == "min_variable_cost":

            @self.model.Objective(sense=pyo.minimize)
            def obj_rule_opt(m):
                """
                Minimizes the total variable cost over all time steps.
                """
                total_variable_cost = pyo.quicksum(
                    self.model.variable_cost[t] for t in self.model.time_steps
                )

                return total_variable_cost

        else:
            raise ValueError(f"Unknown objective: {self.objective}")

    def electricity_price_signal(self, model):
        """
        Determine the optimal operation using a new electricity price signal.
        Allows power flexibility within cost tolerance limits.
        """
        # Replace electricity price parameter
        if hasattr(model, "electricity_price"):
            model.del_component(model.electricity_price)

        model.add_component(
            "electricity_price",
            pyo.Param(
                model.time_steps,
                initialize={
                    t: value
                    for t, value in enumerate(self.forecaster.electricity_price_flex)
                },
            ),
        )

        # Add cost tolerance parameter
        model.cost_tolerance = pyo.Param(initialize=self.cost_tolerance)
        model.total_cost = pyo.Param(initialize=0.0, mutable=True)

        # Delete old cost constraints that may conflict
        if hasattr(model, "variable_cost_constraint"):
            model.del_component(model.variable_cost_constraint)
        if hasattr(model, "cost_per_time_step"):
            model.del_component(model.cost_per_time_step)

        # Define new variable cost constraint based on electricity price
        @model.Constraint(model.time_steps)
        def variable_cost_constraint(m, t):
            return m.variable_cost[t] == m.total_power_input[t] * m.electricity_price[t]

        # Add cost tolerance constraint
        @model.Constraint()
        def total_cost_upper_limit(m):
            return pyo.quicksum(
                m.variable_cost[t] for t in m.time_steps
            ) <= m.total_cost * (1 + (m.cost_tolerance / 100))

        @model.Objective(sense=pyo.minimize)
        def obj_rule_flex(m):
            total_variable_cost = pyo.quicksum(m.variable_cost[t] for t in m.time_steps)
            return total_variable_cost

    def cost_based_flexibility(self, model):
        """
        Modify the optimization model to include constraints for flexibility within cost tolerance.
        """

        model.cost_tolerance = pyo.Param(initialize=(self.cost_tolerance))
        model.total_cost = pyo.Param(initialize=0.0, mutable=True)

        # Variables
        model.load_shift_pos = pyo.Var(model.time_steps, within=pyo.NonNegativeIntegers)
        model.load_shift_neg = pyo.Var(model.time_steps, within=pyo.NonNegativeIntegers)
        model.shift_indicator = pyo.Var(model.time_steps, within=pyo.Binary)

        @model.Constraint()
        def total_cost_upper_limit(m):
            return pyo.quicksum(
                m.variable_cost[t] for t in m.time_steps
            ) <= m.total_cost * (1 + (m.cost_tolerance / 100))

        @model.Constraint(model.time_steps)
        def flex_constraint_upper(m, t):
            return m.load_shift_pos[t] <= (1 - m.shift_indicator[t]) * self.big_M

        @model.Constraint(model.time_steps)
        def flex_constraint_lower(m, t):
            return m.load_shift_neg[t] <= m.shift_indicator[t] * self.big_M

        @model.Constraint(model.time_steps)
        def total_power_input_constraint_with_flex(m, t):
            # Apply constraints based on the technology type
            if self.technology == "hydrogen_plant":
                # Hydrogen plant constraint
                return (
                    m.total_power_input[t] + m.load_shift_pos[t] - m.load_shift_neg[t]
                    == self.model.dsm_blocks["electrolyser"].power_in[t]
                )
            elif self.technology == "steel_plant":
                # Steel plant constraint with conditional electrolyser inclusion
                if self.has_electrolyser:
                    return (
                        m.total_power_input[t]
                        + m.load_shift_pos[t]
                        - m.load_shift_neg[t]
                        == self.model.dsm_blocks["electrolyser"].power_in[t]
                        + self.model.dsm_blocks["eaf"].power_in[t]
                        + self.model.dsm_blocks["dri_plant"].power_in[t]
                    )
                else:
                    return (
                        m.total_power_input[t]
                        + m.load_shift_pos[t]
                        - m.load_shift_neg[t]
                        == self.model.dsm_blocks["eaf"].power_in[t]
                        + self.model.dsm_blocks["dri_plant"].power_in[t]
                    )

            elif self.technology == "building":
                total_power_input = m.inflex_demand[t]

                # heat pumps
                if hasattr(self, "heat_pumps"):
                    for hp in self.heat_pumps:
                        total_power_input += m.dsm_blocks[hp].power_in[t]

                # boilers
                if hasattr(self, "boilers"):
                    for boiler in self.boilers:
                        total_power_input += m.dsm_blocks[boiler].power_in[t]

                # EV topology
                if getattr(self, "has_ev", False) and getattr(
                    self, "has_charging_station", False
                ):
                    # charging stations connect to grid/building
                    for cs in self.charging_stations:
                        total_power_input += m.dsm_blocks[cs].charge[t]
                        total_power_input -= m.dsm_blocks[cs].discharge[t]

                elif getattr(self, "has_ev", False):
                    # no charging station: EVs directly connect to grid
                    for ev in self.evs:
                        total_power_input += m.dsm_blocks[ev].charge[t]
                        total_power_input -= m.dsm_blocks[ev].discharge[t]

                # stationary batteries
                if hasattr(self, "battery_storages"):
                    for bat in self.battery_storages:
                        total_power_input += m.dsm_blocks[bat].charge[t]
                        total_power_input -= m.dsm_blocks[bat].discharge[t]

                # PV
                if hasattr(self, "pv_plants"):
                    for pv in self.pv_plants:
                        total_power_input -= m.dsm_blocks[pv].power[t]

                return (
                    m.total_power_input[t] + m.load_shift_pos[t] - m.load_shift_neg[t]
                    == total_power_input
                )

            elif self.technology == "steam_generator_plant":
                total_power = 0
                if self.has_heatpump:
                    total_power += self.model.dsm_blocks["heat_pump"].power_in[t]
                if self.has_boiler:
                    boiler = self.components["boiler"]
                    if boiler.fuel_type == "electricity":
                        total_power += self.model.dsm_blocks["boiler"].power_in[t]
                return (
                    m.total_power_input[t] + m.load_shift_pos[t] - m.load_shift_neg[t]
                    == total_power
                )

            else:
                # Any other DSM unit: the plant load is the sum of its component loads
                return m.total_power_input[t] + m.load_shift_pos[t] - m.load_shift_neg[
                    t
                ] == self._component_power_expr(m, t)

        @self.model.Objective(sense=pyo.maximize)
        def obj_rule_flex(m):
            """
            Maximizes the load shift over all time steps.
            """

            maximise_load_shift = pyo.quicksum(
                m.load_shift_pos[t] for t in m.time_steps
            )

            return maximise_load_shift

    def symmetric_flexible_block(self, model):
        """
        Cost-based CRM flexibility (rolling 4-hour blocks) for steam_generator_plant.
        Optimizes a feasible operational profile (sum of tech variables), calculates
        up/down 4-hour CRM blocks, and enforces a total cost limit.
        Also stores static plant-wide max and min capacity as attributes for later use.
        """
        block_length = 4
        min_bid_MW = 1
        time_steps = list(sorted(model.time_steps))
        T = len(time_steps)
        possible_starts = [time_steps[i] for i in range(T - block_length + 1)]

        # ---- STATIC PLANT-WIDE MAX/MIN CAPACITY ----
        max_plant_capacity = 0
        min_plant_capacity = 0
        if self.has_heatpump:
            max_plant_capacity += model.dsm_blocks["heat_pump"].max_power
            min_plant_capacity += model.dsm_blocks["heat_pump"].min_power
        if self.has_boiler:
            boiler = self.components["boiler"]
            if boiler.fuel_type == "electricity":
                max_plant_capacity += model.dsm_blocks["boiler"].max_power
                min_plant_capacity += model.dsm_blocks["boiler"].min_power

        # Save as attributes on the unit for use in bidding strategy, etc.
        self.max_plant_capacity = max_plant_capacity
        self.min_plant_capacity = min_plant_capacity

        # ---- FLEXIBILITY BLOCK VARIABLES ----
        model.block_up = pyo.Var(possible_starts, within=pyo.NonNegativeReals)
        model.block_down = pyo.Var(possible_starts, within=pyo.NonNegativeReals)
        model.block_is_bid_up = pyo.Var(possible_starts, within=pyo.Binary)
        model.block_is_bid_down = pyo.Var(possible_starts, within=pyo.Binary)

        # ConstraintLists to hold per-block constraints
        model.block_up_window = pyo.ConstraintList()
        model.block_down_window = pyo.ConstraintList()

        for t in possible_starts:
            for offset in range(block_length):
                tau = time_steps[time_steps.index(t) + offset]
                total_power = 0
                if self.has_heatpump:
                    total_power += model.dsm_blocks["heat_pump"].power_in[tau]
                if self.has_boiler:
                    boiler = self.components["boiler"]
                    if boiler.fuel_type == "electricity":
                        total_power += model.dsm_blocks["boiler"].power_in[tau]
                # Use the stored plant-wide capacities here if you want,
                # or (if you allow for time-varying max/min in the future) keep the local max/min per tau

                # Block up/down window constraints (use static min/max plant capacity here)
                model.block_up_window.add(
                    model.block_up[t] <= self.max_plant_capacity - total_power
                )
                model.block_down_window.add(
                    model.block_down[t] <= total_power - self.min_plant_capacity
                )

        @model.Constraint(possible_starts)
        def block_bid_logic_up(m, t):
            return m.block_up[t] >= min_bid_MW * m.block_is_bid_up[t]

        @model.Constraint(possible_starts)
        def block_bid_logic_down(m, t):
            return m.block_down[t] >= min_bid_MW * m.block_is_bid_down[t]

        @model.Constraint(possible_starts)
        def symmetric_block(m, t):
            return m.block_is_bid_up[t] + m.block_is_bid_down[t] <= 1

        # ---- COST TOLERANCE ----
        model.cost_tolerance = pyo.Param(initialize=self.cost_tolerance)
        model.total_cost = pyo.Param(initialize=0.0, mutable=True)

        @model.Constraint()
        def total_cost_upper_limit(m):
            return pyo.quicksum(
                m.variable_cost[t] for t in m.time_steps
            ) <= m.total_cost * (1 + (m.cost_tolerance / 100))

        # ---- OBJECTIVE: MAXIMIZE CRM UPWARD FLEXIBILITY ----
        @model.Objective(sense=pyo.maximize)
        def obj_rule_flex(m):
            return sum(m.block_up[t] for t in possible_starts)

    def grid_congestion_management(self, model):
        """
        Adjust load shifting based directly on grid congestion signals to enable
        congestion-responsive flexibility.

        Args:
            model (pyomo.ConcreteModel): The Pyomo model being optimized.
        """

        # Generate the congestion indicator dictionary based on the threshold
        congestion_indicator_dict = {
            i: int(value > self.congestion_threshold)
            for i, value in enumerate(self.congestion_signal)
        }

        # Define the cost tolerance parameter
        model.cost_tolerance = pyo.Param(initialize=(self.cost_tolerance))
        model.total_cost = pyo.Param(initialize=0.0, mutable=True)
        # Define congestion_indicator as a fixed parameter with matching indices
        model.congestion_indicator = pyo.Param(
            model.time_steps, initialize=congestion_indicator_dict
        )

        # Variables
        model.load_shift_pos = pyo.Var(model.time_steps, within=pyo.NonNegativeIntegers)
        model.load_shift_neg = pyo.Var(model.time_steps, within=pyo.NonNegativeIntegers)
        model.shift_indicator = pyo.Var(model.time_steps, within=pyo.Binary)

        # Constraint to manage total cost upper limit with cost tolerance
        @model.Constraint()
        def total_cost_upper_limit(m):
            return pyo.quicksum(
                m.variable_cost[t] for t in m.time_steps
            ) <= m.total_cost * (1 + (m.cost_tolerance / 100))

        @model.Constraint(model.time_steps)
        def flex_constraint_upper(m, t):
            return m.load_shift_pos[t] <= (1 - m.shift_indicator[t]) * self.big_M

        @model.Constraint(model.time_steps)
        def flex_constraint_lower(m, t):
            return m.load_shift_neg[t] <= m.shift_indicator[t] * self.big_M

        # Power input constraint with flexibility based on congestion
        @model.Constraint(model.time_steps)
        def total_power_input_constraint_with_flex(m, t):
            if self.technology == "steel_plant":
                if self.has_electrolyser:
                    return (
                        m.total_power_input[t]
                        + m.load_shift_pos[t]
                        - m.load_shift_neg[t]
                        == self.model.dsm_blocks["electrolyser"].power_in[t]
                        + self.model.dsm_blocks["eaf"].power_in[t]
                        + self.model.dsm_blocks["dri_plant"].power_in[t]
                    )
                else:
                    return (
                        m.total_power_input[t]
                        + m.load_shift_pos[t]
                        - m.load_shift_neg[t]
                        == self.model.dsm_blocks["eaf"].power_in[t]
                        + self.model.dsm_blocks["dri_plant"].power_in[t]
                    )

            elif self.technology == "hydrogen_plant":
                # Hydrogen plant constraint
                return (
                    m.total_power_input[t] + m.load_shift_pos[t] - m.load_shift_neg[t]
                    == self.model.dsm_blocks["electrolyser"].power_in[t]
                )
            elif self.technology == "steam_generator_plant":
                total_power = 0
                if self.has_heatpump:
                    total_power += self.model.dsm_blocks["heat_pump"].power_in[t]
                if self.has_boiler:
                    boiler = self.components["boiler"]
                    if boiler.fuel_type == "electricity":
                        total_power += self.model.dsm_blocks["boiler"].power_in[t]
                return (
                    m.total_power_input[t] + m.load_shift_pos[t] - m.load_shift_neg[t]
                    == total_power
                )

            else:
                # Any other DSM unit: the plant load is the sum of its component loads
                return m.total_power_input[t] + m.load_shift_pos[t] - m.load_shift_neg[
                    t
                ] == self._component_power_expr(m, t)

        @self.model.Objective(sense=pyo.maximize)
        def obj_rule_flex(m):
            """
            Maximizes the load shift over all time steps.
            """
            maximise_load_shift = pyo.quicksum(
                m.load_shift_neg[t] * m.congestion_indicator[t] for t in m.time_steps
            )

            return maximise_load_shift

    def peak_load_shifting_flexibility(self, model):
        """
        Implements constraints for peak load shifting flexibility by identifying peak periods
        and allowing load shifts from peak to off-peak periods within a cost tolerance.

        Args:
            model (pyomo.ConcreteModel): The Pyomo model being optimized.
        """

        max_load = max(self.opt_power_requirement)

        peak_load_cap_value = max_load * (
            self.peak_load_cap / 100
        )  # E.g., 10% threshold
        # Add peak_threshold_value as a Param on the model so it can be accessed elsewhere
        model.peak_load_cap_value = pyo.Param(initialize=peak_load_cap_value)

        # Parameters
        model.cost_tolerance = pyo.Param(initialize=self.cost_tolerance)
        model.total_cost = pyo.Param(initialize=0.0, mutable=True)

        # Variables for load shifting
        model.load_shift_pos = pyo.Var(model.time_steps, within=pyo.NonNegativeIntegers)
        model.load_shift_neg = pyo.Var(model.time_steps, within=pyo.NonNegativeIntegers)
        model.shift_indicator = pyo.Var(model.time_steps, within=pyo.Binary)

        peak_periods = {
            t
            for t in model.time_steps
            if self.opt_power_requirement.iloc[t] > peak_load_cap_value
        }
        model.peak_indicator = pyo.Param(
            model.time_steps,
            initialize={t: int(t in peak_periods) for t in model.time_steps},
        )

        @model.Constraint()
        def total_cost_upper_limit(m):
            return pyo.quicksum(
                m.variable_cost[t] for t in m.time_steps
            ) <= m.total_cost * (1 + (m.cost_tolerance / 100))

        @model.Constraint(model.time_steps)
        def flex_constraint_upper(m, t):
            return m.load_shift_pos[t] <= (1 - m.shift_indicator[t]) * self.big_M

        @model.Constraint(model.time_steps)
        def flex_constraint_lower(m, t):
            return m.load_shift_neg[t] <= m.shift_indicator[t] * self.big_M

        # Power input constraint with flexibility based on congestion
        @model.Constraint(model.time_steps)
        def total_power_input_constraint_with_peak_shift(m, t):
            return m.total_power_input[t] + m.load_shift_pos[t] - m.load_shift_neg[
                t
            ] == self._component_power_expr(m, t)

        @model.Constraint(model.time_steps)
        def peak_threshold_constraint(m, t):
            """
            Ensures that the power input during peak periods does not exceed the peak threshold value.
            """
            return self._component_power_expr(m, t) <= peak_load_cap_value

        @self.model.Objective(sense=pyo.maximize)
        def obj_rule_flex(m):
            """
            Maximizes the load shift over all time steps.
            """
            maximise_load_shift = pyo.quicksum(
                m.load_shift_neg[t] * m.peak_indicator[t] for t in m.time_steps
            )

            return maximise_load_shift

    def renewable_utilisation(self, model):
        """
        Implements flexibility based on the renewable utilisation signal. The normalized renewable intensity
        signal indicates the periods with high renewable availability, allowing the steel plant to adjust
        its load flexibly in response.

        Args:
            model (pyomo.ConcreteModel): The Pyomo model being optimized.
        """
        # Normalize renewable utilization signal between 0 and 1
        renewable_signal_normalised = (
            self.renewable_utilisation_signal - self.renewable_utilisation_signal.min()
        ) / (
            self.renewable_utilisation_signal.max()
            - self.renewable_utilisation_signal.min()
        )
        # Add normalized renewable signal as a model parameter
        model.renewable_signal = pyo.Param(
            model.time_steps,
            initialize={
                t: renewable_signal_normalised.iloc[t] for t in model.time_steps
            },
        )

        model.cost_tolerance = pyo.Param(initialize=self.cost_tolerance)
        model.total_cost = pyo.Param(initialize=0.0, mutable=True)

        # Variables for load flexibility based on renewable intensity
        model.load_shift_pos = pyo.Var(model.time_steps, within=pyo.NonNegativeIntegers)
        model.load_shift_neg = pyo.Var(model.time_steps, within=pyo.NonNegativeIntegers)
        model.shift_indicator = pyo.Var(model.time_steps, within=pyo.Binary)

        # Constraint to manage total cost upper limit with cost tolerance
        @model.Constraint()
        def total_cost_upper_limit(m):
            return pyo.quicksum(
                m.variable_cost[t] for t in m.time_steps
            ) <= m.total_cost * (1 + (m.cost_tolerance / 100))

        @model.Constraint(model.time_steps)
        def flex_constraint_upper(m, t):
            return m.load_shift_pos[t] <= (1 - m.shift_indicator[t]) * self.big_M

        @model.Constraint(model.time_steps)
        def flex_constraint_lower(m, t):
            return m.load_shift_neg[t] <= m.shift_indicator[t] * self.big_M

        # Power input constraint integrating flexibility
        @model.Constraint(model.time_steps)
        def total_power_input_constraint_flex(m, t):
            return m.total_power_input[t] + m.load_shift_pos[t] - m.load_shift_neg[
                t
            ] == self._component_power_expr(m, t)

        @self.model.Objective(sense=pyo.maximize)
        def obj_rule_flex(m):
            """
            Maximizes the load increase over all time steps based on renewable surplus.
            """
            maximise_renewable_utilisation = pyo.quicksum(
                m.load_shift_pos[t] * m.renewable_signal[t] for t in m.time_steps
            )

            return maximise_renewable_utilisation

    # ------------------------------------------------------------------
    # Rolling-horizon helpers
    # ------------------------------------------------------------------

    def _parse_duration_to_steps(self, duration_str: str) -> int:
        """Convert a duration string such as '24h' or '72h' to an integer
        number of time steps, based on the current ``self.index.freq``."""
        duration_seconds = pd.to_timedelta(duration_str).total_seconds()
        step_seconds = self.index.freq.total_seconds()
        return int(duration_seconds / step_seconds)

    def _collect_series_attrs_for_window(
        self, window_start: int, window_end: int, full_len: int
    ) -> dict:
        """Replace every :class:`FastSeries` attribute whose length matches the
        full simulation horizon with the corresponding numpy slice for the
        current window.

        Returns a dict of ``{attr_name: original_FastSeries}`` that is used by
        :meth:`_restore_series_attrs` to undo the substitution afterwards.
        """
        saved: dict = {}
        for attr_name, val in list(self.__dict__.items()):
            if isinstance(val, FastSeries) and len(val) == full_len:
                saved[attr_name] = val
                # Replace with a plain numpy slice; enumerate() works on ndarrays
                # so define_parameters() calls enumerate(self.attr) still work.
                setattr(self, attr_name, val.data[window_start:window_end])
        return saved

    def _restore_series_attrs(self, saved_attrs: dict) -> None:
        """Restore unit-level attributes previously saved by
        :meth:`_collect_series_attrs_for_window`."""
        for attr_name, val in saved_attrs.items():
            setattr(self, attr_name, val)

    def _deep_slice_component_data(
        self,
        comp_data,
        window_start: int,
        window_end: int,
        full_len: int,
    ):
        """Recursively copy *comp_data*, replacing any :class:`FastSeries` values
        of length *full_len* with a new :class:`FastSeries` aligned to the current
        window index (``self.index`` must already be the window :class:`FastIndex`
        at the time this is called).

        Dicts are recursed into; all other types are returned unchanged.
        """
        if isinstance(comp_data, dict):
            return {
                k: self._deep_slice_component_data(
                    v, window_start, window_end, full_len
                )
                for k, v in comp_data.items()
            }
        if isinstance(comp_data, FastSeries) and len(comp_data) == full_len:
            window_data = comp_data.data[window_start:window_end]
            return FastSeries(index=self.index, value=window_data)
        return comp_data

    def _prepare_window_components(
        self,
        window_start: int,
        window_end: int,
        full_len: int,
        init_states: dict,
        remaining_demand: float = None,
    ) -> dict:
        """Build a fresh dict-of-dicts for the components in the current window.

        Concretely this:
        * deep-copies ``self._orig_components_dict`` (preserving dict structure),
        * slices any nested :class:`FastSeries` to the window length,
        * patches ``initial_soc`` for stateful storage components using the
          state carried over from the previous committed period,
        * patches operational_status, start_up, shut_down states for generation units,
        * patches remaining_demand for steel plants (cumulative demand tracking).

        ``self.index`` must already be the window :class:`FastIndex` at call time.
        """
        window_comps: dict = {}
        for tech_name, comp_data in self._orig_components_dict.items():
            sliced = self._deep_slice_component_data(
                comp_data, window_start, window_end, full_len
            )
            # Patch carried-over state variables for this technology
            if tech_name in init_states:
                state_dict = init_states[tech_name]
                # Patch SoC if present (storage components)
                if "soc" in state_dict:
                    sliced["initial_soc"] = state_dict["soc"]
                # Patch operational status if present (generation/load units)
                if "operational_status" in state_dict:
                    sliced["initial_operational_status"] = state_dict[
                        "operational_status"
                    ]
                # Note: start_up and shut_down are derived from operational_status transitions,
                # so they don't need to be explicitly patched
            window_comps[tech_name] = sliced

        # Store remaining_demand as an instance attribute (not in components dict)
        # so rolling-horizon constraints can access it without polluting the components
        if remaining_demand is not None and self._has_demand_tracking:
            self._rh_window_remaining_demand = remaining_demand

        return window_comps

    # ------------------------------------------------------------------
    # Rolling-horizon shared helpers
    # ------------------------------------------------------------------

    @property
    def _has_demand_tracking(self) -> bool:
        """True when this unit tracks a cumulative production demand across windows."""
        return self._demand_attr_suffix is not None

    def _primary_output_expr(self, m, t):
        """Return the Pyomo expression for the unit's primary production output at step *t*.

        Override in subclasses whose rolling-horizon demand tracking is based on
        a physical output other than total electrical power input
        (e.g. SteelPlant tracks tonnes of steel rather than MWh consumed).
        """
        return m.total_power_input[t]

    def _collect_init_states(self) -> dict:
        """Collect initial states (SoC, operational_status) from the original component dicts."""
        init_states: dict = {}
        for tech, data in self._orig_components_dict.items():
            state: dict = {}
            if "initial_soc" in data:
                state["soc"] = data["initial_soc"]
            if "initial_operational_status" in data:
                state["operational_status"] = data["initial_operational_status"]
            if state:
                init_states[tech] = state
        return init_states

    def _update_init_states(
        self, instance, commit_local: int, init_states: dict
    ) -> None:
        """Update *init_states* in-place with end-of-commit values from the solved instance.

        Iterates over every solved block (not only the pre-seeded keys) so that on/off
        status carries across windows even for components that never set
        ``initial_operational_status`` in their config dict.

        Note: only the on/off *flag* is carried, not the run length, so min-operating /
        min-down-time constraints still reset their clock at each window boundary. Fully
        carrying runtime history would need a richer component initial-state interface.
        """
        for tech_name in instance.dsm_blocks:
            try:
                block = instance.dsm_blocks[tech_name]
                state: dict = {}
                if hasattr(block, "soc"):
                    state["soc"] = pyo.value(block.soc[commit_local])
                if hasattr(block, "operational_status"):
                    state["operational_status"] = int(
                        round(pyo.value(block.operational_status[commit_local]))
                    )
                if state:
                    init_states[tech_name] = state
            except (KeyError, AttributeError):
                pass

    def _detect_operation_strategy(self, N: int, saved_attrs: dict) -> tuple:
        """Detect the operation strategy for the current unit.

        Checks standard unit forecast attributes in precedence order:
        *profile_guided* → *min_demand* → *cost_optimized* (default).

        Returns ``(strategy, full_horizon_load_profile, full_horizon_min_demand)``.
        Each non-``None`` sequence is padded/truncated to exactly *N* steps and
        its original value is preserved in *saved_attrs* for later restoration.

        When ``_demand_attr_suffix`` is ``None`` (no demand tracking) the method
        always returns ``("cost_optimized", None, None)``.
        """
        if not self._has_demand_tracking:
            return "cost_optimized", None, None

        def _fit_to_horizon(attr_name: str, pad_value=None):
            if not (attr_name and hasattr(self, attr_name)):
                return None
            # Prefer the saved full-horizon series: the attribute itself may already
            # have been sliced down to the current window by
            # _collect_series_attrs_for_window, and window offsets are applied to the
            # returned sequence later on.
            val = saved_attrs.get(attr_name, getattr(self, attr_name))
            if val is None:
                return None
            try:
                lst = list(val)
            except TypeError:
                return None
            if not lst:
                return None
            if len(lst) < N:
                lst.extend(
                    [lst[-1] if pad_value is None else pad_value] * (N - len(lst))
                )
            else:
                lst = lst[:N]
            if attr_name not in saved_attrs:
                saved_attrs[attr_name] = val
            return lst

        profile = _fit_to_horizon("normalized_load_profile")
        if profile is not None:
            return "profile_guided", profile, None

        demand = _fit_to_horizon(
            f"{self._demand_attr_suffix}_per_timestep", pad_value=0.0
        )
        if demand is not None:
            return "min_demand", None, demand

        return "cost_optimized", None, None

    def _add_window_demand_constraints(
        self,
        strategy: str,
        remaining_demand: float,
        full_horizon_load_profile,
        full_horizon_min_demand,
        window_start: int,
        commit_end: int,
    ) -> None:
        """Add demand-related constraints to the current window model.

        Uses ``_primary_output_expr`` so subclasses can track any physical output
        (e.g. steel tonnes, hydrogen kg) rather than just electrical energy.
        """
        # Upper-bound on total window production (skipped for min_demand strategy)
        if strategy != "min_demand":
            self.model.window_demand_limit = pyo.Param(
                initialize=remaining_demand, mutable=True
            )
            self.model.window_demand_con = pyo.Constraint(
                rule=lambda m: (
                    sum(self._primary_output_expr(m, t) for t in m.time_steps)
                    <= m.window_demand_limit
                )
            )

        if (
            strategy == "profile_guided"
            and full_horizon_load_profile is not None
            and remaining_demand > 0
        ):
            remaining_profile = (
                list(full_horizon_load_profile[window_start:])
                if hasattr(full_horizon_load_profile, "__getitem__")
                else list(full_horizon_load_profile)[window_start:]
            )
            commit_profile = (
                list(full_horizon_load_profile[window_start:commit_end])
                if hasattr(full_horizon_load_profile, "__getitem__")
                else list(full_horizon_load_profile)[window_start:commit_end]
            )
            remaining_sum = sum(remaining_profile) if remaining_profile else 1.0
            commit_sum = sum(commit_profile) if commit_profile else 0.0
            if remaining_sum > 0:
                fraction = commit_sum / remaining_sum
                min_commit = (
                    remaining_demand * fraction * (1.0 - self.load_profile_deviation)
                )
                n_commit = commit_end - window_start
                self.model.min_commit_production = pyo.Param(
                    initialize=min_commit, mutable=True
                )
                self.model.window_min_commit_con = pyo.Constraint(
                    rule=lambda m: (
                        sum(self._primary_output_expr(m, t) for t in range(n_commit))
                        >= m.min_commit_production
                    )
                )
                logger.info(
                    "[RH-STRATEGY] profile_guided: min_commit=%.1f MWh over %d steps",
                    min_commit,
                    n_commit,
                )

        elif strategy == "min_demand" and full_horizon_min_demand is not None:
            n_steps = commit_end - window_start
            min_window = (
                list(full_horizon_min_demand[window_start:commit_end])
                if hasattr(full_horizon_min_demand, "__getitem__")
                else list(full_horizon_min_demand)[window_start:commit_end]
            )
            min_window = (min_window + [0.0] * n_steps)[:n_steps]
            self.model.min_hourly_demand_param = pyo.Param(
                range(n_steps), initialize=dict(enumerate(min_window))
            )
            self.model.min_hourly_demand_con = pyo.Constraint(
                range(n_steps),
                rule=lambda m, t: (
                    self._primary_output_expr(m, t) >= m.min_hourly_demand_param[t]
                ),
            )
            logger.info(
                "[RH-STRATEGY] min_demand: per-hour constraints over %d steps", n_steps
            )

        else:
            logger.info("[RH-STRATEGY] cost_optimized: pure cost minimisation")

    def _add_profile_soft_constraints(
        self, window_start: int, window_end: int, full_horizon_load_profile
    ) -> bool:
        """Add soft profile-tracking deviation variables and a penalised objective.

        Returns ``True`` if the constraints were added successfully.
        """
        try:
            window_len = window_end - window_start
            window_profile = (
                list(full_horizon_load_profile[window_start:window_end])
                if hasattr(full_horizon_load_profile, "__getitem__")
                else list(full_horizon_load_profile)[window_start:window_end]
            )
            if len(window_profile) < window_len and window_profile:
                window_profile.extend(
                    [window_profile[-1]] * (window_len - len(window_profile))
                )
            window_profile = window_profile[:window_len]
            if (
                not window_profile
                or max(window_profile) == 0
                or sum(window_profile) == 0
            ):
                return False

            max_power = getattr(self, "max_power", 922.0)
            targets = {
                t: window_profile[t] * max_power for t in range(len(window_profile))
            }
            self.model.profile_dev_pos = pyo.Var(
                self.model.time_steps, within=pyo.NonNegativeReals
            )
            self.model.profile_dev_neg = pyo.Var(
                self.model.time_steps, within=pyo.NonNegativeReals
            )
            self.model.profile_target = pyo.Param(
                self.model.time_steps, initialize=targets, default=0.0
            )

            @self.model.Constraint(self.model.time_steps)
            def profile_deviation_con(m, t):
                return (
                    m.total_power_input[t]
                    == m.profile_target[t] + m.profile_dev_pos[t] - m.profile_dev_neg[t]
                )

            penalty = 10.0 / max(self.load_profile_deviation, 0.01)
            self.model.del_component(self.model.obj_rule_opt)

            @self.model.Objective(sense=pyo.minimize)
            def obj_rule_opt(m):
                return pyo.quicksum(
                    m.variable_cost[t] for t in m.time_steps
                ) + penalty * pyo.quicksum(
                    m.profile_dev_pos[t] + m.profile_dev_neg[t] for t in m.time_steps
                )

            logger.info(
                "[LOAD-PROFILE-RH] Window [%d:%d]: soft constraint active "
                "(penalty=%.1f, deviation=%.0f%%)",
                window_start,
                window_end,
                penalty,
                self.load_profile_deviation * 100,
            )
            return True
        except Exception as e:
            logger.warning(
                "[LOAD-PROFILE-RH] Failed to add profile soft constraint: %s. "
                "Continuing without.",
                e,
            )
            return False

    def _solve_with_profile_fallback(
        self, load_profile_added: bool, window_start: int, window_end: int
    ):
        """Create instance and solve; retry without profile penalty if infeasible.

        Returns ``(instance, results)``, or ``(None, None)`` when the window has no
        feasible solution at all. Some solver interfaces (e.g. appsi HiGHS) raise
        instead of reporting an infeasible termination condition, so an unsolvable
        window must be reported back rather than crashing the caller: the window is
        then left uncommitted and the simulation continues.
        """
        _profile_comps = [
            "profile_deviation_con",
            "profile_dev_pos",
            "profile_dev_neg",
            "profile_target",
            "obj_rule_opt",
        ]

        def _strip_profile_and_plain_obj():
            for c in _profile_comps:
                if hasattr(self.model, c):
                    self.model.del_component(c)

            @self.model.Objective(sense=pyo.minimize)
            def obj_rule_opt(m):
                return pyo.quicksum(m.variable_cost[t] for t in m.time_steps)

        instance = self.model.create_instance()
        try:
            results = self.solver.solve(instance, options={})
        except RuntimeError as e:
            if not load_profile_added:
                logger.warning(
                    "Window [%d:%d] has no feasible solution (%.80s); "
                    "leaving it uncommitted.",
                    window_start,
                    window_end,
                    str(e),
                )
                return None, None
            logger.warning(
                "[LOAD-PROFILE-RH] Solver error in window [%d:%d] with profile: %.80s. "
                "Re-solving without.",
                window_start,
                window_end,
                str(e),
            )
            _strip_profile_and_plain_obj()
            instance = self.model.create_instance()
            try:
                results = self.solver.solve(instance, options={})
            except RuntimeError as retry_error:
                logger.warning(
                    "Window [%d:%d] has no feasible solution without the profile "
                    "either (%.80s); leaving it uncommitted.",
                    window_start,
                    window_end,
                    str(retry_error),
                )
                return None, None
            load_profile_added = False

        if (
            load_profile_added
            and results.solver.status == SolverStatus.ok
            and results.solver.termination_condition == TerminationCondition.infeasible
        ):
            logger.warning(
                "[LOAD-PROFILE-RH] Profile infeasible in window [%d:%d]; re-solving without.",
                window_start,
                window_end,
            )
            _strip_profile_and_plain_obj()
            instance = self.model.create_instance()
            try:
                results = self.solver.solve(instance, options={})
            except RuntimeError as retry_error:
                logger.warning(
                    "Window [%d:%d] has no feasible solution without the profile "
                    "either (%.80s); leaving it uncommitted.",
                    window_start,
                    window_end,
                    str(retry_error),
                )
                return None, None

        return instance, results

    def _log_solver_status(self, results, window_start: int, window_end: int) -> None:
        """Log the solver termination status for a window."""
        tc = results.solver.termination_condition
        if (
            results.solver.status == SolverStatus.ok
            and tc == TerminationCondition.optimal
        ):
            logger.debug("Window [%d:%d] solved optimally.", window_start, window_end)
        elif tc == TerminationCondition.infeasible:
            logger.warning(
                "Window [%d:%d] infeasible — committed values remain zero.",
                window_start,
                window_end,
            )
        else:
            logger.warning(
                "Window [%d:%d] solver status: %s / %s",
                window_start,
                window_end,
                results.solver.status,
                tc,
            )

    def _extract_component_operations(
        self,
        instance,
        window_start: int,
        commit_end: int,
        saved_index,
    ) -> None:
        """Append per-component operational data for the committed window steps."""
        if not hasattr(self, "_component_operations"):
            self._component_operations = []

        _block_schema = self._component_schema

        for local_t in range(commit_end - window_start):
            global_t = window_start + local_t
            row: dict = {
                "global_t": global_t,
                "timestamp": str(saved_index[global_t]),
            }
            try:
                if hasattr(instance, "dsm_blocks"):
                    for blk, (
                        pwr_attr,
                        out_attr,
                        pwr_key,
                        out_key,
                    ) in _block_schema.items():
                        row[pwr_key] = 0.0
                        row[out_key] = 0.0
                        if blk not in instance.dsm_blocks:
                            continue
                        b = instance.dsm_blocks[blk]
                        if hasattr(b, pwr_attr) and local_t in getattr(b, pwr_attr):
                            row[pwr_key] = float(
                                pyo.value(getattr(b, pwr_attr)[local_t])
                            )
                        if hasattr(b, out_attr) and local_t in getattr(b, out_attr):
                            row[out_key] = float(
                                pyo.value(getattr(b, out_attr)[local_t])
                            )
            except Exception as ex:
                logger.debug(
                    "Could not extract component data for t=%d: %s", local_t, ex
                )
            self._component_operations.append(row)

    # ------------------------------------------------------------------
    # /Rolling-horizon helpers
    # ------------------------------------------------------------------

    def _check_and_reoptimize_rolling_window(self, current_time) -> bool:
        """Check whether to re-optimise for the next rolling window.

        Called by the bidding strategy each time it generates bids.
        Returns ``True`` if re-optimisation was performed.
        """
        if self.horizon_mode != "rolling_horizon":
            return False

        try:
            current_step = self.index.get_idx_from_date(current_time)
        except (KeyError, ValueError, AttributeError, TypeError) as e:
            logger.debug(
                "Could not map %s to index step: %s. Skipping re-optimisation.",
                current_time,
                e,
            )
            return False

        if current_step >= self._rh_optimized_until_step:
            logger.info(
                "[RH-MARKET-TRIGGER] %s | step=%d >= opt_until=%d | "
                "re-optimising window for %s",
                current_time,
                current_step,
                self._rh_optimized_until_step,
                self.id,
            )
            self._solve_rolling_horizon_next_window(current_step)
            return True

        return False

    def _solve_rolling_horizon_next_window(self, current_step: int) -> None:
        """Optimise the next rolling window starting from *current_step*.

        Called after each market round to re-optimise for the next window only,
        using the current component states as the initial condition.
        """
        N = len(self.index)
        freq = self.index.freq

        if not hasattr(self, "_rh_full_horizon_production"):
            self._rh_full_horizon_production = [0.0] * N

        look_ahead_steps = self._parse_duration_to_steps(self._rh_look_ahead)
        commit_steps = self._parse_duration_to_steps(self._rh_commit)

        window_start = current_step
        window_end = min(window_start + look_ahead_steps, N)
        commit_end = min(window_start + commit_steps, N)

        if window_start >= N:
            return

        logger.info(
            "[RH-WINDOW-START] %s | window=[%d:%d], commit=[%d:%d]",
            self.id,
            window_start,
            window_end,
            window_start,
            commit_end,
        )

        saved_index = self.index
        saved_model = self.model if hasattr(self, "model") else None
        saved_components = self.components

        # Seed the carried state once from the original config. Thereafter reuse the
        # persistent dict so each window starts from the previous window's end state.
        # _update_init_states (below) mutates this dict in place, so the advance survives.
        if self._rh_init_states is None:
            self._rh_init_states = self._collect_init_states()
        init_states = self._rh_init_states

        self.index = FastIndex(
            start=saved_index[window_start],
            end=saved_index[window_end - 1],
            freq=freq,
        )
        saved_attrs = self._collect_series_attrs_for_window(window_start, window_end, N)
        self._rh_window_start = window_start
        self._rh_full_horizon_len = N

        # Detect operation strategy; preserve full-horizon sequences in saved_attrs
        operation_strategy, full_horizon_load_profile, full_horizon_min_demand = (
            self._detect_operation_strategy(N, saved_attrs)
        )
        if operation_strategy != "cost_optimized":
            logger.info("[RH-SETUP] strategy=%s", operation_strategy)

        # Save full-horizon time-series attributes not yet captured by
        # _collect_series_attrs_for_window (subclass-specific, e.g. commodity prices)
        for attr_name in self._extra_price_attrs:
            if attr_name not in saved_attrs and hasattr(self, attr_name):
                val = getattr(self, attr_name)
                try:
                    if len(val) == N and hasattr(val, "__getitem__"):
                        saved_attrs[attr_name] = val
                        setattr(self, attr_name, val[window_start:window_end])
                except (TypeError, AttributeError):
                    pass

        _pending_opr_updates: dict = {}
        pending_component_values: dict = {}
        window_production = 0.0

        try:
            remaining_demand = None
            if self._has_demand_tracking:
                produced_so_far = sum(
                    float(v)
                    for v in self._rh_full_horizon_production[:current_step]
                    if v and v > 0
                )
                total_demand = getattr(self, self._demand_attr_suffix)
                remaining_demand = max(0.0, total_demand - produced_so_far)
                logger.info(
                    "[RH-WINDOW-DEMAND] global=%.2f, produced=%.2f, remaining=%.2f",
                    total_demand,
                    produced_so_far,
                    remaining_demand,
                )

            self.components = self._prepare_window_components(
                window_start, window_end, N, init_states, remaining_demand
            )

            self.model = pyo.ConcreteModel()
            self.define_sets()
            self.define_parameters()
            self.define_variables()
            self.initialize_components()
            self.initialize_process_sequence()
            self.define_constraints()

            if remaining_demand is not None and self._has_demand_tracking:
                self._add_window_demand_constraints(
                    operation_strategy,
                    remaining_demand,
                    full_horizon_load_profile,
                    full_horizon_min_demand,
                    window_start,
                    commit_end,
                )

            self.define_objective_opt()

            load_profile_added = False
            if (
                self._has_demand_tracking
                and operation_strategy == "profile_guided"
                and full_horizon_load_profile is not None
            ):
                load_profile_added = self._add_profile_soft_constraints(
                    window_start, window_end, full_horizon_load_profile
                )

            instance, results = self._solve_with_profile_fallback(
                load_profile_added, window_start, window_end
            )
            if instance is None:
                # Unsolvable window: keep the schedule as it is and move on, so the
                # simulation continues with the previously committed values.
                return
            self._log_solver_status(results, window_start, window_end)

            n_commit = commit_end - window_start
            for local_t in range(n_commit):
                global_t = window_start + local_t
                power_val = pyo.value(instance.total_power_input[local_t])
                _pending_opr_updates[global_t] = power_val

                try:
                    prod_val = pyo.value(self._primary_output_expr(instance, local_t))
                except (KeyError, AttributeError, TypeError):
                    prod_val = power_val

                window_production += prod_val
                if hasattr(self, "_rh_full_horizon_production"):
                    self._rh_full_horizon_production[global_t] = prod_val

            logger.info("[RH-MARKET] Window production: %.2f MWh", window_production)

            if self._has_demand_tracking:
                self._extract_component_operations(
                    instance, window_start, commit_end, saved_index
                )

            pending_component_values = self._component_schedule_values(
                instance, n_commit
            )

            self._update_init_states(instance, n_commit - 1, init_states)

        finally:
            self._restore_series_attrs(saved_attrs)
            self._rh_window_start = None
            self._rh_full_horizon_len = None
            self.index = saved_index
            if saved_model is not None:
                self.model = saved_model
            self.components = saved_components

        for global_t, power_val in _pending_opr_updates.items():
            try:
                self.opt_power_requirement[saved_index[global_t]] = power_val
            except (IndexError, KeyError, AttributeError, TypeError) as e:
                logger.debug(
                    "Could not update opt_power_requirement[%d]: %s", global_t, e
                )

        if not hasattr(self, "_component_schedule"):
            self._component_schedule = {}
        self._commit_component_schedule(pending_component_values, window_start)

        self._rh_optimized_until_step = commit_end
        logger.info(
            "[RH-WINDOW-COMPLETE] production=%.2f MWh | opt_until=%d | states=%s",
            window_production,
            commit_end,
            list(init_states.keys()),
        )

    # ------------------------------------------------------------------

    def determine_optimal_operation_without_flex(self, switch_flex_off=True):
        """
        Determines the optimal operation of the steel plant without considering flexibility.

        This performs a single full-horizon solve. For rolling-horizon units it is
        the setup-time presolve that seeds ``_rh_full_horizon_production``; the
        per-window re-optimisation at market time is handled separately by
        ``_check_and_reoptimize_rolling_window``.
        """
        # create an instance of the model
        instance = self.model.create_instance()
        # switch the instance to the optimal mode by deactivating the flexibility constraints and objective
        if switch_flex_off:
            instance = self.switch_to_opt(instance)

        # solve the instance
        results = self.solver.solve(instance, options={})

        # Check solver status and termination condition
        if (results.solver.status == SolverStatus.ok) and (
            results.solver.termination_condition == TerminationCondition.optimal
        ):
            logger.debug("The model was solved optimally.")
            # Display the Objective Function Value
            objective_value = instance.obj_rule_opt()
            logger.debug("The value of the objective function is %s.", objective_value)

        elif results.solver.termination_condition == TerminationCondition.infeasible:
            logger.warning("The model is infeasible - check constraints.")
            if switch_flex_off and self._has_demand_tracking:
                total_demand = getattr(self, self._demand_attr_suffix)
                logger.warning(
                    "  Full-horizon solve is INFEASIBLE with demand constraint of %.2f",
                    total_demand,
                )
            return

        else:
            logger.debug("Solver Status: %s", results.solver.status)
            logger.debug(
                "Termination Condition: %s", results.solver.termination_condition
            )

        opt_power_requirement = [
            pyo.value(instance.total_power_input[t]) for t in instance.time_steps
        ]
        self.opt_power_requirement = FastSeries(
            index=self.index, value=opt_power_requirement
        )

        # CRITICAL: If rolling horizon is enabled, populate the full-horizon accumulator
        # This ensures the first market call has correct production history
        if self.horizon_mode == "rolling_horizon":
            if not hasattr(self, "_rh_full_horizon_production"):
                self._rh_full_horizon_production = [0.0] * len(self.index)

            # Track primary production output (subclass may override _primary_output_expr)
            try:
                production_schedule = [
                    pyo.value(self._primary_output_expr(instance, t))
                    for t in instance.time_steps
                ]
            except (KeyError, AttributeError):
                production_schedule = opt_power_requirement

            for i, prod_val in enumerate(production_schedule):
                self._rh_full_horizon_production[i] = prod_val

            # Log the full-horizon production profile
            total_full_horizon = sum(production_schedule)
            logger.info(
                f"[RH-SETUP] Full-horizon solve complete: Total production = {total_full_horizon:.2f} MWh, "
                f"First 24 hours = {sum(production_schedule[:24]):.2f} MWh"
            )
            logger.debug(
                f"[RH-SETUP] Full-horizon production schedule (first 24h): {[f'{v:.1f}' for v in production_schedule[:24]]}"
            )

        self.total_cost = sum(
            instance.variable_cost[t].value for t in instance.time_steps
        )

        # Variable cost series
        variable_cost = [
            pyo.value(instance.variable_cost[t]) for t in instance.time_steps
        ]
        self.variable_cost_series = FastSeries(index=self.index, value=variable_cost)

        self._capture_component_schedule(instance, "baseline")

    def determine_optimal_operation_with_flex(self):
        """
        Determines the optimal operation of the steel plant without considering flexibility.
        """
        # create an instance of the model
        instance = self.model.create_instance()
        # switch the instance to the flexibility mode by deactivating the optimal constraints and objective
        instance = self.switch_to_flex(instance)

        # solve the instance with error handling
        try:
            results = self.solver.solve(instance)
        except RuntimeError as e:
            # If solver fails, log warning and continue with current solution
            logger.warning(
                f"[FLEX-PHASE] Solver raised RuntimeError during flexibility phase: {str(e)[:80]}... "
                "Continuing with current optimal operation without flexibility."
            )
            return

        # Check solver status and termination condition
        if (results.solver.status == SolverStatus.ok) and (
            results.solver.termination_condition == TerminationCondition.optimal
        ):
            logger.debug("The model was solved optimally.")

            # Display the Objective Function Value
            objective_value = instance.obj_rule_flex()
            logger.debug("The value of the objective function is %s.", objective_value)

        elif results.solver.termination_condition == TerminationCondition.infeasible:
            logger.debug("The model is infeasible.")

        else:
            logger.debug("Solver Status: ", results.solver.status)
            logger.debug(
                "Termination Condition: ", results.solver.termination_condition
            )

        if self.flexibility_measure == "electricity_price_signal":
            flex_power_requirement = [
                pyo.value(instance.total_power_input[t]) for t in instance.time_steps
            ]
            self.flex_power_requirement = FastSeries(
                index=self.index, value=flex_power_requirement
            )
        elif self.flexibility_measure == "symmetric_flexible_block":
            adjusted_total_power_input = []
            for t in instance.time_steps:
                total_power = 0.0
                for tech_name, tech_block in instance.dsm_blocks.items():
                    if hasattr(tech_block, "power_in"):
                        total_power += pyo.value(tech_block.power_in[t])
                adjusted_total_power_input.append(total_power)

            self.flex_power_requirement = FastSeries(
                index=self.index, value=adjusted_total_power_input
            )

            # Now assign to your series
            self.flex_power_requirement = FastSeries(
                index=self.index, value=adjusted_total_power_input
            )

        else:
            # Compute adjusted total power input with load shift applied
            adjusted_total_power_input = []
            for t in instance.time_steps:
                # Calculate the load-shifted value of total_power_input
                adjusted_power = (
                    instance.total_power_input[t].value
                    + instance.load_shift_pos[t].value
                    - instance.load_shift_neg[t].value
                )
                adjusted_total_power_input.append(adjusted_power)

            # Assign this list to flex_power_requirement as a pandas Series
            self.flex_power_requirement = FastSeries(
                index=self.index, value=adjusted_total_power_input
            )

        # Variable cost series
        flex_variable_cost = [
            instance.variable_cost[t].value for t in instance.time_steps
        ]
        self.flex_variable_cost_series = FastSeries(
            index=self.index, value=flex_variable_cost
        )

        self._capture_component_schedule(instance, "flex")

    def switch_to_opt(self, instance):
        if hasattr(instance, "obj_rule_flex"):
            instance.obj_rule_flex.deactivate()

        if hasattr(instance, "total_cost_upper_limit"):
            instance.total_cost_upper_limit.deactivate()

        if hasattr(instance, "peak_load_shift_constraint"):
            instance.peak_load_shift_constraint.deactivate()

        if hasattr(instance, "total_power_input_constraint_with_flex"):
            instance.total_power_input_constraint_with_flex.deactivate()

        if hasattr(instance, "total_power_input_constraint_with_peak_shift"):
            instance.total_power_input_constraint_with_peak_shift.deactivate()

        if hasattr(instance, "total_power_input_constraint_flex"):
            instance.total_power_input_constraint_flex.deactivate()

        return instance

    def switch_to_flex(self, instance):
        """
        Switches the instance to flexibility mode by deactivating few constraints and objective function.

        Args:
            instance (pyomo.ConcreteModel): The instance of the Pyomo model.

        Returns:
            pyomo.ConcreteModel: The modified instance with optimal constraints and objective deactivated.
        """
        # deactivate the optimal constraints and objective
        instance.obj_rule_opt.deactivate()

        # For electricity_price_signal, don't fix power input - let it vary within cost tolerance
        if self.flexibility_measure != "electricity_price_signal":
            instance.total_power_input_constraint.deactivate()

            # fix values of model.total_power_input
            for t in instance.time_steps:
                instance.total_power_input[t].fix(self.opt_power_requirement.iloc[t])
            instance.total_cost = self.total_cost
        else:
            # For electricity_price_signal, set the cost upper limit that was computed
            instance.total_cost = self.total_cost

        return instance

    def calculate_marginal_cost(self, start: datetime, power: float) -> float:
        """
        Calculates the marginal cost of operating the building unit at a specific time and power level.

        The marginal cost represents the additional cost incurred by increasing the power output by one unit.

        Args:
            start (datetime): The start time of the dispatch period.
            power (float): The power output level of the unit during the dispatch.

        Returns:
            float: The marginal cost of the unit for the given power level. Returns 0 if there is no power requirement.
        """
        # Initialize marginal cost
        marginal_cost = 0
        epsilon = 1e-3

        if power > epsilon:
            marginal_cost = abs(self.variable_cost_series.at[start] / power)
        return marginal_cost

    def as_dict(self) -> dict:
        """
        Returns the attributes of the unit as a dictionary, including specific attributes.

        Returns:
            dict: The attributes of the unit as a dictionary.
        """
        # Assuming unit_dict is a dictionary that you want to save to the database
        components_list = [component for component in self.model.dsm_blocks.keys()]

        # Convert the list to a delimited string
        components_string = ",".join(components_list)

        unit_dict = super().as_dict()
        unit_dict.update(
            {
                "unit_type": "demand",
                "components": components_string,
            }
        )

        return unit_dict

    # DSM schedule output (``dsm_schedule`` / ``dsm_component_meta`` tables)
    @staticmethod
    def _component_schedule_values(instance, n_steps: int) -> dict[tuple, list]:
        """Read the first *n_steps* values of every schedule variable of *instance*.

        Schedule variables are the non-binary variables indexed by time of each
        technology block (power, material and fuel flows, emissions, operating cost,
        storage levels, ...) and of the model itself (``total_power_input``,
        ``variable_cost``, the load shift variables, ...). The unit-level series are
        stored under the pseudo technology :data:`UNIT_LEVEL_TECHNOLOGY`, together
        with the electricity price the solve used (the flexibility measure
        ``electricity_price_signal`` replaces it between the baseline and the
        flexible solve, so it cannot be read from the forecaster afterwards).

        Returns:
            dict: ``{(technology, variable): [value per step]}``, NaN where a variable
            has no value. ``+ 0.0`` turns solver noise like ``-0.0`` into ``0.0``.
        """

        def read_values(var):
            return [
                float("nan") if var[t].value is None else var[t].value + 0.0
                for t in range(n_steps)
            ]

        values = {}
        for technology, block in instance.dsm_blocks.items():
            for var in block.component_objects(pyo.Var, descend_into=False):
                # variables not indexed by the model's time steps (scalars or
                # differently indexed sets) are no schedules and cannot be read per step
                if var.index_set() is not instance.time_steps:
                    continue
                if next(iter(var.values())).is_binary():
                    continue
                values[(technology, var.local_name)] = read_values(var)

        for var in instance.component_objects(pyo.Var, descend_into=False):
            if var.index_set() is not instance.time_steps:
                continue
            if next(iter(var.values())).is_binary():
                continue
            values[(UNIT_LEVEL_TECHNOLOGY, var.local_name)] = read_values(var)

        price = getattr(instance, "electricity_price", None)
        if price is not None and price.index_set() is instance.time_steps:
            values[(UNIT_LEVEL_TECHNOLOGY, "electricity_price")] = [
                pyo.value(price[t]) for t in range(n_steps)
            ]

        return values

    def _capture_component_schedule(self, instance, mode: str) -> None:
        """Store the schedule of every component block of a solved full-horizon *instance*.

        Args:
            instance: The solved Pyomo instance holding ``dsm_blocks``.
            mode (str): ``"baseline"`` (optimal operation) or ``"flex"`` (flexible operation).
        """
        if not hasattr(self, "_component_schedule"):
            self._component_schedule = {}

        for key, values in self._component_schedule_values(
            instance, len(self.index)
        ).items():
            self._component_schedule.setdefault(key, {})[mode] = FastSeries(
                index=self.index, value=values
            )

        if mode == "baseline":
            self._capture_component_meta(instance)

    def _schedule_variable_meta(self, technology: str, variable: str) -> tuple:
        """Metadata ``(carrier, direction, unit of measure)`` of a schedule variable.

        Component-class specific entries (storages share variable names across
        carriers) take precedence over the global registry; unknown variables get
        empty metadata.
        """
        if technology != UNIT_LEVEL_TECHNOLOGY:
            component = self.components.get(technology)
            class_meta = COMPONENT_VARIABLE_META.get(type(component).__name__, {})
            if variable in class_meta:
                return class_meta[variable]
        return SCHEDULE_VARIABLE_META.get(variable, ("", "", ""))

    def _capture_component_meta(self, instance) -> None:
        """Store the technical specification of every component block of *instance*.

        The specification covers all scalar Pyomo parameters of each technology block
        (capacities, efficiencies, power limits, ...) plus the component class name.
        """
        meta = []
        for technology, block in instance.dsm_blocks.items():
            component = self.components.get(technology)
            meta.append(
                {
                    "unit": self.id,
                    "technology": technology,
                    "parameter": "component_class",
                    "value": type(component).__name__,
                }
            )
            for param in block.component_objects(pyo.Param, descend_into=False):
                if param.is_indexed():
                    continue
                try:
                    value = pyo.value(param)
                except (ValueError, TypeError):
                    continue
                meta.append(
                    {
                        "unit": self.id,
                        "technology": technology,
                        "parameter": param.local_name,
                        "value": value,
                    }
                )
        self._component_meta = meta

    def get_component_meta(self) -> list[dict]:
        """Technical specification of the unit's components for the output agent.

        Returns:
            list[dict]: One entry per technology and scalar parameter with the keys
            ``unit``, ``technology``, ``parameter`` and ``value``. Empty as long as
            no baseline optimisation ran.
        """
        return getattr(self, "_component_meta", [])

    def _commit_component_schedule(
        self, values: dict[tuple, list], window_start: int
    ) -> None:
        """Overwrite the baseline schedule with the steps committed by a rolling window."""
        for key, window_values in values.items():
            series = self._component_schedule.setdefault(key, {}).setdefault(
                "baseline", FastSeries(index=self.index, value=float("nan"))
            )
            series.iloc[window_start : window_start + len(window_values)] = (
                window_values
            )

    def get_component_schedule(self, start: datetime, end: datetime) -> list[dict]:
        """Per-technology planned schedule of the unit between *start* and *end* (inclusive).

        Returns:
            list[dict]: One entry per technology and variable with the keys ``unit``,
            ``technology``, ``variable``, ``carrier``, ``direction``,
            ``unit_of_measure``, ``time`` and the arrays ``baseline`` and ``flex``.
            ``flex`` is NaN as long as no flexible operation was determined.
        """
        dispatch = []
        times = self.index.get_date_list(start, end)
        not_determined = FastSeries(index=self.index, value=float("nan"))
        for (technology, variable), modes in getattr(
            self, "_component_schedule", {}
        ).items():
            carrier, direction, unit_of_measure = self._schedule_variable_meta(
                technology, variable
            )
            entry = {
                "unit": self.id,
                "technology": technology,
                "variable": variable,
                "carrier": carrier,
                "direction": direction,
                "unit_of_measure": unit_of_measure,
                "time": times,
            }
            for mode in ("baseline", "flex"):
                entry[mode] = modes.get(mode, not_determined).loc[start:end]
            dispatch.append(entry)
        return dispatch


# ----------------------------------------------------------------------
# Metadata registries for the DSM dispatch output
# ----------------------------------------------------------------------

# Name of the pseudo technology under which unit-level (model) series such as
# ``total_power_input`` or ``variable_cost`` appear in the DSM dispatch output.
UNIT_LEVEL_TECHNOLOGY = "unit"

# Metadata of the schedule variables written to the ``dsm_schedule`` output:
# variable name -> (carrier, direction, unit of measure). ``direction`` is one of
# ``in`` (consumed by the technology), ``out`` (produced), ``state`` (storage
# level), ``cost`` or ``price``. Variables that are not listed here are exported
# with empty metadata.
SCHEDULE_VARIABLE_META = {
    # electricity
    "power_in": ("electricity", "in", "MW"),
    "aux_power": ("electricity", "in", "MW"),
    "power": ("electricity", "out", "MW"),
    "charge": ("electricity", "in", "MW"),
    "discharge": ("electricity", "out", "MW"),
    "usage": ("electricity", "out", "MW"),
    "soc": ("electricity", "state", "MWh"),
    "total_power_input": ("electricity", "in", "MW"),
    "load_shift_pos": ("electricity", "in", "MW"),
    "load_shift_neg": ("electricity", "out", "MW"),
    "profile_dev_pos": ("electricity", "in", "MW"),
    "profile_dev_neg": ("electricity", "out", "MW"),
    # heat
    "heat_out": ("heat", "out", "MW"),
    "cumulative_thermal_output": ("heat", "out", "MWh"),
    "external_heat_in": ("heat", "in", "MW"),
    "effective_heat_in": ("heat", "in", "MW"),
    # fuels
    "natural_gas_in": ("natural_gas", "in", "MW"),
    "coal_in": ("coal", "in", "MW"),
    # aggregate of natural_gas_in + coal_in; do not add it to the fuel inputs again
    "fossil_in": ("fossil", "in", "MW"),
    "hydrogen_in": ("hydrogen", "in", "MW"),
    "hydrogen_gas_in": ("hydrogen", "in", "MW"),
    "hydrogen_out": ("hydrogen", "out", "MW"),
    "cumulative_hydrogen_output": ("hydrogen", "out", "MWh"),
    # materials
    "iron_ore_in": ("iron_ore", "in", "t"),
    "dri_input": ("dri", "in", "t"),
    "dri_output": ("dri", "out", "t"),
    "steel_output": ("steel", "out", "t"),
    "lime_demand": ("lime", "in", "t"),
    "material_input": ("material", "in", "t"),
    "material_output": ("material", "out", "t"),
    "raw_meal_out": ("material", "out", "t"),
    "clinker_out": ("material", "out", "t"),
    "clinker_rate": ("material", "out", "t"),
    # emissions
    "co2_emission": ("co2", "out", "t"),
    "co2_process": ("co2", "out", "t"),
    "co2_energy": ("co2", "out", "t"),
    # costs and prices
    "operating_cost": ("", "cost", "EUR"),
    "variable_cost": ("", "cost", "EUR"),
    "electricity_price": ("electricity", "price", "EUR/MWh"),
}

# Storage components share the variable names ``charge``, ``discharge`` and
# ``soc`` across carriers, so their metadata depends on the component class.
COMPONENT_VARIABLE_META = {
    "ThermalStorage": {
        "charge": ("heat", "in", "MW"),
        "discharge": ("heat", "out", "MW"),
        "soc": ("heat", "state", "MWh"),
    },
    "HydrogenBufferStorage": {
        "charge": ("hydrogen", "in", "MW"),
        "discharge": ("hydrogen", "out", "MW"),
        "soc": ("hydrogen", "state", "MWh"),
    },
    "SeasonalHydrogenStorage": {
        "charge": ("hydrogen", "in", "MW"),
        "discharge": ("hydrogen", "out", "MW"),
        "soc": ("hydrogen", "state", "MWh"),
    },
    "DRIStorage": {
        "charge": ("dri", "in", "t"),
        "discharge": ("dri", "out", "t"),
        "soc": ("dri", "state", "t"),
    },
}
