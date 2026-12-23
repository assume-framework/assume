# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
import math
from datetime import datetime, timedelta
from functools import lru_cache

import numpy as np

from assume.common.base import MinMaxStrategy, SupportsMinMax
from assume.common.exceptions import ValidationError
from assume.common.fast_pandas import FastSeries
from assume.common.forecaster import PowerplantForecaster
from assume.common.utils import convert_ramp_to_timestep

logger = logging.getLogger(__name__)


class PowerPlant(SupportsMinMax):
    """
    A class for a power plant unit.

    Args:
        id (str): The ID of the storage unit.
        unit_operator (str): The operator of the unit.
        technology (str): The technology of the unit.
        bidding_strategies (dict[str, MinMaxChargeStrategy]): The bidding strategies of the unit.
        forecaster (Forecaster): A forecaster used to get key variables such as fuel or electricity prices.
        max_power (float): The maximum power output capacity of the power plant in MW.
        min_power (float, optional): The minimum power output capacity of the power plant in MW. Defaults to 0.0 MW.
        efficiency (float, optional): The efficiency of the power plant in converting fuel to electricity. Defaults to 1.0.
        additional_cost (float, optional): Additional costs associated with power generation, in EUR/MWh. Defaults to 0.
        partial_load_eff (bool, optional): Does the efficiency vary at part loads? Defaults to False.
        fuel_type (str, optional): The type of fuel used by the power plant for power generation. Defaults to "others".
        emission_factor (float, optional): The emission factor associated with the power plant's fuel type (tons of CO2 emissions per MWh). Defaults to 0.0.
        ramp_up (Union[float, None], optional): The ramp-up rate (positive, in MW/min) of the power plant, indicating how quickly it can increase power output. Defaults to None.
        ramp_down (Union[float, None], optional): The ramp-down rate (positive, in MW/min) of the power plant, indicating how quickly it can decrease power output. Defaults to None.
        hot_start_cost (float, optional): The cost of a hot start, where the power plant is restarted after a recent shutdown. Defaults to 0.
        warm_start_cost (float, optional): The cost of a warm start, where the power plant is restarted after a moderate downtime. Defaults to 0.
        cold_start_cost (float, optional): The cost of a cold start, where the power plant is restarted after a prolonged downtime. Defaults to 0.
        min_operating_time (float, optional): The minimum time in hours the power plant has to run once started, e.g. 1.5. Rounded up to whole simulation time steps. Defaults to 1.
        min_down_time (float, optional): The minimum time in hours the power plant has to stay off after a shutdown, e.g. 0.5. Rounded up to whole simulation time steps. Defaults to 1.
        downtime_hot_start (float, optional): The longest downtime in hours after which a start is still a hot start, e.g. 2.5. Rounded down to whole simulation time steps. Defaults to 0.
        downtime_warm_start (float, optional): The longest downtime in hours after which a start is still a warm start, longer downtimes are cold starts. Rounded down to whole simulation time steps. Defaults to 0.
        max_heat_extraction (float, optional): The maximum amount of heat that the power plant can extract for external use, in some suitable unit. Defaults to 0.
        location (Tuple[float, float], optional): The geographical coordinates (latitude and longitude) of the power plant's location. Defaults to (0.0, 0.0).
        node (str, optional): The identifier of the electrical bus or network node to which the power plant is connected. Defaults to "node0".
        **kwargs (dict, optional): Additional keyword arguments to be passed to the base class. Defaults to {}.
    """

    def __init__(
        self,
        id: str,
        unit_operator: str,
        technology: str,
        bidding_strategies: dict[str, MinMaxStrategy],
        forecaster: PowerplantForecaster,
        max_power: float,
        min_power: float = 0.0,
        efficiency: float = 1.0,
        additional_cost: float = 0.0,
        partial_load_eff: bool = False,
        fuel_type: str = "others",
        emission_factor: float = 0.0,
        ramp_up: float | None = None,
        ramp_down: float | None = None,
        hot_start_cost: float = 0,
        warm_start_cost: float = 0,
        cold_start_cost: float = 0,
        min_operating_time: float = 1,  # hours
        min_down_time: float = 1,  # hours
        downtime_hot_start: float = 0,  # hours
        downtime_warm_start: float = 0,  # hours
        max_heat_extraction: float = 0,
        location: tuple[float, float] = (0.0, 0.0),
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
            location=location,
            **kwargs,
        )

        if not isinstance(forecaster, PowerplantForecaster):
            raise ValueError(
                f"forecaster must be of type {PowerplantForecaster.__name__}"
            )

        if min_power < 0:
            raise ValidationError(
                message=f"{min_power=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="min_power",
            )
        if max_power < 0:
            raise ValidationError(
                message=f"{max_power=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="max_power",
            )
        if min_power > max_power:
            raise ValidationError(
                message=f"{min_power=} must be <= {max_power=} for unit {self.id}",
                id=self.id,
                field="min_power",
            )
        if efficiency < 0:
            raise ValidationError(
                message=f"{efficiency=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="efficiency",
            )
        if emission_factor < 0:
            raise ValidationError(
                message=f"{emission_factor=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="emission_factor",
            )
        if max_heat_extraction < 0:
            raise ValidationError(
                message=f"{max_heat_extraction=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="max_heat_extraction",
            )
        self.max_power = max_power
        self.min_power = min_power
        self.efficiency = efficiency
        self.additional_cost = additional_cost
        self.partial_load_eff = partial_load_eff
        self.fuel_type = fuel_type
        self.emission_factor = emission_factor
        self.max_heat_extraction = max_heat_extraction
        self.hot_start_cost = hot_start_cost * max_power
        self.warm_start_cost = warm_start_cost * max_power
        self.cold_start_cost = cold_start_cost * max_power

        # check ramping enabled
        self.ramp_down = None if ramp_down == 0 else ramp_down
        self.ramp_up = None if ramp_up == 0 else ramp_up

        # the ramping rates are given in MW/min, but handled in MW/timestep for the simulation.
        self.ramp_down = convert_ramp_to_timestep(self.ramp_down, self.index.freq)
        self.ramp_up = convert_ramp_to_timestep(self.ramp_up, self.index.freq)

        # the operating times are given in hours, but handled in whole time steps of the index.
        # Minimum times are rounded up, start thresholds are rounded down.
        hours_to_steps = timedelta(hours=1) / self.index.freq

        if min_operating_time < 0:
            raise ValidationError(
                message=f"{min_operating_time=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="min_operating_time",
            )
        self.min_operating_time = math.ceil(min_operating_time * hours_to_steps)
        if min_down_time < 0:
            raise ValidationError(
                message=f"{min_down_time=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="min_down_time",
            )
        self.min_down_time = math.ceil(min_down_time * hours_to_steps)
        if downtime_hot_start < 0:
            raise ValidationError(
                message=f"{downtime_hot_start=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="downtime_hot_start",
            )
        if downtime_warm_start < 0:
            raise ValidationError(
                message=f"{downtime_warm_start=} must be >= 0 for unit {self.id}",
                id=self.id,
                field="downtime_warm_start",
            )
        # a warm start threshold of 0 means there is no warm start tier
        if 0 < downtime_warm_start < downtime_hot_start:
            raise ValidationError(
                message=f"{downtime_warm_start=} must be >= {downtime_hot_start=} for unit {self.id}, or 0 to skip warm starts",
                id=self.id,
                field="downtime_warm_start",
            )
        self.downtime_hot_start = math.floor(downtime_hot_start * hours_to_steps)
        self.downtime_warm_start = math.floor(downtime_warm_start * hours_to_steps)

        self.marginal_cost = self.calc_simple_marginal_cost()

    def execute_current_dispatch(
        self,
        start: datetime,
        end: datetime,
    ) -> np.ndarray:
        """
        Executes the current dispatch of the unit based on the provided timestamps.

        The dispatch is only executed, if it is in the constraints given by the unit.
        Returns the volume of the unit within the given time range.

        Args:
            start (pandas.Timestamp): The start time of the dispatch.
            end (pandas.Timestamp): The end time of the dispatch.

        Returns:
            np.ndarray: The volume of the unit within the given time range.
        """
        start = max(start, self.index.start)

        max_power_values = self.forecaster.availability.loc[start:end] * self.max_power

        for t, max_power in zip(self.index[start:end], max_power_values):
            current_power = self.outputs["energy"].at[t]
            previous_power = self.get_output_before(t)
            op_time = self.get_operation_time(t)

            current_power = self.calculate_ramp(
                op_time, previous_power, current_power, available_power=max_power
            )

            if current_power > 0:
                current_power = max(current_power, self.min_power)

            self.outputs["energy"].at[t] = current_power

        return self.outputs["energy"].loc[start:end]

    def calc_simple_marginal_cost(
        self,
    ) -> FastSeries:
        """
        Calculates the marginal cost of the unit (simple method) and returns the marginal cost of the unit.

        Returns:
            pandas.Series: The marginal cost of the unit.
        """
        fuel_price = self.forecaster.get_price(self.fuel_type)
        co2_price = self.forecaster.get_price("co2")
        marginal_cost = (
            fuel_price / self.efficiency
            + co2_price * self.emission_factor / self.efficiency
            + self.additional_cost
        )

        return marginal_cost

    @lru_cache(maxsize=256)
    def calc_marginal_cost_with_partial_eff(
        self,
        power_output: float,
        timestep: datetime,
    ) -> float:
        """
        Calculates the marginal cost of the unit based on power output and timestamp, considering partial efficiency.
        Returns the marginal cost of the unit.

        Args:
            power_output (float): The power output of the unit.
            timestep (datetime.datetime): The timestamp of the unit.

        Returns:
            float: The marginal cost of the unit at the given timestamp.
        """
        fuel_price = self.forecaster.get_price(self.fuel_type).at[timestep]

        capacity_ratio = power_output / self.max_power

        if self.fuel_type in ["lignite", "hard coal"]:
            eta_loss = (
                0.095859 * (capacity_ratio**4)
                - 0.356010 * (capacity_ratio**3)
                + 0.532948 * (capacity_ratio**2)
                - 0.447059 * capacity_ratio
                + 0.174262
            )

        elif self.fuel_type == "combined cycle gas turbine":
            eta_loss = (
                0.178749 * (capacity_ratio**4)
                - 0.653192 * (capacity_ratio**3)
                + 0.964704 * (capacity_ratio**2)
                - 0.805845 * capacity_ratio
                + 0.315584
            )

        elif self.fuel_type == "open cycle gas turbine":
            eta_loss = (
                0.485049 * (capacity_ratio**4)
                - 1.540723 * (capacity_ratio**3)
                + 1.899607 * (capacity_ratio**2)
                - 1.251502 * capacity_ratio
                + 0.407569
            )

        else:
            eta_loss = 0

        efficiency = self.efficiency - eta_loss
        co2_price = self.forecaster.get_price("co2").at[timestep]

        marginal_cost = (
            fuel_price / efficiency
            + co2_price * self.emission_factor / efficiency
            + self.additional_cost
        )

        return marginal_cost

    def get_available_power(self, start: datetime, end: datetime) -> float:
        """
        Returns the lowest available power in the given period, reduced by outages and deratings.

        Args:
            start (datetime.datetime): The start of the period.
            end (datetime.datetime): The end of the period (exclusive).

        Returns:
            float: The available power.
        """
        availability = self.forecaster.availability.loc[start : end - self.index.freq]
        return availability.min() * self.max_power

    def get_free_power(self, start: datetime, end: datetime) -> float:
        """
        Returns the available power for the first time step of the given period, reduced if
        less power is free on top of the sold schedule in one of the other time steps.

        Args:
            start (datetime.datetime): The start of the period.
            end (datetime.datetime): The end of the period (exclusive).

        Returns:
            float: The available power.
        """
        time_steps = slice(start, end - self.index.freq)
        available_power = self.forecaster.availability.loc[time_steps] * self.max_power
        sold_power = self.outputs["energy"].loc[time_steps]
        if len(sold_power) == 1:
            return available_power[0]
        return sold_power[0] + (available_power - sold_power).min()

    def calculate_min_max_power(
        self, start: datetime, end: datetime, product_type="energy"
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculates the additional minimum and maximum power output.

        "Additional" means relative to the already-committed power, e.g. at other markets.
        Considers heat demand, positive capacity reserve (capacity_pos reduces headroom),
        and negative capacity reserve (capacity_neg raises the minimum obligation).

        Args:
            start (datetime): The start time of the dispatch.
            end (datetime): The end time of the dispatch (exclusive).
            product_type (str, optional): The product type. Defaults to "energy".

        Returns:
            tuple[np.ndarray, np.ndarray]: The additional minimum and maximum power output of the unit.

        Note:
            The calculation does not include ramping constraints and can be used for arbitrary start times in the future.
            Ramping constraints can be applied afterwards via calculate_ramp().
        """
        # end includes the end of the last product, to get the last products' start time we deduct the frequency once
        end_excl = end - self.index.freq

        current_power = self.outputs["energy"].loc[start:end_excl]
        heat_demand = self.outputs["heat"].loc[start:end_excl]
        capacity_pos = self.outputs["capacity_pos"].loc[start:end_excl]
        capacity_neg = self.outputs["capacity_neg"].loc[start:end_excl]

        availability = self.forecaster.availability.loc[start:end_excl]
        available_power = availability * self.max_power

        # check if available power is larger than max_power and raise an error if so
        if (available_power > self.max_power).any():
            raise ValidationError(
                message=f"Available power is larger than max_power for unit {self.id} at time {start}.",
                id=self.id,
                field="availability",
            )

        # subtract positive reserve commitment and already-dispatched current_power from available power
        max_power = available_power - capacity_pos - current_power

        # warn if previous dispatch exceeded available power
        if (max_power < 0).any():
            logger.warning(
                f"Unit {self.id}: previous dispatch exceeded available power between {start} and {end}. Limiting additional power to 0."
            )
        # additional power can never be negative
        max_power = max_power.clip(min=0)

        # actual minimum is technical minimum + negative reserve obligation - already dispatched current_power
        min_power = self.min_power + capacity_neg - current_power
        # must also cover any heat demand not yet met by current_power
        # clip to 0: negative values mean current_power already covers heat demand fully
        heat_demand_still_needed = (heat_demand - current_power).clip(min=0)
        min_power = min_power.clip(min=heat_demand_still_needed)

        # if additional max_power is below the technical minimum, the unit cannot run at all
        infeasible = max_power < min_power
        min_power[infeasible] = 0
        max_power[infeasible] = 0

        return min_power, max_power

    def calculate_marginal_cost(self, start: datetime, power: float) -> float:
        """
        Calculates the marginal cost of the unit based on the provided start time and power output and returns it.
        Returns the marginal cost of the unit.

        Args:
            start (datetime.datetime): The start time of the dispatch.
            power (float): The power output of the unit.

        Returns:
            float: The marginal cost of the unit.
        """
        # if marginal costs already exists, return it
        if self.marginal_cost is not None:
            return (
                self.marginal_cost[start]
                if len(self.marginal_cost) > 1
                else self.marginal_cost
            )
        # if not, calculate it
        else:
            return self.calc_marginal_cost_with_partial_eff(
                power_output=power,
                timestep=start,
            )

    def as_dict(self) -> dict:
        """
        Returns the attributes of the unit as a dictionary, including specific attributes.

        Returns:
            dict: The attributes of the unit as a dictionary.
        """
        unit_dict = super().as_dict()
        unit_dict.update(
            {
                "max_power": self.max_power,
                "min_power": self.min_power,
                "emission_factor": self.emission_factor,
                "efficiency": self.efficiency,
                "fuel_type": self.fuel_type,
                "max_heat_extraction": self.max_heat_extraction,
                "hot_start_cost": self.hot_start_cost,
                "warm_start_cost": self.warm_start_cost,
                "cold_start_cost": self.cold_start_cost,
                "unit_type": "power_plant",
            }
        )

        return unit_dict
