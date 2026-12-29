# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from assume.common.exceptions import ValidationError
from assume.common.fast_pandas import FastIndex, FastSeries
from assume.common.forecaster import UnitForecaster
from assume.common.market_objects import MarketConfig, Orderbook, Product

logger = logging.getLogger(__name__)


class BaseStrategy:
    pass


class BaseUnit:
    """
    A base class for a unit. This class is used as a foundation for all units.

    Args:
        id (str): The ID of the unit.
        unit_operator (str): The operator of the unit.
        technology (str): The technology of the unit.
        bidding_strategies (dict[str, BaseStrategy]): The bidding strategies of the unit.
        forecaster (Forecaster, optional): The forecast of the unit. Defaults to None.
        node (str, optional): The node of the unit. Defaults to "".
        location (tuple[float, float], optional): The location of the unit. Defaults to (0.0, 0.0).
        **kwargs: Additional keyword arguments.

    """

    def __init__(
        self,
        id: str,
        unit_operator: str,
        technology: str,
        bidding_strategies: dict[str, BaseStrategy],
        forecaster: UnitForecaster,
        node: str = "node0",
        location: tuple[float, float] = (0.0, 0.0),
        **kwargs,
    ):
        self.id = id
        self.unit_operator = unit_operator
        self.technology = technology
        self.bidding_strategies: dict[str, BaseStrategy] = bidding_strategies
        self.forecaster = forecaster
        self.index: FastIndex = forecaster.index

        self.node = node
        self.location = location

        self.outputs = defaultdict(lambda: FastSeries(value=0.0, index=self.index))
        # series does not like to convert from tensor to float otherwise

        self.avg_op_time = 0
        self.total_op_time = 0

    def calculate_bids(
        self,
        market_config: MarketConfig,
        product_tuples: list[tuple],
    ) -> Orderbook:
        """
        Calculates the bids for the next time step.

        Args:
            market_config (MarketConfig): The market configuration.
            product_tuples (list[tuple]): The product tuples.

        Returns:
            Orderbook: The bids.

        Raises:
            KeyError: If the product type is not found in the bidding strategies.

        """

        if market_config.market_id not in self.bidding_strategies:
            return []

        bids = self.bidding_strategies[market_config.market_id].calculate_bids(
            unit=self,
            market_config=market_config,
            product_tuples=product_tuples,
        )
        # TODO one should make sure to use valid bidding strategies
        for i, _ in enumerate(bids):
            bids[i].update(
                {
                    field: None
                    for field in market_config.additional_fields
                    if field not in bids[i].keys()
                }
            )

        return bids

    def calculate_marginal_cost(self, start: datetime, power: float) -> float:
        """
        Calculates the marginal cost for the given power.`

        Args:
            start (datetime.datetime): The start time of the dispatch.
            power (float): The power output of the unit.

        Returns:
            float: The marginal cost for the given power.

        """
        return 0

    def set_dispatch_plan(
        self,
        marketconfig: MarketConfig,
        orderbook: Orderbook,
    ) -> None:
        """
        Iterates through the orderbook, adding the accepted volumes to the corresponding time slots
        in the dispatch plan.

        Args:
            marketconfig (MarketConfig): The market configuration.
            orderbook (Orderbook): The orderbook.

        """

        product_type = marketconfig.product_type
        for order in orderbook:
            start = order["start_time"]
            end = order["end_time"]
            # end includes the end of the last product, to get the last products' start time we deduct the frequency once
            end_excl = end - self.index.freq

            # Determine the added volume
            if isinstance(order["accepted_volume"], dict):
                added_volume = list(order["accepted_volume"].values())
            else:
                added_volume = order["accepted_volume"]
            self.outputs[product_type].loc[start:end_excl] += added_volume

            # Get the accepted price and store it in the outputs
            if isinstance(order["accepted_price"], dict):
                accepted_price = list(order["accepted_price"].values())
            else:
                accepted_price = order["accepted_price"]
            self.outputs[f"{product_type}_accepted_price"].loc[start:end_excl] = (
                accepted_price
            )

    def calculate_cashflow_and_reward(
        self,
        marketconfig: MarketConfig,
        orderbook: Orderbook,
    ) -> None:
        """
        Calculates the cashflow and the reward for the given unit.

        Args:
            marketconfig (MarketConfig): The market configuration.
            orderbook (Orderbook): The orderbook.
        """

        product_type = marketconfig.product_type
        self.calculate_cashflow(product_type, orderbook)

        self.bidding_strategies[marketconfig.market_id].calculate_reward(
            unit=self,
            marketconfig=marketconfig,
            orderbook=orderbook,
        )

    def calculate_generation_cost(
        self, start: datetime, end: datetime, product_type: str
    ) -> None:
        """
        Calculates the generation cost for a specific product type within the given time range.

        Like label-based slicing in pandas, both start and end are inclusive.
        A start between two index steps is rounded up to the next step.

        Args:
            start (datetime.datetime): The start time for the calculation (inclusive).
            end (datetime.datetime): The end time for the calculation (inclusive).
            product_type (str): The type of product for which the generation cost is to be calculated.
        """

        start = max(start, self.index.start)

        # Adjusted code for accessing product data and mapping over the index
        product_data = self.outputs[product_type].loc[start:end]

        marginal_costs = [
            self.calculate_marginal_cost(t, product_data[idx])
            for idx, t in enumerate(self.index[start:end])
        ]
        generation_costs = np.abs(marginal_costs * product_data)
        self.outputs[f"{product_type}_generation_costs"].loc[start:end] = (
            generation_costs
        )

    def calculate_costs(self, start: datetime, end: datetime) -> None:
        """
        Calculates the generation, start-up and total costs of the executed dispatch.

        Args:
            start (datetime.datetime): The start time for the calculation.
            end (datetime.datetime): The end time for the calculation.
        """
        self.calculate_generation_cost(start, end, "energy")

        start = max(start, self.index.start)
        energy = self.outputs["energy"].loc[start:end]
        starting_costs = np.zeros(len(energy))
        for i, t in enumerate(self.index[start:end]):
            previous = energy[i - 1] if i > 0 else self.get_output_before(t)
            if energy[i] != 0 and previous == 0:
                op_time = self.get_operation_time(t)
                if op_time < 0:
                    starting_costs[i] = self.get_starting_costs(op_time)
        self.outputs["starting_costs"].loc[start:end] = starting_costs

        self.outputs["total_costs"].loc[start:end] = (
            self.outputs["energy_generation_costs"].loc[start:end]
            + self.outputs["starting_costs"].loc[start:end]
        )

    def execute_current_dispatch(
        self,
        start: datetime,
        end: datetime,
    ) -> np.ndarray:
        """
        Checks if the total dispatch plan is feasible.

        This method checks if the market feedback is feasible for the given unit and sets the closest dispatch if not.
        The end parameter should be inclusive.

        Args:
            start: The start time of the dispatch.
            end: The end time of the dispatch.

        Returns:
            The volume of the unit within the given time range.
        """
        return self.outputs["energy"].loc[start:end]

    def get_output_before(self, dt: datetime, product_type: str = "energy") -> float:
        """
        Returns output before the given datetime.

        If the datetime is before the start of the index and thereby before the start of the simulation, 0 is returned.

        Args:
            dt: The datetime.
            product_type: The product type (default is "energy").

        Returns:
            The output before the given datetime.
        """
        if dt - self.index.freq < self.index.start:
            # before start of index: the unit is assumed to be off
            return 0
        else:
            return self.outputs[product_type].at[dt - self.index.freq]

    def as_dict(self) -> dict[str, str | int]:
        """
        Returns a dictionary representation of the unit.

        Returns:
            A dictionary representation of the unit.
        """
        return {
            "id": self.id,
            "technology": self.technology,
            "unit_operator": self.unit_operator,
            "node": self.node,
            "unit_type": "base_unit",
        }

    def calculate_cashflow(self, product_type: str, orderbook: Orderbook):
        """
        Calculates the cashflow for the given product type.

        Args:
            product_type: The product type.
            orderbook: The orderbook.
        """
        for order in orderbook:
            start = order["start_time"]
            end = order["end_time"]
            # end includes the end of the last product, to get the last products' start time we deduct the frequency once
            end_excl = end - self.index.freq

            if isinstance(order["accepted_volume"], dict):
                cashflow = np.array(
                    [
                        float(order["accepted_price"][i] * order["accepted_volume"][i])
                        for i in order["accepted_volume"].keys()
                    ]
                )
            else:
                cashflow = float(
                    order.get("accepted_price", 0) * order.get("accepted_volume", 0)
                )

            elapsed_intervals = (end - start) / self.index.freq
            self.outputs[f"{product_type}_cashflow"].loc[start:end_excl] += (
                cashflow * elapsed_intervals
            )

    def get_starting_costs(self, op_time: int) -> float:
        """
        Returns the costs if start-up is planned.

        Args:
            op_time: Operation time in time steps running from get_operation_time.

        Returns:
            Start-up costs.
        """
        return 0

    def get_operation_time(self, start: datetime) -> int:
        """
        Returns the time the unit is operating (positive) or shut down (negative).

        Args:
            start (datetime.datetime): The start time.

        Returns:
            int: The operation time as a positive integer if operating, or negative if shut down.
        """
        # no operation tracking if not overwritten, so units like storages book no start-up costs yet
        return 0


class SupportsMinMax(BaseUnit):
    """
    Base class used for units supporting continuous dispatch and without energy storage.
    This class is best to be used as foundation for classes of power plants and similar units.
    """

    min_power: float
    max_power: float
    ramp_down: float = None
    ramp_up: float = None
    efficiency: float
    emission_factor: float
    # in whole time steps of the index, converted from hours by the unit:
    # minimum times are rounded up, as they are "at least" values, and
    # downtime thresholds are rounded down, as they are "up to" values
    min_operating_time: int = 0
    min_down_time: int = 0
    downtime_hot_start: int = 0
    downtime_warm_start: int = 0
    hot_start_cost: float = 0
    warm_start_cost: float = 0
    cold_start_cost: float = 0

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        bidding_strategies: dict[str, BaseStrategy] = kwargs["bidding_strategies"]
        for strategy in bidding_strategies.values():
            if not isinstance(strategy, MinMaxStrategy):
                raise ValueError(f"strategy {strategy} is not a MinMaxStrategy!")

    def calculate_min_max_power(
        self, start: datetime, end: datetime, product_type: str = "energy"
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculates the min and max power for the given time period.

        Args:
            start (datetime.datetime): The start time of the dispatch.
            end (datetime.datetime): The end time of the dispatch.
            product_type (str): The product type of the unit.

        Returns:
            tuple[np.ndarray, np.ndarray]: The min and max power for the given time period.
        """

    def calculate_product_min_max_power(
        self, product_tuples: list[Product], product_type: str = "energy"
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculates the min and max power for each product instead of each time step.

        A product can be longer than a time step. Its volume is constant, so it has to be
        feasible in all time steps of the product.

        Args:
            product_tuples (list[Product]): The products, sorted by time.
            product_type (str): The product type of the unit.

        Returns:
            tuple[np.ndarray, np.ndarray]: The min and max power for each product.
        """
        begin = product_tuples[0][0]
        end = max(product[1] for product in product_tuples)
        min_power, max_power = self.calculate_min_max_power(begin, end, product_type)
        freq = self.index.freq
        if end - begin == len(product_tuples) * freq and all(
            product[1] - product[0] == freq for product in product_tuples
        ):
            # one product for each time step
            return min_power, max_power

        product_min, product_max = [], []
        for product in product_tuples:
            first = round((product[0] - begin) / freq)
            last = round((product[1] - begin) / freq)
            if first >= len(max_power):
                # the product starts after the end of the simulation
                break
            minimum, maximum = self._aggregate_min_max_power(
                min_power[first:last], max_power[first:last]
            )
            product_min.append(minimum)
            product_max.append(maximum)
        return np.array(product_min), np.array(product_max)

    def _aggregate_min_max_power(
        self, min_power: np.ndarray, max_power: np.ndarray
    ) -> tuple[float, float]:
        """
        Aggregates the min and max power of the time steps of one product.

        Args:
            min_power (np.ndarray): The min power of each time step.
            max_power (np.ndarray): The max power of each time step.

        Returns:
            tuple[float, float]: The min and max power which are feasible in all time steps.
        """
        minimum, maximum = min_power.max(), max_power.min()
        if maximum < minimum:
            return 0, 0
        return minimum, maximum

    def get_last_output(self, start: datetime, end: datetime) -> float:
        """
        Returns the energy output in the last time step of the given period.

        Args:
            start (datetime.datetime): The start of the period.
            end (datetime.datetime): The end of the period (exclusive).

        Returns:
            float: The output in the last time step.
        """
        return self.outputs["energy"].loc[start : end - self.index.freq][-1]

    def get_available_power(self, start: datetime, end: datetime) -> float:
        """
        Returns the lowest available power in the given period, e.g. reduced by an outage.

        Args:
            start (datetime.datetime): The start of the period.
            end (datetime.datetime): The end of the period (exclusive).

        Returns:
            float: The available power. Infinite if the unit has no outages or deratings.
        """
        return math.inf

    def get_free_power(self, start: datetime, end: datetime) -> float:
        """
        Returns the available power for the first time step of the given period, reduced if
        less power is free on top of the sold schedule in one of the other time steps.

        Used as available_power in calculate_ramp for a volume which is constant in the period.

        Args:
            start (datetime.datetime): The start of the period.
            end (datetime.datetime): The end of the period (exclusive).

        Returns:
            float: The available power. Infinite if the unit has no outages or deratings.
        """
        return self.get_available_power(start, end)

    def calculate_ramp(
        self,
        op_time: int,
        previous_power: float,
        requested_power: float,
        current_power: float = 0,
        available_power: float = math.inf,
    ) -> float:
        """
        Corrects the possible power to offer according to ramping restrictions.

        Args:
            op_time (int): The operation time.
            previous_power (float): The previous power output of the unit.
            requested_power (float): The planned power offer of the unit, additional to current_power.
            current_power (float): The power already sold for this time, e.g. at other markets.
            available_power (float): The available power from get_available_power. An outage or
                derating overrides the ramp rates and the minimum operating time.

        Returns:
            float: The corrected possible power to offer according to ramping restrictions.
        """
        # was off before, but should be on now and min_down_time is not reached
        if requested_power > 0 and op_time < 0 and op_time > -self.min_down_time:
            requested_power = 0
        # was on before, but should be off now and min_operating_time is not reached
        # the unit is only off if nothing is sold already, as requested_power is additional
        elif (
            requested_power == 0
            and current_power == 0
            and op_time > 0
            and op_time < self.min_operating_time
        ):
            requested_power = self.min_power

        if requested_power == 0:
            # the unit is off or keeps its sold schedule
            return requested_power

        # ramp up constraint
        # max_power + current_power < previous_power + unit.ramp_up
        if self.ramp_up is not None:
            requested_power = min(
                requested_power,
                previous_power + self.ramp_up - current_power,
                self.max_power - current_power,
            )
        # ramp down constraint
        # min_power + current_power > previous_power - unit.ramp_down
        if self.ramp_down is not None:
            requested_power = max(
                requested_power,
                previous_power - self.ramp_down - current_power,
                self.min_power - current_power,
            )

        # the unit cannot run at all below min_power
        if available_power < self.min_power:
            available_power = 0
        return min(requested_power, max(available_power - current_power, 0))

    def get_max_lookback_op_time(self) -> int:
        """
        Returns the number of time steps the operation time looks back.

        The window covers the longest of the minimum operating time, the minimum down
        time and the hot and warm start thresholds, plus one step for the thresholds. This
        way a downtime longer than the warm start threshold can be told apart from a
        warm start and is charged as a cold start.

        Returns:
            int: The lookback window in time steps.
        """
        return math.ceil(
            max(
                self.min_operating_time,
                self.min_down_time,
                self.downtime_hot_start + 1,
                self.downtime_warm_start + 1,
                1,
            )
        )

    def get_operation_time(self, start: datetime) -> int:
        """
        Returns the time in simulation time steps the unit is operating (positive) or shut down (negative).

        The operation time is limited by the lookback window of
        :meth:`get_max_lookback_op_time`.

        Args:
            start (datetime.datetime): The start time.

        Returns:
            int: The operation time as a positive integer if operating, or negative if shut down.
        """
        max_time = self.get_max_lookback_op_time()
        begin = max(start - self.index.freq * max_time, self.index.start)
        end = start - self.index.freq

        # add consistent behavior at beginning of simulation
        if start <= self.index.start:
            # the unit is assumed to be off, consistent with get_output_before returning 0 for the same range
            # exceeds min_down_time and every start tier, so a start in the first time step is never blocked and is always booked as a cold start.
            initial_downtime = (
                max(
                    self.min_down_time,
                    self.downtime_hot_start,
                    self.downtime_warm_start,
                )
                + 1
            )
            return -initial_downtime

        # Check energy output in the defined time window, reversed for most recent state
        arr = (self.outputs["energy"].loc[begin:end] > 0)[::-1]

        # Determine initial state (off if the first period shows zero energy output)
        if len(arr) > 0:
            is_off = not arr[0]
        else:
            is_off = False
        run = 0

        # Count consecutive periods with the same status, break on change
        for val in arr:
            if val != (not is_off):  # Stop if the state changes
                break
            run += 1

        # Return positive time if operating, negative if shut down
        return -run if is_off else run

    def get_starting_costs(self, op_time: int) -> float:
        """
        Returns the start-up cost for the given operation time.
        If operation time is positive, the unit is running, so no start-up costs are returned.
        If operation time is negative, the unit is not running, so start-up costs are returned
        according to the start-up costs of the unit and the hot/warm/cold start times.

        Args:
            op_time (int): The operation time.

        Returns:
            float: The start-up costs depending on the down time.
        """
        if op_time > 0:
            # The unit is running, no start-up cost is needed
            return 0

        downtime = abs(op_time)

        # Check and return the appropriate start-up cost
        if downtime <= self.downtime_hot_start:
            return self.hot_start_cost

        if downtime <= self.downtime_warm_start:
            return self.warm_start_cost

        # If it exceeds warm start threshold, return cold start cost
        return self.cold_start_cost


class SupportsMinMaxCharge(BaseUnit):
    """
    Base Class used for units with energy storage.

    The volume is always the amount of energy which is put on (if positive) the market or (if negative) taken from the market.
    A demand does always have a negative volume - as it buys/consumes energy .
    A powerplant does always have a positive volume - as it produces energy.

    All charging related params are negative, as charging is a demand.
    This is special for SupportsMinMaxCharge as both charge and discharge is available.
    """

    initial_soc: float
    # float between 0 and 1 - initial state of charge
    min_power_charge: float
    # negative float - if this storage is charging, what is the minimum charging power (the negative non-zero power closest to zero) (resulting in negative current power)
    max_power_charge: float
    # negative float - if this storage is charging, what is the maximum charging power (resulting in negative current power)
    min_power_discharge: float
    # positive float - if this storage is discharging, what is the minimum output power
    max_power_discharge: float
    # positive float - if this storage is discharging, what is the maximum output power
    ramp_up_discharge: float | None
    # positive float - when discharging,
    ramp_down_discharge: float | None
    # positive float
    ramp_up_charge: float | None
    # negative
    ramp_down_charge: float | None
    # ramp_down_charge is negative
    simultaneous_charge_discharge_ramping: bool
    capacity: float
    efficiency_charge: float
    efficiency_discharge: float

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        bidding_strategies: dict[str, BaseStrategy] = kwargs["bidding_strategies"]
        for strategy in bidding_strategies.values():
            if not isinstance(strategy, MinMaxChargeStrategy):
                raise ValueError(f"strategy {strategy} is not a MinMaxChargeStrategy!")

        # outputs["soc"] is only valid up to here (inclusive), see ensure_soc
        self._soc_valid_until = self.index.start
        # what can be delivered of the plan in outputs["energy"], valid before _soc_valid_until
        self._delivered_power = np.zeros(len(self.index))

    def calculate_min_max_charge(
        self, start: datetime, end: datetime, soc: float = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculates the min and max charging power for the given time period.

        Args:
            start (datetime.datetime): The start time of the dispatch.
            end (datetime.datetime): The end time of the dispatch.
            soc (float, optional): The current state-of-charge (between 0 and 1). Defaults to None.

        Returns:
            tuple[np.ndarray, np.ndarray]: The min and max charging power for the given time period.
        """

    def calculate_min_max_discharge(
        self, start: datetime, end: datetime, soc: float = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Calculates the min and max discharging power for the given time period.

        Args:
            start (datetime.datetime): The start time of the dispatch.
            end (datetime.datetime): The end time of the dispatch.
            soc (float, optional): The current state-of-charge (between 0 and 1). Defaults to None.

        Returns:
            tuple[np.ndarray, np.ndarray]: The min and max discharging power for the given time period.
        """

    def calculate_ramp_discharge(
        self,
        previous_power: float,
        requested_power_discharge: float,
        current_power: float = 0,
    ) -> float:
        """
        Adjusts the discharging power to the ramping constraints.
        Given previous_power in the step before, we want to offer requested_power_discharge (positive or zero) to some market,
        while we already sold current_power on some other market.

        requested_power_discharge is a power level, not a change relative to another power level. Its sign indicates direction.
        This function checks if this amount is still feasible to sell.

        This function has two different behaviors, depending on the simultaneous_charge_discharge_ramping attribute of the unit, which incorporates different definitions of the ramping constraints:
        - If simultaneous_charge_discharge_ramping is True, the unit can ramp ramp_up_discharge + ramp_down_charge (or ramp_up_charge + ramp_down_discharge) in one time step. This technically necessitates that the charging ramp down takes place simultaneously with the discharging ramp up, which is physically only possible for separate turbines/pumps.
        - If simultaneous_charge_discharge_ramping is False, the unit cannot ramp charging and discharging at the same time, leading to a division of the ramping constraints.

        Args:
            previous_power (float): The previous power output of the unit.
            requested_power_discharge (float): The requested discharging power output of the unit (positive or zero).
            current_power (float, optional): The current power output of the unit already sold on another market. Defaults to 0.

        Returns:
            float: The feasible discharging power adjusted by current power commitments and limited by ramping constraints.
        """
        if requested_power_discharge < 0:
            raise ValidationError(
                message=f"{requested_power_discharge=} must be positive or zero for unit {self.id}",
                id=self.id,
                field="requested_power_discharge",
            )
        # 1. Can we switch to direction of requested power?
        # previously charging (previous_power < 0) wants to go to discharging (requested_power_discharge > 0) - but must first check if switching to discharging in one time step is even possible
        # if storage was charging before we need to check if we can ramp back to zero, this holds independent of the simultaneous_charge_discharge_ramping attribute
        if (
            previous_power < 0
            and self.ramp_down_charge is not None
            and previous_power - self.ramp_down_charge - current_power < 0
            # current_power is included here, for multi-market settings.
            # example (previous_power = -60, ramp_down_charge = -50, so the least reachable charging is −10):
            # current_power	    Discharge bid	Total
            # −20	            10	            −10     --> "discharge" bid as in "charging less"
            # −10	            0	            −10
            # --> selling energy from market1 on market2 is the expected behavior in multi-market settings.
        ):
            # if we can not ramp back to 0, we can not discharge anything
            return 0

        # A true sign switch is handled by the net-ramp calculation below (cases with ramp_down_charge < previous_power).
        # If the previous charging power cannot reach zero, constrain this bid to keep the unavoidable residual charging power in the total output.
        # Only afterwards can the code treat the previous_power as 0 for the remaining ramp calculations.
        if (
            previous_power < 0
            and self.ramp_down_charge is not None
            and previous_power < self.ramp_down_charge
        ):
            requested_power_discharge = min(
                requested_power_discharge,
                previous_power - self.ramp_down_charge - current_power,
            )

        # 2. How do we switch to requested power?
        # 2.1 Allow for simultaneous charge and discharge ramping, if the unit is capable of this

        if self.simultaneous_charge_discharge_ramping:
            # disregard a max_net_ramping per timestep. If the unit wants to switch signs within one step, allow this
            # we can e.g. ramp_down_discharge from 50 to 0 and ramp_up_charge from 0 to -60 in one timestep

            # as we can ramp the charging to 0, we can assume that previous power = 0
            previous_power = max(previous_power, 0)

            # limit the highest possible discharge
            adjusted_power_discharge = min(
                requested_power_discharge, self.max_power_discharge - current_power
            )
            if self.ramp_up_discharge is not None:
                # limit to the ramp
                # what I had + how much I could - what I already sold
                ramp_limited_discharge = max(
                    previous_power + self.ramp_up_discharge - current_power, 0
                )
                adjusted_power_discharge = min(
                    adjusted_power_discharge, ramp_limited_discharge
                )

            # restrict only if ramping defined
            if self.ramp_down_discharge is not None:
                # what I had - ramp down = minimum_required
                minimum_required = previous_power - self.ramp_down_discharge
                # as I already provide current_power, need to at least offer minimum_required - current_power
                adjusted_power_discharge = max(
                    adjusted_power_discharge, minimum_required - current_power, 0
                )
            return adjusted_power_discharge

        # 2.2 No simultaneous charge and discharge
        # If simultaneous_charge_discharge_ramping is False, we are more restrictive, but sign switches are still allowed.
        # We need to check the net ramping to avoid units can ramp ~2x single ramp limits
        remaining_net_ramp = None
        if (
            previous_power < 0
            and self.ramp_down_charge is not None
            and previous_power - self.ramp_down_charge - current_power >= 0
            and self.ramp_up_discharge is not None
        ):
            # if we can ramp back to 0, we can discharge, but need to check the net ramping to avoid units can ramp ~2x single ramp limits
            # net_ramp is the average of the ramp down and ramp up, as we can not ramp down and up within the same timestep
            # could also be weighted average
            net_ramp = (abs(self.ramp_down_charge) + self.ramp_up_discharge) / 2
            utilized_net_ramp = abs(previous_power)  # positive
            remaining_net_ramp = (
                (net_ramp - utilized_net_ramp)
                if (self.ramp_down_charge < previous_power)
                else 0
            )

        # if we were discharging before, keep previous_power
        # if we were charging before, set 0 and utilize the net_ramp to limit the discharging
        previous_power = max(previous_power, 0)

        # limit the highest possible discharge
        adjusted_power_discharge = min(
            requested_power_discharge, self.max_power_discharge - current_power
        )
        if self.ramp_up_discharge is not None:
            if remaining_net_ramp is None:  # no sign switch
                # what I had + how much I could - what I already sold
                ramp_limited_discharge = max(
                    previous_power + self.ramp_up_discharge - current_power, 0
                )
            else:  # sign switch, limit the discharging to the remaining net ramp
                ramp_limited_discharge = max(
                    previous_power + remaining_net_ramp - current_power, 0
                )
            adjusted_power_discharge = min(
                adjusted_power_discharge, ramp_limited_discharge
            )

        # restrict only if ramping defined
        if self.ramp_down_discharge is not None:
            # what I had - ramp down = minimum_required
            minimum_required = previous_power - self.ramp_down_discharge
            # as I already provide current_power, need to at least offer minimum_required - current_power
            adjusted_power_discharge = max(
                adjusted_power_discharge, minimum_required - current_power, 0
            )
        return adjusted_power_discharge

    def calculate_ramp_charge(
        self,
        previous_power: float,
        requested_power_charge: float,
        current_power: float = 0,
    ) -> float:
        """
        Adjusts the charging power to the ramping constraints.
        Given previous_power in the step before, we want to offer requested_power_charge (negative or zero) to some market,
        while we already sold current_power on some other market.

        requested_power_charge is a power level, not a change relative to another power level. Its sign indicates direction.
        This function checks if this amount is still feasible to buy.

        This function has two different behaviors, depending on the simultaneous_charge_discharge_ramping attribute of the unit, which incorporates different definitions of the ramping constraints:
        - If simultaneous_charge_discharge_ramping is True, the unit can ramp ramp_up_discharge + ramp_down_charge (or ramp_up_charge + ramp_down_discharge) in one time step. This technically necessitates that the charging ramp down takes place simultaneously with the discharging ramp up, which is physically only possible for separate turbines/pumps.
        - If simultaneous_charge_discharge_ramping is False, the unit cannot ramp charging and discharging at the same time, leading to a division of the ramping constraints.

        Args:
            previous_power (float): The previous power output of the unit.
            requested_power_charge (float): The requested charging power of the unit (negative or zero).
            current_power (float, optional): The power we already sold on some other market. Defaults to 0.

        Returns:
            float: The feasible charging power adjusted by current power commitments and limited by ramping constraints.
        """
        if requested_power_charge > 0:
            raise ValidationError(
                message=f"{requested_power_charge=} must be negative or zero for unit {self.id}",
                id=self.id,
                field="requested_power_charge",
            )
        # 1. Can we switch to direction of requested power?
        # previously discharging (previous_power > 0) wants to go to charging (requested_power_charge < 0) - but must first check if switching to charging in one time step is even possible
        # if storage was discharging before we need to check if we can ramp back to zero, this holds independent of the simultaneous_charge_discharge_ramping attribute
        if (
            previous_power > 0
            and self.ramp_down_discharge is not None
            and previous_power - self.ramp_down_discharge - current_power > 0
            # current_power is included here, for multi-market settings.
            # example (previous_power = 60, ramp_down_discharge = 50, so the least reachable discharging is 10):
            # current_power	    Charging bid	Total
            # 20	            -10	            10     --> "charge" bid as in "discharging less"
            # 10	            0	            10
            # --> buying energy from market1 on market2 is the expected behavior in multi-market settings.
        ):
            # if we can not ramp back to 0, we can not charge anything
            return 0

        # A true sign switch is handled by the net-ramp calculation below (cases with ramp_down_discharge > previous_power).
        # If the previous discharging power cannot reach zero, constrain this bid to keep the unavoidable residual discharging power in the total output.
        # Only afterwards can the code treat the previous_power as 0 for the remaining ramp calculations.
        if (
            previous_power > 0
            and self.ramp_down_discharge is not None
            and previous_power > self.ramp_down_discharge
        ):
            requested_power_charge = max(
                requested_power_charge,
                previous_power - self.ramp_down_discharge - current_power,
            )

        # 2. How do we switch to requested power?
        # 2.1 Allow for simultaneous charge and discharge ramping, if the unit is capable of this
        if self.simultaneous_charge_discharge_ramping:
            # disregard a max_net_ramping per timestep. If the unit wants to switch signs within one step, allow this
            # we can e.g. ramp_down_discharge from 50 to 0 and ramp_up_charge from 0 to -60 in one timestep

            # as we can ramp the discharging to 0, we can assume that the previous_power = 0
            previous_power = min(previous_power, 0)

            # limit the highest possible charge
            power_charge = max(
                requested_power_charge, self.max_power_charge - current_power
            )
            if self.ramp_up_charge is not None:
                # what I had + how much I could - what I already sold
                ramp_limited_charge = min(
                    previous_power + self.ramp_up_charge - current_power, 0
                )
                power_charge = max(power_charge, ramp_limited_charge)
            # restrict only if ramping defined
            if self.ramp_down_charge is not None:
                # what I had - ramp down = minimum_required
                minimum_required = previous_power - self.ramp_down_charge
                # as I already provide current_power, need to at least offer minimum_required - current_power
                power_charge = min(power_charge, minimum_required - current_power, 0)
            return power_charge

        # 2.2 No simultaneous charge and discharge
        # If simultaneous_charge_discharge_ramping is False, we are more restrictive, but sign switches are still allowed.
        # We need to check the net ramping to avoid units can ramp ~2x single ramp limits
        remaining_net_ramp = None
        if (
            previous_power > 0
            and self.ramp_down_discharge is not None
            and previous_power - self.ramp_down_discharge - current_power
            <= 0  # sign switch
            and self.ramp_up_charge is not None
        ):
            # if we can ramp back to 0, we can charge, but need to check the net ramping to avoid units can ramp ~2x single ramp limits
            # net_ramp is the average of the ramp down and ramp up, as we can not ramp down and up within the same timestep
            # could also be weighted average
            net_ramp = (self.ramp_down_discharge + abs(self.ramp_up_charge)) / 2
            utilized_net_ramp = previous_power  # positive
            remaining_net_ramp = (
                (net_ramp - utilized_net_ramp)
                if (self.ramp_down_discharge > previous_power)
                else 0
            )

        # if we were charging before, keep previous_power
        # if we were discharging before, set previous_power to 0 and utilize the net_ramp to limit the charging
        original_previous_power = previous_power
        previous_power = min(previous_power, 0)

        # limit the highest possible charge
        power_charge = max(
            requested_power_charge, self.max_power_charge - current_power
        )
        if self.ramp_up_charge is not None:
            if remaining_net_ramp is None:  # no sign switch
                # what I had + how much I could - what I already sold
                ramp_limited_charge = min(
                    previous_power + self.ramp_up_charge - current_power, 0
                )
            else:  # sign switch, limit the charging to the remaining net ramp
                ramp_limited_charge = min(
                    previous_power - remaining_net_ramp - current_power, 0
                )
            power_charge = max(power_charge, ramp_limited_charge)

        previous_power = (
            original_previous_power  # restore previous_power for the next calculation
        )
        # restrict only if ramping defined
        if self.ramp_down_charge is not None:
            # what I had - ramp down = minimum_required
            minimum_required = previous_power - self.ramp_down_charge
            # as I already provide current_power,
            # need to at least offer minimum_required - current_power
            power_charge = min(power_charge, minimum_required - current_power, 0)
        return power_charge

    def limit_to_ramps(self, planned_power: float, previous_power: float) -> float:
        """
        Limits a planned power to what can be reached from the output before.

        The ramp rates only reduce the power. A unit does not run without a plan because
        it ramps down too slowly, as this energy is not traded.

        Args:
            planned_power (float): The planned power, negative when charging.
            previous_power (float): The output in the time step before.

        Returns:
            float: The reachable power, between 0 and the planned power.
        """
        # subclasses add the SOC limit to the ramp functions, which is checked separately
        if planned_power > 0:
            power = SupportsMinMaxCharge.calculate_ramp_discharge(
                self, previous_power, planned_power
            )
            return min(max(power, 0), planned_power)
        if planned_power < 0:
            power = SupportsMinMaxCharge.calculate_ramp_charge(
                self, previous_power, planned_power
            )
            return max(min(power, 0), planned_power)
        return 0

    def calculate_feasible_power(
        self,
        current_power: float,
        soc: float,
        previous_power: float | None = None,
        capacity_pos: float = 0,
        capacity_neg: float = 0,
    ) -> float:
        """
        Limits a planned power to what the unit can run at.

        Reserve held in this time step needs power and energy as well, so the unit runs at less than planned if both
        are not possible. Each limit only reduces the planned power, a unit without a plan does not run.

        Args:
            current_power (float): The planned power, negative when charging.
            soc (float): The state of charge the power would run from.
            previous_power (float | None): The output in the time step before, None to ignore the ramp rates.
            capacity_pos (float): The held positive reserve.
            capacity_neg (float): The held negative reserve (positive).

        Returns:
            float: The power the unit can actually run at.
        """
        soc_max_discharge = self.calculate_soc_max_discharge(soc)
        soc_max_charge = self.calculate_soc_max_charge(soc)

        power = current_power
        if power > 0:
            limit = min(self.max_power_discharge, soc_max_discharge) - capacity_pos
            power = min(power, max(limit, 0))
        elif power < 0:
            limit = max(self.max_power_charge, soc_max_charge) + capacity_neg
            power = max(power, min(limit, 0))

        if previous_power is not None:
            power = self.limit_to_ramps(power, previous_power)

        # the unit cannot run below its minimum power, also not if the SOC limits the power,
        # the tolerance avoids that rounding errors of the SOC switch off the unit
        tolerance = 1e-6
        if (
            0 < power < self.min_power_discharge - tolerance
            or 0 > power > self.min_power_charge + tolerance
        ):
            power = 0
        return power

    def calculate_delta_soc(self, current_power: float) -> float:
        """
        The change in state of charge caused by running at ``current_power``.

        Args:
            current_power (float): A feasible power, negative when charging.

        Returns:
            float: The change in state of charge.
        """
        time_delta = self.index.freq / timedelta(hours=1)
        if current_power > 0:
            return (
                -current_power * time_delta / self.efficiency_discharge
            ) / self.capacity
        if current_power < 0:
            return (
                -current_power * time_delta * self.efficiency_charge
            ) / self.capacity
        return 0.0

    def simulate_plan(
        self,
        start: datetime,
        planned_power: np.ndarray,
        soc: float,
        previous_power: float,
    ) -> tuple[np.ndarray, float]:
        """
        Calculates what the unit delivers of a plan, without changing the unit.

        Args:
            start (datetime.datetime): The first time step of the plan.
            planned_power (np.ndarray): The planned power of each time step, negative when charging.
            soc (float): The state of charge at the start.
            previous_power (float): The output in the time step before.

        Returns:
            tuple[np.ndarray, float]: The delivered power of each time step and the state of charge afterwards.
        """
        first = self.index.get_idx_from_date(start)
        capacity_pos = self.outputs["capacity_pos"].data
        capacity_neg = self.outputs["capacity_neg"].data
        delivered = np.zeros(len(planned_power))
        for i, power in enumerate(planned_power):
            previous_power = self.calculate_feasible_power(
                power,
                soc,
                previous_power,
                capacity_pos[first + i],
                capacity_neg[first + i],
            )
            delivered[i] = previous_power
            soc += self.calculate_delta_soc(previous_power)
        return delivered, soc

    def get_output_before(self, dt: datetime, product_type: str = "energy") -> float:
        """
        Returns the output before the given datetime.

        For energy, this is what the unit can deliver of its plan, which matters for the ramp rates.

        Args:
            dt (datetime.datetime): The datetime.
            product_type (str): The product type (default is "energy").

        Returns:
            float: The output before the given datetime, 0 before the start of the simulation.
        """
        if product_type != "energy" or dt - self.index.freq < self.index.start:
            return super().get_output_before(dt, product_type)
        self.ensure_soc(dt)
        return self._delivered_power[self.index.get_idx_from_date(dt - self.index.freq)]

    def ensure_soc(self, until: datetime) -> None:
        """
        Propagates the state of charge from the frontier up to ``until``.

        Each step moves the SOC by the feasible power, not by the plan in
        ``outputs["energy"]``, which is left untouched until delivery.

        Args:
            until (datetime.datetime): The point in time the SOC is needed for.
        """
        last = self.index[-1]
        until = min(self.index.align_up(until), last)
        if until <= self._soc_valid_until:
            return

        self._run_plan(self._soc_valid_until, until - self.index.freq)
        self._soc_valid_until = until

    def _run_plan(self, start: datetime, end: datetime) -> np.ndarray:
        """
        Calculates the delivered power and the resulting SOC from ``start`` to ``end`` (inclusive).

        Args:
            start (datetime.datetime): The first time step, its SOC has to be valid.
            end (datetime.datetime): The last time step.

        Returns:
            np.ndarray: The delivered power of each time step.
        """
        first = self.index.get_idx_from_date(start)
        last = self.index.get_idx_from_date(end)
        soc = self.outputs["soc"].data
        previous_power = self._delivered_power[first - 1] if first > 0 else 0
        for i in range(first, last + 1):
            previous_power = self.calculate_feasible_power(
                self.outputs["energy"].data[i],
                soc[i],
                previous_power,
                self.outputs["capacity_pos"].data[i],
                self.outputs["capacity_neg"].data[i],
            )
            self._delivered_power[i] = previous_power
            if i + 1 < len(soc):
                soc[i + 1] = soc[i] + self.calculate_delta_soc(previous_power)
        return self._delivered_power[first : last + 1]

    def set_soc(self, t: datetime, soc: float) -> None:
        """
        Sets a known state of charge at ``t``, invalidating everything after it.

        Args:
            t (datetime.datetime): The time to set the SOC at.
            soc (float): The state of charge (between 0 and 1).
        """
        t = self.index.align_up(t)
        # propagate up to t first, so the range before it is valid
        self.ensure_soc(t)
        self.outputs["soc"].at[t] = soc
        self._soc_valid_until = t

    def get_soc(self, t: datetime) -> float:
        """
        Returns the state of charge at the beginning of ``t``, propagating it
        there if needed.

        Prefer this over ``outputs["soc"]``, which is only up to date until
        the last propagation.

        Args:
            t (datetime.datetime): The time to read the SOC at.

        Returns:
            float: The state of charge at ``t``.
        """
        self.ensure_soc(t)
        return self.outputs["soc"].at[t]

    def set_dispatch_plan(
        self, marketconfig: MarketConfig, orderbook: Orderbook
    ) -> None:
        """
        Adds the accepted volumes and invalidates the SOC from the earliest one on.

        Held reserve limits the delivery as well. An empty orderbook - e.g. after
        ``remove_empty_bids`` - and other products invalidate nothing.
        """
        super().set_dispatch_plan(marketconfig, orderbook)

        if (
            marketconfig.product_type not in ("energy", "capacity_pos", "capacity_neg")
            or not orderbook
        ):
            return

        earliest = min(order["start_time"] for order in orderbook)
        self._soc_valid_until = min(
            self._soc_valid_until, self.index.align_up(earliest)
        )


class BaseStrategy:
    """
    A base class for a bidding strategy.

    Args:
        *args (list): The arguments.
        **kwargs (dict): The keyword arguments.
    """

    def __init__(self, *args, **kwargs):
        pass

    def calculate_bids(
        self,
        unit: BaseUnit,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        """
        Calculates the bids for the next time step.

        Args:
            unit (BaseUnit): The unit.
            market_config (MarketConfig): The market configuration.
            product_tuples (list[Product]): The product tuples.

        Returns:
            Orderbook: The bids.
        """

    def calculate_reward(
        self,
        unit: BaseUnit,
        marketconfig: MarketConfig,
        orderbook: Orderbook,
    ):
        """
        Calculates the reward for the given unit.

        Args:
            unit (BaseUnit): The unit.
            marketconfig (MarketConfig): The market configuration.
            orderbook (Orderbook): The orderbook.
        """

    def remove_empty_bids(self, bids: list) -> list:
        """
        Removes empty bids from the orderbook. Use this method to clean the bids before submitting
        them to the market to speed up the market clearing process, and if zero volume bids are not
        required for the specific market.

        Args:
            bids (list): The bids.

        Returns:
            list: The cleaned bids.
        """

        cleaned_bids = []
        for bid in bids:
            if isinstance(bid["volume"], dict):
                if all(volume == 0 for volume in bid["volume"].values()):
                    continue
            elif bid["volume"] == 0:
                continue
            cleaned_bids.append(bid)

        return cleaned_bids

    def update_forecasts_if_needed(unit: BaseUnit, *args, **kwargs):
        unit.forecaster.update(*args, **kwargs)


@dataclass
class LearningConfig:
    """
    A class for the learning configuration.

    Parameters:
        learning_mode (bool): Should we use learning mode at all? If False, the learning bidding strategy is
            loaded from trained_policies_load_path and no training occurs. Default is False.
        evaluation_mode (bool): This setting is modified internally. Whether to run in evaluation mode. If True, the agent uses the learned policy
            without exploration noise and no training updates occur. Default is False.
        continue_learning (bool): Whether to use pre-learned strategies and then continue learning.
            If True, loads existing policies from trained_policies_load_path and continues training. Default is False.
        trained_policies_save_path (str | None): The directory path - relative to the scenario's inputs_path - where newly trained RL policies (actor and
            critic networks) will be saved. Only needed when learning_mode is True. Value is set in setup_world(). Defaults to None.
        trained_policies_load_path (str | None): The directory path - relative to the scenario's inputs_path - from which pre-trained policies should be
            loaded. Needed when continue_learning is True or using pre-trained strategies. Default is None.

        min_bid_price (float | None): The minimum bid price which limits the action of the actor to this price.
            Used to constrain the actor's output to a realistic price range. Default is -100.0.
        max_bid_price (float | None): The maximum bid price which limits the action of the actor to this price.
            Used to constrain the actor's output to a realistic price range. Default is 100.0.

        device (str): The device to use for PyTorch computations. Options include "cpu", "cuda", or specific
            CUDA devices like "cuda:0". Default is "cpu".
        episodes_collecting_initial_experience (int): The number of episodes at the start during which random
            actions are chosen instead of using the actor network. This helps populate the replay buffer with
            diverse experiences. Default is 5.
        exploration_noise_std (float): The standard deviation of the Gaussian noise that is used as action during
            the first episodes_collecting_initial_experience episodes, in which the actor network is not used yet.
            Higher values cover a larger part of the action space. Afterwards, the exploration noise is defined by
            noise_sigma, noise_scale and noise_dt. Default is 0.2.
        training_episodes (int): The number of training episodes, where one episode is the entire simulation
            horizon specified in the general config. Default is 100.
        validation_episodes_interval (int): The interval (in episodes) at which validation episodes are run
            to evaluate the current policy's performance without training updates. Default is 5.
        train_freq (str): Defines the frequency in time steps at which the actor and critic networks are updated.
            Accepts time strings like "24h" for 24 hours or "1d" for 1 day. Default is "24h".
        batch_size (int): The batch size of experiences sampled from the replay buffer for each training update.
            Larger batches provide more stable gradients but require more memory. In environments with many learning agents we advise small batch sizes.
            Default is 128.
        gradient_steps (int): The number of gradient descent steps performed during each training update.
            More steps can lead to better learning but increase computation time. Default is 100.
        learning_rate (float): The learning rate (step size) for the optimizer, which controls how much the
            policy and value networks are updated during training. Default is 0.001.
        learning_rate_schedule (str | None): Which learning rate decay schedule to use. Currently only "linear"
            decay is available, which linearly decreases the learning rate over time. Default is None (constant learning rate).
        early_stopping_steps (int | None): The number of validation steps over which the moving average reward
            is calculated for early stopping. If the reward doesn't change by early_stopping_threshold over
            this many steps, training stops. If None, early stopping is disabled. Default is None.
        early_stopping_threshold (float): The minimum improvement in moving average reward required to avoid
            early stopping. If the reward improvement is less than this threshold over early_stopping_steps,
            training is terminated early. Default is 0.05. Only available if early_stopping_steps is set.

        algorithm (str): Specifies which reinforcement learning algorithm to use. Currently, only "matd3"
            (Multi-Agent Twin Delayed Deep Deterministic Policy Gradient) is implemented. Default is "matd3".
        replay_buffer_size (int): The maximum number of transitions stored in the replay buffer for experience replay.
            Larger buffers allow for more diverse training samples. Default is 50000.
        gamma (float): The discount factor for future rewards, ranging from 0 to 1. Higher values give more
            weight to long-term rewards in decision-making. Default is 0.99.
        actor_architecture (str): The architecture of the neural networks used for the actors. Options include
            "mlp" (Multi-Layer Perceptron) and "lstm" (Long Short-Term Memory). Default is "mlp".
        policy_delay (int): The frequency (in gradient steps) at which the actor policy is updated.
            TD3 updates the critic more frequently than the actor to stabilize training. Default is 2.
        noise_sigma (float): Standard deviation of the Gaussian exploration noise added to the actor's actions
            after the initial experience collection. The effective noise std is noise_sigma * noise_scale * noise_dt. Default is 0.1.
        noise_scale (float): Constant factor multiplied onto the sampled noise. Larger values increase exploration.
            Default is 1.
        noise_dt (float): Noise multiplier that is subject to the action noise schedule. With
            action_noise_schedule="linear" it decays linearly from noise_dt to 0 over the training episodes;
            with None it stays constant at noise_dt.
            Default is 1.
        action_noise_schedule (str | None): Which action noise decay schedule to use. Currently only "linear"
            is available, which linearly decreases noise_dt (and with it the exploration noise) to 0 over training.
            Default is None (constant exploration noise).
        tau (float): The soft update coefficient for updating target networks. Controls how slowly target
            networks track the main networks. Smaller values mean slower updates. Default is 0.005.
        target_policy_noise (float): The standard deviation of noise added to target policy actions during
            critic updates. This smoothing helps prevent overfitting to narrow policy peaks. Default is 0.2.
        target_noise_clip (float): The maximum absolute value for clipping the target policy noise.
            Prevents the noise from being too large. Default is 0.5.

    """

    learning_mode: bool = False
    evaluation_mode: bool = False
    continue_learning: bool = False
    trained_policies_save_path: str | None = None
    trained_policies_load_path: str | None = None

    min_bid_price: float | None = -100.0
    max_bid_price: float | None = 100.0

    device: str = "cpu"
    episodes_collecting_initial_experience: int = 5
    exploration_noise_std: float = 0.2
    training_episodes: int = 100
    validation_episodes_interval: int = 5
    train_freq: str = "24h"
    batch_size: int = 128
    gradient_steps: int = 100
    learning_rate: float = 0.001
    learning_rate_schedule: str | None = None
    early_stopping_steps: int | None = None
    early_stopping_threshold: float = 0.05

    algorithm: str = "matd3"
    replay_buffer_size: int = 50000
    gamma: float = 0.99
    actor_architecture: str = "mlp"
    policy_delay: int = 2
    noise_sigma: float = 0.1
    noise_scale: int = 1
    noise_dt: int = 1
    action_noise_schedule: str | None = None
    tau: float = 0.005
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5

    def __post_init__(self):
        # if we do not have initial experience collected we will get an error as no samples are available on the
        # buffer from which we can draw experience to adapt the strategy, hence we set it to minimum one episode
        if self.episodes_collecting_initial_experience < 1:
            logger.warning(
                f"episodes_collecting_initial_experience need to be at least 1 to sample from buffer, got {self.episodes_collecting_initial_experience}. setting to 1"
            )

            self.episodes_collecting_initial_experience = 1

        # check that gradient_steps is positive
        if self.gradient_steps <= 0:
            raise ValueError(
                f"gradient_steps need to be positive, got {self.gradient_steps}"
            )


class LearningStrategy(BaseStrategy):
    """
    A strategy which provides learning functionality, has a method to calculate the reward.

    It is important to keep in mind, that the DRL method and the centralized critic relies on
    unique observations of individual units. The algorithm is designed in such a way, that
    the unique observations are always placed at the end of the observation space. Please follow this
    convention when designing your create_observation method and the observation space.

    Attributes:
        foresight (int): Number of steps of for- and backwards looking in observations.
        act_dim (int): The action dimension.
        unique_obs_dim (int): The unique observation dimension.
        num_timeseries_obs_dim (int): The number of observation timeseries dimension.
        learning_role (Learning): The learning role orchestrating the learning.

    Args:
        *args (list): The arguments.
        **kwargs (dict): The keyword arguments.
    """

    def __init__(
        self,
        learning_role,
        foresight: int,
        act_dim: int,
        unique_obs_dim: int,
        num_timeseries_obs_dim: int = 3,
        *args,
        **kwargs,
    ):
        """
        Initializes the learning strategy.
        """
        super().__init__(*args, **kwargs)

        # access to the learning_role that orchestrates learning
        self.learning_role = learning_role
        self.learning_config = learning_role.learning_config

        self.foresight = foresight
        self.act_dim = act_dim

        # this defines the number of unique observations, which are not the same for all units
        # this is used by the centralised critic and will return an error if not matched
        self.unique_obs_dim = unique_obs_dim

        # defines the number of provided timeseries, this is necessary for correctly splitting
        # them into suitable format for recurrent neural networks
        self.num_timeseries_obs_dim = num_timeseries_obs_dim

        self.obs_dim = num_timeseries_obs_dim * foresight + unique_obs_dim


class MinMaxStrategy(BaseStrategy):
    pass


class MinMaxChargeStrategy(BaseStrategy):
    pass


class ExchangeStrategy(BaseStrategy):
    pass
