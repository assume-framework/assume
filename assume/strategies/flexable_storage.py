# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

from datetime import timedelta

import numpy as np

from assume.common.base import MinMaxChargeStrategy, SupportsMinMaxCharge
from assume.common.market_objects import MarketConfig, Orderbook, Product
from assume.common.utils import parse_duration


class StorageEnergyHeuristicFlexableStrategy(MinMaxChargeStrategy):
    """
    The strategy is based on the storage strategy in flexABLE.

    If the current price forecast is higher than the average price forecast for a given foresight,
    the unit will discharge.
    The price is then set as the average price divided by the discharge efficiency of the unit.
    Otherwise, the unit will charge with the price defined as the average price multiplied by the charge efficiency of the unit.

    Attributes:
        foresight (datetime.timedelta): Foresight for the average price calculation.

    Args:
        *args: Additional arguments.
        **kwargs: Additional keyword arguments.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.foresight = parse_duration(kwargs.get("eom_foresight", "12h"))

    def calculate_bids(
        self,
        unit: SupportsMinMaxCharge,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        """
        Takes information from a unit that the unit operator manages and
        defines how it is dispatched to the market.

        Args:
            unit (SupportsMinMaxCharge): The unit that is dispatched.
            market_config (MarketConfig): The market configuration.
            product_tuples (list[Product]): List of product tuples.
            **kwargs: Additional keyword arguments.

        Returns:
            Orderbook: Bids containing start_time, end_time, only_hours, price, volume.

        Note:
            The strategy is based on flexABLE
        """

        # =============================================================================
        # Calculate bids
        # =============================================================================
        # save a theoretic SOC to calculate the ramping
        start = product_tuples[0][0]
        theoretic_SOC = unit.get_soc(start)
        previous_power = unit.get_output_before(start)

        bids = []
        for product in product_tuples:
            start, end = product[0], product[1]
            if start > unit.index[-1]:
                # the product starts after the end of the simulation
                break

            current_power = unit.outputs["energy"].at[start]
            # ensures that potential additional commitment in this market is only in direction of already committed power in other market (=current_power)
            # does not use full potential of ramping in multi-market bidding, is a simplification of this heuristic strategy in accordance with flexABLE methodology
            current_power_discharge = max(current_power, 0)
            current_power_charge = min(current_power, 0)

            # calculate min and max power for charging and discharging
            min_power_charge, max_power_charge = unit.calculate_min_max_charge(
                start, end, soc=theoretic_SOC
            )
            min_power_discharge, max_power_discharge = unit.calculate_min_max_discharge(
                start, end, soc=theoretic_SOC
            )

            # the volume is offered for the whole product, so the maximum has to be feasible in
            # all time steps, and the minimum is what is needed in all time steps
            min_power_charge, max_power_charge = (
                min_power_charge.max(),
                max_power_charge.max(),
            )
            min_power_discharge, max_power_discharge = (
                min_power_discharge.min(),
                max_power_discharge.min(),
            )

            # Calculate ramping constraints using helper function
            max_power_discharge = unit.calculate_ramp_discharge(
                theoretic_SOC,
                previous_power,
                max_power_discharge,
                current_power_discharge,
                min_power_discharge,
            )
            min_power_discharge = unit.calculate_ramp_discharge(
                theoretic_SOC,
                previous_power,
                min_power_discharge,
                current_power_discharge,
                min_power_discharge,
            )
            max_power_charge = unit.calculate_ramp_charge(
                theoretic_SOC,
                previous_power,
                max_power_charge,
                current_power_charge,
                min_power_charge,
            )
            min_power_charge = unit.calculate_ramp_charge(
                theoretic_SOC,
                previous_power,
                min_power_charge,
                current_power_charge,
                min_power_charge,
            )
            # the stored energy limits all volumes, also those required by the ramp rates
            (
                max_power_discharge,
                min_power_discharge,
                max_power_charge,
                min_power_charge,
            ) = (
                unit.calculate_soc_limited_power(power, start, end, theoretic_SOC)
                for power in (
                    max_power_discharge,
                    min_power_discharge,
                    max_power_charge,
                    min_power_charge,
                )
            )
            price_forecast = unit.forecaster.price[market_config.market_id]

            # calculate average price
            average_price = calculate_price_average(
                current_time=start,
                foresight=self.foresight,
                price_forecast=price_forecast,
            )

            # if price is higher than average price, discharge
            # if price is lower than average price, charge
            if price_forecast[start] >= average_price:
                # favor discharge:
                if max_power_discharge != 0:
                    price = average_price / unit.efficiency_discharge
                    bid_quantity = max_power_discharge
                else:
                    # might be that we must charge, due to technical constraints
                    price = average_price * unit.efficiency_charge
                    bid_quantity = min_power_charge
            else:
                # favor charge
                if max_power_charge != 0:
                    price = average_price * unit.efficiency_charge
                    bid_quantity = max_power_charge
                else:
                    # might be that we must discharge, due to technical constraints
                    price = average_price / unit.efficiency_discharge
                    bid_quantity = min_power_discharge

            bids.append(
                {
                    "start_time": start,
                    "end_time": end,
                    "only_hours": None,
                    "price": price,
                    "volume": bid_quantity,
                    "node": unit.node,
                }
            )

            # calculate theoretic SOC, more energy than stored may be sold already
            sold_power = unit.outputs["energy"].loc[start : end - unit.index.freq]
            delivered, theoretic_SOC = unit.simulate_plan(
                start, sold_power + bid_quantity, theoretic_SOC, previous_power
            )
            previous_power = delivered[-1]

        bids = self.remove_empty_bids(bids)

        return bids


class StorageCapacityHeuristicBalancingPosStrategy(MinMaxChargeStrategy):
    """
    The strategy is based on the storage strategy in flexABLE.

    The strategy bids the energy_price for the energy_pos product if the specific revenue is positive.
    Otherwise, the strategy bids the capacity_price for the capacity_pos product.

    Attributes:
        foresight (datetime.timedelta): Foresight for the average price calculation.
        reference_market (str): The market whose price forecast is used to calculate the specific revenue.

    Args:
        *args: Additional arguments.
        **kwargs: Additional keyword arguments.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        # check if kwargs contains crm_foresight argument
        self.foresight = parse_duration(kwargs.get("crm_foresight", "4h"))
        # market used as reference for the specific revenue calculation
        self.reference_market = kwargs.get("reference_market", "EOM")

    def calculate_bids(
        self,
        unit: SupportsMinMaxCharge,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        """
        Calculates bids for the positive CRM market.

        Takes information from a unit that the unit operator manages and
        defines how it is dispatched to the market and returns bids
        containing start_time, end_time, only_hours, price, volume.

        Args:
            unit (SupportsMinMaxCharge): The unit that is dispatched.
            market_config (MarketConfig): The market configuration.
            product_tuples (list[Product]): List of product tuples.
            **kwargs: Additional keyword arguments.

        Returns:
            Orderbook: A list of bids.
        """
        start = product_tuples[0][0]
        previous_power = unit.get_output_before(start)
        theoretic_SOC = unit.get_soc(start)

        bids = []
        for product in product_tuples:
            start = product[0]
            end = product[1]
            sold_power = unit.outputs["energy"].loc[start : end - unit.index.freq]
            if len(sold_power) == 0:
                # the product starts after the end of the simulation
                break
            current_power = sold_power[0]
            if market_config.product_type == "capacity_pos":
                # held capacity does not change the schedule
                previous_power = unit.get_output_before(start)
                theoretic_SOC = unit.get_soc(start)

            # the volume is offered for the whole product, so it has to be feasible in all time steps
            _, max_power_discharge = unit.calculate_min_max_discharge(
                start, end, soc=theoretic_SOC
            )
            # calculate ramping constraints for discharge
            bid_quantity = unit.calculate_ramp_discharge(
                theoretic_SOC,
                previous_power,
                max_power_discharge.min(),
                current_power,
            )
            bid_quantity = unit.calculate_soc_limited_power(
                bid_quantity, start, end, theoretic_SOC
            )

            if bid_quantity == 0:
                delivered, theoretic_SOC = unit.simulate_plan(
                    start, sold_power, theoretic_SOC, previous_power
                )
                previous_power = delivered[-1]
                continue

            marginal_cost = unit.calculate_marginal_cost(
                start=start, power=bid_quantity
            )

            specific_revenue = get_specific_revenue(
                unit=unit,
                marginal_cost=marginal_cost,
                t=start,
                foresight=self.foresight,
                price_forecast=unit.forecaster.price[self.reference_market],
            )

            # if specific revenue is positive, bid specific_revenue
            if specific_revenue >= 0:
                energy_price = specific_revenue
            else:
                energy_price = (
                    abs(specific_revenue) * unit.min_power_discharge / bid_quantity
                )

            # the energy price is in €/MWh, the capacity price in €/MW for the whole product
            capacity_price = energy_price * ((end - start) / timedelta(hours=1))

            if market_config.product_type == "capacity_pos":
                bids.append(
                    {
                        "start_time": start,
                        "end_time": end,
                        "only_hours": None,
                        "price": capacity_price,
                        "volume": bid_quantity,
                        "node": unit.node,
                    }
                )

            elif market_config.product_type == "energy_pos":
                bids.append(
                    {
                        "start_time": start,
                        "end_time": end,
                        "only_hours": None,
                        "price": energy_price,
                        "volume": bid_quantity,
                        "node": unit.node,
                    }
                )
                # calculate theoretic SOC
                delivered, theoretic_SOC = unit.simulate_plan(
                    start, sold_power + bid_quantity, theoretic_SOC, previous_power
                )
                previous_power = delivered[-1]
            else:
                raise ValueError(
                    f"Product {market_config.product_type} is not supported by this strategy."
                )

        bids = self.remove_empty_bids(bids)

        return bids


class StorageCapacityHeuristicBalancingNegStrategy(MinMaxChargeStrategy):
    """
    A strategy that bids the energy_price or the capacity_price of the unit on the negative CRM(reserve market).

    Attributes:
        foresight (datetime.timedelta): Foresight for the average price calculation.

    Args:
        *args: Additional arguments.
        **kwargs: Additional keyword arguments.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.foresight = parse_duration(kwargs.get("crm_foresight", "4h"))

    def calculate_bids(
        self,
        unit: SupportsMinMaxCharge,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        """
        Takes information from a unit that the unit operator manages and
        defines how it is dispatched to the market.
        Returns a list of bids consisting of the start time, end time, only hours, price and volume.

        Args:
            unit (SupportsMinMax): A unit that the unit operator manages.
            market_config (MarketConfig): A market configuration.
            product_tuples (list[Product]): A list of tuples containing the start and end time of each product.
            kwargs (dict): Additional arguments.

        Returns:
            Orderbook: A list of bids.
        """
        start = product_tuples[0][0]
        previous_power = unit.get_output_before(start)
        theoretic_SOC = unit.get_soc(start)

        bids = []
        for product in product_tuples:
            start = product[0]
            end = product[1]
            sold_power = unit.outputs["energy"].loc[start : end - unit.index.freq]
            if len(sold_power) == 0:
                # the product starts after the end of the simulation
                break
            current_power = sold_power[0]
            if market_config.product_type == "capacity_neg":
                # held capacity does not change the schedule
                previous_power = unit.get_output_before(start)
                theoretic_SOC = unit.get_soc(start)

            # the volume is offered for the whole product, so it has to be feasible in all time steps
            _, max_power_charge = unit.calculate_min_max_charge(
                start, end, soc=theoretic_SOC
            )
            bid_quantity = unit.calculate_ramp_charge(
                theoretic_SOC,
                previous_power,
                max_power_charge.max(),
                current_power,
            )
            bid_quantity = abs(
                unit.calculate_soc_limited_power(
                    bid_quantity, start, end, theoretic_SOC
                )
            )

            # if bid_quantity >= min_bid_volume  --> not checked here
            if bid_quantity == 0:
                delivered, theoretic_SOC = unit.simulate_plan(
                    start, sold_power, theoretic_SOC, previous_power
                )
                previous_power = delivered[-1]
                continue

            if market_config.product_type == "capacity_neg":
                bids.append(
                    {
                        "start_time": start,
                        "end_time": end,
                        "only_hours": None,
                        "price": 0,
                        "volume": bid_quantity,
                        "node": unit.node,
                    }
                )

            elif market_config.product_type == "energy_neg":
                bids.append(
                    {
                        "start_time": start,
                        "end_time": end,
                        "only_hours": None,
                        "price": 0,
                        "volume": bid_quantity,
                        "node": unit.node,
                    }
                )
                # calculate theoretic SOC, the reserve is charging and lowers the output
                delivered, theoretic_SOC = unit.simulate_plan(
                    start, sold_power - bid_quantity, theoretic_SOC, previous_power
                )
                previous_power = delivered[-1]
            else:
                raise ValueError(
                    f"Product {market_config.product_type} is not supported by this strategy."
                )

        bids = self.remove_empty_bids(bids)

        return bids


def calculate_price_average(current_time, foresight, price_forecast):
    """
    Calculates the average price for a given foresight and returns the average price.

    Args:
        current_time (datetime.datetime): The current time.
        foresight (datetime.timedelta): The foresight.
        price_forecast (FastSeries): The price forecast.

    Returns:
        float: The average price.
    """
    start = max(current_time - foresight, price_forecast.index[0])
    end = min(current_time + foresight, price_forecast.index[-1])

    average_price = np.mean(price_forecast.loc[start:end])

    return average_price


def get_specific_revenue(unit, marginal_cost, t, foresight, price_forecast):
    """
    Calculates the specific revenue as difference between price forecast
    and marginal costs for the time defined by the foresight.

    Args:
        unit (SupportsMinMaxCharge): The unit that is dispatched.
        marginal_cost (float): The marginal cost.
        t (datetime.datetime): The start time of the product.
        foresight (datetime.timedelta): The foresight.
        price_forecast (FastSeries): The price forecast.

    Returns:
        float: The specific revenue in €/MWh, averaged over the energy which can be discharged.
    """

    possible_revenue = 0
    soc = unit.get_soc(t)
    theoretic_SOC = soc

    # slices include the end, the step starting at t + foresight is not part of the foresight
    last = t + foresight - unit.index.freq
    if last > price_forecast.index[-1]:
        _, max_power_discharge_values = unit.calculate_min_max_discharge(
            start=t, end=price_forecast.index[-1] + unit.index.freq, soc=theoretic_SOC
        )
        price_forecast = price_forecast.loc[t:]
    else:
        _, max_power_discharge_values = unit.calculate_min_max_discharge(
            start=t, end=t + foresight, soc=theoretic_SOC
        )
        price_forecast = price_forecast.loc[t:last]

    previous_power = unit.get_output_before(t)

    for market_price, max_power_discharge in zip(
        price_forecast, max_power_discharge_values
    ):
        theoretic_power_discharge = unit.calculate_ramp_discharge(
            theoretic_SOC,
            previous_power=previous_power,
            requested_power_discharge=max_power_discharge,
        )
        possible_revenue += (
            (market_price - marginal_cost)
            * theoretic_power_discharge
            * (unit.index.freq / timedelta(hours=1))
        )
        theoretic_SOC -= (
            theoretic_power_discharge
            * unit.index.freq
            / timedelta(hours=1)
            / unit.efficiency_discharge
        ) / unit.capacity
        previous_power = theoretic_power_discharge

    if soc != theoretic_SOC:
        possible_revenue = possible_revenue / (
            (soc - theoretic_SOC) * unit.efficiency_discharge * unit.capacity
        )
    else:
        possible_revenue = possible_revenue / unit.capacity

    return possible_revenue
