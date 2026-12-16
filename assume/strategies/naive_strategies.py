# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT


from datetime import datetime

from assume.common.base import (
    MinMaxChargeStrategy,
    MinMaxStrategy,
    SupportsMinMax,
    SupportsMinMaxCharge,
)
from assume.common.market_objects import MarketConfig, Order, Orderbook, Product


class EnergyNaiveStrategy(MinMaxStrategy):
    """
    A naive strategy that bids the marginal cost of the unit on the market.

    Methods
    -------
    """

    def calculate_bids(
        self,
        unit: SupportsMinMax,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        """
        Takes information from a unit that the unit operator manages and
        defines how it is dispatched to the market.

        Args:
            unit (SupportsMinMax): The unit to be dispatched.
            market_config (MarketConfig): The market configuration.
            product_tuples (list[Product]): The list of all products the unit can offer.

        Returns:
            Orderbook: The bids consisting of the start time, end time, only hours, price and volume.
        """
        start = product_tuples[0][0]  # start time of the first product
        end_all = product_tuples[-1][1]  # end time of the last product
        previous_power = unit.get_output_before(
            start
        )  # power output of the unit before the start time of the first product
        op_time = unit.get_operation_time(start)
        min_power_values, max_power_values = unit.calculate_min_max_power(
            start, end_all
        )  # minimum and maximum power output of the unit between the start time of the first product and the end time of the last product

        bids = []
        for product, min_power, max_power in zip(
            product_tuples, min_power_values, max_power_values
        ):
            # for each product, calculate the marginal cost of the unit at the start time of the product
            # and the volume of the product. Dispatch the order to the market.
            start = product[0]
            current_power = unit.outputs["energy"].at[
                start
            ]  # power output of the unit at the start time of the current product
            marginal_cost = unit.calculate_marginal_cost(
                start, previous_power
            )  # calculation of the marginal costs
            volume = unit.calculate_ramp(
                op_time, previous_power, max_power, current_power
            )
            bids.append(
                {
                    "start_time": start,
                    "end_time": product[1],
                    "only_hours": product[2],
                    "price": marginal_cost,
                    "volume": volume,
                    "node": unit.node,
                }
            )

            if "node" in market_config.additional_fields:
                bids[-1]["max_power"] = unit.max_power if volume > 0 else unit.min_power
                bids[-1]["min_power"] = min_power if volume > 0 else unit.max_power

            previous_power = volume + current_power
            if previous_power > 0:
                op_time = max(op_time, 0) + 1
            else:
                op_time = min(op_time, 0) - 1

        if "node" in market_config.additional_fields:
            return bids
        else:
            return self.remove_empty_bids(bids)


class EnergyNaiveProfileStrategy(MinMaxStrategy):
    """
    A naive strategy that bids the marginal cost of the unit as block bids over 24 hours on the day ahead market.
    """

    def calculate_bids(
        self,
        unit: SupportsMinMax,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        """
        Takes information from a unit that the unit operator manages and
        defines how it is dispatched to the market.

        Args:
            unit (SupportsMinMax): The unit to be dispatched.
            market_config (MarketConfig): The market configuration.
            product_tuples (list[Product]): The list of all products the unit can offer.

        Returns:
            Orderbook: The bids consisting of the start time, end time, only hours, price and volume.
        """

        start = product_tuples[0][0]
        end_all = product_tuples[-1][1]
        previous_power = unit.get_output_before(start)
        op_time = unit.get_operation_time(start)
        _, max_power = unit.calculate_min_max_power(start, end_all)

        current_power = unit.outputs["energy"].at[start]
        marginal_cost = unit.calculate_marginal_cost(start, previous_power)

        # calculate the ramp up volume using the initial maximum power
        volume = unit.calculate_ramp(
            op_time, previous_power, max_power[0], current_power
        )

        profile = {product[0]: volume for product in product_tuples}
        order: Order = {
            "start_time": start,
            "end_time": product_tuples[-1][1],
            "only_hours": product_tuples[0][2],
            "price": marginal_cost,
            "volume": profile,
            "bid_type": "BB",
            "node": unit.node,
        }

        bids = [order]

        bids = self.remove_empty_bids(bids)
        return bids


class DsmEnergyOptimizationStrategy(MinMaxStrategy):
    """
    A naive strategy of a Demand Side Management (DSM) unit. The bid volume is the optimal power requirement of
    the unit at the start time of the product. The bid price is the marginal cost of the unit at the start time of the product.

    For rolling-horizon configured units, this strategy triggers re-optimization at each market clearing round,
    ensuring the unit optimizes for the next window using updated state and remaining demand.
    """

    def calculate_bids(
        self,
        unit: SupportsMinMax,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        """
        Takes information from a unit that the unit operator manages and
        defines how it is dispatched to the market.

        Args:
            unit (SupportsMinMax): The unit to be dispatched.
            market_config (MarketConfig): The market configuration.
            product_tuples (list[Product]): The list of all products the unit can offer.

        Returns:
            Orderbook: The bids consisting of the start time, end time, only hours, price and volume.
        """

        if unit.horizon_mode == "rolling_horizon":
            current_market_time = product_tuples[0][0]
            # Hook to refresh runtime forecasts before re-optimising the next window.
            # Currently the configured update algorithms default to no-ops; the hook is
            # kept so price/forecast learning can be plugged in without touching strategies.
            unit.forecaster.update(unit=unit)
            did_reoptimize = unit._check_and_reoptimize_rolling_window(
                current_market_time
            )
            if not did_reoptimize and unit.optimisation_counter == 0:
                unit.determine_optimal_operation_with_flex()
                unit.optimisation_counter = 1
        elif unit.optimisation_counter == 0:
            unit.determine_optimal_operation_with_flex()
            unit.optimisation_counter = 1

        bids = []
        for product in product_tuples:
            """
            for each product, calculate the marginal cost of the unit at the start time of the product
            and the volume of the product. Dispatch the order to the market.
            """
            start = product[0]

            volume = unit.opt_power_requirement.at[start]

            bids.append(
                {
                    "start_time": start,
                    "end_time": product[1],
                    "only_hours": product[2],
                    "price": 3000,
                    "volume": -volume,
                }
            )

        return bids


class DsmEnergyNaiveRedispatchStrategy(MinMaxStrategy):
    """
    A naive strategy of a Demand Side Management (DSM) unit that bids the available flexibility of the unit on the redispatch market.
    The bid volume is the flexible power requirement of the unit at the start time of the product. The bid price is the marginal cost of the unit at the start time of the product.

    For rolling-horizon configured units, this strategy triggers re-optimization at each market clearing round.
    """

    def calculate_bids(
        self,
        unit: SupportsMinMax,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        if unit.horizon_mode == "rolling_horizon":
            current_market_time = product_tuples[0][0]
            # Hook to refresh runtime forecasts before re-optimising the next window.
            # Currently the configured update algorithms default to no-ops; the hook is
            # kept so price/forecast learning can be plugged in without touching strategies.
            unit.forecaster.update(unit=unit)
            unit._check_and_reoptimize_rolling_window(current_market_time)

        # calculate the optimal operation of the unit according to the objective function
        unit.determine_optimal_operation_with_flex()

        bids = []
        for product in product_tuples:
            """
            for each product, calculate the marginal cost of the unit at the start time of the product
            and the volume of the product. Dispatch the order to the market.
            """
            start = product[0]
            volume = unit.flex_power_requirement.at[start]
            marginal_price = unit.calculate_marginal_cost(start, volume)
            bids.append(
                {
                    "start_time": start,
                    "end_time": product[1],
                    "only_hours": product[2],
                    "price": marginal_price,
                    "volume": -volume,
                }
            )

        return bids


class EnergyNaiveRedispatchStrategy(MinMaxStrategy):
    """
    A naive strategy that simply submits all information about the unit and
    currently dispatched power for the following hours to the redispatch market.
    Information includes the marginal cost, the ramp up and down values, and the dispatch.

    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def calculate_bids(
        self,
        unit: SupportsMinMax,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        """
        Takes information from a unit that the unit operator manages and
        defines how it is dispatched to the market

        :param unit: the unit to be dispatched
        :type unit: SupportsMinMax
        :param market_config: the market configuration
        :type market_config: MarketConfig
        :param product_tuples: list of all products the unit can offer
        :type product_tuples: list[Product]
        :return: the bids consisting of the start time, end time, only hours, price and volume.
        :rtype: Orderbook
        """
        start = product_tuples[0][0]
        previous_power = unit.get_output_before(start)
        p_nom = unit.max_power

        bids = []
        for product in product_tuples:
            start = product[0]
            current_power = unit.outputs["energy"].at[start]
            marginal_cost = unit.calculate_marginal_cost(
                start, previous_power
            )  # calculation of the marginal costs
            available_power = unit.forecaster.availability.at[start] * unit.max_power
            # if additional max_power is below the technical minimum, the unit cannot run
            # set to current power to avoid supplying redispatch potential (although current power should generally be 0 in that case)
            if available_power < unit.min_power:
                min_power = current_power
                max_power = current_power
            else:
                min_power = unit.min_power
                max_power = available_power

            bids.append(
                {
                    "start_time": product[0],
                    "end_time": product[1],
                    "only_hours": product[2],
                    "price": marginal_cost,
                    "volume": current_power,
                    "max_power": max_power,
                    "min_power": min_power,
                    "p_nom": p_nom,
                    "node": unit.node,
                }
            )

            # update previous power for the next iteration
            previous_power = current_power

        return bids


class StorageEnergyHeuristicRedispatchStrategy(MinMaxChargeStrategy):
    """
    Redispatch strategy for storage units with a price for every direction.

    A storage can be pushed both ways around its cleared position: discharge more
    or charge less (upward), charge more or discharge less (downward). For every
    product the bid carries:

    - ``volume``: what the storage can run of its cleared dispatch at the state of
      charge from :meth:`get_soc` (``+`` discharge, ``-`` charge),
    - ``max_power`` / ``min_power``: the discharge (``>= 0``) and charge (``<= 0``)
      limits without the capacity reserved on other markets (the clearing models
      the state of charge),
    - ``initial_soc``: the state of charge (fraction) at the start of the product,
    - ``node``: where the storage is connected,
    - ``price_discharge``: per MWh discharged more (the TSO pays),
    - ``price_discharge_less``: per MWh discharged less (the storage pays),
    - ``price_charge_less``: per MWh charged less (the TSO pays),
    - ``price_charge``: per MWh charged more (the storage pays),
    - ``reference_price``: the EOM price of the time step
      (:meth:`reference_price`); the clearing uses it as floor for the upward and
      as cap for the downward prices,
    - ``price``: repeats ``price_discharge`` for mechanisms that read one price.

    The prices are what a move changes in the storage's later sale, bounded by
    what the storage revealed with its own day-ahead decision at the EOM price,
    so that a call never leaves it worse off (cost-based redispatch, Section 13a
    EnWG). With ``P`` the reference price of the time step (EOM), ``F`` the
    highest reference price of the later products in the same clearing (``P``
    for the last product)
    and ``eta = efficiency_charge * efficiency_discharge``:

    - discharge more: ``max(P, F)``, the best sale it gives up,
    - discharge less: ``min(P, F)``, it keeps the energy for a later sale,
    - charge less: ``max(P, eta * F)``, the later sale of the energy it does not
      get,
    - charge more: ``min(P, eta * F)``, the later sale of the extra energy.

    Variable costs are not added: the moves shift energy in time, so the costs
    occur either way.
    """

    def reference_price(self, unit: SupportsMinMaxCharge, start: datetime) -> float:
        """
        Price the storage got on the EOM for the time step starting at ``start``
        (cost-based redispatch).

        Redispatch clears after the EOM, so when the redispatch bids are made
        ``outputs["energy_accepted_price"]`` still holds the EOM result. In time
        steps where the storage had no EOM result (no accepted price and no
        dispatch), the EOM price forecast of that time step is used.
        """
        accepted_price = unit.outputs["energy_accepted_price"].at[start]
        if accepted_price != 0 or unit.outputs["energy"].at[start] != 0:
            return accepted_price
        forecast = unit.forecaster.price
        if "EOM" in forecast:
            return forecast["EOM"].at[start]
        return accepted_price

    def calculate_redispatch_prices(
        self,
        unit: SupportsMinMaxCharge,
        start: datetime,
        price_future: float,
    ) -> dict:
        """
        Prices of the four storage's redispatch moves in the product starting at
        ``start``, given price_future (the best later price within the clearing
        horizon in EUR/MWh).
        Returns ``price_discharge``, ``price_discharge_less``,
        ``price_charge_less``, ``price_charge`` and ``reference_price``.
        """
        reference = self.reference_price(unit, start)
        later_sale = unit.efficiency_charge * unit.efficiency_discharge * price_future
        return {
            "price_discharge": max(reference, price_future),
            "price_discharge_less": min(reference, price_future),
            "price_charge_less": max(reference, later_sale),
            "price_charge": min(reference, later_sale),
            "reference_price": reference,
        }

    def calculate_bids(
        self,
        unit: SupportsMinMaxCharge,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        """
        Takes information from a storage unit and defines how it participates
        in the redispatch market.

        Args:
            unit (SupportsMinMaxCharge): The unit that is dispatched.
            market_config (MarketConfig): The market configuration.
            product_tuples (list[Product]): List of product tuples.
            **kwargs: Additional keyword arguments.

        Returns:
            Orderbook: One bid per product with the fields listed in the class
            docstring.
        """
        # reference prices until the end of the clearing horizon
        references = {
            start: self.reference_price(unit, start) for start, _, _ in product_tuples
        }

        bids = []
        for start, end, only_hours in product_tuples:
            # SOC at the start of the product (ensure_soc) and what the storage can
            # run of its schedule there; time steps without a schedule are idle
            initial_soc = unit.get_soc(start)
            planned = unit.outputs["energy"].at[start] if start in unit.index else 0.0
            min_power, max_power = unit.calculate_redispatch_power_limits(start)
            # price_future is the best reference price of a product that clears later than the current one,
            #  but within the clearing horizon; if there is no later product, it is the current reference price
            price_future = max(
                (price for t, price in references.items() if t > start),
                default=references[start],
            )
            prices = self.calculate_redispatch_prices(unit, start, price_future)
            bids.append(
                {
                    "start_time": start,
                    "end_time": end,
                    "only_hours": only_hours,
                    "price": prices["price_discharge"],
                    **prices,
                    "volume": unit.calculate_feasible_power(planned, initial_soc),
                    "max_power": max_power,
                    "min_power": min_power,
                    "initial_soc": initial_soc,
                    "node": unit.node,
                }
            )

        # keep zero-volume bids: an idle storage is a valid redispatch resource
        return bids


class ExchangeEnergyNaiveStrategy(MinMaxStrategy):
    """
    A naive strategy for an exchange unit that bids the defined import and export prices on the market.
    It submits two bids, one for import and one for export, with the respective prices and volumes.
    Export bids have negative volumes and are treated as demand on the market.
    Import bids have positive volumes and are treated as supply on the market.

    Methods
    -------
    """

    def calculate_bids(
        self,
        unit: SupportsMinMax,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        """
        Takes information from a unit that the unit operator manages and
        defines how it is dispatched to the market.

        Args:
            unit (SupportsMinMax): The unit to be dispatched.
            market_config (MarketConfig): The market configuration.
            product_tuples (list[Product]): The list of all products the unit can offer.

        Returns:
            Orderbook: The bids consisting of the start time, end time, only hours, price and volume.
        """

        bids = []
        for product in product_tuples:
            # for each product, calculate the marginal cost of the unit at the start time of the product
            # and the volume of the product. Dispatch the order to the market.
            start = product[0]

            # append import bid
            bids.append(
                {
                    "start_time": start,
                    "end_time": product[1],
                    "only_hours": product[2],
                    "price": unit.price_import.at[start],
                    "volume": unit.volume_import.at[start],
                    "node": unit.node,
                }
            )

            # append export bid
            bids.append(
                {
                    "start_time": start,
                    "end_time": product[1],
                    "only_hours": product[2],
                    "price": unit.price_export.at[start],
                    "volume": unit.volume_export.at[start],
                    "node": unit.node,
                }
            )

        # clean up empty bids
        bids = self.remove_empty_bids(bids)

        return bids


class EnergyHeuristicElasticStrategy(MinMaxStrategy):
    """
    A bidding strategy for a demand unit that submits multiple bids to approximate
    a marginal utility curve, based on linear or isoelastic demand theory.
    P = Price, Q = Quantity, E = Elasticity.

    - Linear model: P = P_max + slope * Q (slope is only defined by P_max and Q_max, negative value)
    - Isoelastic model: P = (Q/Q_max) ** (1/E) (E is negative)
      (derived from log-log price elasticity of demand)

    See:
    - https://en.wikipedia.org/wiki/Price_elasticity_of_demand
    - Arnold, Fabian. 2023. https://hdl.handle.net/10419/286380
    - Hirth, Lion et al. 2024. https://doi.org/10.1016/j.eneco.2024.107652.

    """

    def calculate_bids(
        self,
        unit: SupportsMinMax,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        bids = []

        for product in product_tuples:
            start, end, only_hours = product
            max_abs_power = max(abs(unit.min_power), abs(unit.max_power))

            if unit.elasticity_model == "isoelastic":
                # ISOELASTIC model (constant elasticity of demand):
                # P = (Q / Q_max)^(1 / E)
                # Derived from:
                #   E = (dQ/dP) * (P / Q(P)), E == constant
                #   E = Q'(P) * (P / Q(P))
                #   Q'(P) = E * 1/P * Q(P)
                #   dQ/dP = E * (1 / P) * Q
                #   integrate:
                #   \int 1/Q dQ = E * \int 1/P dP
                #   ln(Q) = E * ln(P) + C
                #   exp(ln(Q)) = exp(E * ln(p) + C)
                #   Q(p) = (exp(ln(p))^E) * exp(C)
                #   Q(p) = P^E * exp(C)
                #   possibly C = 0, C = 1 or C >= 1. We assume C >= 1.
                #   C shifts the demand curve (demand vs. price) up / down and
                #   can be interpreted as the demand that will always be served
                #   we set C = ln(Q_max) and derive the demand curve from there:
                #   P = Q^(1/E) * exp(-C/E) and C = ln(Q_max)
                #   => P = Q^(1/E) * exp(-ln(Q_max)/E) and because exp(-ln(Q_max)/E) = Q_max^(-1/E)
                #   => P = Q^(1/E) * Q_max^(-1/E)
                #   finally
                #   => P = (Q / Q_max)^(1/E)
                # This yields decreasing price as volume increases

                # calculate first bid in isoelastic model (the volume that is bid at max price)
                first_bid_volume = self.find_first_block_bid(
                    unit.elasticity, unit.max_price, max_abs_power
                )
                bids.append(
                    {
                        "start_time": start,
                        "end_time": end,
                        "only_hours": only_hours,
                        "price": unit.max_price,
                        "volume": -first_bid_volume,
                        "node": unit.node,
                    }
                )

                remaining_volume = max_abs_power - first_bid_volume
                if remaining_volume < 0:
                    raise ValueError(
                        "Negative remaining volume for bidding. Check max_power and elasticity."
                    )

                bid_volume = remaining_volume / (unit.num_bids - 1)
                # calculate the remaining bids in isoelastic model
                # P = (Q/Q_max) ** (1/E)
                for i in range(1, unit.num_bids):
                    ratio = (first_bid_volume + i * bid_volume) / max_abs_power
                    if ratio <= 0:
                        continue
                    bid_price = ratio ** (1 / unit.elasticity)

                    bids.append(
                        {
                            "start_time": start,
                            "end_time": end,
                            "only_hours": only_hours,
                            "price": bid_price,
                            "volume": -bid_volume,
                            "node": unit.node,
                        }
                    )

            elif unit.elasticity_model == "linear":
                # LINEAR model: P = P_max - slope * Q
                # where slope = -(P_max / Q_max)
                # This ensures price drops linearly with volume
                bid_volume = max_abs_power / unit.num_bids
                slope = -(unit.max_price / max_abs_power)
                for i in range(unit.num_bids):
                    bid_price = unit.max_price + (slope * i * bid_volume)

                    bids.append(
                        {
                            "start_time": start,
                            "end_time": end,
                            "only_hours": only_hours,
                            "price": bid_price,
                            "volume": -bid_volume,
                            "node": unit.node,
                        }
                    )

        return self.remove_empty_bids(bids)

    def find_first_block_bid(
        self, elasticity: float, max_price: float, max_power: float
    ) -> float:
        """
        Calculate the first block bid volume at max_price. P = Price, Q = Quantity, E = Elasticity.
        Assumes isoelastic demand:

        .. math::
            Q = Q_{max} * P^E

        The first block bid is the volume that is always bid at maximum price, because the
        willingness to pay for it is higher than the markets maximal price.
        The first block bid volume is calculated by finding the intersection of the isoelastic demand
        curve and the maximum price in the marginal utility plot. All demand left of the intersection
        is always bought at maximum price and is called $Q_{first}$.

        .. math::
            Q_{first} = Q
            Q_{first} = Q_{max} * P^E

        Therefore:

        .. math::
            Q_{first} = power_{max} * (price_{max} ^ E)

        Returns:
            float: Volume > 0, demand that is always bought at max willingness to pay
        """
        volume = max_power * max_price**elasticity

        if abs(volume) > abs(max_power):
            raise ValueError(
                f"Calculated first block bid volume ({volume}) exceeds max power ({max_power})."
            )
        return volume


class DsmCapacityHeuristicBalancingStrategy(MinMaxStrategy):
    """
    Strategy for Positive/Negative CRM Reserve (Demand Side, i.e., up & down, symmetric).
    """

    def calculate_bids(self, unit, market_config, product_tuples, **kwargs):
        bids = []
        max_power = unit.max_plant_capacity
        min_power = unit.min_plant_capacity

        for product in product_tuples:
            start, end, only_hours = product
            block_times = [dt for dt in unit.index.get_date_list() if start <= dt < end]

            # For all time steps in block, calculate possible symmetric bid
            up_caps = []
            down_caps = []
            for t in block_times:
                flex = unit.flex_power_requirement.at[t]
                up_caps.append(max_power - flex)
                down_caps.append(flex - min_power)
            # The symmetric bid is the minimum capacity that is possible in *all* timesteps in the block
            symmetric_capacity = min(min(up_caps), min(down_caps))
            if symmetric_capacity > 0:
                bids.append(
                    {
                        "start_time": start,
                        "end_time": end,
                        "only_hours": only_hours,
                        "price": 0,  # or unit.calculate_marginal_cost(...)
                        "volume": symmetric_capacity,
                        "unit_id": unit.id,
                    }
                )
        return self.remove_empty_bids(bids)
