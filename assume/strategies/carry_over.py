# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Strategies for a plant that plans to take part of its electricity as negative
aFRR energy and catches up on the day-ahead market what it did not win.

The plan is fixed and has two parts per time step, both negative like every
demand: ``forecaster.demand`` (day-ahead) and ``forecaster.afrr_demand`` (aFRR).

Order of events (German market sequence):
    1. Day-ahead auction for day D+1, at noon of day D: the plant buys the
       day-ahead part of its plan and adds energy that is still pending, as far
       as there is room below ``unit.site_max_power``. The aFRR results up to the
       end of day D are known at that time.
    2. aFRR energy auction for day D+1, at the end of day D: the plant offers the
       aFRR part of its plan as downward energy, as far as there is still room.
    3. What it does not win is pending and enters step 1 of the next day.

"Pending" is planned minus procured energy since the first auctioned hour. It
therefore also covers day-ahead volumes that were not served.
"""

from datetime import timedelta

import numpy as np

from assume.common.base import MinMaxStrategy, SupportsMinMax
from assume.common.market_objects import MarketConfig, Orderbook, Product


def _check_plant(unit: SupportsMinMax) -> None:
    if getattr(unit.forecaster, "afrr_demand", None) is None:
        raise ValueError(f"{unit.id}: carry-over strategies need an 'afrr_profile'")
    if not getattr(unit, "site_max_power", 0) > 0:
        raise ValueError(f"{unit.id}: carry-over strategies need a 'site_max_power'")


class DemandEnergyCarryOverStrategy(MinMaxStrategy):
    """
    Day-ahead bid: planned day-ahead purchase plus pending energy.

    Pending energy goes first into the hour in which it was missing the day before.
    What does not fit there is spread over the other hours in proportion to their
    free capacity. The rest stays pending.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.first_step = None

    def calculate_bids(
        self,
        unit: SupportsMinMax,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        _check_plant(unit)
        steps = [product[0] for product in product_tuples]
        if self.first_step is None:
            self.first_step = steps[0]

        planned = np.array([-unit.forecaster.demand.at[t] for t in steps])
        carry_over = self._carry_over(unit, steps, planned)

        bids = []
        for product, base, extra in zip(product_tuples, planned, carry_over):
            unit.outputs["carry_over"].at[product[0]] = extra
            bids.append(
                {
                    "start_time": product[0],
                    "end_time": product[1],
                    "only_hours": product[2],
                    "price": unit.calculate_marginal_cost(product[0], 0.0),
                    "volume": -float(base + extra),
                    "node": unit.node,
                }
            )
        return self.remove_empty_bids(bids)

    def _carry_over(
        self, unit: SupportsMinMax, steps: list, planned: np.ndarray
    ) -> np.ndarray:
        """Pending energy to add in each of the given time steps."""
        first, last = self.first_step, steps[0] - unit.index.freq
        if last < first:
            return np.zeros(len(steps))

        plan = -(
            unit.forecaster.demand.loc[first:last]
            + unit.forecaster.afrr_demand.loc[first:last]
        )
        procured = (
            unit.outputs["energy_neg"].loc[first:last]
            - unit.outputs["energy"].loc[first:last]
        )
        pending = max(0.0, float((plan - procured).sum()))
        room = np.clip(unit.site_max_power - planned, 0.0, None)

        # energy that went missing in the same hours of the previous day
        lost = plan - procured + unit.outputs["carry_over"].loc[first:last]
        lost = np.clip(lost[-int(timedelta(days=1) / unit.index.freq) :], 0.0, None)
        carry_over = np.zeros(len(steps))
        if len(lost) == len(steps):
            carry_over = np.minimum(lost, room)
            if carry_over.sum() > pending:
                carry_over *= pending / carry_over.sum()

        rest, free = pending - carry_over.sum(), room - carry_over
        if rest > 0 and free.sum() > 0:
            carry_over += free * min(1.0, rest / free.sum())
        return carry_over

    def calculate_reward(
        self,
        unit: SupportsMinMax,
        marketconfig: MarketConfig,
        orderbook: Orderbook,
    ):
        """Remember the day-ahead price; ``energy_accepted_price`` is overwritten by redispatch."""
        for order in orderbook:
            unit.outputs["day_ahead_price"].at[order["start_time"]] = order[
                "accepted_price"
            ]
            unit.outputs["day_ahead_price_known"].at[order["start_time"]] = 1.0


class DemandCrmNegCarryOverStrategy(MinMaxStrategy):
    """
    Negative aFRR energy bid: the aFRR part of the plan, as far as there is room
    left after the day-ahead purchases.

    The plant competes with power plants and storage as a provider of downward
    energy (positive volume). A price is what a provider receives, so the plant
    bids minus the day-ahead price: it pays at most what the energy would have
    cost on the day-ahead market.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eom_market_id = kwargs.get("eom_market_id", "EOM")

    def calculate_bids(
        self,
        unit: SupportsMinMax,
        market_config: MarketConfig,
        product_tuples: list[Product],
        **kwargs,
    ) -> Orderbook:
        _check_plant(unit)
        bids = []
        for start, end, only_hours in product_tuples:
            room = unit.site_max_power + unit.outputs["energy"].at[start]
            volume = min(-unit.forecaster.afrr_demand.at[start], room)
            if volume <= 0:
                continue
            price = -self._day_ahead_price(unit, start)
            bids.append(
                {
                    "start_time": start,
                    "end_time": end,
                    "only_hours": only_hours,
                    "price": float(
                        np.clip(
                            price,
                            market_config.minimum_bid_price,
                            market_config.maximum_bid_price,
                        )
                    ),
                    "volume": float(volume),
                    "node": unit.node,
                }
            )
        return bids

    def _day_ahead_price(self, unit: SupportsMinMax, start) -> float:
        """Clearing price of the hour, or the forecast if the plant did not bid there."""
        if unit.outputs["day_ahead_price_known"].at[start]:
            return float(unit.outputs["day_ahead_price"].at[start])
        forecast = unit.forecaster.price.get(self.eom_market_id)
        return 0.0 if forecast is None else float(forecast.at[start])
