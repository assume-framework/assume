# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""
Unit tests for the carry-over strategies: a plant bids part of its planned
electricity as negative aFRR energy and buys what it did not win day-ahead on a
later day, as far as the site has free capacity.
"""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from assume.common.fast_pandas import FastIndex
from assume.common.forecaster import DemandForecaster
from assume.strategies.carry_over import (
    DemandCrmNegCarryOverStrategy,
    DemandEnergyCarryOverStrategy,
)
from assume.units import Demand

DAYS = 12
START = pd.Timestamp("2030-01-01")
H = timedelta(hours=1)


class _Cfg:
    additional_fields: list = []

    def __init__(self, market_id, product_type):
        self.market_id, self.product_type = market_id, product_type
        self.maximum_bid_price, self.minimum_bid_price = 9999.0, -9999.0


EOM = _Cfg("EOM", "energy")
AFRR = _Cfg("CRM_energy_neg", "energy_neg")


def _plant(day_ahead, afrr, site_max, forecast_price=50.0):
    index = FastIndex(start=START, end=START + timedelta(days=DAYS) - H, freq="h")
    n = DAYS * 24
    strategies = {
        "EOM": DemandEnergyCarryOverStrategy(),
        "CRM_energy_neg": DemandCrmNegCarryOverStrategy(),
    }
    return Demand(
        id="plant",
        unit_operator="op",
        technology="steel plant",
        bidding_strategies=strategies,
        max_power=-1e6,
        min_power=0,
        forecaster=DemandForecaster(
            index,
            market_prices={"EOM": forecast_price},
            demand=-np.broadcast_to(day_ahead, n).astype(float),
            afrr_demand=-np.broadcast_to(afrr, n).astype(float),
        ),
        price=3000.0,
        site_max_power=site_max,
    )


def _products(day):
    t0 = START + timedelta(days=day)
    return [(t0 + i * H, t0 + (i + 1) * H, None) for i in range(24)]


def _clear(unit, cfg, bids, share=1.0, price=0.0):
    """Accept the given share of every bid and feed the result back to the unit."""
    book = [
        dict(b, accepted_volume=b["volume"] * share, accepted_price=price) for b in bids
    ]
    unit.set_dispatch_plan(cfg, book)
    unit.calculate_cashflow_and_reward(cfg, book)
    return book


def _by_hour(bids):
    volume = np.zeros(24)
    for b in bids:
        volume[b["start_time"].hour] += b["volume"]
    return volume


def test_first_day_buys_only_the_plan():
    unit = _plant(day_ahead=60.0, afrr=20.0, site_max=100.0)
    bids = unit.calculate_bids(EOM, _products(0))
    assert _by_hour(bids) == pytest.approx(np.full(24, -60.0))
    assert {b["price"] for b in bids} == {3000.0}


def test_lost_energy_goes_to_the_same_hour_of_the_next_day():
    afrr = np.zeros(24)
    afrr[14] = 10.0
    unit = _plant(60.0, np.tile(afrr, DAYS), 100.0)
    _clear(unit, EOM, unit.calculate_bids(EOM, _products(0)))
    _clear(unit, AFRR, unit.calculate_bids(AFRR, _products(0)), share=0.0)
    expected = np.full(24, -60.0)
    expected[14] = -70.0
    assert _by_hour(unit.calculate_bids(EOM, _products(1))) == pytest.approx(expected)


def test_won_energy_is_not_bought_again():
    unit = _plant(60.0, 20.0, 100.0)
    _clear(unit, EOM, unit.calculate_bids(EOM, _products(0)))
    _clear(unit, AFRR, unit.calculate_bids(AFRR, _products(0)), share=1.0)
    bids = unit.calculate_bids(EOM, _products(1))
    assert _by_hour(bids) == pytest.approx(np.full(24, -60.0))


def test_overflow_is_spread_by_free_capacity():
    """50 MWh missing at 14:00, room 20 there; the other 30 go to 0:00-3:00 (room 40, 20)."""
    day_ahead, afrr = np.full(24, 100.0), np.zeros(24)
    day_ahead[14], afrr[14] = 80.0, 20.0
    day_ahead[0], day_ahead[1] = 60.0, 80.0
    unit = _plant(np.tile(day_ahead, DAYS), np.tile(afrr, DAYS), 100.0)
    _clear(unit, EOM, unit.calculate_bids(EOM, _products(0)))
    # aFRR lost completely and 30 MWh of the day-ahead purchase at 14:00 not served
    unit.outputs["energy"].at[START + 14 * H] += 30.0
    extra = -_by_hour(unit.calculate_bids(EOM, _products(1))) - day_ahead
    assert extra[14] == pytest.approx(20.0)
    assert extra[0] == pytest.approx(20.0)
    assert extra[1] == pytest.approx(10.0)
    assert extra.sum() == pytest.approx(50.0)


def test_energy_stays_pending_until_there_is_room():
    day_ahead = np.full(DAYS * 24, 100.0)
    day_ahead[:24] = 90.0  # aFRR planned on day 0 only
    day_ahead[72:] = 95.0  # free capacity again from day 3
    afrr = np.zeros(DAYS * 24)
    afrr[:24] = 10.0
    unit = _plant(day_ahead, afrr, 100.0)
    bought = []
    for day in range(6):
        bids = unit.calculate_bids(EOM, _products(day))
        bought.append(-_by_hour(bids).sum() - day_ahead[day * 24 : day * 24 + 24].sum())
        _clear(unit, EOM, bids)
    # 240 MWh lost on day 0, no room on days 1 and 2, then 24 x 5 MWh per day
    assert bought == pytest.approx([0, 0, 0, 120, 120, 0])


def test_afrr_bid_uses_the_room_left_and_the_day_ahead_price():
    unit = _plant(60.0, 30.0, 80.0)
    _clear(unit, EOM, unit.calculate_bids(EOM, _products(0)), price=42.0)
    # redispatch also reports as "energy" and overwrites energy_accepted_price
    unit.outputs["energy_accepted_price"].loc[START : START + 23 * H] = 0.0
    bids = unit.calculate_bids(AFRR, _products(0))
    assert _by_hour(bids) == pytest.approx(np.full(24, 20.0))
    assert {b["price"] for b in bids} == {-42.0}


def test_afrr_price_falls_back_to_the_forecast():
    unit = _plant(0.0, 30.0, 80.0, forecast_price=55.0)
    assert unit.calculate_bids(EOM, _products(0)) == []
    bids = unit.calculate_bids(AFRR, _products(0))
    assert {b["price"] for b in bids} == {-55.0}


def test_energy_balance_and_site_limit_over_several_days():
    """Independent bookkeeping: procured + pending = planned, never above the limit."""
    rng = np.random.default_rng(1)
    day_ahead = rng.uniform(20, 70, DAYS * 24)
    afrr = np.minimum(rng.uniform(0, 60, DAYS * 24), 100.0 - day_ahead)
    unit = _plant(day_ahead, afrr, 100.0)
    pending, procured = 0.0, 0.0
    for day in range(DAYS):
        span = slice(day * 24, day * 24 + 24)
        eom = _clear(unit, EOM, unit.calculate_bids(EOM, _products(day)), price=30.0)
        bought = -_by_hour([dict(o, volume=o["accepted_volume"]) for o in eom])
        extra = bought - day_ahead[span]
        assert (extra >= -1e-9).all()
        free = (100.0 - day_ahead[span]).sum()
        assert extra.sum() == pytest.approx(min(pending, free))

        share = rng.uniform(0, 0.6)
        crm = _clear(unit, AFRR, unit.calculate_bids(AFRR, _products(day)), share)
        won = _by_hour([dict(o, volume=o["accepted_volume"]) for o in crm])
        assert (bought + won <= 100.0 + 1e-9).all()

        pending += afrr[span].sum() - won.sum() - extra.sum()
        procured += bought.sum() + won.sum()
    assert procured + pending == pytest.approx(day_ahead.sum() + afrr.sum())
    assert pending > 0


@pytest.mark.parametrize("market", [EOM, AFRR])
def test_missing_inputs_are_reported(market):
    unit = _plant(60.0, 20.0, 0.0)
    with pytest.raises(ValueError, match="site_max_power"):
        unit.calculate_bids(market, _products(0))
    unit = _plant(60.0, 20.0, 100.0)
    unit.forecaster.afrr_demand = None
    with pytest.raises(ValueError, match="afrr_profile"):
        unit.calculate_bids(market, _products(0))
