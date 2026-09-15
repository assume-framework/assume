# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from assume.common.fast_pandas import FastSeries
from assume.common.forecaster import UnitForecaster
from assume.common.market_objects import MarketConfig
from assume.common.utils import datetime2timestamp
from assume.strategies.ev_aggregator import (
    EVPortfolioMemberStrategy,
    EVPortfolioStrategy,
)
from assume.units.electric_vehicle import ElectricVehicleUnit


def vehicle(
    prices=(10, 100, 50, 50),
    availability=(1, 1, 0, 1),
    trips=(0, 0, 0.2, 0),
    freq="1h",
    **kwargs,
):
    index = pd.date_range("2020-01-01", periods=len(prices), freq=freq)
    return ElectricVehicleUnit(
        id="ev",
        unit_operator="aggregator",
        technology="electric_vehicle",
        bidding_strategies={},
        forecaster=UnitForecaster(
            index, market_prices={"EOM": list(prices)}, availability=list(availability)
        ),
        capacity=1,
        max_power_charge=-1,
        max_power_discharge=1,
        initial_soc=0.5,
        trip_energy_consumption=list(trips),
        **kwargs,
    )


def test_arbitrage_driving_and_terminal_energy():
    unit = vehicle()
    plan = EVPortfolioStrategy().optimize(
        [unit], unit.index[0], unit.index[-1] + unit.index.freq
    )[unit.id]
    assert plan[unit.index[0]] == pytest.approx(-0.5)
    assert plan[unit.index[1]] == pytest.approx(0.8)
    assert plan[unit.index[2]] == 0
    for t, power in plan.items():
        unit.outputs["energy"].at[t] = power
    assert unit.energy_at(unit.index[-1] + unit.index.freq) == pytest.approx(0.5)
    assert sum(plan.values()) == pytest.approx(-0.2)


def test_shared_connection_limits_include_background():
    first = vehicle(availability=(1, 1, 1, 1), trips=(0, 0, 0, 0))
    second = vehicle(availability=(1, 1, 1, 1), trips=(0, 0, 0, 0))
    second.id = "second"
    times = list(first.index)
    plan = EVPortfolioStrategy(ev_import_limit_mw=0.5, ev_export_limit_mw=0.2).optimize(
        [first, second],
        times[0],
        times[-1] + first.index.freq,
        background_load=dict.fromkeys(times, 0.1),
    )
    net = np.array([-sum(plan[u.id][t] for u in (first, second)) + 0.1 for t in times])
    assert net.max() <= 0.5 + 1e-7
    assert net.min() >= -0.2 - 1e-7
    assert net.max() == pytest.approx(0.5)


def test_peak_charge_flattens_charging_and_import_fee_has_no_export_credit():
    unit = vehicle(
        prices=(10, 20, 30, 40), availability=(1, 1, 0, 1), trips=(0, 0, 0.4, 0)
    )
    unit.max_power_discharge = 0
    start, end = unit.index[0], unit.index[-1] + unit.index.freq
    plain = EVPortfolioStrategy().optimize([unit], start, end)[unit.id]
    peak = EVPortfolioStrategy(ev_peak_price=1000).optimize([unit], start, end)[unit.id]
    assert max(-p for p in peak.values()) < max(-p for p in plain.values())
    assert sum(peak.values()) == pytest.approx(-0.4)
    unit = vehicle(prices=(10, 100, 50, 50))
    tariff = EVPortfolioStrategy().optimize(
        [unit],
        start,
        end,
        grid_fees=dict.fromkeys(unit.index, 1000),
    )[unit.id]
    # Import-only fees eliminate arbitrage, but cannot pay for exports.
    assert sum(max(p, 0) for p in tariff.values()) == pytest.approx(0)
    assert -sum(tariff.values()) == pytest.approx(0.2)


def test_independent_and_joint_energy_objectives_match():
    units = [vehicle(), vehicle(availability=(0, 1, 1, 1), trips=(0.1, 0, 0, 0))]
    units[1].id = "other"
    start, end = units[0].index[0], units[0].index[-1] + units[0].index.freq
    strategy = EVPortfolioStrategy()
    joint = strategy.optimize(units, start, end)
    separate = {u.id: strategy.optimize([u], start, end)[u.id] for u in units}

    def cost(plan):
        return sum(
            -power * u.forecaster.price["EOM"].at[t]
            for u in units
            for t, power in plan[u.id].items()
        )

    assert cost(joint) == pytest.approx(cost(separate))


def test_contracted_capacity_allows_cheap_charging_up_to_threshold():
    unit = vehicle(
        prices=(10, 20, 30, 40), availability=(1, 1, 0, 1), trips=(0, 0, 0.4, 0)
    )
    unit.max_power_discharge = 0
    plan = EVPortfolioStrategy(ev_peak_price=1000, ev_observed_peak_mw=0.2).optimize(
        [unit],
        unit.index[0],
        unit.index[-1] + unit.index.freq,
    )[unit.id]
    assert -plan[unit.index[0]] == pytest.approx(0.2)
    assert -plan[unit.index[1]] == pytest.approx(0.2)
    assert max(-p for p in plan.values()) <= 0.2 + 1e-7


@pytest.mark.parametrize(
    "params",
    [
        {"ev_import_limit_mw": -1},
        {"ev_peak_price": float("nan")},
        {"ev_export_limit_mw": float("inf")},
        {"ev_background_load": -1},
    ],
)
def test_invalid_portfolio_limits(params):
    with pytest.raises(ValueError, match="finite/nonnegative"):
        EVPortfolioStrategy(**params)


def test_half_hour_efficiency_and_idempotent_dispatch():
    unit = vehicle(
        prices=(1, 2, 3, 4),
        availability=(1, 0, 1, 1),
        trips=(0, 0.1, 0, 0),
        freq="30min",
        efficiency_charge=0.8,
    )
    unit.outputs["energy"].at[unit.index[0]] = -0.5
    unit.outputs["energy"].at[unit.index[1]] = -1  # unplugged dispatch is clipped
    unit.execute_current_dispatch(unit.index[0], unit.index[-1])
    first = unit.outputs["soc"].copy()
    unit.execute_current_dispatch(unit.index[0], unit.index[-1])
    assert np.allclose(first, unit.outputs["soc"])
    assert unit.energy_at(unit.index[2]) == pytest.approx(0.6)


def test_storage_interface_respects_plug_availability():
    unit = vehicle()
    start, end = unit.index[2], unit.index[3]
    assert all(
        np.allclose(limit, 0) for limit in unit.calculate_min_max_charge(start, end)
    )
    assert all(
        np.allclose(limit, 0) for limit in unit.calculate_min_max_discharge(start, end)
    )


def test_tariff_does_not_commit_energy_and_rejected_bid_does():
    unit = vehicle()
    order = {
        "start_time": unit.index[0],
        "end_time": unit.index[1],
        "accepted_volume": -0.4,
        "accepted_price": 50,
    }
    unit.set_dispatch_plan(MarketConfig(product_type="grid_fee"), [order])
    assert unit.energy_at(unit.index[1]) == 0.5
    assert unit.outputs["energy_committed"].at[unit.index[0]] == 0
    order["accepted_volume"] = 0
    unit.set_dispatch_plan(MarketConfig(product_type="energy"), [order])
    plan = EVPortfolioStrategy().optimize(
        [unit], unit.index[0], unit.index[-1] + unit.index.freq
    )
    assert plan[unit.id][unit.index[0]] == pytest.approx(0)


def test_negative_prices_cannot_create_simultaneous_losses():
    unit = vehicle(
        prices=(-100, -100, -100, -100),
        availability=(1, 1, 1, 1),
        trips=(0, 0, 0, 0),
        efficiency_charge=0.8,
        efficiency_discharge=0.8,
    )
    plan = EVPortfolioStrategy().optimize(
        [unit], unit.index[0], unit.index[-1] + unit.index.freq
    )[unit.id]
    for t, power in plan.items():
        unit.outputs["energy"].at[t] = power
    unit.execute_current_dispatch(unit.index[0], unit.index[-1])
    assert unit.energy_at(unit.index[-1] + unit.index.freq) >= 0.5 - 1e-7
    assert np.allclose(list(plan.values()), unit.outputs["energy"])


def test_impossible_trip_degrades_instead_of_raising():
    """A trip the battery cannot cover is reported, not raised.

    The vehicle itself floors at min_soc and books unmet_driving_energy, so the
    aggregator has to plan the same way - a hard constraint would turn one
    under-charged car into an unsolvable portfolio.
    """
    unit = vehicle(trips=(0, 0, 2, 0))
    plan = EVPortfolioStrategy().optimize(
        [unit], unit.index[0], unit.index[-1] + unit.index.freq
    )
    assert unit.id in plan
    unmet = unit.outputs["ev_planned_unmet_energy"]
    assert unmet.at[unit.index[2]] > 0
    # The vehicle still charges as hard as it can beforehand.
    assert plan[unit.id][unit.index[0]] < 0


@pytest.mark.parametrize("mode", ["rolling_horizon", "perfect_foresight"])
def test_operator_bids_preserve_unit_and_node(mode):
    unit = vehicle()
    operator = SimpleNamespace(
        units={unit.id: unit},
        context=SimpleNamespace(
            current_timestamp=datetime2timestamp(unit.index[0] - unit.index.freq),
            addr="operator",
        ),
    )
    strategy = EVPortfolioStrategy(ev_horizon_mode=mode)
    products = [(unit.index[0], unit.index[1], None)]
    bids = strategy.calculate_bids(
        operator, MarketConfig(market_id="EOM", product_type="energy"), products
    )
    assert bids[0]["unit_id"] == unit.id
    assert bids[0]["node"] == unit.node
    assert bids[0]["volume"] < 0
    assert unit.outputs["energy"].at[unit.index[0]] == 0


def test_invalid_availability_and_plugged_driving():
    with pytest.raises(ValueError, match="binary"):
        vehicle(availability=(0.5, 1, 0, 1))
    with pytest.raises(ValueError, match="unplugged"):
        vehicle(trips=(0.1, 0, 0.2, 0))


def test_tariff_feedback_updates_price_and_changes_plan():
    from assume.common.forecast_algorithms import price_plus_grid_fee

    unit = vehicle()
    strategy = EVPortfolioStrategy()
    before = strategy.optimize([unit], unit.index[0], unit.index[-1] + unit.index.freq)
    market = MarketConfig(product_type="grid_fee")
    order = {
        "start_time": unit.index[0],
        "end_time": unit.index[1],
        "accepted_volume": 0,
        "accepted_price": 200,
    }
    unit.set_dispatch_plan(market, [order])
    EVPortfolioMemberStrategy().calculate_reward(unit, market, [order])
    # Explicitly publish zero for subsequent hours, rather than persist 200.
    unit.outputs["grid_fee_announced"].loc[unit.index[1] : unit.index[-1]] = 1
    unit.forecaster.price = price_plus_grid_fee(unit.forecaster.price, {}, unit=unit)
    after = strategy.optimize([unit], unit.index[0], unit.index[-1] + unit.index.freq)
    assert after[unit.id][unit.index[0]] > before[unit.id][unit.index[0]]
    assert unit.outputs["energy"].at[unit.index[0]] == 0


def test_csv_example_loads_independent_evs():
    from assume.scenario.loader_csv import (
        load_config_and_create_forecaster,
        setup_world,
    )
    from assume.world import World

    world = World()
    world.scenario_data = load_config_and_create_forecaster(
        inputs_path="examples/inputs",
        scenario="example_lv_tariff",
        study_case="no_tariff",
    )
    setup_world(world)
    world._validate_setup()
    operator = world.unit_operators["aggregator_operator"]
    assert len(operator.units) == 6
    assert all(isinstance(u, ElectricVehicleUnit) for u in operator.units.values())
    assert isinstance(operator.portfolio_strategies["EOM"], EVPortfolioStrategy)


def test_short_horizon_differs_from_perfect_foresight():
    unit = vehicle(
        prices=(50, 50, 1, 100), availability=(1, 1, 1, 1), trips=(0, 0, 0, 0)
    )
    operator = SimpleNamespace(
        units={unit.id: unit},
        context=SimpleNamespace(
            current_timestamp=datetime2timestamp(unit.index[0] - unit.index.freq),
            addr="operator",
        ),
    )
    product = [(unit.index[0], unit.index[1], None)]
    market = MarketConfig(market_id="EOM", product_type="energy")
    rolling = EVPortfolioStrategy(ev_look_ahead_horizon="1h").calculate_bids(
        operator, market, product
    )
    perfect = EVPortfolioStrategy(ev_horizon_mode="perfect_foresight").calculate_bids(
        operator, market, product
    )
    assert rolling[0]["volume"] == pytest.approx(0)
    # Hours 0 and 1 are both priced at 50, so which of them carries the early
    # discharge is an arbitrary tie-break; assert the behaviour that matters,
    # namely that foresight makes the vehicle trade the 1 -> 100 spread at all.
    planned = unit.outputs["ev_planned_energy"]
    assert planned.at[unit.index[2]] < 0
    assert planned.at[unit.index[3]] > 0
    assert planned.at[unit.index[0]] + planned.at[unit.index[1]] > 0


def test_rolling_window_extends_through_return_and_recharge():
    unit = vehicle(
        prices=(10, 10, 10, 10), availability=(1, 0, 0, 1), trips=(0, 0.4, 0.4, 0)
    )
    operator = SimpleNamespace(
        units={unit.id: unit},
        context=SimpleNamespace(
            current_timestamp=datetime2timestamp(unit.index[0] - unit.index.freq),
            addr="operator",
        ),
    )
    bids = EVPortfolioStrategy(ev_look_ahead_horizon="3h").calculate_bids(
        operator,
        MarketConfig(market_id="EOM", product_type="energy"),
        [(unit.index[0], unit.index[1], None)],
    )
    assert bids[0]["volume"] <= -0.3 + 1e-7
    assert unit.outputs["ev_planned_energy"].at[unit.index[3]] < 0


def test_portfolio_keeps_vehicle_availability_separate():
    first = vehicle()
    second = vehicle(availability=(0, 1, 1, 1), trips=(0.1, 0, 0, 0))
    second.id = "second"
    plan = EVPortfolioStrategy().optimize(
        [first, second], first.index[0], first.index[-1] + first.index.freq
    )
    assert plan[first.id][first.index[0]] < 0
    assert plan[second.id][second.index[0]] == 0


def test_published_products_beyond_simulation_are_ignored():
    unit = vehicle()
    operator = SimpleNamespace(
        units={unit.id: unit},
        context=SimpleNamespace(
            current_timestamp=datetime2timestamp(unit.index[-2]), addr="operator"
        ),
    )
    bids = EVPortfolioStrategy().calculate_bids(
        operator,
        MarketConfig(product_type="grid_fee"),
        [
            (
                unit.index[-1] + unit.index.freq,
                unit.index[-1] + 2 * unit.index.freq,
                None,
            )
        ],
    )
    assert bids == []


# ---------------------------------------------------------------------------
# Regression tests for the portfolio fixes
# ---------------------------------------------------------------------------


def _operator(units, now):
    return SimpleNamespace(
        units={u.id: u for u in units},
        context=SimpleNamespace(current_timestamp=datetime2timestamp(now), addr="op"),
    )


def test_shared_horizon_stays_feasible_for_every_vehicle():
    """The terminal SOC is imposed at one shared horizon end, so that end has to
    suit every vehicle - not just the one that asked for the longest window."""
    idx = pd.date_range("2020-01-01", periods=8, freq="1h")

    def ev(uid, availability, trips, mpc):
        return ElectricVehicleUnit(
            id=uid,
            unit_operator="agg",
            technology="electric_vehicle",
            bidding_strategies={},
            forecaster=UnitForecaster(
                idx, market_prices={"EOM": [50.0] * 8}, availability=list(availability)
            ),
            capacity=1,
            max_power_charge=mpc,
            max_power_discharge=0,
            initial_soc=0.5,
            trip_energy_consumption=list(trips),
        )

    # A is a slow charger away early, so it drags the shared horizon outwards;
    # B is away at the far end and used to be handed an impossible terminal SOC.
    a = ev("A", (1, 0, 0, 1, 1, 1, 1, 1), (0, 0.3, 0.3, 0, 0, 0, 0, 0), -0.12)
    b = ev("B", (1, 1, 1, 1, 1, 1, 0, 0), (0, 0, 0, 0, 0, 0, 0.25, 0.25), -0.05)
    bids = EVPortfolioStrategy(ev_look_ahead_horizon="3h").calculate_bids(
        _operator([a, b], idx[0] - a.index.freq),
        MarketConfig(market_id="EOM", product_type="energy"),
        [(idx[0], idx[1], None)],
    )
    assert {bid["unit_id"] for bid in bids} == {"A", "B"}


def test_grid_fee_is_not_credited_to_v2g_exports():
    """A volumetric tariff is levied on withdrawal; feed-in must not earn it."""
    from assume.common.forecast_algorithms import price_plus_grid_fee

    # Lossy round trip, so harvesting a fee credit would have to be strictly
    # profitable to be worth doing - no break-even tie to hide behind.
    unit = vehicle(
        prices=(50, 50, 50, 50),
        availability=(1, 1, 1, 1),
        trips=(0,) * 4,
        efficiency_charge=0.95,
        efficiency_discharge=0.95,
    )
    # Announce a steep fee for the first two hours, nothing afterwards.
    unit.outputs["grid_fee_announced"].loc[unit.index[0] : unit.index[-1]] = 1
    unit.outputs["grid_fee_accepted_price"].loc[unit.index[0] : unit.index[1]] = 280.0
    unit.forecaster.price = price_plus_grid_fee(unit.forecaster.price, {}, unit=unit)

    bids = EVPortfolioStrategy(ev_horizon_mode="perfect_foresight").calculate_bids(
        _operator([unit], unit.index[0] - unit.index.freq),
        MarketConfig(market_id="EOM", product_type="energy"),
        [(unit.index[0], unit.index[1], None)],
    )
    planned = unit.outputs["ev_planned_energy"]
    # With a flat energy price the fee creates no arbitrage at all, so the
    # vehicle must not discharge into the fee hours to harvest a credit.
    assert planned.at[unit.index[0]] <= 1e-9
    assert planned.at[unit.index[1]] <= 1e-9
    assert bids[0]["volume"] <= 1e-9


def test_peak_and_fee_are_billed_on_the_whole_connection():
    """Background load shares the connection, so it counts towards the peak."""
    first = vehicle(availability=(1, 1, 1, 1), trips=(0, 0, 0, 0))
    second = vehicle(availability=(1, 1, 1, 1), trips=(0, 0, 0, 0))
    second.id = "second"
    for unit in (first, second):
        unit.max_power_discharge = 0
    times = list(first.index)
    background = 0.1
    contracted = 0.5
    plan = EVPortfolioStrategy(
        ev_peak_price=1e5, ev_observed_peak_mw=contracted
    ).optimize(
        [first, second],
        times[0],
        times[-1] + first.index.freq,
        background_load=dict.fromkeys(times, background),
    )
    total = [-sum(plan[u.id][t] for u in (first, second)) + background for t in times]
    # The fleet may fill the contracted capacity, but not exceed it once the
    # background load is counted in - which is what the DSO actually meters.
    assert max(total) <= contracted + 1e-6


def test_realised_peak_carries_across_rolling_rounds():
    """A rolling plan must not re-buy a peak it has already been billed for."""
    unit = vehicle(prices=(10, 10, 10, 10), availability=(1, 1, 1, 1), trips=(0,) * 4)
    unit.max_power_discharge = 0
    strategy = EVPortfolioStrategy(ev_peak_price=1e4)
    assert strategy._realised_peak([unit], unit.index[0]) == 0.0
    unit.outputs["energy"].at[unit.index[0]] = -0.4
    assert strategy._realised_peak([unit], unit.index[2]) == pytest.approx(0.4)


def test_relaxation_and_milp_agree_on_the_plan():
    """The LP-first path is a speed-up, not a different model."""
    units = [vehicle(), vehicle(availability=(0, 1, 1, 1), trips=(0.1, 0, 0, 0))]
    units[1].id = "other"
    start, end = units[0].index[0], units[0].index[-1] + units[0].index.freq
    relaxed = EVPortfolioStrategy().optimize(units, start, end)
    forced = EVPortfolioStrategy(ev_force_milp=True).optimize(units, start, end)

    def cost(plan):
        return sum(
            -power * u.forecaster.price["EOM"].at[t]
            for u in units
            for t, power in plan[u.id].items()
        )

    assert cost(relaxed) == pytest.approx(cost(forced))


def test_negative_prices_still_force_the_milp():
    """Relaxing the disjunction under negative prices would invent free energy."""
    unit = vehicle(
        prices=(-100, -100, -100, -100),
        availability=(1, 1, 1, 1),
        trips=(0, 0, 0, 0),
        efficiency_charge=0.8,
        efficiency_discharge=0.8,
    )
    plan = EVPortfolioStrategy().optimize(
        [unit], unit.index[0], unit.index[-1] + unit.index.freq
    )[unit.id]
    for t, power in plan.items():
        unit.outputs["energy"].at[t] = power
    unit.execute_current_dispatch(unit.index[0], unit.index[-1])
    # The realised dispatch must match the plan: nothing was clipped away.
    assert np.allclose(list(plan.values()), unit.outputs["energy"])


def test_typo_in_an_ev_parameter_is_rejected():
    with pytest.raises(ValueError, match="Unknown EV portfolio parameters"):
        EVPortfolioStrategy(ev_look_ahead_horizen="24h")
    # Parameters belonging to other strategies are left alone.
    EVPortfolioStrategy(grid_fee_base=30.0)


@pytest.mark.parametrize(
    "params",
    [{"min_power_charge": -0.5}, {"ramp_up_discharge": 0.5}],
)
def test_unmodelled_storage_limits_are_rejected(params):
    with pytest.raises(ValueError, match="minimum power or ramp limits"):
        vehicle(**params)


def test_declared_background_load_reaches_the_simulation_path():
    """`ev_background_load` has to bind in calculate_bids, not only in a
    direct optimize() call from the offline harness.

    A connection limit that the vehicles alone can respect, but that the whole
    connection cannot, is the case that tells the two apart.
    """
    unit = vehicle(prices=(10, 10, 10, 10), availability=(1, 1, 1, 1), trips=(0,) * 4)
    unit.max_power_discharge = 0
    limit, background = 0.5, 0.2
    market = MarketConfig(
        market_id="EOM",
        product_type="energy",
        maximum_bid_price=3000,
        minimum_bid_price=-500,
    )
    products = [(t, t + unit.index.freq, None) for t in unit.index[1:]]
    strategy = EVPortfolioStrategy(
        ev_horizon_mode="perfect_foresight",
        ev_import_limit_mw=limit,
        ev_background_load=background,
    )
    bids = strategy.calculate_bids(_operator([unit], unit.index[0]), market, products)
    charging = [-b["volume"] for b in bids]
    assert charging, "the fleet should still charge under the limit"
    # Without the background load the fleet would be free to draw the full
    # `limit`; the other load behind the meter has to take its share first.
    assert max(charging) <= limit - background + 1e-6


def test_background_load_raises_the_realised_peak_floor():
    """The capacity charge is billed on the connection, so the peak already
    delivered has to include the load behind the same meter."""
    unit = vehicle(prices=(10, 10, 10, 10), availability=(1, 1, 1, 1), trips=(0,) * 4)
    unit.max_power_discharge = 0
    unit.outputs["energy"].at[unit.index[0]] = -0.4
    bare = EVPortfolioStrategy(ev_peak_price=1e4)
    metered = EVPortfolioStrategy(ev_peak_price=1e4, ev_background_load=0.1)
    assert bare._realised_peak([unit], unit.index[2]) == pytest.approx(0.4)
    assert metered._realised_peak([unit], unit.index[2]) == pytest.approx(0.5)


def _attach_background(units, name, values):
    """Give every vehicle the same connection-level background series."""
    for unit in units:
        setattr(unit.forecaster, name, FastSeries(index=unit.index, value=list(values)))


def _charging_by_hour(strategy, unit):
    market = MarketConfig(
        market_id="EOM",
        product_type="energy",
        maximum_bid_price=3000,
        minimum_bid_price=-500,
    )
    products = [(t, t + unit.index.freq, None) for t in unit.index[1:]]
    bids = strategy.calculate_bids(_operator([unit], unit.index[0]), market, products)
    return {b["start_time"]: -b["volume"] for b in bids}


def test_variable_background_load_moves_which_hour_the_limit_binds():
    """The point of a profile rather than a constant.

    A flat background shifts every hour alike, so the fleet still buys the whole
    requirement in the cheapest hour.  A background that peaks in that very hour
    leaves less of the connection for the cars and pushes the energy elsewhere -
    which is the coincidence a flat mean cannot represent, even at equal mean.
    """
    limit, needed = 0.5, 0.4

    def plan(**background):
        unit = vehicle(
            prices=(50, 10, 100, 100), availability=(1, 1, 1, 1), trips=(0,) * 4
        )
        unit.max_power_discharge = 0
        profile = background.pop("profile", None)
        if profile is not None:
            _attach_background([unit], "connection_load", profile)
        strategy = EVPortfolioStrategy(
            ev_horizon_mode="perfect_foresight",
            ev_import_limit_mw=limit,
            ev_terminal_soc=0.9,
            **background,
        )
        return unit, _charging_by_hour(strategy, unit)

    # Same mean background either way; only its shape differs.
    unit, flat = plan(ev_background_load=0.1)
    cheapest = unit.index[1]
    assert flat[cheapest] == pytest.approx(limit - 0.1)
    assert sum(flat.values()) == pytest.approx(needed)

    unit, peaked = plan(
        ev_background_load="connection_load", profile=(0.0, 0.4, 0.0, 0.0)
    )
    assert peaked[cheapest] == pytest.approx(limit - 0.4)
    # The requirement does not go away, it moves to hours the background leaves free.
    assert sum(peaked.values()) == pytest.approx(needed)


def test_variable_background_peaks_the_connection_where_it_coincides():
    """`_realised_peak` has to add the background step by step.

    Adding a scalar to the fleet's own maximum finds the hour the fleet peaked;
    the DSO bills the hour the *connection* peaked, and with a varying
    background those are different hours.
    """
    unit = vehicle(prices=(10, 10, 10, 10), availability=(1, 1, 1, 1), trips=(0,) * 4)
    unit.outputs["energy"].at[unit.index[0]] = -0.4
    unit.outputs["energy"].at[unit.index[1]] = -0.1
    _attach_background([unit], "connection_load", (0.0, 0.5, 0.0, 0.0))
    strategy = EVPortfolioStrategy(
        ev_peak_price=1e4, ev_background_load="connection_load"
    )
    # Fleet peak is 0.4 in hour 0; connection peak is 0.1 + 0.5 in hour 1.
    assert strategy._realised_peak([unit], unit.index[2]) == pytest.approx(0.6)


def test_background_load_column_must_be_named():
    with pytest.raises(ValueError, match="column must be named"):
        EVPortfolioStrategy(ev_background_load="")


def test_background_load_profile_must_be_declared_on_every_vehicle():
    unit = vehicle(prices=(10, 10, 10, 10), availability=(1, 1, 1, 1), trips=(0,) * 4)
    strategy = EVPortfolioStrategy(ev_background_load="connection_load")
    with pytest.raises(ValueError, match="missing from the forecast"):
        strategy._background([unit], list(unit.index))


def test_background_load_profile_must_agree_across_the_connection():
    """A ``{unit_id}_`` prefixed column beats the shared one, so per-vehicle
    background is easy to declare by accident and has to be rejected rather than
    silently meaning one connection per car."""
    first = vehicle(prices=(10, 10, 10, 10), availability=(1, 1, 1, 1), trips=(0,) * 4)
    second = vehicle(prices=(10, 10, 10, 10), availability=(1, 1, 1, 1), trips=(0,) * 4)
    second.id = "ev2"
    _attach_background([first], "connection_load", (0.1, 0.1, 0.1, 0.1))
    _attach_background([second], "connection_load", (0.2, 0.2, 0.2, 0.2))
    strategy = EVPortfolioStrategy(ev_background_load="connection_load")
    with pytest.raises(ValueError, match="differs between vehicles"):
        strategy._background([first, second], list(first.index))


def test_background_load_profile_rejects_impossible_values():
    unit = vehicle(prices=(10, 10, 10, 10), availability=(1, 1, 1, 1), trips=(0,) * 4)
    _attach_background([unit], "connection_load", (0.1, -0.1, 0.1, 0.1))
    strategy = EVPortfolioStrategy(ev_background_load="connection_load")
    with pytest.raises(ValueError, match="finite/nonnegative"):
        strategy._background([unit], list(unit.index))


def test_background_load_profile_reaches_the_simulation_path():
    """The declared column has to be attached to the vehicles' forecasters by the
    CSV loader, or the strategy would look for a series nobody supplied.

    Every study case names `aggregator_load_profile`, so this also pins that the
    portfolio optimises against the shaped background rather than a flat number -
    which is what a load-dependent tariff needs in order to carry information the
    clock does not already have.
    """
    from assume.scenario.loader_csv import (
        load_config_and_create_forecaster,
        setup_world,
    )
    from assume.world import World

    root = Path(__file__).parent.parent / "examples" / "inputs" / "example_lv_tariff"

    world = World()
    world.scenario_data = load_config_and_create_forecaster(
        inputs_path=str(root.parent),
        scenario="example_lv_tariff",
        study_case="constrained",
    )
    setup_world(world)
    world._validate_setup()

    operator = next(
        op
        for op in world.unit_operators.values()
        if op.units
        and all(isinstance(u, ElectricVehicleUnit) for u in op.units.values())
    )
    strategy = operator.portfolio_strategies["EOM"]
    assert strategy.background_load == "aggregator_load_profile"
    units = list(operator.units.values())
    times = list(units[0].index)[:4]

    expected = pd.read_csv(root / "forecasts_df.csv", index_col=0)[
        "aggregator_load_profile"
    ]
    assert strategy._background(units, times) == pytest.approx(
        list(expected.to_numpy()[:4])
    )
    # The shape is the whole point; a flat profile would make the load-dependent
    # tariff a relabelled time-of-use fee.
    assert expected.max() > 1.5 * expected.min()


@pytest.mark.parametrize(
    "case,operators",
    [("constrained", 1), ("peak_price", 1), ("capacity_charge", 1), ("independent", 6)],
)
def test_new_study_cases_load_and_reach_the_strategy(case, operators):
    """The ported harness cases are ordinary study cases: they must set up, pass
    world validation, and carry their `ev_*` keys into the portfolio strategy."""
    from assume.scenario.loader_csv import (
        load_config_and_create_forecaster,
        setup_world,
    )
    from assume.world import World

    world = World()
    world.scenario_data = load_config_and_create_forecaster(
        inputs_path="examples/inputs",
        scenario="example_lv_tariff",
        study_case=case,
    )
    setup_world(world)
    world._validate_setup()
    ev_operators = [
        op
        for op in world.unit_operators.values()
        if op.units
        and all(isinstance(u, ElectricVehicleUnit) for u in op.units.values())
    ]
    assert len(ev_operators) == operators
    assert sum(len(op.units) for op in ev_operators) == 6
    strategy = ev_operators[0].portfolio_strategies["EOM"]
    assert isinstance(strategy, EVPortfolioStrategy)
    assert strategy.background_load == "aggregator_load_profile"
    if case == "constrained":
        assert strategy.import_limit == pytest.approx(0.025)
        assert strategy.export_limit == pytest.approx(0.025)
    if case == "peak_price":
        assert strategy.peak_price == pytest.approx(1000.0)
    if case == "capacity_charge":
        assert strategy.peak_price == pytest.approx(2000.0)
        assert strategy.observed_peak == pytest.approx(0.02)


def test_every_tariff_case_announces_the_full_day():
    """A fee announced for fewer hours than the planning window is flat inside
    each round, so it cannot reallocate load within one and the response is a
    controller artefact. `tou_tariff_myopic` is the deliberate exception.

    Also pins the shared background load: peaks are only comparable across cases
    if every case sits behind the same connection.

    Building cases are scheduled by `Building` rather than `EVPortfolioStrategy`
    and express both quantities elsewhere, so they are checked against the same
    numbers through their own inputs by the test below.
    """
    import yaml

    cases = yaml.safe_load(
        open("examples/inputs/example_lv_tariff/config.yaml", encoding="utf-8")
    )
    announced = {}
    for name, case in cases.items():
        if case.get("residential_dsm_units"):
            continue
        params = case.get("bidding_strategy_params", {})
        assert params.get("ev_background_load") == "aggregator_load_profile", name
        # Every case plans over the same window, or the cases are not comparable.
        assert params.get("ev_look_ahead_horizon") == "27h", name
        tariff = case["markets_config"].get("GridTariff")
        if tariff is not None:
            product = tariff["products"][0]
            announced[name] = product["count"]
            # The announcement must reach the end of the planning window: any
            # shortfall is served by the persisted value instead of a published
            # fee, which is the defect `tou_tariff_myopic` exists to show.
            if name != "tou_tariff_myopic":
                reach = pd.Timedelta(product["first_delivery"]) + pd.Timedelta(
                    hours=product["count"]
                )
                assert reach >= pd.Timedelta(params["ev_look_ahead_horizon"]), name

    assert announced, "the scenario should still have tariff cases"
    assert announced.pop("tou_tariff_myopic") == 1
    assert announced and all(count == 24 for count in announced.values()), announced


def test_building_cases_share_the_connection_and_the_planning_window():
    """The building comparison is only a comparison if both paths sit behind the
    same connection and plan over the same window.

    The EV cases say so in `bidding_strategy_params`; the building says it in two
    other places entirely -- its inflexible demand is a forecast column and its
    look-ahead is a column in residential_dsm_units.csv -- so the same two
    numbers have to be pinned there, or the two paths quietly drift apart and the
    run measures the drift.
    """
    import yaml

    root = Path("examples/inputs/example_lv_tariff")
    cases = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    building_cases = {
        name: case for name, case in cases.items() if case.get("residential_dsm_units")
    }
    assert building_cases, "the scenario should still have building cases"

    forecasts = pd.read_csv(root / "forecasts_df.csv", index_col=0)
    for name, case in building_cases.items():
        units = pd.read_csv(root / case["residential_dsm_units"])
        building = units.name.dropna().iloc[0]
        # Same 27h planning window as ev_look_ahead_horizon above.
        assert units.look_ahead_horizon.dropna().iloc[0] == "27h", name
        # The same other load behind the same meter as ev_background_load above,
        # expressed as the building's own demand. Both paths read one column, so
        # the connection is one physical thing across the whole comparison.
        load = forecasts[f"{building}_load_profile"]
        assert load.mean() == pytest.approx(0.005), name
        # The building already buys this load itself, so its demand file must not
        # also carry the `household_lv` unit the EV cases put on the feeder for
        # the DSO to forecast - otherwise the same load is bought twice.
        assert case.get("demand_units") == "demand_units_building.csv", name
        household = pd.read_csv(root / "demand_units_building.csv", index_col=0)
        assert "household_lv" not in household.index, name
        # A building case must not also carry EV units, or the fleet is doubled.
        assert case.get("electric_vehicle_units") is None, name

        # The building's vehicles are the standalone fleet, component for
        # component; a comparison of two different fleets measures nothing.
        evs = pd.read_csv(root / "electric_vehicle_units.csv", index_col=0)
        components = units[units.technology.astype(str).str.startswith("electric_")]
        components = components.set_index(
            components.technology.str.removeprefix("electric_vehicle_")
        )
        assert sorted(components.index) == sorted(evs.index), name
        for field in (
            "capacity",
            "min_soc",
            "max_soc",
            "initial_soc",
            "max_power_charge",
            "max_power_discharge",
            "efficiency_charge",
            "efficiency_discharge",
        ):
            left = evs[field].abs().round(9)
            assert left.equals(components[field].abs().round(9).reindex(left.index)), (
                f"{name}: {field}"
            )
        # ...driven by the same profiles, written twice under two naming schemes.
        for ev in evs.index:
            for kind in ("availability_profile", "trip_energy_consumption"):
                mirror = f"{building}_electric_vehicle_{ev}_{kind}"
                assert forecasts[f"{ev}_{kind}"].equals(forecasts[mirror]), (
                    f"{name}: {mirror}"
                )


def test_announcement_frequency_ablation_differs_only_in_frequency():
    """The daily-announcement case is an ablation, so it must differ from
    `tou_tariff` in `opening_frequency` and in nothing else."""
    import yaml

    cases = yaml.safe_load(
        open("examples/inputs/example_lv_tariff/config.yaml", encoding="utf-8")
    )
    hourly = cases["tou_tariff"]
    daily = cases["tou_tariff_daily_announcement"]
    assert hourly["bidding_strategy_params"] == daily["bidding_strategy_params"]
    assert hourly["markets_config"]["EOM"] == daily["markets_config"]["EOM"]

    a = dict(hourly["markets_config"]["GridTariff"])
    b = dict(daily["markets_config"]["GridTariff"])
    assert a.pop("opening_frequency") == "1h"
    assert b.pop("opening_frequency") == "24h"
    assert a == b
