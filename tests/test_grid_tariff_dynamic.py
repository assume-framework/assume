# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The load-dependent LV tariff: the DSO's transformer forecast and the headroom
it feeds.

The mechanism is deliberately in two halves. ``transformer_utilisation`` says how
much of the transformer is already taken by load that will not respond to a
tariff; ``headroom_at`` turns that into the volume the DSO offers at the base
price. The published fee is then settled by the clearing, so it depends on what
the aggregators actually announced - which is what separates this from a
time-of-use fee.
"""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from assume.common.exceptions import ValidationError
from assume.common.fast_pandas import FastIndex, FastSeries
from assume.common.forecast_algorithms import calculate_naive_transformer_utilisation
from assume.common.forecaster import (
    DemandForecaster,
    DsoForecaster,
    PowerplantForecaster,
)
from assume.strategies.grid_tariff import GridFeeDsoStrategy
from assume.units.demand import Demand
from assume.units.powerplant import PowerPlant

ROOT = Path(__file__).parent.parent / "examples" / "inputs" / "example_lv_tariff"
RATING = 0.025


def index(periods=4):
    return FastIndex(start="2020-01-01", freq="1h", periods=periods)


def demand_unit(id, node, values):
    idx = index(len(values))
    series = FastSeries(index=idx, value=0.0)
    # Demand forecasts are negative for consumption.
    series[:] = [-abs(v) for v in values]
    return Demand(
        id=id,
        unit_operator="op",
        technology="inflex_demand",
        bidding_strategies={},
        max_power=-1.0,
        min_power=0.0,
        node=node,
        forecaster=DemandForecaster(index=idx, demand=series),
    )


def utilisation_of(units, rating=RATING, periods=4):
    return calculate_naive_transformer_utilisation(
        index(periods), tuple(units), (), preprocess_information=rating
    )


# ---------------------------------------------------------------------------
# the forecast
# ---------------------------------------------------------------------------


def test_utilisation_is_node_load_over_the_rating():
    """The headline contract: node load divided by the transformer rating."""
    load = demand_unit("household_lv", "lv_node", [0.005, 0.010, 0.0125, 0.0025])
    result = utilisation_of([load])
    assert list(result["lv_node_transformer_utilisation"]) == pytest.approx(
        [0.2, 0.4, 0.5, 0.1]
    )


def test_nodes_do_not_leak_into_each_other():
    """A national demand on another bus must not reach the LV transformer.

    This is the defect that rules out ``calculate_naive_congestion_signal`` for
    this job: it sums *both* endpoints of every line, so an lv_node-to-slack line
    hands back national residual load divided by a transformer rating.
    """
    lv = demand_unit("household_lv", "lv_node", [0.005] * 4)
    national = demand_unit("demand_EOM", "node0", [45000.0] * 4)
    result = utilisation_of([lv, national])
    assert list(result["lv_node_transformer_utilisation"]) == pytest.approx([0.2] * 4)
    assert result["node0_transformer_utilisation"].iloc[0] > 1e6


def test_the_dso_token_unit_does_not_offset_the_load_it_measures():
    """The DSO is a powerplant only so it can bid; it must not count as generation.

    Its 0.001 MW would otherwise be subtracted from a 0.025 MW transformer - a 4 %
    error that would look entirely plausible in the output.
    """
    idx = index()
    lv = demand_unit("household_lv", "lv_node", [0.005] * 4)
    dso = PowerPlant(
        id="DSO",
        unit_operator="dso_operator",
        technology="grid_operator",
        bidding_strategies={},
        max_power=0.001,
        min_power=0.0,
        efficiency=1.0,
        node="lv_node",
        forecaster=PowerplantForecaster(index=idx),
    )
    result = utilisation_of([lv, dso])
    assert list(result["lv_node_transformer_utilisation"]) == pytest.approx([0.2] * 4)


def test_no_rating_means_no_forecast():
    """Absent a rating the forecast says nothing, like the other node-wise ones."""
    lv = demand_unit("household_lv", "lv_node", [0.005] * 4)
    assert (
        calculate_naive_transformer_utilisation(
            index(), (lv,), (), preprocess_information=None
        )
        == {}
    )


@pytest.mark.parametrize("rating", [0.0, -1.0])
def test_a_nonsense_rating_raises(rating):
    lv = demand_unit("household_lv", "lv_node", [0.005] * 4)
    with pytest.raises(ValueError, match="rating"):
        utilisation_of([lv], rating=rating)


def test_dso_forecaster_rejects_a_nonsense_rating():
    with pytest.raises(ValidationError):
        DsoForecaster(index=index(), trafo_rating=0.0)


# ---------------------------------------------------------------------------
# the headroom
# ---------------------------------------------------------------------------


def dso_unit(utilisation, node="lv_node"):
    idx = index(len(utilisation))
    series = FastSeries(index=idx, value=0.0)
    series[:] = list(utilisation)
    return SimpleNamespace(
        id="DSO",
        node=node,
        forecaster=SimpleNamespace(
            trafo_rating=RATING,
            transformer_utilisation={f"{node}_transformer_utilisation": series},
        ),
    )


def test_headroom_shrinks_as_the_transformer_fills():
    strategy = GridFeeDsoStrategy(grid_fee_base=30.0, grid_fee_trafo_rating=RATING)
    unit = dso_unit([0.2, 0.4, 0.8, 0.0])
    starts = list(pd.date_range("2020-01-01", periods=4, freq="1h"))
    got = [strategy.headroom_at(unit, s) for s in starts]
    assert got == pytest.approx([0.020, 0.015, 0.005, 0.025])


def test_headroom_floors_at_zero_when_the_transformer_is_already_over():
    """An overloaded transformer has nothing left to sell, not a negative amount."""
    strategy = GridFeeDsoStrategy(grid_fee_base=30.0, grid_fee_trafo_rating=RATING)
    unit = dso_unit([1.4])
    assert strategy.headroom_at(unit, pd.Timestamp("2020-01-01")) == 0.0


def test_a_missing_forecast_raises_instead_of_going_quietly_constant():
    """Falling back here would look exactly like a working dynamic tariff."""
    strategy = GridFeeDsoStrategy(grid_fee_base=30.0, grid_fee_trafo_rating=RATING)
    unit = dso_unit([0.2])
    unit.forecaster.transformer_utilisation = {}
    with pytest.raises(ValueError, match="transformer_utilisation"):
        strategy.headroom_at(unit, pd.Timestamp("2020-01-01"))


def test_without_a_rating_the_strategy_is_unchanged():
    """The no-regression path: capacity_tariff and friends must not move."""
    strategy = GridFeeDsoStrategy(grid_fee_base=30.0, grid_fee_headroom=0.012)
    assert strategy.headroom_at(None, None) == 0.012
    assert GridFeeDsoStrategy(grid_fee_base=30.0).headroom_at(None, None) is None


def test_a_fixed_and_a_derived_headroom_are_mutually_exclusive():
    """Letting one silently win would make half the configuration a no-op."""
    with pytest.raises(ValueError, match="mutually exclusive"):
        GridFeeDsoStrategy(grid_fee_headroom=0.012, grid_fee_trafo_rating=RATING)


def test_the_scarcity_block_is_what_the_transformer_cannot_take():
    """The two blocks have to partition the offered volume at the headroom."""
    strategy = GridFeeDsoStrategy(
        grid_fee_base=30.0, grid_fee_scarcity=400.0, grid_fee_trafo_rating=RATING
    )
    unit = dso_unit([0.4])
    market = SimpleNamespace(maximum_bid_volume=100000)
    start = pd.Timestamp("2020-01-01")
    bids = strategy.calculate_bids(
        unit, market, [(start, start + pd.Timedelta("1h"), None)]
    )
    assert [(b["volume"], b["price"]) for b in bids] == [
        (pytest.approx(0.015), 30.0),
        (pytest.approx(100000 - 0.015), 430.0),
    ]


# ---------------------------------------------------------------------------
# the scenario
# ---------------------------------------------------------------------------


def test_the_dso_sits_on_the_feeder_it_meters():
    """Left on the default node it would forecast the national system instead."""
    plants = pd.read_csv(ROOT / "powerplant_units.csv", index_col=0)
    demands = pd.read_csv(ROOT / "demand_units.csv", index_col=0)
    assert plants.at["DSO", "node"] == "lv_node"
    assert demands.at["household_lv", "node"] == "lv_node"
    # ...and the national units must not be on it.
    assert demands.at["demand_EOM", "node"] != "lv_node"
    assert set(plants.drop(index="DSO")["node"]) == {"node0"}


def test_the_household_load_is_a_unit_and_not_only_a_strategy_parameter():
    """The forecast sums Demand units at the node, so a background that lived only
    inside the aggregator's MILP would leave the transformer reading empty."""
    demands = pd.read_csv(ROOT / "demand_units.csv", index_col=0)
    assert "household_lv" in demands.index
    profile = pd.read_csv(ROOT / "demand_df.csv", index_col=0)["household_lv"]
    forecast = pd.read_csv(ROOT / "forecasts_df.csv", index_col=0)[
        "aggregator_load_profile"
    ]
    # One physical load: the unit the DSO forecasts and the profile the
    # aggregator optimises against have to be the same series.
    assert profile.to_numpy() == pytest.approx(forecast.to_numpy())


def test_dynamic_tariff_differs_from_tou_in_the_mechanism_only():
    """It must price off the transformer, not off an hour list."""
    import yaml

    cases = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    dynamic = cases["dynamic_tariff"]["bidding_strategy_params"]
    tou = cases["tou_tariff"]["bidding_strategy_params"]

    assert dynamic["grid_fee_trafo_rating"] == 0.025
    assert dynamic["grid_fee_scarcity"] == 400.0
    # No time-of-use adder: any time variation has to come from the headroom.
    assert "grid_fee_peak_adder" not in dynamic
    assert "grid_fee_peak_hours" not in dynamic
    # Same base fee and same planning window, so the two are comparable.
    assert dynamic["grid_fee_base"] == tou["grid_fee_base"]
    assert dynamic["ev_look_ahead_horizon"] == tou["ev_look_ahead_horizon"]
    assert dynamic["ev_background_load"] == tou["ev_background_load"]
    # The rating is the constrained case's, so the two compare a price signal
    # against a hard limit on one transformer.
    assert (
        cases["constrained"]["bidding_strategy_params"]["ev_import_limit_mw"]
        == dynamic["grid_fee_trafo_rating"]
    )
