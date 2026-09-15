# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Generate the compact synthetic inputs for the ``example_lv_tariff`` scenario.

The scenario is a plumbing test for the grid-fee market (see
``assume/strategies/grid_tariff.py``): an operator owning independent EV units bids into the EOM, while a DSO unit publishes a grid fee on a
second ``pay_as_clear`` market that opens ahead of it.

Run from the repository root::

    python examples/inputs/example_lv_tariff/generate_inputs.py

The EV availability / trip-energy schema mirrors the ``dist_grid_DE`` inputs, so
that dataset can be dropped in unchanged for a realistic run.
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent

START = "2019-03-01 00:00"
END = "2019-03-05 00:00"
FREQ = "1h"

N_EVS = 6
EV_CAPACITY = 0.03  # MWh
EV_POWER = 0.011  # MW
DAILY_TRIP_ENERGY = 0.015  # MWh per EV per weekday

# The `building` unit in residential_dsm_units.csv holds the same fleet as
# components, so the Building MILP can be compared against the portfolio MILP.
# Its name is the prefix BuildingForecaster expects on every component profile.
BUILDING_ID = "aggregator"
# The other load behind the same meter.  The EV cases declare it as
# `ev_background_load` in config.yaml; the building reads it as its own
# inflexible demand; and `household_lv` in demand_units.csv puts it into the
# market so the DSO can forecast it.  All three have to quote the same series.
# This is its daily *mean* - the shape comes from `background_profile`.
BACKGROUND_LOAD_MW = 0.005

# The node the connection sits behind.  The DSO measures its transformer here,
# so it has to be the same node the EVs and the household load bid at.
LV_NODE = "lv_node"

# Everything that is not behind the LV transformer: the national merit order and
# the national demand.  Named explicitly rather than left to BaseUnit's default
# so the split between "on the feeder" and "not on the feeder" is visible in the
# CSVs rather than implied by an absent column.
SYSTEM_NODE = "node0"


def background_profile(index):
    """Household load behind the LV transformer, MW per step.

    An evening-peaking residential shape, scaled so the daily mean is exactly
    ``BACKGROUND_LOAD_MW``.  The shape is the point: a flat background shifts
    every hour's effective price by the same amount and very nearly cancels out
    of the arbitrage, so a tariff derived from it would carry no information the
    clock does not already have.  A real LV background peaks in the early evening
    - exactly when vehicles plug in - which is what decides *which* hours the
    transformer is actually short of headroom.
    """
    hour = index.hour.to_numpy()
    shape = (
        0.45
        + 0.95 * np.exp(-(((hour - 19) / 2.6) ** 2))
        + 0.35 * np.exp(-(((hour - 7.5) / 2.0) ** 2))
    )
    return BACKGROUND_LOAD_MW * shape / shape.mean()


def generate(output_dir=HERE, n_evs=N_EVS, seed=42):
    """Generate one reproducible fleet; existing EV profiles survive fleet growth."""
    if n_evs < 1:
        raise ValueError("n_evs must be positive")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    index = pd.date_range(START, END, freq=FREQ)
    index.name = "datetime"

    def write(name: str, df: pd.DataFrame) -> None:
        df.to_csv(output_dir / name)
        print(f"wrote {name}: {df.shape}")

    # --------------------------------------------------------------------------
    # System side: a small merit order plus a day/night demand profile, so the EOM
    # price the aggregator optimises against actually has a shape.
    # --------------------------------------------------------------------------
    hour = index.hour.to_numpy()

    solar = np.clip(np.sin((hour - 6) / 12 * np.pi), 0, None) ** 1.5
    wind = 0.35 + 0.25 * np.sin(np.arange(len(index)) / 17.0)
    write(
        "availability_df.csv",
        pd.DataFrame({"Solar": solar, "Wind Onshore": wind}, index=index),
    )

    demand_shape = (
        0.78
        + 0.13 * np.sin((hour - 8) / 24 * 2 * np.pi)
        + 0.09 * np.exp(-(((hour - 19) / 2.5) ** 2))
    )
    background = background_profile(index)
    write(
        "demand_df.csv",
        pd.DataFrame(
            {"demand_EOM": 45000 * demand_shape, "household_lv": background},
            index=index,
        ),
    )

    fuel = pd.DataFrame(
        {
            "uranium": 0.9,
            "lignite": 1.8,
            "hard coal": 8.5,
            "natural gas": 26.0,
            "oil": 21.7,
            "co2": 24.9,
        },
        index=index,
    )
    write("fuel_prices_df.csv", fuel)

    powerplants = pd.DataFrame(
        [
            # name, technology, fuel, emission, max_power, efficiency, extra cost
            (
                "Solar",
                "solar",
                "renewable",
                0.0,
                14000,
                1.0,
                0.0,
                "renewables_operator",
            ),
            (
                "Wind_Onshore",
                "wind_onshore",
                "renewable",
                0.0,
                10000,
                1.0,
                0.0,
                "renewables_operator",
            ),
            ("Nuclear", "nuclear", "uranium", 0.0, 8000, 0.33, 10.3, "conv_operator"),
            (
                "Lignite",
                "lignite",
                "lignite",
                0.406,
                18000,
                0.43,
                1.65,
                "conv_operator",
            ),
            (
                "Hard_Coal",
                "hard coal",
                "hard coal",
                0.335,
                20000,
                0.45,
                1.3,
                "conv_operator",
            ),
            (
                "Natural_Gas",
                "open cycle gas turbine",
                "natural gas",
                0.201,
                30000,
                0.32,
                5.5,
                "conv_operator",
            ),
            ("Oil", "oil", "oil", 0.776, 8000, 0.31, 5.5, "conv_operator"),
        ],
        columns=[
            "name",
            "technology",
            "fuel_type",
            "emission_factor",
            "max_power",
            "efficiency",
            "additional_cost",
            "unit_operator",
        ],
    )
    powerplants["min_power"] = 0
    powerplants["bidding_EOM"] = "powerplant_energy_heuristic_flexable"
    powerplants["bidding_GridTariff"] = ""
    powerplants["node"] = SYSTEM_NODE

    # The DSO: an ordinary powerplant that only ever bids on the grid-fee market.
    # It carries no meaningful physics - the tariff lives entirely in its strategy.
    dso = {
        "name": "DSO",
        "technology": "grid_operator",
        "fuel_type": "natural gas",
        "emission_factor": 0.0,
        "max_power": 0.001,
        "efficiency": 1.0,
        "additional_cost": 0.0,
        "unit_operator": "dso_operator",
        "min_power": 0,
        "bidding_EOM": "",
        "bidding_GridTariff": "powerplant_grid_fee_dso",
        # The DSO has to sit on the feeder it meters.  Left on the default node
        # it would forecast the transformer loading of the national system.
        "node": LV_NODE,
    }
    powerplants = pd.concat([powerplants, pd.DataFrame([dso])], ignore_index=True)
    write("powerplant_units.csv", powerplants.set_index("name"))

    national_demand = {
        "name": "demand_EOM",
        "technology": "inflex_demand",
        "bidding_EOM": "demand_energy_naive",
        "bidding_GridTariff": "",
        "max_power": 1000000.0,
        "min_power": 0.0,
        "unit_operator": "eom_operator",
        "node": SYSTEM_NODE,
    }
    # The household load behind the LV transformer, as a unit rather than only as
    # a number on the aggregator's strategy.  The DSO's transformer_utilisation
    # forecast sums the Demand units at its node, so a background that exists only
    # inside the EV portfolio's MILP would be invisible to it and the forecast
    # would read a transformer carrying nothing at all.
    household = {
        "name": "household_lv",
        "technology": "inflex_demand",
        "bidding_EOM": "demand_energy_naive",
        "bidding_GridTariff": "",
        "max_power": 0.05,
        "min_power": 0.0,
        "unit_operator": "eom_operator",
        "node": LV_NODE,
    }
    write(
        "demand_units.csv",
        pd.DataFrame([national_demand, household]).set_index("name"),
    )
    # The Building path already carries this load internally as its own
    # `inflex_demand`, so the building study cases take a demand file without the
    # household unit; otherwise the same physical load would be bought twice.
    write(
        "demand_units_building.csv",
        pd.DataFrame([national_demand]).set_index("name"),
    )

    # --------------------------------------------------------------------------
    # The aggregator owns independent EV units and schedules them as a portfolio.
    # --------------------------------------------------------------------------
    rows = []
    for i in range(n_evs):
        rows.append(
            {
                "name": f"EV_{i}",
                "technology": "electric_vehicle",
                "node": "lv_node",
                "unit_operator": "aggregator_operator",
                "bidding_EOM": "ev_portfolio_member",
                "bidding_GridTariff": "ev_portfolio_member",
                "capacity": EV_CAPACITY,
                "min_soc": 0.2,
                "max_soc": 1.0,
                "initial_soc": 0.6,
                "max_power_charge": -EV_POWER,
                "max_power_discharge": EV_POWER,
                "efficiency_charge": 0.95,
                "efficiency_discharge": 0.95,
            }
        )
    write("electric_vehicle_units.csv", pd.DataFrame(rows).set_index("name"))

    # The same fleet, but every EV is owned by its own operator, so each one is a
    # portfolio of one and there is nothing to aggregate.  This is the reference
    # the aggregation benefit is measured against; see the `independent` study
    # case in config.yaml.
    solo = [dict(row, unit_operator=f"owner_{i}") for i, row in enumerate(rows)]
    write(
        "electric_vehicle_units_independent.csv",
        pd.DataFrame(solo).set_index("name"),
    )
    # EOM only, like unit_operators_no_tariff.csv: an operator may not name a
    # market the study case does not create.  Add a bidding_GridTariff column of
    # "units_operator_ev" to pair independent owners with a tariff case.
    write(
        "unit_operators_independent.csv",
        pd.DataFrame(
            [
                {"name": f"owner_{i}", "bidding_EOM": "units_operator_ev"}
                for i in range(n_evs)
            ]
        ).set_index("name"),
    )
    write(
        "unit_operators_no_tariff.csv",
        pd.DataFrame(
            [
                {
                    "name": "aggregator_operator",
                    "bidding_EOM": "units_operator_ev",
                }
            ]
        ).set_index("name"),
    )
    write(
        "unit_operators.csv",
        pd.DataFrame(
            [
                {
                    "name": "aggregator_operator",
                    "bidding_EOM": "units_operator_ev",
                    "bidding_GridTariff": "units_operator_ev",
                }
            ]
        ).set_index("name"),
    )

    # --------------------------------------------------------------------------
    # EV availability and trip energy. Each EV leaves in the morning and returns in
    # the evening; the daily trip energy is spread over the hours it is away.
    # --------------------------------------------------------------------------
    forecasts = {}
    for i in range(n_evs):
        leave = 7 + int(rng.integers(0, 3))  # 7, 8 or 9
        ret = 16 + int(rng.integers(0, 4))  # 16..19
        away = (hour >= leave) & (hour < ret) & (index.dayofweek < 5)

        availability = np.where(away, 0.0, 1.0)
        trip = np.zeros(len(index))
        # usage[t] == (1 - availability[t]) * trip_energy[t], so the energy has to be
        # spread over the away hours rather than booked at departure.
        trip[away] = DAILY_TRIP_ENERGY / max(ret - leave, 1)

        forecasts[f"EV_{i}_availability_profile"] = availability
        forecasts[f"EV_{i}_trip_energy_consumption"] = trip

        # The same two profiles again under the name the Building path reads:
        # BuildingForecaster collects every `{building_id}_*` column and
        # Building looks up `{building_id}_{component}_{profile}`, where the
        # component key is the `technology` cell in residential_dsm_units.csv.
        # Same arrays, so any difference between the two runs is the
        # optimisation and not the input.
        component = f"{BUILDING_ID}_electric_vehicle_EV_{i}"
        forecasts[f"{component}_availability_profile"] = availability
        forecasts[f"{component}_trip_energy_consumption"] = trip

    # Building.inflex_demand. The EV portfolio never bids this load - it only
    # models it, through `ev_background_load` - whereas the building buys it
    # on the EOM as part of `total_power_input`. Same physical load either way;
    # compare_study_cases.py settles both on the connection so the difference in
    # who buys it does not land in the comparison.
    forecasts[f"{BUILDING_ID}_load_profile"] = background

    write("forecasts_df.csv", pd.DataFrame(forecasts, index=index))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-evs", type=int, default=N_EVS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=HERE)
    args = parser.parse_args()
    generate(args.output_dir, args.n_evs, args.seed)
