# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import asyncio
from datetime import datetime

import numpy as np
import pandas as pd
import pytest

from assume.common.outputs import WriteOutput
from assume.common.units_operator import UnitsOperator
from assume.common.utils import datetime2timestamp

from .test_rolling_horizon_dsm import (  # noqa: F401
    _make_rh_plant_with_demand,
    rh_config,
)
from .test_steam_plant import (  # noqa: F401
    steam_plant_components_with_hp_b_ts,
    steam_plant_with_hp_b_ts,
)
from .test_steel_plant import create_steel_plant, dsm_components  # noqa: F401


@pytest.fixture
def plant(dsm_components):  # noqa: F811
    return create_steel_plant(dsm_components, "cost_based_load_shift")


def _by_key(schedule):
    return {(d["technology"], d["variable"]): d for d in schedule}


def test_baseline_schedule_is_captured_per_technology(plant):
    schedule = _by_key(plant.get_component_schedule(plant.index[0], plant.index[-1]))

    assert {"electrolyser", "dri_plant", "eaf", "unit"} == {
        tech for tech, _ in schedule
    }
    for entry in schedule.values():
        assert entry["unit"] == plant.id
        assert len(entry["time"]) == len(entry["baseline"]) == len(plant.index)
        # no flexible operation determined yet
        assert np.isnan(entry["flex"]).all()

    # the technology schedules add up to the total power requirement of the unit
    power = sum(
        entry["baseline"]
        for (tech, var), entry in schedule.items()
        if var == "power_in" and tech != "unit"
    )
    np.testing.assert_allclose(power, plant.opt_power_requirement.data, atol=1e-6)

    # unit-level series are captured under the pseudo technology "unit"
    np.testing.assert_allclose(
        schedule[("unit", "total_power_input")]["baseline"],
        plant.opt_power_requirement.data,
        atol=1e-6,
    )
    np.testing.assert_allclose(
        schedule[("unit", "variable_cost")]["baseline"],
        plant.variable_cost_series.data,
        atol=1e-6,
    )
    # the electricity price is captured at solve time
    np.testing.assert_allclose(
        schedule[("unit", "electricity_price")]["baseline"],
        plant.forecaster.electricity_price,
        atol=1e-6,
    )


def test_storage_variables_get_the_carrier_of_their_storage(
    steam_plant_with_hp_b_ts,  # noqa: F811
):
    plant = steam_plant_with_hp_b_ts
    schedule = _by_key(plant.get_component_schedule(plant.index[0], plant.index[-1]))

    # storages share the variable names charge, discharge and soc, so the
    # storage class decides the carrier, not the general registry (electricity)
    soc = schedule[("thermal_storage", "soc")]
    assert (soc["carrier"], soc["direction"], soc["unit_of_measure"]) == (
        "heat",
        "state",
        "MWh",
    )
    assert schedule[("thermal_storage", "charge")]["carrier"] == "heat"
    assert schedule[("thermal_storage", "discharge")]["carrier"] == "heat"

    # the general registry still applies to everything else
    power_in = schedule[("heat_pump", "power_in")]
    assert (power_in["carrier"], power_in["direction"]) == ("electricity", "in")
    assert schedule[("unit", "electricity_price")]["direction"] == "price"


def test_component_meta_is_captured(plant):
    meta = plant.get_component_meta()

    assert all(row["unit"] == plant.id for row in meta)
    by_key = {(s["technology"], s["parameter"]): s["value"] for s in meta}
    assert {"electrolyser", "dri_plant", "eaf"} == {tech for tech, _ in by_key}
    assert by_key[("electrolyser", "max_power")] == 100
    # only numeric parameters, so the value column keeps a numeric type
    assert all(isinstance(row["value"], (int, float)) for row in meta)


def test_flex_schedule_is_added_after_flex_optimisation(plant):
    plant.determine_optimal_operation_with_flex()
    schedule = _by_key(plant.get_component_schedule(plant.index[0], plant.index[-1]))

    # the load shift variables are only part of the flexible optimisation
    flex_only = {"load_shift_pos", "load_shift_neg"}
    for (_, variable), entry in schedule.items():
        assert not np.isnan(entry["flex"]).any()
        if variable in flex_only:
            assert np.isnan(entry["baseline"]).all()
        else:
            assert not np.isnan(entry["baseline"]).any()


def test_dsm_schedule_is_written_to_csv(plant, tmp_path):
    output = WriteOutput(
        "test_sim",
        datetime(2023, 1, 1),
        datetime(2023, 1, 2),
        save_frequency_hours=None,
        export_csv_path=str(tmp_path),
    )
    output.handle_output_message(
        {
            "context": "write_results",
            "type": "dsm_schedule",
            "data": plant.get_component_schedule(plant.index[0], plant.index[-1]),
        },
        {"sender_id": None},
    )
    asyncio.run(output.store_dfs())

    df = pd.read_csv(tmp_path / "test_sim" / "dsm_schedule.csv", index_col="time")
    assert set(df.columns) == {
        "baseline",
        "carrier",
        "direction",
        "flex",
        "simulation",
        "technology",
        "unit",
        "unit_of_measure",
        "variable",
    }
    assert (df["simulation"] == "test_sim").all()
    assert (df["unit"] == plant.id).all()
    eaf = df[(df.technology == "eaf") & (df.variable == "power_in")]
    assert len(eaf) == len(plant.index)


def test_dsm_component_meta_are_written_to_csv(plant, tmp_path):
    output = WriteOutput(
        "test_sim",
        datetime(2023, 1, 1),
        datetime(2023, 1, 2),
        save_frequency_hours=None,
        export_csv_path=str(tmp_path),
    )
    output.handle_output_message(
        {
            "context": "write_results",
            "type": "dsm_component_meta",
            "data": plant.get_component_meta(),
        },
        {"sender_id": None},
    )
    asyncio.run(output.store_dfs())

    df = pd.read_csv(tmp_path / "test_sim" / "dsm_component_meta.csv", index_col="unit")
    assert set(df.columns) == {"parameter", "simulation", "technology", "value"}
    assert (df.index == plant.id).all()
    assert {"electrolyser", "dri_plant", "eaf"} <= set(df["technology"])


class _OutputContextStub:
    """Collects the messages the units operator sends to the output agent."""

    def __init__(self, now: datetime):
        self.current_timestamp = datetime2timestamp(now)
        self.data = {"output_agent_addr": "output_agent"}
        self.sent: list[dict] = []

    async def send_message(self, content, receiver_addr):
        self.sent.append(content)

    def schedule_instant_message(self, receiver_addr, content):
        self.sent.append(content)


class _PlainUnit:
    """A unit without component meta data, e.g. a demand or power plant."""

    def as_dict(self) -> dict:
        return {"id": "plain", "unit_type": "demand"}


def _operator_with(units, now: datetime) -> UnitsOperator:
    operator = UnitsOperator(available_markets=[])
    operator._context = _OutputContextStub(now)
    for i, unit in enumerate(units):
        operator.units[f"unit_{i}"] = unit
    return operator


def _sent_types(operator):
    return [message["type"] for message in operator.context.sent]


def test_dsm_component_meta_are_sent_with_the_unit_meta_data(plant):
    # the plain unit has no component meta data and must be skipped
    operator = _operator_with([_PlainUnit(), plant], now=plant.index[1])
    asyncio.run(operator.store_units())

    assert _sent_types(operator).count("dsm_component_meta") == 1
    message = next(
        m for m in operator.context.sent if m["type"] == "dsm_component_meta"
    )
    assert message["data"] == plant.get_component_meta()


def test_dsm_schedule_is_exported_in_consecutive_windows(plant):
    operator = _operator_with([plant], now=plant.index[3])
    operator.write_actual_dispatch("energy")
    operator.context.current_timestamp = datetime2timestamp(plant.index[7])
    operator.write_actual_dispatch("energy")

    exports = [m["data"] for m in operator.context.sent if m["type"] == "dsm_schedule"]
    assert len(exports) == 2
    first, second = (_by_key(data)[("eaf", "power_in")] for data in exports)
    # each export starts right after the previous one: no gap, no overlap
    assert list(first["time"]) == list(plant.index[0:4])
    assert list(second["time"]) == list(plant.index[4:8])
    np.testing.assert_allclose(
        np.concatenate([first["baseline"], second["baseline"]]),
        _by_key(plant.get_component_schedule(plant.index[0], plant.index[7]))[
            ("eaf", "power_in")
        ]["baseline"],
    )
    # the component meta data is static and is not sent with the dispatch
    assert "dsm_component_meta" not in _sent_types(operator)


def test_rolling_window_commits_its_steps_to_the_baseline(
    dsm_components,  # noqa: F811
    rh_config,  # noqa: F811
):
    prices = [50.0, 40.0, 60.0, 30.0, 55.0, 45.0]
    plant = _make_rh_plant_with_demand(dsm_components, rh_config, prices, demand=60)
    # the full-horizon presolve already filled every step, so start from an empty
    # schedule: then only the committed steps hold values
    plant._component_schedule = {}

    # two windows of 2 committed steps each: steps 0-1, then 2-3
    for step in (0, 2):
        assert plant._check_and_reoptimize_rolling_window(plant.index[step])

    total = _by_key(plant.get_component_schedule(plant.index[0], plant.index[-1]))[
        ("unit", "total_power_input")
    ]["baseline"]
    committed = plant.opt_power_requirement.data[:4]
    np.testing.assert_allclose(total[:4], committed, atol=1e-6)
    # a non-zero step makes a commit to the wrong time steps visible
    assert np.abs(committed).max() > 0
    # steps after the second window are not committed yet
    assert np.isnan(total[4:]).all()
