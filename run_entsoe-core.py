# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
from datetime import datetime, timedelta
from dateutil import rrule as rr
import pandas as pd
import yaml
from pathlib import Path

from assume import World
from assume.scenario.loader_entsoe import load_entsoe
from assume.scenario.loader_csv import load_market_configs, read_grid
from assume.common.market_objects import MarketConfig, MarketProduct
from assume.common.forecaster import (
    DemandForecaster,
    PowerplantForecaster,
    UnitForecaster,
)
from tests.test_exchanges import market_config

log = logging.getLogger(__name__)

csv_path = ""
scenarios = {
    "test_core": {"scenario":"core-entsoe", "study_case":"test"},
    "base_core": {"scenario":"core-entsoe", "study_case":"base"},
}
run = "base_core"
study_case = scenarios[run]["study_case"]
scenario = scenarios[run]["scenario"]

config_path = Path(r"C:\Users\Gunter\assume-examples\inputs") / scenario
if config_path.is_dir():
    config_path = config_path / "config.yaml"
with open(config_path) as f:
    config = yaml.safe_load(f)
config = config[study_case]
start = pd.Timestamp(config["start_date"])
end = pd.Timestamp(config["end_date"])
index = pd.date_range(
        start=start,
        end=end,
        freq=config["time_step"],
    )

areas = "AT, BE, HR, CZ, FR, DE_LU, HU, NL, PL, RO, SK, SI".split(",")
# areas = "DE_LU, FR".split(",")
areas = [area.strip() for area in areas if area.strip()]

if __name__ == "__main__":
    db_uri = "postgresql://assume:assume@localhost:5432/assume"
    
    simulation_id = config.get("simulation_id", f"{scenario}_{study_case}")

    world = World(database_uri=db_uri, export_csv_path=csv_path)

    marketconfigs = load_market_configs(config_path, study_case)

    for mc in marketconfigs:
        if "network_path" in mc.param_dict.keys():
            grid_data = read_grid(mc.param_dict["network_path"])
            mc.param_dict["grid_data"] = grid_data
            print(grid_data['buses'])

    default_strategy = {mc.market_id: "powerplant_energy_naive" for mc in marketconfigs}
    default_demand_strategy = {
        mc.market_id: "demand_energy_naive" for mc in marketconfigs
    }
    bidding_strategies = {
        "hard coal": default_strategy,
        "lignite": default_strategy,
        "oil": default_strategy,
        "gas": default_strategy,
        "biomass": default_strategy,
        "hydro": default_strategy,
        "nuclear": default_strategy,
        "wind": default_strategy,
        "solar": default_strategy,
        "storage": {
            mc.market_id: "storage_energy_heuristic_flexable" for mc in marketconfigs
        },
        "demand": default_demand_strategy,
    }
    
    load_entsoe(
        world,
        scenario,
        study_case,
        start,
        end,
        areas,
        marketconfigs,
        bidding_strategies,
        config["time_step"],
    )
    world.run()