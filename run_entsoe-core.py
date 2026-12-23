# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
import pandas as pd
import yaml
from pathlib import Path
import pypsa

from assume import World
from assume.scenario.loader_entsoe import load_entsoe
from assume.scenario.loader_csv import load_market_configs, read_grid

log = logging.getLogger(__name__)

csv_path = ""
scenarios = {
    "test_core": {"scenario":"core-entsoe", "study_case":"test", "areas":"DE_LU, FR"}, # with DE_LU and FR
    "base_core": {"scenario":"core-entsoe", "study_case":"base", "areas":"AT, BE, HR, CZ, FR, DE_LU, HU, NL, PL, RO, SK, SI"}, # with all areas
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

areas = scenarios[run]["areas"].split(",")
areas = [area.strip() for area in areas if area.strip()]

# # import pypsa network and check bus names and if the correct zones_identifier (e.g. 'zone_id') is present in n.buses
# pypsa_network_path = config.get("network_path")
# zones_identifier = config.get("zones_identifier", "zone_id")
# n = pypsa.Network(pypsa_network_path)
# acbuses = {'LUAC':'LU', 'DEAC':'DE', 'FRAC':'FR', 'ATAC':'AT', 'BEAC':'BE', 'HRAC':'HR', 'CZAC':'CZ', 'HUAC':'HU', 'NLAC':'NL', 'PLAC':'PL', 'ROAC':'RO', 'SKAC':'SK', 'SIAC':'SI'}
# n.buses.rename(acbuses, inplace=True)
# n.lines.loc[:, 'bus0'] = n.lines.loc[:, 'bus0'].replace(acbuses)
# n.lines.loc[:, 'bus1'] = n.lines.loc[:, 'bus1'].replace(acbuses)
# n.links.loc[:, 'bus0'] = n.links.loc[:, 'bus0'].replace(acbuses)
# n.links.loc[:, 'bus1'] = n.links.loc[:, 'bus1'].replace(acbuses)
# n.export_to_netcdf(pypsa_network_path)
# n = pypsa.Network(pypsa_network_path)  # reload network after renaming buses
market_params = config["markets_config"]["EOM"]["param_dict"]
zones_identifier = market_params.get("zones_identifier", "zone_id")

pypsa_network_path = Path(market_params["network_path"])
if not pypsa_network_path.is_absolute():
    pypsa_network_path = (
        Path(__file__).resolve().parent / pypsa_network_path
    ).resolve()

if not pypsa_network_path.is_file():
    raise FileNotFoundError(f"PyPSA network file not found: {pypsa_network_path}")

n = pypsa.Network(str(pypsa_network_path))
print("Loaded network:", pypsa_network_path)
print("Buses:", n.buses.index.tolist())

if zones_identifier not in n.buses.columns:
    log.warning(
        "zones_identifier %r not found in bus columns: %s",
        zones_identifier,
        n.buses.columns.tolist(),
    )

bus_names = n.buses.index
missing_areas = [area for area in areas if area not in bus_names]
if missing_areas:
    log.warning(
        "Areas not found in network buses: %s. Available bus names: %s",
        missing_areas,
        bus_names.tolist(),
    )
# check if the zones_identifier values correspond to the area names in the pypsa network
if zones_identifier in n.buses.columns:
    zone_values = n.buses[zones_identifier].unique()
    if not all(area in zone_values for area in areas):
        missing_zones = [area for area in areas if area not in zone_values]
        log.warning(f"The following areas are not found in the pypsa network zones_identifier '{zones_identifier}': {missing_zones}. Available zone values: {zone_values}")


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