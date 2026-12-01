# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
from datetime import datetime, timedelta

import holidays
import numpy as np
import pandas as pd
from demandlib.bdew import ElecSlp
from pvlib.irradiance import erbs
from pvlib.location import Location
from pvlib.pvsystem import PVSystem
from sqlalchemy import create_engine
from tqdm import tqdm
from windpowerlib import ModelChain, WindTurbine

from assume.scenario.oeds.static import (
    mastr_fuel_type,
    mastr_solar_azimuth,
    mastr_solar_codes,
    mastr_solar_power_limit,
    mastr_solar_tilt,
    mastr_storage,
    mastr_wind_type,
    technical_parameter,
)

WEATHER_PARAMS_ECMWF = [
    "temp_air",
    "ghi",
    "wind_speed",
]

logger = logging.getLogger(__name__)

# PV losses between the module DC rating and the AC output: inverter and
# system losses as in the Atlite CSi panel default
PV_INVERTER_EFFICIENCY = 0.9
# linear PV module degradation per year of operation
PV_AGING_RATE = 0.005

# MaStR units without an Inbetriebnahmedatum (status: In Planung) leak into
# queries that are not time-bounded, so a status filter keeps replacing the
# old numeric "EinheitBetriebsstatus >= 35" (codes 35/37/38).
MASTR_OPERATIONAL_STATUS = (
    "('In Betrieb', 'Vorübergehend stillgelegt', 'Endgültig stillgelegt')"
)
# Storage units were gated to "EinheitBetriebsstatus = 35" (In Betrieb only).
MASTR_IN_OPERATION_STATUS = "'In Betrieb'"


def map_mastr_codes(codes: pd.Series, mapping: dict, default: str) -> pd.Series:
    """
    Maps MaStR code values, which may carry stray whitespace, via mapping.

    Missing codes get the default; unknown codes too, with a warning.
    """
    codes = codes.astype("string").str.strip()
    mapped = codes.map(mapping)
    unknown = codes[mapped.isna() & codes.notna()].unique()
    if len(unknown):
        logger.warning("unknown MaStR codes %s, using %s", list(unknown), default)
    return mapped.fillna(default).astype(str)


class InfrastructureInterface:
    """
    The infrastructure interface abstracts access to the open-energy-data-server database.
    The database contains different schemas to access the MaStR, ENTSO-E or ECMWF weather.
    It allows the construction of a simulation solely from public data.
    """

    def __init__(
        self,
        name,
        db_server_uri,
        structure_databases=(
            "mastr",
            "oep",
            "nuts",
            "scigrid",
            "ecmwf",
            "opec",
            "instrat_pl",
            "entsoe",
        ),
    ):
        self.databases = {}
        for db in structure_databases:
            schema_name = db
            if db == "nuts":
                schema_name = "public"
            self.databases[db] = create_engine(
                f"{db_server_uri}?options=--search_path={schema_name}",
                connect_args={"application_name": name},
                pool_pre_ping=True,
            )
        self.setup()

    def setup(self):
        with self.databases["nuts"].connect() as conn:
            self.plz_nuts = pd.read_sql_query(
                "select code, nuts1, nuts2, nuts3, longitude, latitude from plz",
                conn,
                index_col="code",
            )
        self.energietraeger_translated = mastr_fuel_type
        self.mastr_generation_codes = {}

    def get_lat_lon(self, plz):
        if not isinstance(plz, int):
            raise ValueError(f"invalid plz {plz}")
        latitude, longitude = self.plz_nuts.loc[plz, ["latitude", "longitude"]]
        return latitude, longitude

    def get_lat_lon_area(self, area):
        if not isinstance(area, str) or not area.startswith("DE"):
            return self.get_lat_lon(int(area))
        plz_codes = self.get_plz_codes(area)
        if not plz_codes:
            raise ValueError(f"invalid area selected: {area}")
        lat_lons = [self.get_lat_lon(plz) for plz in plz_codes]
        lat, lon = np.array(lat_lons).mean(axis=0)
        return lat, lon

    def get_plz_codes(self, area):
        plzs = self.plz_nuts["nuts3"].str.startswith(area)
        return list(self.plz_nuts.loc[plzs].index)

    def resolve_area(self, area):
        """
        Resolves an area to its SQL postal code list and mean location.

        Args:
            area (str | int | None): NUTS area, German postal code or None.
                None selects all units without a postal code filter, which also
                keeps units whose postal code is missing from the plz table.

        Returns:
            tuple: (postal code list for an SQL IN clause or None, latitude, longitude)
        """
        if area is None:
            latitude, longitude = self.plz_nuts[["latitude", "longitude"]].mean()
            return None, latitude, longitude

        if isinstance(area, str) and area.startswith("DE"):
            plz_codes = self.get_plz_codes(area)
            if not plz_codes:
                raise ValueError("invalid areas")
        else:
            plz_codes = [int(area)]

        for plz in plz_codes:
            if plz not in self.plz_nuts.index:
                raise ValueError("invalid plz code")

        latitude, longitude = self.get_lat_lon_area(area)
        plz_codes_str = "', '".join([f"{int(x):05d}" for x in plz_codes])
        return f"('{plz_codes_str}')", latitude, longitude

    def aggregate_cchps(self, df):
        # CCHP Power Plant with Combination
        cchps = df[df["combination"] == 1]
        new_cchps = []
        # aggregate with generatorID
        for genID in cchps["generatorID"].unique():
            cchp = cchps[cchps["generatorID"] == genID]
            if genID != 0:
                cchp.index = range(len(cchp))
                cchp.at[0, "maxPower"] = sum(cchp["maxPower"])
                cchp.at[0, "kwkPowerTherm"] = sum(cchp["kwkPowerTherm"])
                cchp.at[0, "kwkPowerElec"] = sum(cchp["kwkPowerElec"])
                cchp.at[0, "turbineTyp"] = "Closed Cycle Heat Power"
                cchp.at[0, "fuel"] = "gas_combined"
                new_cchps.append(
                    cchp.loc[0, cchp.columns]
                )  # only append the aggregated row!
            else:
                cchp["turbineTyp"] = "Closed Cycle Heat Power"
                cchp["fuel"] = "gas_combined"
                for line in range(len(cchp)):
                    new_cchps.append(cchp.iloc[line])  # append all rows

        # combine the gas turbines without combination flag with the new created
        df = pd.concat([df[df["combination"] == 0], pd.DataFrame(new_cchps)])
        df.index = range(len(df))

        # check the gas turbines with non set combination flag but turbine = typ Closed Cycle Heat Power
        for line, row in df.iterrows():
            if all(
                [
                    row["combination"] == 0,
                    row["turbineTyp"] == "Closed Cycle Heat Power",
                    row["fuel"] == "gas",
                ]
            ):
                df.at[line, "fuel"] = "gas_combined"

        return df

    def set_default_params(self, df: pd.DataFrame):
        # df holds the units coming from oeds/mastr
        # df["maxPower"] is Rated Power [kW]
        # conversion of capacities from kW to MW and ramp rates from kW/h to MW/min is done in loader_oeds.py
        df["minPower"] = df["maxPower"] * 0.5  # MinPower = 1/2 MaxPower
        df["P0"] = df["minPower"] + 0.1
        df["ramp_up"] = (
            0.1 * df["maxPower"] / 60
        )  # 10% change per hour converted to %/min, result is in kW/min
        df["ramp_down"] = (
            0.1 * df["maxPower"] / 60
        )  # 10% change per hour converted to %/min, result is kW/min
        df["min_down_time"] = 5  # default min stop time 5h
        df["min_operating_time"] = 5  # default min run time 5h
        df["on"] = 1  # on counter --> Plant is on till 1 hour
        df["off"] = 0  # off counter --> Plant is on NOT off
        df["eta"] = 0.3  # efficiency
        df["chi"] = 1.0  # emission factor [t/MWh therm]
        df["start_cost"] = 100 * df["maxPower"]  # starting cost [€/kW Rated]

        if getattr(self, "mastr_generation_codes", None):
            df["turbineTyp"] = df["turbineTyp"].replace(self.mastr_generation_codes)

        df["startDate"] = df["startDate"].fillna(pd.to_datetime("2005-05-05"))
        df["startDate"] = pd.to_datetime(df["startDate"])
        df["endDate"] = pd.to_datetime(df["endDate"])
        df["combination"] = (
            (df["combination"] == 1).astype(int) if "combination" in df.columns else 0
        )
        type_years = np.asarray([0, 2000, 2024])  # technical setting typ
        df["type"] = [type_years[type_years < x.year][-1] for x in df["startDate"]]
        df["generatorID"] = df["generatorID"].fillna(0)
        df["kwkPowerTherm"] = (
            df["kwkPowerTherm"].fillna(0) if "kwkPowerTherm" in df.columns else 0
        )
        df["kwkPowerElec"] = (
            df["kwkPowerElec"].fillna(0) if "kwkPowerElec" in df.columns else 0
        )
        return df

    def get_power_plant_in_area(
        self, area=52353, fuel_type="lignite", created_before=None, stopped_after=None
    ):
        """
        returns the power plants of a given area and given fuel type filtered by commission and decommission date

        Args:
            area (int, optional): NUTS area or German postal code, None for all. Defaults to 52353.
            fuel_type (str, optional): fuel type to filter for. Defaults to "lignite".
            created_before (datetime.datetime, optional): time before which the power plants have to be created. Defaults to None.
            stopped_after (datetime.datetime, optional): time until the power plants have to be running at least. Defaults to None.

        Returns:
            pandas.DataFrame: dataframe of power plants
        """
        plz_codes_str, latitude, longitude = self.resolve_area(area)

        query = f"""
            SELECT ev."EinheitMastrNummer" as "unitID",
            ev."Energietraeger" as "fuel",
            COALESCE(ev."Laengengrad", {longitude}) as "lon",
            COALESCE(ev."Breitengrad", {latitude}) as "lat",
            COALESCE(ev."Inbetriebnahmedatum", '2010-01-01') as "startDate",
            COALESCE(ev."DatumEndgueltigeStilllegung", '2050-01-01') as "endDate",
            ev."Nettonennleistung" as "maxPower",
            COALESCE(ev."Technologie", \'Kondensationsmaschine ohne Entnahme\') as "turbineTyp",
            ev."GenMastrNummer" as "generatorID"
            """
        if fuel_type != "nuclear":
            query += f"""
                ,
                kwk."ThermischeNutzleistung" as "kwkPowerTherm",
                kwk."ElektrischeKwkLeistung" as "kwkPowerElec",
                ev."AnlageIstImKombibetrieb" as "combination"
                FROM "combustion_extended" ev
                LEFT JOIN "kwk" kwk ON kwk."KwkMastrNummer" = ev."KwkMastrNummer"
                WHERE ev."Energietraeger" = \'{mastr_fuel_type[fuel_type]}\'
                AND ev."Nettonennleistung" > 5000
                AND ev.\"EinheitBetriebsstatus\" IN {MASTR_OPERATIONAL_STATUS}
                """
        else:
            query += """
                FROM "nuclear_extended" ev
                WHERE TRUE
                """
        if plz_codes_str:
            query += f'AND ev."Postleitzahl" in {plz_codes_str} '
        if created_before:
            query += f"AND ev.\"Inbetriebnahmedatum\" < '{created_before.isoformat()}' "
        if stopped_after:
            query += f'AND (ev."DatumEndgueltigeStilllegung" IS NULL OR ev."DatumEndgueltigeStilllegung"  > \'{stopped_after.isoformat()}\')'

        with self.databases["mastr"].connect() as conn:
            df = pd.read_sql(query, conn)

        if df.empty:
            return df

        df["fuel"] = fuel_type  # current fuel typ
        df = self.set_default_params(df)

        # for all gas turbines check if they are used in a combination of gas and steam turbine
        if fuel_type == "gas":
            df = self.aggregate_cchps(df)

        # TODO this should not happen
        df = df[~df.type.isna()]

        for line, row in df.iterrows():
            type_year = row["type"]
            current_fuel = row.get("fuel", fuel_type)
            if current_fuel in technical_parameter:
                tech_params = technical_parameter[current_fuel][type_year]
            else:
                tech_params = technical_parameter["gas_combined"][0]

            # df holds data from oeds/mastr in kW
            # tech_params are the parameters definde in static.py
            # oeds/mastr does not provide any technical characteristics, so we use the parameters for estimations
            df.at[line, "minPower"] = (
                df.at[line, "maxPower"] * tech_params.get("minPower", 0) / 100
            )
            df.at[line, "P0"] = df.at[line, "minPower"]
            df.at[line, "ramp_up"] = tech_params["ramp_up"]
            df.at[line, "ramp_down"] = tech_params["ramp_down"]
            df.at[line, "eta"] = tech_params["eta"] / 100  # convert to percentage
            df.at[line, "chi"] = (
                tech_params["chi"] / 1e3
            )  # [t CO2/MWh therm.] -> [t CO2/kWh therm.]
            df.at[line, "min_down_time"] = tech_params["min_down_time"]
            df.at[line, "min_operating_time"] = tech_params["min_operating_time"]

            start_cost = tech_params["start_cost"] / 1e3  # [€/MW] -> [€/kW]
            df.at[line, "start_cost"] = (
                df.at[line, "maxPower"] * start_cost * 2
            )  # multiply by 2 to respect heat demand

        return df

    def get_solar_systems_in_area(
        self, area=520, solar_type="roof_top", created_before=None, stopped_after=None
    ):
        if solar_type and solar_type not in mastr_solar_codes:
            # open-mastr has no ArtDerSolaranlage labels for the former
            # water (3002) and parking lot (3058) codes
            raise ValueError(
                f"unknown solar_type {solar_type}, use one of {list(mastr_solar_codes)} or None"
            )
        plz_codes_str, latitude, longitude = self.resolve_area(area)

        query = (
            f'SELECT "EinheitMastrNummer" as "unitID", '
            f'"Bruttoleistung" as "maxPower", '
            f'"Nettonennleistung" as "acPower", '
            f'"Laengengrad" as "lon", '
            f'"Breitengrad" as "lat", '
            f'"Postleitzahl" as "plzCode", '
            f'"Bundesland" as "state", '
            f'"Hauptausrichtung" as "azimuthCode", '
            f'"Leistungsbegrenzung" as "limited", '
            f'"Einspeisungsart" as "ownConsumption", '
            f'"HauptausrichtungNeigungswinkel" as "tiltCode", '
            f'COALESCE("Inbetriebnahmedatum", \'2018-01-01\') as "startDate", '
            f'"DatumEndgueltigeStilllegung" as "endDate", '
            f'"InanspruchnahmeZahlungNachEeg" as "eeg", '
            f'"ArtDerSolaranlage" as "solar_type" '
            f'FROM "solar_extended" '
            f'LEFT JOIN "solar_eeg" ON "EinheitMastrNummer" = "VerknuepfteEinheit" '
            f'WHERE "EinheitBetriebsstatus" IN {MASTR_OPERATIONAL_STATUS} '
        )

        if plz_codes_str:
            query += f'AND "Postleitzahl" in {plz_codes_str} '
        if solar_type:
            query += f"AND \"ArtDerSolaranlage\" = '{mastr_solar_codes[solar_type]}' "

        if created_before:
            query += f"AND \"Inbetriebnahmedatum\" < '{created_before.isoformat()}' "
        if stopped_after:
            query += f'AND ("DatumEndgueltigeStilllegung" IS NULL OR "DatumEndgueltigeStilllegung"  > \'{stopped_after.isoformat()}\')'

        # Get Data from Postgres
        with self.databases["mastr"].connect() as conn:
            df = pd.read_sql(query, conn)
        # If the response Dataframe is not empty set technical parameter
        if df.empty:
            return df

        df["startDate"] = pd.to_datetime(df["startDate"])

        # Determine rooftop units for imputation
        if "solar_type" in df.columns:
            is_rooftop = df["solar_type"].isin(
                [mastr_solar_codes["roof_top"], "roof_top"]
            )
        elif "ArtDerSolaranlage" in df.columns:
            is_rooftop = df["ArtDerSolaranlage"].isin(
                [mastr_solar_codes["roof_top"], "roof_top"]
            )
        elif solar_type == "roof_top":
            is_rooftop = pd.Series(True, index=df.index)
        else:
            is_rooftop = pd.Series(False, index=df.index)

        # Rooftop PV commissioned after 2013 with NULL ownConsumption defaults to 1 (own consumption).
        # Free-area / other PV with NULL ownConsumption defaults to 0 regardless of date (demand is unknown).
        fallback_own_consumption = pd.Series(0, index=df.index)
        if is_rooftop.any():
            fallback_own_consumption[is_rooftop] = (
                df.loc[is_rooftop, "startDate"].dt.year > 2013
            ).astype(int)
        df["ownConsumption"] = df["ownConsumption"].fillna(fallback_own_consumption)

        # the size thresholds below refer to the whole unit, so they have to
        # run before _finish_solar_systems splits Ost-West units
        # all rooftop PVs with nan and startDate > 2012 and maxPower > 30 kWp are limited to 70%
        missing = df["limited"].isna()
        power_cap = df["maxPower"] > 30
        deadline = df["startDate"].dt.year > 2012
        df.loc[is_rooftop & missing & deadline & power_cap, "limited"] = "Ja, auf 70%"

        # nans have no limitation
        df["limited"] = df["limited"].fillna("Nein")

        # all PVs with nan and startDate > 2016 and maxPower > 100 kWp have direct marketing
        missing = df["eeg"].isna()
        power_cap = df["maxPower"] > 100
        deadline = df["startDate"].dt.year > 2016
        # rest nans are eeg assets and are managed by the tso
        # InanspruchnahmeZahlungNachEeg is boolean in the database, so filling it
        # with 0 leaves a mixed bool/int object column that cannot be serialized
        df["eeg"] = df["eeg"].fillna(0).astype(bool).astype(int)
        df.loc[missing & deadline & power_cap, "eeg"] = 0

        return self._finish_solar_systems(df, latitude, longitude)

    def _finish_solar_systems(self, df, latitude, longitude):
        """
        Post-processing shared by the MaStR PV queries: operating dates,
        coordinate fallback, own consumption flag, feed-in limit, orientation
        and the Ost-West split.
        """
        # DatumEndgueltigeStilllegung is NULL for every unit still standing, so
        # without this the column stays an object mix of dates and None that
        # pandas cannot serialize. Both dates are optional, as in get_solar_series.
        for column in ["startDate", "endDate", "batStartDate", "batEndDate"]:
            if column in df.columns:
                df[column] = pd.to_datetime(df[column])

        # Localized postcode centroid fallback
        df["plzCode_int"] = pd.to_numeric(df["plzCode"], errors="coerce")
        df["lon"] = df["lon"].fillna(df["plzCode_int"].map(self.plz_nuts["longitude"]))
        df["lat"] = df["lat"].fillna(df["plzCode_int"].map(self.plz_nuts["latitude"]))
        df["lon"] = df["lon"].fillna(longitude)
        df["lat"] = df["lat"].fillna(latitude)
        del df["plzCode_int"]

        df["ownConsumption"] = df["ownConsumption"].apply(
            lambda x: (
                1
                if "Teileinspeisung" in str(x)
                or "Eigenverbrauch" in str(x)
                or str(x) == "689"
                or str(x) == "1"
                or x is True
                or x == 1
                else 0
            )
        )
        df["limit_factor"] = (
            df["limited"].map(mastr_solar_power_limit).fillna(1.0).astype(float)
        )

        # PVs without orientation are south oriented with a tilt of 30°
        df["azimuth"] = map_mastr_codes(
            df.pop("azimuthCode"), mastr_solar_azimuth, "180"
        )
        df["tilt"] = map_mastr_codes(df.pop("tiltCode"), mastr_solar_tilt, "30")

        # Ost-West double-row systems cannot be represented by a single
        # azimuth; split each unit into an east- and a west-facing row at
        # half capacity. The (azimuth, tilt) groupby in get_solar_series
        # then treats them as two separate orientations.
        ew_mask = df["azimuth"].eq(mastr_solar_azimuth["Ost-West"])
        if ew_mask.any():
            ew = df[ew_mask].copy()
            # halve every capacity so that totals, e.g. the battery power
            # summed in get_solar_series, are not counted twice
            for column in ["maxPower", "acPower", "batPower", "VMax"]:
                if column in ew.columns:
                    ew[column] /= 2
            ew = pd.concat(
                [ew.assign(azimuth="90"), ew.assign(azimuth="270")],
                ignore_index=True,
            )
            rest = df[~ew_mask]
            df = pd.concat([rest, ew], ignore_index=True)

        # maxPower keeps the installed (DC) capacity in kWp, acPower the AC
        # capacity (Nettonennleistung = min(modules, inverters)). The feed-in
        # limit and acPower are applied as a peak clip in get_solar_series.
        if "acPower" not in df.columns:
            df["acPower"] = df["maxPower"]
        # units without a net rated power are limited by their DC capacity
        df["acPower"] = df["acPower"].fillna(df["maxPower"])
        df["demandP"] = (
            np.minimum(df["maxPower"] * df["limit_factor"], df["acPower"]) * 1e3
        )
        return df

    def get_wind_turbines_in_area(
        self, area=520, wind_type="on_shore", created_before=None, stopped_after=None
    ):
        plz_codes_str, latitude, longitude = self.resolve_area(area)

        query = (
            f'SELECT "EinheitMastrNummer" as "unitID", '
            f'"Nettonennleistung" as "maxPower", '
            f'"Laengengrad" as "lon", '
            f'"Breitengrad" as "lat", '
            f'"Postleitzahl" as "plzCode", '
            f'"Bundesland" as "state", '
            f'"Typenbezeichnung" as "typ", '
            f'COALESCE("Hersteller", \'unknown\') as "manufacturer", '
            f'"Nabenhoehe" as "height", '
            f'"Rotordurchmesser" as "diameter", '
            f'"ClusterNordsee" as "nordicSea", '
            f'"ClusterOstsee" as "balticSea", '
            f'"GenMastrNummer" as "generatorID", '
            f'COALESCE("Inbetriebnahmedatum", \'2018-01-01\') as "startDate", '
            f'COALESCE("DatumEndgueltigeStilllegung", \'2050-01-01\') as "endDate" '
            f'FROM "wind_extended" '
            f"WHERE \"WindAnLandOderAufSee\" = '{mastr_wind_type[wind_type]}' "
            f'AND "EinheitBetriebsstatus" IN {MASTR_OPERATIONAL_STATUS} '
        )
        if wind_type == "on_shore" and plz_codes_str:
            query += f'AND "Postleitzahl" in {plz_codes_str} '

        if created_before:
            query += f"AND \"Inbetriebnahmedatum\" < '{created_before.isoformat()}' "
        if stopped_after:
            query += f'AND ("DatumEndgueltigeStilllegung" IS NULL OR "DatumEndgueltigeStilllegung"  > \'{stopped_after.isoformat()}\')'

        # Get Data from Postgres
        with self.databases["mastr"].connect() as conn:
            df = pd.read_sql_query(query, conn)
        # If the response Dataframe is not empty set technical parameter
        if df.empty:
            return df

        # Localized postcode centroid fallback
        df["plzCode_int"] = pd.to_numeric(df["plzCode"], errors="coerce")
        df["lon"] = df["lon"].fillna(df["plzCode_int"].map(self.plz_nuts["longitude"]))
        df["lat"] = df["lat"].fillna(df["plzCode_int"].map(self.plz_nuts["latitude"]))
        df["lon"] = df["lon"].fillna(longitude)
        df["lat"] = df["lat"].fillna(latitude)
        del df["plzCode_int"]
        # all WEA with na are on shore and not allocated to a sea cluster
        # set tag for wind farms
        wind_farm_prefix = f"{area or 'DE'}0F"
        df["windFarm"] = "x"
        counter = 0
        for genId in df["generatorID"].unique():
            if genId is not None and len(df[df["generatorID"] == genId]) > 1:
                windFarm = df[df["generatorID"] == genId]
                for line, row in windFarm.iterrows():
                    df.at[line, "windFarm"] = f"{wind_farm_prefix}{counter}"
                counter += 1
        return df

    def get_biomass_systems_in_area(
        self, area=520, created_before=None, stopped_after=None
    ):
        plz_codes_str, latitude, longitude = self.resolve_area(area)

        # TODO: Add more Parameters, if the model get more complex
        query = (
            f'SELECT "EinheitMastrNummer" as "unitID", '
            f'COALESCE("Inbetriebnahmedatum", \'2018-01-01\') as "startDate", '
            f'COALESCE("DatumEndgueltigeStilllegung", \'2050-01-01\') as "endDate", '
            f'"Nettonennleistung" as "maxPower", '
            f'COALESCE("Laengengrad", {longitude}) as "lon", '
            f'COALESCE("Breitengrad", {latitude}) as "lat" '
            f'FROM "biomass_extended" '
            f'WHERE "EinheitBetriebsstatus" IN {MASTR_OPERATIONAL_STATUS} '
        )

        if plz_codes_str:
            query += f'AND "Postleitzahl" in {plz_codes_str} '

        if created_before:
            query += f"AND \"Inbetriebnahmedatum\" < '{created_before.isoformat()}' "
        if stopped_after:
            query += f'AND ("DatumEndgueltigeStilllegung" IS NULL OR "DatumEndgueltigeStilllegung"  > \'{stopped_after.isoformat()}\')'

        # Get Data from Postgres
        with self.databases["mastr"].connect() as conn:
            df = pd.read_sql(query, conn)
        # If the response Dataframe is not empty set technical parameter
        return df

    def get_run_river_systems_in_area(
        self, area=520, created_before=None, stopped_after=None
    ):
        plz_codes_str, latitude, longitude = self.resolve_area(area)

        query = (
            f'SELECT "EinheitMastrNummer" as "unitID", '
            f'COALESCE("Inbetriebnahmedatum", \'2018-01-01\') as "startDate", '
            'COALESCE("DatumEndgueltigeStilllegung", \'2050-01-01\') as "endDate", '
            f'"Nettonennleistung" as "maxPower", '
            f'COALESCE("Laengengrad", {longitude}) as "lon", '
            f'COALESCE("Breitengrad", {latitude}) as "lat" '
            f'FROM "hydro_extended" '
            f"WHERE \"ArtDerWasserkraftanlage\" = 'Laufwasseranlage' "
            f'AND "EinheitBetriebsstatus" IN {MASTR_OPERATIONAL_STATUS} '
        )

        if plz_codes_str:
            query += f'AND "Postleitzahl" in {plz_codes_str} '

        if created_before:
            query += f"AND \"Inbetriebnahmedatum\" < '{created_before.isoformat()}' "
        if stopped_after:
            query += f'AND ("DatumEndgueltigeStilllegung" IS NULL OR "DatumEndgueltigeStilllegung"  > \'{stopped_after.isoformat()}\')'

        # Get Data from Postgres
        with self.databases["mastr"].connect() as conn:
            df = pd.read_sql(query, conn)

        return df

    def get_water_storage_systems(
        self, area=800, created_before=None, stopped_after=None
    ):
        plz_codes_str, latitude, longitude = self.resolve_area(area)

        query = (
            f'SELECT spe."EinheitMastrNummer" as "unitID", '
            f'spe."LokationMastrNummer" as "locationID", '
            f'spe."SpeMastrNummer" as "storageID", '
            f'spe."NameStromerzeugungseinheit" as "name", '
            f'COALESCE(spe."Inbetriebnahmedatum", \'2018-01-01\') as "startDate", '
            f'spe."Nettonennleistung" as "PMinus_max", '
            f'su."NutzbareSpeicherkapazitaet" as "VMax", '
            f'spe."PumpbetriebLeistungsaufnahme" as "PPlus_max", '
            f'COALESCE(spe."Laengengrad", {longitude}) as "lon", '
            f'COALESCE(spe."Breitengrad", {latitude}) as "lat" '
            f'FROM "storage_extended" spe '
            f'LEFT JOIN "storage_units" su ON spe."EinheitMastrNummer" = su."VerknuepfteEinheit" '
            f"WHERE spe.\"Technologie\" = 'Pumpspeicher'  AND spe.\"EinheitSystemstatus\"= 'Aktiviert' AND spe.\"Land\"= 'Deutschland' "
            f'AND spe."EinheitBetriebsstatus" = {MASTR_IN_OPERATION_STATUS} '
            f'AND spe."Nettonennleistung" > 500 '
        )

        if plz_codes_str:
            query += f'AND spe."Postleitzahl" in {plz_codes_str} '

        if created_before:
            query += (
                f"AND spe.\"Inbetriebnahmedatum\" < '{created_before.isoformat()}' "
            )
        if stopped_after:
            query += f'AND (spe."DatumEndgueltigeStilllegung" IS NULL OR spe."DatumEndgueltigeStilllegung" > \'{stopped_after.isoformat()}\')'
        # Get Data from Postgres
        with self.databases["mastr"].connect() as conn:
            df = pd.read_sql(query, conn)

        # If the response Dataframe is not empty set technical parameter
        if df.empty:
            return []

        # set charge and discharge power
        df["PPlus_max"] = df["PPlus_max"].fillna(
            df["PMinus_max"]
        )  # fill na with Rated Power

        # fill nan values with default from wikipedia
        # find volume by lookup dictionary
        df["VMax"] = df["VMax"].fillna(0)
        for index, row in df[df["VMax"] == 0].iterrows():
            # storage_volumes is in [MWh], look up by plant name substring
            name = str(row["name"]) if pd.notna(row.get("name")) else ""
            for key, cap in mastr_storage.items():
                if key in name:
                    df.at[index, "VMax"] = cap * 1e3
                    break

        storages = []
        for id_ in df["storageID"].unique():
            data = df[df["storageID"] == id_]
            storage = {
                "unitID": id_,
                "startDate": pd.to_datetime(data["startDate"].to_numpy()[0]),
                "max_power_discharge": data["PMinus_max"].sum(),
                "max_power_charge": -data["PPlus_max"].sum(),
                "capacity": data["VMax"].to_numpy()[0],
                "max_soc": 1,
                "min_soc": 0,
                "initial_soc": 0.5,
                "lat": data["lat"].to_numpy()[0],
                "lon": data["lon"].to_numpy()[0],
                "efficiency_charge": 0.88,
                "efficiency_discharge": 0.92,
            }
            # https://energie.ch/pumpspeicherkraftwerk/
            if storage["capacity"] > 0:
                storages.append(storage)
        return storages

    def get_demand_in_area(self, area):
        """
        gets localized aggregated annual demand for a given area from the openEGO project.
        Absolute values are taken from something like 2016
        useful for scaling, but not so much for new simulations
        """
        if area == "DE91C":
            # nuts areas changed: https://en.wikipedia.org/wiki/NUTS_statistical_regions_of_Germany#Older_Version
            # upstream issue: https://github.com/openego/data_processing/issues/379
            DE915 = self.get_demand_in_area("DE915")
            DE919 = self.get_demand_in_area("DE919")
            return DE915 + DE919
        elif area == "DEB1C":
            return self.get_demand_in_area("DEB16")
        elif area == "DEB1D":
            return self.get_demand_in_area("DEB19")
        ## changes from NUTS2021 to NUTS2024
        elif area == "DEG0S":
            return self.get_demand_in_area("DEG04")
        elif area == "DEG0T":
            return self.get_demand_in_area("DEG0F")
        elif area == "DEG0Q":
            return self.get_demand_in_area("DEG0B")
        elif area == "DEG0R":
            DEG0P = self.get_demand_in_area("DEG0P")
            DEG0N = self.get_demand_in_area("DEG0N")
            return DEG0N + DEG0P
        elif area == "DEG0V":
            return self.get_demand_in_area("DEG0H")
        elif area == "DEG0U":
            return self.get_demand_in_area("DEG0I")
        query = f"""select sum(sector_consumption_residential) as household, sum(sector_consumption_retail) as business,
                sum(sector_consumption_industrial) as industry, sum(sector_consumption_agricultural) as agriculture
                from ego_demand where version='v0.4.5' and nuts LIKE '{area}%%'
                """
        with self.databases["oep"].connect() as conn:
            df = pd.read_sql(query, conn)
        # returned in GWh
        return df * 1e3  # convert to MWh

    def get_solar_storage_systems_in_area(
        self, area, created_before=None, stopped_after=None
    ):
        plz_codes_str, latitude, longitude = self.resolve_area(area)

        query = f"""SELECT
spe."LokationMastrNummer" as "unitID",
spe."EinheitMastrNummer" as "unitMastrID",
so."Bruttoleistung" as "maxPower",
so."Nettonennleistung" as "acPower",
spe."Nettonennleistung" as "batPower",
so."Laengengrad" as "lon",
so."Breitengrad" as "lat",
so."Postleitzahl" as "plzCode",
so."Hauptausrichtung" as "azimuthCode",
COALESCE(so."Leistungsbegrenzung", 'Nein') as "limited",
COALESCE(so."Einspeisungsart", 'Teileinspeisung (einschließlich Eigenverbrauch)') as "ownConsumption",
so."HauptausrichtungNeigungswinkel" as "tiltCode",
COALESCE(so."Inbetriebnahmedatum", '2018-01-01') as "startDate",
so."DatumEndgueltigeStilllegung" as "endDate",
COALESCE(spe."Inbetriebnahmedatum", '2018-01-01') as "batStartDate",
spe."DatumEndgueltigeStilllegung" as "batEndDate",
an."NutzbareSpeicherkapazitaet" as "VMax"
FROM "storage_extended" spe
INNER JOIN "solar_extended" so ON spe."LokationMastrNummer" = so."LokationMastrNummer"
 INNER JOIN "storage_units" an ON spe."SpeMastrNummer" = an."MastrNummer"
WHERE so."EinheitBetriebsstatus" IN {MASTR_OPERATIONAL_STATUS}
AND spe."EinheitBetriebsstatus" IN {MASTR_OPERATIONAL_STATUS}
"""
        if plz_codes_str:
            query += f'AND so."Postleitzahl" in {plz_codes_str} '
        if created_before:
            query += f"AND so.\"Inbetriebnahmedatum\" < '{created_before.isoformat()}' "
            query += (
                f"AND spe.\"Inbetriebnahmedatum\" < '{created_before.isoformat()}' "
            )
        if stopped_after:
            query += f'AND (so."DatumEndgueltigeStilllegung" IS NULL OR so."DatumEndgueltigeStilllegung" > \'{stopped_after.isoformat()}\') '
            query += f'AND (spe."DatumEndgueltigeStilllegung" IS NULL OR spe."DatumEndgueltigeStilllegung" > \'{stopped_after.isoformat()}\')'

        # Get Data from Postgres
        with self.databases["mastr"].connect() as conn:
            df = pd.read_sql(query, conn)

        # If the response Dataframe is not empty set technical parameter
        if df.empty:
            return df

        df["VMax"] = df["VMax"].fillna(10)
        if "batStartDate" in df.columns and "startDate" in df.columns:
            df["batStartDate"] = pd.concat(
                [pd.to_datetime(df["batStartDate"]), pd.to_datetime(df["startDate"])],
                axis=1,
            ).max(axis=1)
        if "batEndDate" in df.columns and "endDate" in df.columns:
            df["batEndDate"] = pd.concat(
                [pd.to_datetime(df["batEndDate"]), pd.to_datetime(df["endDate"])],
                axis=1,
            ).min(axis=1)
        df = self._finish_solar_systems(df, latitude, longitude)
        df["eta"] = 0.96
        return df

    def get_demand_series_in_area(self, area, year=2019):
        demand = self.get_demand_in_area(area=area)
        demand = demand.T.to_dict()[0]
        ann_el_demand_per_sector = {
            "g0": demand["business"] / 2,
            # "h0": demand["household"],
            "h0_dyn": demand["household"],
            # use g7/const instead
            # otherwise the peaks are too high
            # "l0": demand["agriculture"],
            # "g3": demand["industry"],
        }
        # d = holidays.DE(subdiv='NW', years=year)
        holi = holidays.DE(years=year)
        e_slp = ElecSlp(year, holidays=holi)
        profile = e_slp.get_scaled_power_profiles(ann_el_demand_per_sector)
        profile["g7"] = (
            demand["industry"] + demand["agriculture"] + demand["business"] / 2
        ) / 8760
        return profile

    def get_co2_price(
        self,
        start: datetime,
        end: datetime,
    ):
        """returns price of CO2 equivalents per ton from EU ETS trading"""
        query = f"SELECT date as time, eur_per_tco2 FROM eu_ets  WHERE date BETWEEN '{start.isoformat()}' AND '{end.isoformat()}'"
        with self.databases["instrat_pl"].connect() as connection:
            return pd.read_sql_query(query, connection, index_col="time")[
                "eur_per_tco2"
            ]

    def get_coal_price(
        self,
        start: datetime,
        end: datetime,
    ):
        """returns coal price from instat_pl converted to €/kWh"""
        query = f"SELECT date as time, price_eur_per_kwh*1000 as price_eur_per_mwh FROM coal_price WHERE date BETWEEN '{start.isoformat()}' AND '{end.isoformat()}'"
        with self.databases["instrat_pl"].connect() as connection:
            return pd.read_sql_query(query, connection, index_col="time")[
                "price_eur_per_mwh"
            ]

    def get_gas_price(
        self,
        start: datetime,
        end: datetime,
    ):
        """returns gas price from instrat_pl converted to €/MWh"""
        query = f"SELECT date as time, price_eur_per_kwh*1000 as price_eur_per_mwh FROM gas_price WHERE date BETWEEN '{start.isoformat()}' AND '{end.isoformat()}'"
        with self.databases["instrat_pl"].connect() as connection:
            return pd.read_sql_query(query, connection, index_col="time")[
                "price_eur_per_mwh"
            ]

    def get_oil_price(
        self,
        start: datetime,
        end: datetime,
    ):
        """returns price of CO2 equivalents per ton from EU ETS trading"""
        query = f"SELECT date as time, euro_per_kwh*1000 as euro_per_mwh FROM opec WHERE date BETWEEN '{start.isoformat()}' AND '{end.isoformat()}'"
        with self.databases["opec"].connect() as connection:
            return pd.read_sql_query(query, connection, index_col="time")[
                "euro_per_mwh"
            ]

    def get_weather_param(
        self,
        params: str | list[str],
        start: datetime,
        end: datetime,
        area: str = "",
    ):
        if isinstance(params, str):
            params = [params]
        params = [f"avg({p}) as {p}" for p in params]
        selection = ", ".join(params)
        query = f"SELECT time, {selection} FROM ecmwf_eu  WHERE time BETWEEN '{start.isoformat()}' AND '{end.isoformat()}'"
        if area is not None:
            query += f" AND nuts_id LIKE '{area.upper()}%%'"
        query += "group by time order by time asc"
        with self.databases["ecmwf"].connect() as connection:
            return pd.read_sql_query(query, connection, index_col="time")

    def get_offshore_wind_series(self, start: datetime, end: datetime):
        area = "DEF02"
        # TODO get specific weather of each plant
        latitude, longitude = self.get_lat_lon_area(area)
        weather_df = self.get_weather_param(
            WEATHER_PARAMS_ECMWF,
            start,
            end,
            area,
        )
        wind_offshore = self.get_wind_turbines_in_area(
            area, wind_type="off_shore", created_before=end, stopped_after=start
        )
        return get_wind_series(wind_offshore, weather_df) / 1e3

    def get_renewables_series_in_area(
        self, area: str | int, start: datetime, end: datetime
    ):
        # prepare weather
        latitude, longitude = self.get_lat_lon_area(area)
        location = Location(latitude, longitude, tz="Europe/Berlin")
        date_range = pd.date_range(start=start, end=end, freq="h")
        sun_position = location.get_solarposition(date_range)
        weather_df = self.get_weather_param(
            WEATHER_PARAMS_ECMWF,
            start,
            end,
            area,
        )
        if weather_df.empty:
            # happened for DE221
            weather_df = self.get_weather_param(
                WEATHER_PARAMS_ECMWF,
                start,
                end,
                area[:-1],  # get weather for greater area
            )

        # convert from J/m^2 to Wh/m^2
        weather_df["ghi"] /= 3600
        weather_df["zenith"] = sun_position["zenith"]
        weather_df["azimuth"] = sun_position["azimuth"]
        # calculate ghi and zenith
        calculated = erbs(
            np.array(weather_df["ghi"]),
            np.array(weather_df["zenith"]),
            date_range,
        )
        weather_df["dni"] = calculated["dni"]
        weather_df["dhi"] = calculated["dhi"]

        # load systems from mastr
        solar_stor = self.get_solar_storage_systems_in_area(
            area, created_before=end, stopped_after=start
        )
        solar = self.get_solar_systems_in_area(
            area, created_before=end, stopped_after=start
        )
        wind_onshore = self.get_wind_turbines_in_area(
            area, wind_type="on_shore", created_before=end, stopped_after=start
        )
        solar_series, bat_power = get_solar_series(solar, weather_df)
        solar_series_stor, bat_power_stor = get_solar_series(solar_stor, weather_df)
        wind_power_onshore = get_wind_series(wind_onshore, weather_df)
        solar_power = solar_series + solar_series_stor
        battery_power = bat_power + bat_power_stor
        # conversion kW -> MW
        return solar_power / 1e3, wind_power_onshore / 1e3, battery_power / 1e3

    def get_country_demand(
        self,
        start: datetime,
        end: datetime,
        country: str = "DE",
    ):
        """returns actual entsoe demand of the given country for the given time"""
        query = f"""
SELECT
  "index" as time,
  actual_load
FROM query_load
WHERE
  index BETWEEN '{start}' AND '{end}' AND country = '{country}'
ORDER BY 1
"""
        with self.databases["entsoe"].connect() as connection:
            return pd.read_sql_query(query, connection, index_col="time")[
                "actual_load"
            ].tz_localize(None)

    def get_country_renewables(
        self,
        start: datetime,
        end: datetime,
        country: str = "DE",
    ):
        """returns renewables generation of a country from entsoe"""
        query = f"""
SELECT
  "index" as time,
  solar,
  wind_onshore,
  wind_offshore
FROM query_generation
WHERE
  index BETWEEN '{start}' AND '{end}' AND country = '{country}'
ORDER BY 1
"""
        with self.databases["entsoe"].connect() as connection:
            return pd.read_sql_query(query, connection, index_col="time")

    def get_grid_nodes(self):
        # get scigrid
        return {}

    def get_grid_edges(self):
        return {}


def naive_index(weather_df: pd.DataFrame) -> pd.DatetimeIndex:
    """Returns the weather index without timezone, as MaStR dates carry none."""
    index = weather_df.index
    return index.tz_localize(None) if index.tz else index


def operating_slice(index: pd.DatetimeIndex, start, end) -> slice:
    """
    Selects the time steps of a sorted index in which a unit operates,
    start <= t < end. A missing start or end date does not restrict it.
    """
    first = index.searchsorted(pd.Timestamp(start)) if pd.notna(start) else 0
    last = index.searchsorted(pd.Timestamp(end)) if pd.notna(end) else len(index)
    return slice(first, last)


def get_wind_series(wind_systems: pd.DataFrame, weather_df: pd.DataFrame):
    """
    Calculates the wind feed-in of the given turbines in kW.

    Each turbine only produces between its startDate and endDate, if given,
    so a fleet growing within the simulated period is not applied to the
    whole period.
    """
    data = [
        0.2 * np.ones(len(weather_df.index)),
        weather_df["temp_air"],
        weather_df["wind_speed"],
    ]

    # multiindex, second index is height of param
    # TODO pressure could be added as well
    columns = [["roughness_length", "temperature", "wind_speed"], [0, 2, 10]]
    # temperature at 2m height
    # and wind measured at 10m in ECMWF data
    ww = pd.DataFrame(
        np.asarray(data).T,
        index=weather_df.index,
        columns=columns,
    )

    wt = WindTurbine(82, turbine_type="E-82/2300")
    # todo get wind turbine types from database
    wind_power = pd.Series(0.0, weather_df.index)
    index = naive_index(weather_df)
    std_curve = wt.power_curve
    std_curve["value"] = std_curve["value"] / wt.power_curve["value"].max()
    # MaStR lacks some hub heights and rotor diameters, use the mean of the
    # given systems, 80 m hub height if none is known
    heights = wind_systems["height"].astype(float)
    heights = heights.fillna(heights.mean() if heights.notna().any() else 80)
    diameters = wind_systems["diameter"].astype(float)
    diameters = diameters.fillna(diameters.mean()).fillna(heights)
    model_chain_cache = {}
    for line, row in tqdm(wind_systems.iterrows(), total=len(wind_systems)):
        max_power = row["maxPower"] * 1e3
        diameter = diameters[line]
        height = heights[line]
        if height <= 0:
            # weird fix
            height = max_power / 20

        # small wind systems have no diameter set
        if diameter <= 0:
            diameter = height
        if diameter / 2 > height:
            diameter = height

        key = (height, diameter)
        if key not in model_chain_cache:
            p_curve = std_curve.copy()
            # evaluate at unit capacity (1 kW = 1e3 W)
            p_curve["value"] = std_curve["value"] * 1e3
            wt = WindTurbine(
                hub_height=height,
                rotor_diameter=diameter,
                nominal_power=1e3,
                power_curve=p_curve,
            )
            mc = ModelChain(wt).run_model(ww)
            model_chain_cache[key] = mc.power_output.to_numpy() / 1e3

        wpower = model_chain_cache[key] * (max_power / 1e3)  # in kW
        active = operating_slice(index, row.get("startDate"), row.get("endDate"))
        wind_power.iloc[active] += wpower[active]
    return wind_power


def clipped_feed_in(share, installed, cap):
    """
    Sums min(share * installed, cap) over all units for every time step.

    All units of an orientation group produce the same share of their
    installed capacity, but each unit is clipped at its own feed-in cap.
    Sorting the units by cap / installed gives the exact sum without a loop
    over units.

    Args:
        share (numpy.ndarray): produced share of the installed capacity per time step
        installed (numpy.ndarray): installed capacity per unit
        cap (numpy.ndarray): maximum feed-in per unit

    Returns:
        numpy.ndarray: summed feed-in per time step
    """
    valid = installed > 0
    installed, cap = installed[valid], cap[valid]
    order = np.argsort(cap / installed)
    ratio = (cap / installed)[order]
    # units with ratio <= share run at their cap, the others follow share
    capped = np.concatenate([[0.0], np.cumsum(cap[order])])
    uncapped = installed.sum() - np.concatenate([[0.0], np.cumsum(installed[order])])
    n_capped = np.searchsorted(ratio, share, side="right")
    return share * uncapped[n_capped] + capped[n_capped]


def get_solar_series(
    solar_systems: pd.DataFrame,
    weather_df: pd.DataFrame,
    inverter_efficiency: float = PV_INVERTER_EFFICIENCY,
    aging_rate: float = PV_AGING_RATE,
):
    """
    Calculates the PV feed-in of the given systems in kW.

    maxPower is the installed (DC) capacity in kWp. The DC output is reduced
    by inverter_efficiency and, if startDate is given, by aging_rate per year
    of operation at the middle of the simulated period. Each unit's AC output
    is then clipped at its feed-in limit (limit_factor * maxPower) and its AC
    capacity (acPower), if these columns are given. Each unit only produces
    between its startDate and endDate, if given, so a fleet growing within
    the simulated period is not applied to the whole period. If batPower is
    present, battery availability is governed by batStartDate and batEndDate
    (defaulting to startDate/endDate), using the later start and earlier end.
    """
    if solar_systems.empty:
        return pd.Series(0.0, weather_df.index), pd.Series(0.0, weather_df.index)
    solar_power = np.zeros(len(weather_df.index))
    battery_power = np.zeros(len(weather_df.index))
    index = naive_index(weather_df)
    mid_period = index[0] + (index[-1] - index[0]) / 2
    for info, group in tqdm(solar_systems.groupby(["azimuth", "tilt"])):
        azimuth = int(info[0])
        tilt = int(info[1])
        installed = group["maxPower"].to_numpy(dtype=float)  # in kW
        cap = installed.copy()
        if "limit_factor" in group.columns:
            cap *= group["limit_factor"].to_numpy(dtype=float)
        if "acPower" in group.columns:
            cap = np.minimum(cap, group["acPower"].to_numpy(dtype=float))
        # AC output at 1e3 W/m2 after losses and aging
        rated_ac = installed * inverter_efficiency
        if "startDate" in group.columns:
            age = (mid_period - pd.to_datetime(group["startDate"])).dt.days / 365.25
            rated_ac *= 1 - aging_rate * age.clip(lower=0).fillna(0).to_numpy()
        system = PVSystem(
            surface_tilt=tilt,
            surface_azimuth=azimuth,
            module_parameters={"pdc0": installed.sum()},
        )

        ir = system.get_irradiance(
            solar_zenith=weather_df["zenith"],
            solar_azimuth=weather_df["azimuth"],
            dni=weather_df["dni"],
            ghi=weather_df["ghi"],
            dhi=weather_df["dhi"],
        )
        # poa_global is [W/m2]; 1e3 W/m2 corresponds to the installed capacity.
        # feed-in limits and inverters clip the peak rather than scaling the
        # whole curve.
        share = ir["poa_global"].to_numpy() / 1e3

        # dates outside the period do not restrict the operation within it,
        # dates outside the period do not restrict the operation within it,
        # and MaStR dates are daily, so few distinct operating periods remain
        start = pd.to_datetime(pd.Series(group.get("startDate"), index=group.index))
        end = pd.to_datetime(pd.Series(group.get("endDate"), index=group.index))
        periods = pd.DataFrame(
            {"start": start.where(start > index[0]), "end": end.where(end <= index[-1])}
        )
        for (start_val, end_val), units in periods.groupby(
            ["start", "end"], dropna=False
        ).indices.items():
            active = operating_slice(index, start_val, end_val)
            solar_power[active] += clipped_feed_in(
                share[active], rated_ac[units], cap[units]
            )

        if "batPower" in group.columns:
            if "batStartDate" in group.columns:
                bat_start = pd.to_datetime(group["batStartDate"])
                if "startDate" in group.columns:
                    bat_start = pd.concat([bat_start, start], axis=1).max(axis=1)
            else:
                bat_start = start

            if "batEndDate" in group.columns:
                bat_end = pd.to_datetime(group["batEndDate"])
                if "endDate" in group.columns:
                    bat_end = pd.concat([bat_end, end], axis=1).min(axis=1)
            else:
                bat_end = end

            bat_periods = pd.DataFrame(
                {
                    "start": bat_start.where(bat_start > index[0]),
                    "end": bat_end.where(bat_end <= index[-1]),
                }
            )
            for (b_start, b_end), b_units in bat_periods.groupby(
                ["start", "end"], dropna=False
            ).indices.items():
                b_active = operating_slice(index, b_start, b_end)
                battery_power[b_active] += group["batPower"].iloc[b_units].sum()
    return (
        pd.Series(solar_power, weather_df.index),
        pd.Series(battery_power, weather_df.index),
    )


def get_pwp_agents(interface, areas):
    pwp_agents = []
    for area in areas:
        logger.info(area)
        plants = False
        for fuel in ["lignite", "gas", "oil", "hard coal", "nuclear"]:
            df = interface.get_power_plant_in_area(area=area, fuel_type=fuel)
            if not df.empty:
                plants = True
                break
        if plants:
            pwp_agents.append(area)
    return pwp_agents


def get_res_agents(interface, areas):
    res_agents = []
    for area in areas:
        logger.info(area)
        wind = interface.get_wind_turbines_in_area(area=area)
        solar = interface.get_solar_storage_systems_in_area(area=area)
        bio = interface.get_biomass_systems_in_area(area=area)
        water = interface.get_run_river_systems_in_area(area=area)
        if any([not wind.empty, not solar.empty, not bio.empty, not water.empty]):
            res_agents.append(area)
    return res_agents


def get_storage_agents(interface, areas):
    str_agents = []
    for area in areas:
        logger.info(area)
        str = interface.get_water_storage_systems(area)
        if str.empty:
            continue
        if any(str["PMinus_max"] > 1) and any(str["VMax"] > 1):
            logger.info(f"add {area}")
            str_agents.append(area)
    return str_agents


def get_dem_agents(areas):
    dem_agents = []
    for area in areas:
        dem_agents.append(area)
    return dem_agents


if __name__ == "__main__":
    import json
    import os

    x = os.getenv("INFRASTRUCTURE_SOURCE", "timescale.nowum.fh-aachen.de:5432/opendata")
    y = os.getenv("INFRASTRUCTURE_LOGIN", "readonly:readonly")
    uri = f"postgresql://{y}@{x}"
    interface = InfrastructureInterface("test", uri)

    year = 2023
    start = datetime(year, 1, 1)
    end = datetime(year, 12, 31)
    area = "DE221"
    area = "DE2"
    biomass = interface.get_biomass_systems_in_area(area=area)
    water = interface.get_run_river_systems_in_area(area=area)
    storage = interface.get_water_storage_systems(area)
    solar, wind, battery = interface.get_renewables_series_in_area("DE221", start, end)
    solar_systems = interface.get_solar_systems_in_area("DE221", "roof_top", start, end)
    interface.get_plz_codes("DEF")
    interface.get_lat_lon(52379)
    # x = interface.get_power_plant_in_area(area='DEA2D', fuel_type='gas')
    # y = interface.get_water_storage_systems(area=415)
    # z = interface.get_solar_storage_systems_in_area(area=415)
    # a = interface.get_run_river_systems_in_area(area='DE111')
    areas = interface.plz_nuts["nuts3"].unique()

    create_agents = True
    if create_agents:
        agents = {}
        agents["dem"] = get_dem_agents(areas)
        agents["res"] = get_res_agents(interface, areas)
        agents["str"] = get_storage_agents(interface, areas)
        agents["pwp"] = get_pwp_agents(interface, areas)
        with open("../agents.json", "w") as f:
            json.dump(agents, f, indent=2)
    else:
        with open("../agents.json") as f:
            agents = json.load(f)

    dem = interface.get_demand_in_area(area="DE91C")
    solar = interface.get_solar_storage_systems_in_area("DE7")
    lignite = interface.get_power_plant_in_area("DE", fuel_type="lignite")

    ## test DEM from NUTS2 vs NUTS3:
    level_3 = agents["dem"]
    level_2 = list({a[0 : 2 + 2] for a in level_3})
    level_1 = list({a[0 : 2 + 1] for a in level_3})

    summe = 0
    for a in level_1:
        print(a)
        dem_a = interface.get_demand_in_area(area=a)
        summe += dem_a
    print(summe)

    for a in level_2:
        print(a)
        l3_a = [ag for ag in level_3 if ag.startswith(a)]

        dem_a = interface.get_demand_in_area(area=a)
        print(dem_a)

        for area in l3_a:
            df = interface.get_demand_in_area(area=area)
            print(area, df)
            dem_a -= df.fillna(0)

        print(dem_a)
        assert (dem_a < 1e-10).all().all()

    ## infra tests
    year = 2023
    start = datetime(year, 1, 1)
    end = datetime(year, 12, 31)
    index = pd.date_range(
        start=start,
        end=end + timedelta(hours=24),
        freq="h",
    )
    database = os.getenv(
        "INFRASTRUCTURE_SOURCE", "timescale.nowum.fh-aachen.de:5432/opendata"
    )
    login = os.getenv("INFRASTRUCTURE_LOGIN", "readonly:readonly")
    infra_uri = f"postgresql://{login}@{database}"
    infra_interface = InfrastructureInterface("test", infra_uri)

    solar, wind, battery = infra_interface.get_renewables_series_in_area(
        "DE221", start, end
    )

    solar = infra_interface.get_solar_storage_systems_in_area("DE123")
    solar_sys = infra_interface.get_solar_systems_in_area("DE127")
    wind = infra_interface.get_wind_turbines_in_area("DE7")
    weather_df = infra_interface.get_weather_param(
        WEATHER_PARAMS_ECMWF, start, end, "DEA"
    )
    weather_df_de = infra_interface.get_weather_param(
        WEATHER_PARAMS_ECMWF, start, end, "DE"
    )
