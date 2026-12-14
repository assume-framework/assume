"""Build annual load CSVs and a filtered, static PyPSA network template."""

from __future__ import annotations

import logging
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pypsa

from workflow import config as cfg

logger = logging.getLogger(__name__)

# downscale must run floor directly when loading the network
MUST_RUN_FLOOR_FACTOR = 0.75

def annual_grid(freq: str) -> pd.DatetimeIndex:
    """Consecutive elapsed intervals spanning the configured local year."""
    start = pd.Timestamp(
        year=cfg.LOAD_PROFILE_YEAR, month=1, day=1
    ).tz_localize(cfg.LOAD_TIMEZONE)

    end = pd.Timestamp(
        year=cfg.LOAD_PROFILE_YEAR + 1, month=1, day=1
    ).tz_localize(cfg.LOAD_TIMEZONE)

    return pd.date_range(
        start=start,
        end=end,
        freq=freq,
        inclusive="left",
        name="timestamp",
    )


def delivery_day_grid(delivery_date: datetime) -> pd.DatetimeIndex:
    """Timezone-aware load grid for an ordinary local delivery day.

    Transition days are rejected regardless of the load-profile DST setting,
    because the existing market workflow only supports ordinary 96-MTU days.
    """
    day = pd.Timestamp(delivery_date)

    if day.tzinfo is not None:
        day = day.tz_convert("Europe/Berlin").tz_localize(None)

    day = day.normalize()
    next_day = day + pd.Timedelta(days=1)

    market_start = day.tz_localize("Europe/Berlin")
    market_end = next_day.tz_localize("Europe/Berlin")

    if market_end - market_start != pd.Timedelta(hours=24):
        raise ValueError(
            f"DST transition delivery day {day.date()} is unsupported "
            "by the current 96-MTU workflow."
        )

    start = day.tz_localize(cfg.LOAD_TIMEZONE)
    end = next_day.tz_localize(cfg.LOAD_TIMEZONE)

    grid = pd.date_range(
        start=start,
        end=end,
        freq="15min",
        inclusive="left",
        name="snapshot",
    )

    if len(grid) != 96:
        raise ValueError(
            f"Expected 96 load intervals for {day.date()}, found {len(grid)}."
        )

    return grid


def write_timestamped_csv(
    values: pd.DataFrame,
    timestamps: pd.DatetimeIndex,
    output: Path,
) -> None:
    """Write ISO timestamps with explicit UTC offsets as the first column."""
    if len(values) != len(timestamps):
        raise ValueError("Timestamp and load row counts differ.")

    output.parent.mkdir(parents=True, exist_ok=True)

    frame = values.reset_index(drop=True).copy()
    frame.insert(
        0,
        "timestamp",
        [timestamp.isoformat() for timestamp in timestamps],
    )
    frame.to_csv(output, index=False)


def read_filtered_sources():
    folder = cfg.NETWORK_SOURCE_DIR

    bus = pd.read_csv(
        folder / "df_bus_final.csv",
        dtype={"BusID": str},
    )
    branch = pd.read_csv(
        folder / "df_branch_final.csv",
        dtype={"FromBus": str, "ToBus": str, "BranchID": str},
    )
    gen = pd.read_csv(
        folder / "df_gen_final.csv",
        sep=";",
        dtype={"OnBus": str, "GenID": str},
    )
    hourly = pd.read_csv(cfg.RAW_LOAD_CSV)

    for frame, columns in (
        (bus, ["BusID"]),
        (branch, ["FromBus", "ToBus", "BranchID"]),
        (gen, ["OnBus", "GenID"]),
    ):
        for column in columns:
            frame[column] = frame[column].str.strip()

    hourly.columns = hourly.columns.astype(str).str.strip()

    if "timestamp" in hourly.columns:
        raise ValueError("The raw load CSV must not already contain timestamps.")

    if bus["BusID"].duplicated().any():
        raise ValueError("Duplicate BusID values in bus input.")

    expected = annual_grid("h")
    if len(hourly) != len(expected):
        raise ValueError(
            f"Raw load CSV has {len(hourly)} rows; "
            f"{len(expected)} hourly rows are required for "
            f"{cfg.LOAD_PROFILE_YEAR}. Do not use the truncated CSV."
        )

    hourly = hourly.apply(pd.to_numeric, errors="raise")
    values = hourly.to_numpy(dtype=float)

    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError("Load values must be finite, nonnegative MW.")

    # Numeric comparison also handles source zone values such as 1.0.
    selected_zones = {str(zone).strip() for zone in cfg.NETWORK_ZONES}
    bus_zones = bus["Zone"].astype(str).str.strip()
    bus = bus.loc[bus_zones.isin(selected_zones)].copy()

    if bus.empty:
        raise ValueError("Zone filtering retained no buses.")

    kept_ids = set(bus["BusID"])

    branch = branch.loc[
        branch["FromBus"].isin(kept_ids)
        & branch["ToBus"].isin(kept_ids)
    ].copy()

    gen = gen.loc[gen["OnBus"].isin(kept_ids)].copy()

    missing = sorted(kept_ids - set(hourly.columns))
    if missing:
        raise ValueError(
            f"Retained buses have no load columns: {missing}. "
            "Provide explicit zero profiles if these buses have no demand."
        )

    return bus, branch, gen, hourly


def build_input_files() -> None:
    bus, branch, gen, hourly = read_filtered_sources()

    # Keep a timestamped hourly copy for all original load columns.
    write_timestamped_csv(
        hourly,
        annual_grid("h"),
        cfg.TIMESTAMPED_HOURLY_LOAD_CSV,
    )

    # Filtering before expansion is equivalent to filtering afterwards,
    # but avoids expanding columns belonging to excluded zones.
    retained_hourly = hourly.loc[:, bus["BusID"].tolist()]

    quarter_hourly = pd.DataFrame(
        np.repeat(retained_hourly.to_numpy(), 4, axis=0),
        columns=retained_hourly.columns,
    )

    write_timestamped_csv(
        quarter_hourly,
        annual_grid("15min"),
        cfg.QUARTER_HOURLY_LOAD_CSV,
    )

    network = pypsa.Network()

    # A single placeholder snapshot; workflow loading replaces it with
    # the selected day before injecting the real demand.
    network.set_snapshots(
        pd.DatetimeIndex(
            [pd.Timestamp(year=cfg.LOAD_PROFILE_YEAR, month=1, day=1)],
            name="snapshot",
        )
    )
    network.snapshot_weightings.loc[:, :] = 0.25

    for _, row in bus.iterrows():
        network.add(
            "Bus",
            row["BusID"],
            x=row["Longitude"],
            y=row["Latitude"],
            zone=row["Zone"],
        )

    for _, row in branch.iterrows():
        network.add(
            "Line",
            f"Line_{row['BranchID']}",
            bus0=row["FromBus"],
            bus1=row["ToBus"],
            r=row["R"],
            x=row["X"],
            s_nom=row["Pmax"],
        )

    for _, row in gen.iterrows():
        p_nom = float(row["Pmax"])
        p_min = float(row["Pmin"])

        if (
            not np.isfinite([p_nom, p_min]).all()
            or p_nom < 0.0
            or not 0.0 <= p_min <= p_nom
        ):
            raise ValueError(
                f"Invalid Pmin/Pmax for generator {row['GenID']}."
            )

        scaled_p_min = MUST_RUN_FLOOR_FACTOR * p_min

        network.add(
            "Generator",
            f"Generator_{row['GenID']}",
            bus=row["OnBus"],
            carrier=row["Type"],
            p_nom=p_nom,
            p_min_pu=(scaled_p_min / p_nom) if p_nom > 0.0 else 0.0,
            marginal_cost=row["Costs"],
        )

    for bus_id in network.buses.index:
        network.add("Load", f"Load_{bus_id}", bus=bus_id, p_set=0.0)

    # Generator floors remain unchanged in the template.
    # Rescale only after loading an actual delivery day's demand.
    network.meta = {
        "input_kind": "static_network_template",
        "load_profile_year": cfg.LOAD_PROFILE_YEAR,
        "load_timezone": cfg.LOAD_TIMEZONE,
        "selected_zones": list(cfg.NETWORK_ZONES),
    }

    network.sanitize()
    cfg.NETWORK_FILE.parent.mkdir(parents=True, exist_ok=True)
    network.export_to_netcdf(str(cfg.NETWORK_FILE))

    # Useful when rebuilding and subsequently loading in the same process.
    _cached_load_profile.cache_clear()

    logger.info(
        "Created %s hourly rows and %s quarter-hourly rows.",
        len(hourly),
        len(quarter_hourly),
    )
    logger.info(
        "Template: %s buses, %s lines, %s generators, %s loads.",
        len(network.buses),
        len(network.lines),
        len(network.generators),
        len(network.loads),
    )
    logger.info("Saved template: %s", cfg.NETWORK_FILE)


@lru_cache(maxsize=2)
def _cached_load_profile(
    path: str,
    modified_ns: int,
    file_size: int,
    year: int,
    timezone: str,
) -> pd.DataFrame:
    """Read/validate once per process and file version.

    Stat/config arguments form the cache key. Callers must not modify
    the returned cached DataFrame.
    """
    frame = pd.read_csv(path)

    if "timestamp" not in frame:
        raise ValueError(f"{path} lacks the timestamp column.")

    # UTC parsing safely handles mixed CET/CEST offsets in one CSV.
    timestamps = pd.DatetimeIndex(
        pd.to_datetime(frame.pop("timestamp"), utc=True, errors="raise"),
        name="timestamp",
    )
    expected = annual_grid("15min").tz_convert("UTC")

    if not timestamps.equals(expected):
        raise ValueError(
            "Annual load timestamps do not match the configured year/timezone. "
            "Rebuild the input files using create_pypsa_network."
        )

    frame.columns = frame.columns.astype(str)
    frame = frame.apply(pd.to_numeric, errors="raise")
    values = frame.to_numpy(dtype=float)

    if not np.isfinite(values).all() or (values < 0.0).any():
        raise ValueError("Annual load CSV contains invalid MW values.")

    frame.index = timestamps
    return frame


def inject_delivery_day_load(
    network: pypsa.Network,
    delivery_date: datetime,
) -> None:
    """Select actual source timestamps, then inject naive-local daily loads."""
    meta = network.meta or {}

    if (
        meta.get("input_kind") != "static_network_template"
        or meta.get("load_profile_year") != cfg.LOAD_PROFILE_YEAR
        or meta.get("load_timezone") != cfg.LOAD_TIMEZONE
        or meta.get("selected_zones") != list(cfg.NETWORK_ZONES)
    ):
        raise ValueError(
            "Network template/configuration mismatch. "
            "Rebuild with create_pypsa_network."
        )

    local_grid = delivery_day_grid(delivery_date)
    utc_grid = local_grid.tz_convert("UTC")

    path = Path(cfg.QUARTER_HOURLY_LOAD_CSV)
    stat = path.stat()

    annual = _cached_load_profile(
        str(path.resolve()),
        stat.st_mtime_ns,
        stat.st_size,
        cfg.LOAD_PROFILE_YEAR,
        cfg.LOAD_TIMEZONE,
    )

    missing = utc_grid.difference(annual.index)
    if not missing.empty:
        raise ValueError(
            f"No complete load profile for {pd.Timestamp(delivery_date).date()}. "
            f"Missing timestamps: {list(missing[:5])}"
        )

    bus_ids = network.loads["bus"].astype(str).tolist()
    missing_columns = sorted(set(bus_ids) - set(annual.columns))
    if missing_columns:
        raise ValueError(
            f"Annual load CSV lacks bus columns: {missing_columns}"
        )

    # Selection uses real, timezone-aware instants.
    daily = annual.loc[utc_grid, bus_ids].copy()

    # Existing clearing/order-book tools expect naive local wall-clock labels.
    snapshots = local_grid.tz_localize(None)
    network.set_snapshots(snapshots)
    network.snapshot_weightings.loc[:, :] = 0.25

    daily.index = network.snapshots
    daily.columns = network.loads.index
    network.loads_t.p_set = daily

    # Preserve the selection convention for diagnostics.
    network.meta = {
        **meta,
        "delivery_date": str(snapshots[0].date()),
        "daily_load_start_utc": utc_grid[0].isoformat(),
        "daily_load_end_utc": utc_grid[-1].isoformat(),
    }

    logger.info(
        "Injected %s load snapshots for %s using %s.",
        len(snapshots),
        snapshots[0].date(),
        cfg.LOAD_TIMEZONE,
    )


def rescale_must_run_floor(
    network: pypsa.Network,
    safety_margin: float = cfg.MUST_RUN_SAFETY_MARGIN,
) -> None:
    """Scale static generator floors against the selected day's minimum load.

    This is an aggregate safeguard, not a guarantee of network-constrained
    feasibility.
    """
    if not 0.0 < safety_margin <= 1.0:
        raise ValueError("safety_margin must be in (0, 1].")

    loads = network.loads_t.p_set.reindex(
        index=network.snapshots,
        columns=network.loads.index,
    )

    if loads.empty or not np.isfinite(loads.to_numpy(dtype=float)).all():
        raise ValueError("Inject complete daily demand before rescaling floors.")

    min_load = float(loads.sum(axis=1).min())
    target_floor = safety_margin * min_load

    floors = network.generators["p_min_pu"].fillna(0.0)
    mask = floors.gt(0.0)
    current_floor = float(
        (floors.loc[mask] * network.generators.loc[mask, "p_nom"]).sum()
    )

    if current_floor <= target_floor:
        return

    scale = target_floor / current_floor
    network.generators.loc[mask, "p_min_pu"] *= scale

    logger.info(
        "Daily must-run floor scaled by %.4f: %.1f -> %.1f MW.",
        scale,
        current_floor,
        target_floor,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    build_input_files()


if __name__ == "__main__":
    main()