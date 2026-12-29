# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: MIT

import logging
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from assume.common.exceptions import AssumeException
from assume.scenario.entsoe_helper.mappings import PSR_TO_ASSUME

logger = logging.getLogger(__name__)


def _require_entsoe_client():
    try:
        from entsoe import EntsoePandasClient
    except ImportError as exc:
        raise AssumeException(
            "entsoe-py is required for the ENTSO-E loader. "
            "Install it with: pip install 'assume-framework[entsoe]'"
        ) from exc
    return EntsoePandasClient


def _flatten_columns(data: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    if not isinstance(data, pd.DataFrame):
        return data
    data = data.copy()
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data.columns = data.columns.map(str)
    # flattening to level 0 can produce duplicate production-type columns
    # (e.g. different subcategories sharing a name); sum them into one
    if data.columns.has_duplicates:
        data = data.T.groupby(level=0).sum(min_count=1).T
    return data


class EntsoeInterface:
    """Fetch area-level ENTSO-E load, generation and capacity data."""

    def __init__(self, api_key: str, cache_dir: Path | None = None):
        EntsoePandasClient = _require_entsoe_client()
        self.client = EntsoePandasClient(api_key=api_key)
        self.cache_dir = cache_dir or Path.home() / ".assume" / "entsoe"

    def _cache_path(
        self,
        area: str,
        start: datetime,
        end: datetime,
        dataset: str,
    ) -> Path:
        area = area.upper()
        # installed capacity is published per year, so it is cached per year
        if dataset == "capacity":
            return self.cache_dir / f"{area}_{start.year}" / f"{dataset}.csv"
        period = f"{start:%Y%m%d}_{end:%Y%m%d}"
        return self.cache_dir / f"{area}_{period}" / f"{dataset}.csv"

    def _read_cache(
        self,
        path: Path,
        parse_dates: bool = True,
        squeeze_single_column: bool = True,
    ) -> pd.Series | pd.DataFrame | None:
        if not path.is_file():
            return None
        logger.info(f"using cached ENTSO-E data from {path}")
        data = pd.read_csv(path, index_col=0)
        if parse_dates:
            # cached raw data has mixed UTC offsets across DST switches, which
            # read_csv cannot parse into a DatetimeIndex, so parse as UTC
            data.index = pd.to_datetime(data.index, utc=True)
        if (
            squeeze_single_column
            and isinstance(data, pd.DataFrame)
            and data.shape[1] == 1
        ):
            # iloc keeps a Series for one-row files, where squeeze() gives a scalar
            return data.iloc[:, 0]
        return data

    def _write_cache(self, path: Path, data: pd.Series | pd.DataFrame) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path)

    @staticmethod
    def _ensure_unique_index(
        data: pd.Series | pd.DataFrame,
    ) -> pd.Series | pd.DataFrame:
        if data.index.is_unique:
            return data
        # duplicate timestamps are averaged
        return data.groupby(level=0).mean()

    @staticmethod
    def _to_naive_index(
        data: pd.Series | pd.DataFrame,
    ) -> pd.Series | pd.DataFrame:
        # ASSUME simulates with tz-naive timestamps; entsoe-py returns data in the
        # area's local time zone, so convert to UTC before dropping the zone
        if isinstance(data.index, pd.DatetimeIndex) and data.index.tz is not None:
            data = data.copy()
            data.index = data.index.tz_convert("UTC").tz_localize(None)
        return data

    @staticmethod
    def _slice_to_period(
        data: pd.Series | pd.DataFrame,
        start: datetime,
        end: datetime,
    ) -> pd.Series | pd.DataFrame:
        return data.loc[pd.Timestamp(start) : pd.Timestamp(end)]

    @staticmethod
    def _to_utc_timestamp(value: datetime) -> pd.Timestamp:
        ts = pd.Timestamp(value)
        if ts.tzinfo is None:
            return ts.tz_localize("UTC")
        return ts.tz_convert("UTC")

    def get_area_demand(
        self,
        start: datetime,
        end: datetime,
        area: str,
        timestep: timedelta,
        use_cache: bool = True,
    ) -> pd.Series:
        area = area.upper()
        cache_path = self._cache_path(area, start, end, "demand")
        if use_cache:
            cached = self._read_cache(cache_path)
            if cached is not None:
                cached = cached.resample(timestep).mean()
                return self._slice_to_period(
                    self._ensure_unique_index(self._to_naive_index(cached)),
                    start,
                    end,
                )

        logger.info(f"querying ENTSO-E load for {area}")
        start_ts = self._to_utc_timestamp(start)
        end_ts = self._to_utc_timestamp(end)
        load = _flatten_columns(
            self.client.query_load(area, start=start_ts, end=end_ts)
        )
        if isinstance(load, pd.Series):
            load_series = load
        elif "Actual Load" in load.columns:
            load_series = load["Actual Load"]
        elif load.shape[1] == 1:
            load_series = load.iloc[:, 0]
        else:
            raise AssumeException(
                f"Unexpected ENTSO-E load format for {area}: "
                f"columns={list(load.columns)}"
            )

        # write to cache before resampling
        if use_cache:
            self._write_cache(cache_path, load_series)

        # resample to the simulation step
        demand = load_series.resample(timestep).mean()
        demand = self._ensure_unique_index(self._to_naive_index(demand))
        return self._slice_to_period(demand, start, end)

    def get_area_generation(
        self,
        start: datetime,
        end: datetime,
        area: str,
        timestep: timedelta,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        area = area.upper()
        cache_path = self._cache_path(area, start, end, "generation")
        if use_cache:
            # generation must stay a DataFrame even when the cached file has a
            # single column (downstream code relies on generation.columns)
            cached = self._read_cache(cache_path, squeeze_single_column=False)
            if cached is not None:
                if isinstance(cached, pd.Series):
                    cached = cached.to_frame()
                cached = cached.resample(timestep).mean()
                return self._slice_to_period(
                    self._ensure_unique_index(self._to_naive_index(cached)),
                    start,
                    end,
                )

        logger.info(f"querying ENTSO-E generation for {area}")
        start_ts = self._to_utc_timestamp(start)
        end_ts = self._to_utc_timestamp(end)
        generation = self.client.query_generation(
            area, start=start_ts, end=end_ts, nett=True
        )
        if isinstance(generation, pd.Series):
            generation = generation.to_frame()
        generation = _flatten_columns(generation)

        # cache before resampling
        if use_cache:
            self._write_cache(cache_path, generation)

        generation = generation.resample(timestep).mean()
        generation = self._ensure_unique_index(self._to_naive_index(generation))
        return self._slice_to_period(generation, start, end)

    def get_installed_capacity(
        self,
        start: datetime,
        end: datetime,
        area: str,
        use_cache: bool = True,
    ) -> pd.Series:
        area = area.upper()
        cache_path = self._cache_path(area, start, end, "capacity")
        if use_cache:
            cached = self._read_cache(cache_path, parse_dates=False)
            if cached is not None:
                return cached

        logger.info(f"querying ENTSO-E installed capacity for {area}")
        start_ts = self._to_utc_timestamp(start)
        end_ts = self._to_utc_timestamp(end)
        try:
            capacity = self.client.query_installed_generation_capacity(
                area, start=start_ts, end=end_ts
            )
        except Exception as exc:
            if type(exc).__name__ != "NoMatchingDataError":
                raise
            # ENTSO-E does not publish installed capacity for every bidding zone
            # (e.g. the IT_* and SE_* zones); aggregate_by_technology then falls
            # back to the observed peak generation per technology
            logger.warning(
                f"no installed capacity published for {area} in {start.year}, "
                "using peak generation as capacity"
            )
            return pd.Series(dtype=float)
        if isinstance(capacity, pd.Series):
            capacity = capacity.to_frame().T
        capacity = _flatten_columns(capacity)
        if capacity.empty:
            raise AssumeException(
                f"No installed capacity data returned for {area} in {start.year}"
            )

        # use the capacity valid on 1 January of the start year, else the latest
        if isinstance(capacity.index, pd.DatetimeIndex):
            index_tz = capacity.index.tz
            target = pd.Timestamp(start.year, 1, 1, tz=index_tz)
            capacity_row = (
                capacity.loc[target] if target in capacity.index else capacity.iloc[-1]
            )
        else:
            # single-row response without a datetime index: take the last row
            capacity_row = capacity.iloc[-1]

        if isinstance(capacity_row, pd.DataFrame):
            capacity_row = capacity_row.iloc[0]

        capacity_row = capacity_row.fillna(0)
        capacity_row.index = capacity_row.index.map(str)
        if use_cache:
            self._write_cache(cache_path, capacity_row)
        return capacity_row

    @staticmethod
    def aggregate_by_technology(
        capacity: pd.Series,
        generation: pd.DataFrame,
    ) -> dict[str, dict]:
        """Group production types by ASSUME technology, summing capacity and output."""
        capacity = capacity.fillna(0)
        capacity.index = capacity.index.map(str)
        generation = generation.fillna(0)
        generation.columns = generation.columns.map(str)

        aggregated: dict[str, dict] = {}
        all_psr_types = set(capacity.index) | set(generation.columns)

        for psr_name in sorted(all_psr_types):
            mapping = PSR_TO_ASSUME.get(psr_name)
            if mapping is None:
                raise AssumeException(
                    f"Unmapped ENTSO-E production type '{psr_name}'. "
                    "Extend PSR_TO_ASSUME in "
                    "assume/scenario/entsoe_helper/mappings.py"
                )

            cap_mw = float(capacity.get(psr_name, 0.0))
            gen_series = (
                generation[psr_name]
                if psr_name in generation.columns
                else pd.Series(0.0, index=generation.index)
            )
            peak_gen = float(gen_series.max())

            # no reported capacity: fall back to the observed peak generation
            if cap_mw <= 0 and peak_gen > 0:
                cap_mw = peak_gen
                logger.info(
                    f"using peak generation {cap_mw:.1f} MW as capacity for {psr_name}"
                )

            if cap_mw <= 0 and peak_gen <= 0:
                continue

            tech = mapping.technology
            if tech not in aggregated:
                aggregated[tech] = {
                    "mapping": mapping,
                    "capacity_mw": cap_mw,
                    "generation_mw": gen_series,
                }
            else:
                aggregated[tech]["capacity_mw"] += cap_mw
                aggregated[tech]["generation_mw"] = (
                    aggregated[tech]["generation_mw"] + gen_series
                )

        return aggregated
