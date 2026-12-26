# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Extraction/caching helpers for the new-demand-actor EOM/aFRR price-impact analysis.

Reads the per-case plain-CSV scenario output directories under
``examples/outputs/cases_rerun/<case>/<family>_<year>/<family>_<year>_base_case_<year>/``
(market_meta.csv, market_orders.csv, grid_line_loading.csv) and the no-actor baseline
``examples/outputs/base_rerun/<family>_<year>/<family>_<year>_base_case_<year>/`` (the
corrected-base re-run, one output dir per family/year), and caches parsed, aggregated
results as pickles under ``examples/outputs/_analysis_cache`` so re-running the notebook
only does work for scenarios that are new since the last run.

Scenario inputs (powerplant/demand units and the grid) are read from
``examples/inputs/cases_final/<case>/<family>_<year>/``.

The large market_orders.csv of each scenario is streamed in chunks straight off disk --
nothing multi-gigabyte is ever held in memory at once.
"""

from __future__ import annotations

import contextlib
import re
import subprocess
from pathlib import Path

import pandas as pd

NOTEBOOKS_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = NOTEBOOKS_DIR.parent / "outputs"
INPUTS_DIR = NOTEBOOKS_DIR.parent / "inputs"
CACHE_DIR = OUTPUTS_DIR / "_analysis_cache"
# With-actor scenario outputs live under outputs/cases_rerun/<case>/...; their inputs
# under inputs/cases_final/<case>/... (both the full-pipeline redo of 2026-12-18).
CASES_OUTPUT_DIR = OUTPUTS_DIR / "cases_rerun"
CASE_INPUTS_DIR = INPUTS_DIR / "cases_final"
# No-actor baseline: the corrected-base re-run (missing sector loads added, OCGT->H2,
# battery rescale, HVDC links), one plain-CSV output dir per family/year under
# outputs/base_rerun/. Same demand as the actor scenarios minus the actors themselves.
BASELINE_CASE = "base_rerun"
BASELINE_DIR = OUTPUTS_DIR / BASELINE_CASE

FAMILIES = [
    "aktuellepolitiken",
    "fokusH2",
    "fokusstrom",
    "hohenachfrage",
    "niedrigenachfrage",
    "technologiemix",
]
YEARS = [2030, 2035, 2040, 2045]

# ---------------------------------------------------------------------------
# Naming convention for the paper (display only -- folder, file and cache names
# keep the original spelling). Pathway = Ariadne scenario = "family" folder.
# ---------------------------------------------------------------------------
PATHWAY_NAME = {  # English name used in the paper text and tables
    "technologiemix": "Technology Mix",
    "fokusstrom": "Electrification Focus",
    "fokusH2": "Hydrogen Focus",
    "niedrigenachfrage": "Low Demand",
    "hohenachfrage": "High Demand",
    "aktuellepolitiken": "Existing Policies",
}
PATHWAY_ABBR = {  # abbreviation used in figures and compact tables
    "technologiemix": "Mix",
    "fokusstrom": "Elec",
    "fokusH2": "H\u2082",
    "niedrigenachfrage": "LowDem",
    "hohenachfrage": "HighDem",
    "aktuellepolitiken": "ExPol",
}
# Original German report names (for reference in captions / appendix).
PATHWAY_GERMAN = {
    "technologiemix": "Technologiemix",
    "fokusstrom": "Fokus Elektrifizierung",
    "fokusH2": "Fokus Wasserstoff",
    "niedrigenachfrage": "Niedrige Nachfrage",
    "hohenachfrage": "Hohe Nachfrage",
    "aktuellepolitiken": "Existierende Politiken",
}
# Case-folder prefix -> pathway key (a *_RN case is the risk-neutral decision optimised for that pathway).
_CASE_PATHWAY = {
    "AktuellePolitiken": "aktuellepolitiken",
    "FokusH2": "fokusH2",
    "FokusStrom": "fokusstrom",
    "HoheNachfrage": "hohenachfrage",
    "NachfrageNiedrig": "niedrigenachfrage",
    "Technologiemix": "technologiemix",
}
_WC = {"WCMean": ("Worst-case mean", "Worst-case mean NPV"), "WCTail": ("Worst-case ES", "Worst-case expected shortfall")}


def pathway_label(family: str, long: bool = False) -> str:
    """Paper label of a pathway folder name, e.g. ``fokusH2`` -> ``H\u2082`` (``Hydrogen Focus`` if long)."""
    return (PATHWAY_NAME if long else PATHWAY_ABBR).get(family, family)


def case_label(case: str, long: bool = False) -> str:
    """Paper label of a behavioural case.

    ``FokusH2_RN`` -> ``AN\u2013H\u2082`` (long: ``Ambiguity-neutral with Hydrogen Focus\u2013weighted beliefs``);
    ``WCMean`` -> ``Worst-case mean``; ``WCTail`` -> ``Worst-case ES``. A ``_BID`` suffix (price-setter
    bidding treatment) is shown as `` (PS)`` (long: ``, price-setter``).
    """
    base, is_bid = (case[: -len("_BID")], True) if case.endswith("_BID") else (case, False)
    if base in _WC:
        text = _WC[base][1 if long else 0]
    elif base.endswith("_RN") and base[:-3] in _CASE_PATHWAY:
        key = _CASE_PATHWAY[base[:-3]]
        text = f"Ambiguity-neutral with {pathway_label(key, True)}\u2013weighted beliefs" if long else f"AN\u2013{pathway_label(key)}"
    else:
        return case
    if is_bid:
        text += ", price-setter" if long else " (PS)"
    return text

PRICE_TAKER_CASES = [
    "AktuellePolitiken_RN",
    "FokusH2_RN",
    "FokusStrom_RN",
    "HoheNachfrage_RN",
    "NachfrageNiedrig_RN",
    "Technologiemix_RN",
    "WCMean",
    "WCTail",
]
BID_CASES = [f"{c}_BID" for c in PRICE_TAKER_CASES]
# Price-setter (BID) is NOT part of the study (user decision 2026-12-08); the
# analysis uses the price-taker (RN) cases only. BID_CASES is kept defined for the
# case_label helper but is excluded from archive discovery / the panel.
ALL_CASES = list(PRICE_TAKER_CASES)

# RN cases are risk-neutral and matched to their own market (demand identical across
# family subfolders, varies only by year); WCMean/WCTail are risk-averse and evaluated
# against every family.
RN_CASES = [c for c in PRICE_TAKER_CASES if c not in ("WCMean", "WCTail")]

COMBO_RE = re.compile(r"^(?P<family>.+)_(?P<year>20\d\d)$")

MARKETS = ["EOM", "CRM_energy_neg"]
CAPACITY_MARKETS = ["CRM_capacity_pos", "CRM_capacity_neg"]
AFRR_ENERGY_MARKETS = ["CRM_energy_pos", "CRM_energy_neg"]

# Actor identification in market_orders.csv unit_id -- see notebook methodology cell
# for how these were verified against demand_units.csv / forecasts_df.csv.
STEEL_RE = re.compile(r"^demand_P100000120")
CEMENT_RE = re.compile(r"^demand_P10000012[45]")
AVMAR_RE = re.compile(r"^demand_AVMAR_")
CATEGORIES = ["steel", "cement", "aviation_maritime"]

ORDERS_USECOLS = ["unit_id", "market_id", "start_time", "volume", "accepted_volume"]
META_USECOLS = ["time", "market_id", "price"]


def classify_unit(unit_id) -> str | None:
    if not isinstance(unit_id, str):
        return None
    if STEEL_RE.match(unit_id):
        return "steel"
    if CEMENT_RE.match(unit_id):
        return "cement"
    if AVMAR_RE.match(unit_id):
        return "aviation_maritime"
    return None


def discover_archives() -> pd.DataFrame:
    """List currently-finished with-actor scenario output dirs (re-glob each call).

    Each row's ``path`` is the plain-CSV scenario output directory
    ``outputs/cases_rerun/<case>/<family>_<year>/<family>_<year>_base_case_<year>/``
    holding market_meta.csv, market_orders.csv and grid_line_loading.csv. (The name
    ``discover_archives`` and the ``path`` column are kept so the notebooks and the
    downstream loaders -- which take an ``archive_path`` argument -- are unchanged.)
    """
    rows = []
    for case in ALL_CASES:
        case_dir = CASES_OUTPUT_DIR / case
        if not case_dir.is_dir():
            continue
        for combo_dir in sorted(case_dir.iterdir()):
            m = COMBO_RE.match(combo_dir.name)
            if not combo_dir.is_dir() or not m:
                continue
            family, year = m["family"], int(m["year"])
            csv_dir = combo_dir / f"{family}_{year}_base_case_{year}"
            if not any((csv_dir / f"market_meta.csv{ext}").exists() for ext in ("", ".zst")):
                continue
            rows.append(
                {
                    "case": case,
                    "family": family,
                    "year": year,
                    "is_bid": case.endswith("_BID"),
                    "path": csv_dir,
                }
            )
    return pd.DataFrame(rows, columns=["case", "family", "year", "is_bid", "path"])


def _warmup_safe_start(year: int) -> pd.Timestamp:
    """Guard against a possible prepended Dec-31 warm-up day (see notebook note)."""
    return pd.Timestamp(year=year, month=1, day=1)


def _cache_path(*parts: str) -> Path:
    p = CACHE_DIR.joinpath(*parts[:-1], f"{parts[-1]}.pkl")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# Baseline (no actors) -- examples/outputs/base_rerun/<family>_<year>/...
# --------------------------------------------------------------------------- #


def _baseline_archive_path(family: str, year: int) -> Path:
    """Per-scenario no-actor baseline output directory (plain CSV), same layout as
    the actor scenario dirs."""
    return BASELINE_DIR / f"{family}_{year}" / f"{family}_{year}_base_case_{year}"


def _ensure_baseline_cached(cache_ns: str, markets: list[str], force: bool = False) -> None:
    """Extract+cache market_meta.csv for each of the 24 no-actor baseline scenarios.

    The baseline is the corrected-base ``base_rerun``: one plain-CSV output dir per
    family/year under ``examples/outputs/base_rerun/`` (same layout as the actor
    scenario dirs), read via ``_open_member``. Each distinct ``cache_ns``/``markets``
    pair caches its own parsed slice the first time it is needed.
    """
    import io

    for family in FAMILIES:
        for year in YEARS:
            cp = _cache_path(cache_ns, f"{family}_{year}")
            if cp.exists() and not force:
                continue
            ap = _baseline_archive_path(family, year)
            if not ap.exists():
                raise FileNotFoundError(f"baseline archive not found: {ap}")
            raw = _open_member(ap, "/market_meta.csv")
            df = pd.read_csv(io.BytesIO(raw), usecols=META_USECOLS)
            df = df[df["market_id"].isin(markets)].copy()
            df["time"] = pd.to_datetime(df["time"])
            df = df[df["time"] >= _warmup_safe_start(year)]
            df.to_pickle(cp)


def ensure_baseline_meta_cached(force: bool = False) -> None:
    _ensure_baseline_cached("baseline_meta", MARKETS, force=force)


def ensure_baseline_capacity_cached(force: bool = False) -> None:
    _ensure_baseline_cached("baseline_capacity", CAPACITY_MARKETS, force=force)


def ensure_baseline_afrr_energy_cached(force: bool = False) -> None:
    _ensure_baseline_cached("baseline_afrr_energy", AFRR_ENERGY_MARKETS, force=force)


def load_baseline_price(family: str, year: int) -> pd.DataFrame:
    ensure_baseline_meta_cached()
    return pd.read_pickle(_cache_path("baseline_meta", f"{family}_{year}"))


def load_baseline_capacity_price(family: str, year: int) -> pd.DataFrame:
    ensure_baseline_capacity_cached()
    return pd.read_pickle(_cache_path("baseline_capacity", f"{family}_{year}"))


def load_baseline_afrr_energy_price(family: str, year: int) -> pd.DataFrame:
    ensure_baseline_afrr_energy_cached()
    return pd.read_pickle(_cache_path("baseline_afrr_energy", f"{family}_{year}"))


# --------------------------------------------------------------------------- #
# With-actor scenarios -- outputs/cases_rerun/<case>/<family>_<year>/<sim_id>/*.csv
# --------------------------------------------------------------------------- #


def _find_csv(directory: Path, name: str) -> Path:
    """Path of ``name`` in ``directory``, either plain or zstd-compressed (``.zst``)."""
    for path in (directory / name, directory / f"{name}.zst"):
        if path.exists():
            return path
    raise FileNotFoundError(f"{name}[.zst] not found in {directory}")


@contextlib.contextmanager
def _open_csv(path: Path):
    """Binary stream of a CSV; ``.zst`` files are decompressed on the fly by the zstd tool."""
    if path.suffix != ".zst":
        with open(path, "rb") as fobj:
            yield fobj
        return
    with subprocess.Popen(["zstd", "-dcq", str(path)], stdout=subprocess.PIPE) as proc:
        yield proc.stdout
        # at end of file, surface a corrupt archive instead of returning partial data
        if not proc.stdout.read(1) and proc.wait() != 0:
            raise OSError(f"zstd failed on {path}")


def _open_member(archive_path: Path, suffix: str) -> bytes:
    """Read a named CSV (e.g. ``/market_meta.csv``) straight out of a scenario
    output directory. ``archive_path`` is the plain-CSV dir; ``suffix`` keeps its
    leading-slash spelling so every caller is unchanged from the old tar layout."""
    with _open_csv(_find_csv(archive_path, suffix.lstrip("/"))) as fobj:
        return fobj.read()


def _load_actor_meta(
    case: str, family: str, year: int, archive_path: Path, cache_ns: str, markets: list[str]
) -> pd.DataFrame:
    cp = _cache_path(cache_ns, case, f"{family}_{year}")
    if cp.exists():
        return pd.read_pickle(cp)

    import io

    raw = _open_member(archive_path, "/market_meta.csv")
    df = pd.read_csv(io.BytesIO(raw), usecols=META_USECOLS)
    df = df[df["market_id"].isin(markets)].copy()
    df["time"] = pd.to_datetime(df["time"])
    df = df[df["time"] >= _warmup_safe_start(year)]
    df.to_pickle(cp)
    return df


def load_actor_price(case: str, family: str, year: int, archive_path: Path) -> pd.DataFrame:
    return _load_actor_meta(case, family, year, archive_path, "actor_meta", MARKETS)


def load_actor_capacity_price(case: str, family: str, year: int, archive_path: Path) -> pd.DataFrame:
    return _load_actor_meta(case, family, year, archive_path, "actor_capacity_meta", CAPACITY_MARKETS)


def load_actor_afrr_energy_price(case: str, family: str, year: int, archive_path: Path) -> pd.DataFrame:
    return _load_actor_meta(case, family, year, archive_path, "actor_afrr_energy_meta", AFRR_ENERGY_MARKETS)


def load_actor_orders_agg(case: str, family: str, year: int, archive_path: Path) -> pd.DataFrame:
    """Per-(hour, market, category) sum of actor bid volume vs. accepted volume.

    Streams market_orders.csv straight out of the tar (chunksize-limited) filtering
    to the handful of actor unit_id prefixes as it goes, so the multi-GB file is
    never held in memory at once.
    """
    cp = _cache_path("actor_orders_agg", case, f"{family}_{year}")
    if cp.exists():
        return pd.read_pickle(cp)

    mo = _find_csv(archive_path, "market_orders.csv")

    parts = []
    # No usecols: some storage-unit rows are written with fewer columns than
    # the header (a ragged-CSV artifact of ASSUME's output writer, not a
    # corrupted file -- verified against the raw bytes). Combining usecols
    # with on_bad_lines hits a pandas C-engine bug (IndexError inside
    # _concatenate_chunks); reading all columns and subsetting after avoids it.
    with _open_csv(mo) as fobj:
        for chunk in pd.read_csv(fobj, chunksize=1_000_000, on_bad_lines="skip", low_memory=False):
            chunk = chunk[ORDERS_USECOLS]
            chunk = chunk[chunk["market_id"].isin(MARKETS)]
            category = chunk["unit_id"].map(classify_unit)
            chunk = chunk[category.notna()].copy()
            if chunk.empty:
                continue
            chunk["category"] = category[category.notna()]
            parts.append(
                chunk.groupby(["start_time", "market_id", "category"], as_index=False)[
                    ["volume", "accepted_volume"]
                ].sum()
            )

    if parts:
        agg = pd.concat(parts, ignore_index=True)
        agg = agg.groupby(["start_time", "market_id", "category"], as_index=False)[
            ["volume", "accepted_volume"]
        ].sum()
    else:
        agg = pd.DataFrame(columns=["start_time", "market_id", "category", "volume", "accepted_volume"])

    agg["start_time"] = pd.to_datetime(agg["start_time"])
    agg = agg[agg["start_time"] >= _warmup_safe_start(year)]
    agg.to_pickle(cp)
    return agg


SYSTEM_ORDERS_USECOLS = ["market_id", "start_time", "accepted_volume"]


def load_system_energy_neg_volume(case: str, family: str, year: int, archive_path: Path) -> pd.DataFrame:
    """System-wide (every participant, not just the new actors) hourly accepted
    volume in CRM_energy_neg -- one row per hour: (start_time, system_accepted_volume).

    Separate streaming pass from load_actor_orders_agg (fewer usecols, no
    classify_unit), kept independent so it doesn't touch that function's
    already-cached results.
    """
    cp = _cache_path("system_energy_neg_volume", case, f"{family}_{year}")
    if cp.exists():
        return pd.read_pickle(cp)

    mo = _find_csv(archive_path, "market_orders.csv")

    # Supply-side (powerplants reducing output, positive) and demand-side
    # (existing demand + the new actors, negative) accepted volumes balance
    # per hour (verified: sum(positive) + sum(negative) ~= 0 to float noise),
    # since one side's accepted volume is the other's by construction. Sum
    # just the demand side (negative) so this is the true cleared volume for
    # the hour, not 2x it from counting both sides of the same trade.
    parts = []
    # See load_actor_orders_agg for why usecols is dropped in favor of
    # reading all columns and subsetting after.
    with _open_csv(mo) as fobj:
        for chunk in pd.read_csv(fobj, chunksize=1_000_000, on_bad_lines="skip", low_memory=False):
            chunk = chunk[SYSTEM_ORDERS_USECOLS]
            chunk = chunk[(chunk["market_id"] == "CRM_energy_neg") & (chunk["accepted_volume"] < 0)]
            if chunk.empty:
                continue
            chunk = chunk.copy()
            chunk["accepted_volume"] = chunk["accepted_volume"].abs()
            parts.append(chunk.groupby("start_time", as_index=False)["accepted_volume"].sum())

    if parts:
        agg = pd.concat(parts, ignore_index=True).groupby("start_time", as_index=False)["accepted_volume"].sum()
    else:
        agg = pd.DataFrame(columns=["start_time", "accepted_volume"])

    agg["start_time"] = pd.to_datetime(agg["start_time"])
    agg = agg[agg["start_time"] >= _warmup_safe_start(year)]
    agg = agg.rename(columns={"accepted_volume": "system_accepted_volume"})
    agg.to_pickle(cp)
    return agg


def build_energy_neg_share_panel(archives: pd.DataFrame) -> pd.DataFrame:
    """Per (case, family, year, hour): system-wide CRM_energy_neg accepted volume
    alongside each actor category's own accepted volume that hour.

    Only CRM_energy_neg -- the new actors never bid into CRM_energy_pos (blank
    bidding_CRM_energy_pos in demand_units.csv for all of them), so a "positive"
    counterpart would be a flat 0% share for every category, every quarter, by
    construction, and isn't included.
    """
    frames = []
    for row in archives.itertuples():
        sys_vol = load_system_energy_neg_volume(row.case, row.family, row.year, row.path)
        actor_agg = load_actor_orders_agg(row.case, row.family, row.year, row.path)
        actor_agg = actor_agg[actor_agg["market_id"] == "CRM_energy_neg"]
        piv = (
            actor_agg.pivot_table(
                index="start_time", columns="category", values="accepted_volume", aggfunc="sum", fill_value=0
            )
            .abs()
            .reindex(columns=CATEGORIES, fill_value=0.0)
        )
        merged = sys_vol.merge(piv, on="start_time", how="left")
        merged[CATEGORIES] = merged[CATEGORIES].fillna(0.0)
        merged["case"] = row.case
        merged["family"] = row.family
        merged["year"] = row.year
        merged["quarter"] = merged["start_time"].dt.quarter
        frames.append(merged)
    if not frames:
        return pd.DataFrame(
            columns=["start_time", "system_accepted_volume", *CATEGORIES, "case", "family", "year", "quarter"]
        )
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Panel assembly
# --------------------------------------------------------------------------- #


def build_capacity_panel(archives: pd.DataFrame) -> pd.DataFrame:
    """One row per (case, family, year, market, product): actor capacity price, baseline capacity price.

    New actors don't bid into CRM_capacity_pos/neg at all (blank bidding_CRM_capacity_pos/neg
    in demand_units.csv for steel/cement/AVMAR) -- this is a descriptive view of the
    background capacity market, not an actor-impact panel, but the baseline is still
    joined in so a quick with-vs-without check is possible.
    """
    frames = []
    for row in archives.itertuples():
        actor_df = load_actor_capacity_price(row.case, row.family, row.year, row.path)
        base_df = load_baseline_capacity_price(row.family, row.year)
        merged = actor_df.merge(
            base_df, on=["time", "market_id"], how="inner", suffixes=("_actor", "_baseline")
        )
        merged["case"] = row.case
        merged["family"] = row.family
        merged["year"] = row.year
        merged["is_bid"] = row.is_bid
        merged["quarter"] = merged["time"].dt.quarter
        frames.append(merged)
    if not frames:
        return pd.DataFrame(
            columns=[
                "time",
                "market_id",
                "price_actor",
                "price_baseline",
                "case",
                "family",
                "year",
                "is_bid",
                "quarter",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def build_afrr_energy_panel(archives: pd.DataFrame) -> pd.DataFrame:
    """One row per (case, family, year, market, hour): actor aFRR energy price, baseline price.

    CRM_energy_neg is the market the new actors actually bid into (down-regulation
    demand); CRM_energy_pos has no actor bids at all, so it's included only for the
    same paired-subplot layout as Section 6's capacity chart, not as an actor-impact
    market.
    """
    frames = []
    for row in archives.itertuples():
        actor_df = load_actor_afrr_energy_price(row.case, row.family, row.year, row.path)
        base_df = load_baseline_afrr_energy_price(row.family, row.year)
        merged = actor_df.merge(
            base_df, on=["time", "market_id"], how="inner", suffixes=("_actor", "_baseline")
        )
        merged["case"] = row.case
        merged["family"] = row.family
        merged["year"] = row.year
        merged["is_bid"] = row.is_bid
        merged["quarter"] = merged["time"].dt.quarter
        frames.append(merged)
    if not frames:
        return pd.DataFrame(
            columns=[
                "time",
                "market_id",
                "price_actor",
                "price_baseline",
                "case",
                "family",
                "year",
                "is_bid",
                "quarter",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def build_price_panel(archives: pd.DataFrame) -> pd.DataFrame:
    """One row per (case, family, year, market, hour): actor price, baseline price, delta."""
    frames = []
    for row in archives.itertuples():
        actor_df = load_actor_price(row.case, row.family, row.year, row.path)
        base_df = load_baseline_price(row.family, row.year)
        merged = actor_df.merge(
            base_df, on=["time", "market_id"], how="inner", suffixes=("_actor", "_baseline")
        )
        merged["case"] = row.case
        merged["family"] = row.family
        merged["year"] = row.year
        merged["is_bid"] = row.is_bid
        merged["delta"] = merged["price_actor"] - merged["price_baseline"]
        frames.append(merged)
    if not frames:
        return pd.DataFrame(
            columns=[
                "time",
                "market_id",
                "price_actor",
                "price_baseline",
                "case",
                "family",
                "year",
                "is_bid",
                "delta",
            ]
        )
    return pd.concat(frames, ignore_index=True)


def build_orders_panel(archives: pd.DataFrame) -> pd.DataFrame:
    """One row per (case, family, year, market, hour, category): actor bid vs. cleared volume."""
    frames = []
    for row in archives.itertuples():
        agg = load_actor_orders_agg(row.case, row.family, row.year, row.path)
        if agg.empty:
            continue
        agg = agg.copy()
        agg["case"] = row.case
        agg["family"] = row.family
        agg["year"] = row.year
        agg["is_bid"] = row.is_bid
        frames.append(agg)
    if not frames:
        return pd.DataFrame(
            columns=[
                "start_time",
                "market_id",
                "category",
                "volume",
                "accepted_volume",
                "case",
                "family",
                "year",
                "is_bid",
            ]
        )
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Redispatch volume/cost and renewable curtailment
# --------------------------------------------------------------------------- #

VRE_TECHNOLOGY_LABEL = {
    "solar": "Solar PV",
    "onshore wind": "Wind Onshore",
    "offshore wind AC": "Wind Offshore",
    "offshore wind DC": "Wind Offshore",
}
CURTAILMENT_SOURCES = ["Wind Offshore", "Wind Onshore", "Solar PV"]

REDISPATCH_COLUMNS = ["market_id", "start_time", "unit_id", "accepted_volume", "accepted_price"]


def _input_dir(case: str, family: str, year: int) -> Path:
    """Scenario input folder. Actor cases live under cases_final/<case>/<fam>_<yr>;
    the baseline (case == BASELINE_CASE) has no cases_final folder -- its grid and
    fleet are the shared base inputs (the actor folders symlink to exactly these),
    so fall back to inputs/base/<fam>_<yr> when the case folder is absent."""
    d = CASE_INPUTS_DIR / case / f"{family}_{year}"
    if not d.is_dir():
        d = INPUTS_DIR / "base" / f"{family}_{year}"
    return d


def _load_vre_technology_map(case: str, family: str, year: int) -> dict[str, str]:
    """unit name -> {Wind Offshore, Wind Onshore, Solar PV} from that scenario's own
    powerplant_units.csv (technology mix is scenario-specific, not shared across
    cases/years, so this isn't cached at module scope)."""
    path = _input_dir(case, family, year) / "powerplant_units.csv"
    df = pd.read_csv(path, usecols=["name", "technology"])
    df = df[df["technology"].isin(VRE_TECHNOLOGY_LABEL)]
    return dict(zip(df["name"], df["technology"].map(VRE_TECHNOLOGY_LABEL)))


def load_redispatch_summary(case: str, family: str, year: int, archive_path: Path) -> pd.DataFrame:
    """One-row-per-scenario summary: system redispatch volume/cost + VRE curtailment by source.

    Redispatch up- and down-instructions balance system-wide per hour (verified:
    sum(positive) + sum(negative) ~= 0 to float noise, same as CRM_energy_neg's
    buyer/seller balance) -- "redispatch volume" and its cost-weighted average price
    are computed from the positive (upward) side only, so up and down aren't both
    counted for the same underlying congestion-relief action. Curtailment is a
    different thing: the downward (negative) redispatch specifically applied to
    wind/solar units, i.e. renewable output cut for grid congestion, which is
    naturally one-sided and needs no such adjustment.
    """
    cp = _cache_path("redispatch_summary", case, f"{family}_{year}")
    if cp.exists():
        return pd.read_pickle(cp)

    vre_map = _load_vre_technology_map(case, family, year)

    mo = _find_csv(archive_path, "market_orders.csv")

    pos_volume = 0.0
    pos_cost_x_volume = 0.0
    curtailment_mwh = dict.fromkeys(CURTAILMENT_SOURCES, 0.0)

    # See load_actor_orders_agg for why usecols is dropped in favor of
    # reading all columns and subsetting after (ragged-row pandas bug).
    with _open_csv(mo) as fobj:
        for chunk in pd.read_csv(fobj, chunksize=1_000_000, on_bad_lines="skip", low_memory=False):
            chunk = chunk[REDISPATCH_COLUMNS]
            chunk = chunk[chunk["market_id"] == "redispatch"]
            if chunk.empty:
                continue

            pos = chunk[chunk["accepted_volume"] > 0]
            pos_volume += pos["accepted_volume"].sum()
            pos_cost_x_volume += (pos["accepted_price"] * pos["accepted_volume"]).sum()

            neg = chunk[chunk["accepted_volume"] < 0].copy()
            if not neg.empty:
                neg["technology"] = neg["unit_id"].map(vre_map)
                neg = neg[neg["technology"].notna()]
                if not neg.empty:
                    by_tech = neg.groupby("technology")["accepted_volume"].sum().abs()
                    for tech, val in by_tech.items():
                        curtailment_mwh[tech] += val

    row = {
        "case": case,
        "family": family,
        "year": year,
        "redispatch_volume_twh": pos_volume / 1e6,
        "avg_redispatch_cost": (pos_cost_x_volume / pos_volume) if pos_volume else float("nan"),
    }
    for tech in CURTAILMENT_SOURCES:
        row[f"{tech}_curtailment_twh"] = curtailment_mwh[tech] / 1e6

    summary = pd.DataFrame([row])
    summary.to_pickle(cp)
    return summary


def build_redispatch_panel(archives: pd.DataFrame) -> pd.DataFrame:
    """One row per (case, family, year): redispatch volume/cost + VRE curtailment by source."""
    frames = [
        load_redispatch_summary(row.case, row.family, row.year, row.path) for row in archives.itertuples()
    ]
    if not frames:
        cols = ["case", "family", "year", "redispatch_volume_twh", "avg_redispatch_cost"] + [
            f"{t}_curtailment_twh" for t in CURTAILMENT_SOURCES
        ]
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Grid maps: line loading before/after redispatch, nodal redispatch
# --------------------------------------------------------------------------- #

import numpy as np  # noqa: E402


def load_line_flows(case: str, family: str, year: int, archive_path: Path) -> pd.DataFrame:
    """Signed pre-redispatch line flow (MW, bus0 -> bus1), hours x lines.

    grid_line_loading.csv is written from the linear power flow of the market dispatch
    *before* the redispatch optimisation resolves congestion, so these are the
    pre-redispatch flows; loading = |flow| / s_nom.
    """
    cp = _cache_path("line_flows", case, f"{family}_{year}")
    if cp.exists():
        return pd.read_pickle(cp)
    with _open_csv(_find_csv(archive_path, "grid_line_loading.csv")) as fobj:
        df = pd.read_csv(fobj, usecols=["datetime", "line", "flow_mw"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    flows = df.pivot_table(index="datetime", columns="line", values="flow_mw", aggfunc="first")
    flows = flows[flows.index >= _warmup_safe_start(year)]
    flows.to_pickle(cp)
    return flows


def load_redispatch_nodal(case: str, family: str, year: int, archive_path: Path) -> pd.DataFrame:
    """Per (hour, node): net / upward / downward accepted redispatch volume in MW.

    Up- and down-instructions are signed as changes in nodal injection (positive =
    more injection), and balance system-wide per hour, so the net is what moves flows.
    """
    cp = _cache_path("redispatch_nodal", case, f"{family}_{year}")
    if cp.exists():
        return pd.read_pickle(cp)
    mo = _find_csv(archive_path, "market_orders.csv")
    parts = []
    with _open_csv(mo) as fobj:
        for chunk in pd.read_csv(fobj, chunksize=1_000_000, on_bad_lines="skip", low_memory=False):
            chunk = chunk[["market_id", "start_time", "node", "accepted_volume"]]
            chunk = chunk[(chunk["market_id"] == "redispatch") & (chunk["accepted_volume"] != 0)].copy()
            if chunk.empty:
                continue
            chunk["up"] = chunk["accepted_volume"].clip(lower=0)
            chunk["down"] = chunk["accepted_volume"].clip(upper=0)
            parts.append(chunk.groupby(["start_time", "node"], as_index=False)[["accepted_volume", "up", "down"]].sum())
    if parts:
        agg = pd.concat(parts).groupby(["start_time", "node"], as_index=False).sum()
    else:
        agg = pd.DataFrame(columns=["start_time", "node", "accepted_volume", "up", "down"])
    agg = agg.rename(columns={"accepted_volume": "net"})
    agg["start_time"] = pd.to_datetime(agg["start_time"])
    agg.to_pickle(cp)
    return agg


def load_grid(case: str, family: str, year: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Buses and AC lines of a scenario. Returns only the AC lines (the PTDF network);
    the controllable HVDC links are loaded separately via ``load_links`` -- see
    ``build_ptdf`` for why they are not part of this matrix."""
    d = _input_dir(case, family, year)
    return pd.read_csv(d / "buses.csv"), pd.read_csv(d / "lines.csv", index_col=0)


def load_links(case: str, family: str, year: int) -> pd.DataFrame:
    """The scenario's controllable HVDC links (links.csv), or empty if the file is
    absent. Links are DC and dispatchable, so they do not enter the AC susceptance
    matrix built by ``build_ptdf``; they act as injections at their endpoint buses.
    Their redispatch setpoints are not exported by the model, so ``grid_snapshot``
    reconstructs post-redispatch AC flows from the generation/demand nodal redispatch
    only (see its docstring)."""
    f = _input_dir(case, family, year) / "links.csv"
    if not f.exists():
        return pd.DataFrame(columns=["name", "bus0", "bus1", "p_nom", "carrier"])
    return pd.read_csv(f)


def build_ptdf(buses: pd.DataFrame, lines: pd.DataFrame) -> np.ndarray:
    """DC power-transfer-distribution matrix (AC lines x buses), flow sign = bus0 -> bus1.

    Built from the AC network only: every AC corridor is 380 kV with susceptance 1/x.
    The controllable HVDC links (``load_links``) are dispatchable rather than passive,
    so they do not enter this matrix -- they instead appear as injections at their
    endpoint buses. AC line-flow changes from any balanced injection change are PTDF @ d_inj.
    """
    idx = {b: i for i, b in enumerate(buses["name"])}
    K = np.zeros((len(lines), len(buses)))
    for li, (bus0, bus1) in enumerate(zip(lines["bus0"], lines["bus1"])):
        K[li, idx[bus0]] = 1.0
        K[li, idx[bus1]] = -1.0
    b = 1.0 / lines["x"].to_numpy()
    B = K.T @ (b[:, None] * K)
    return (b[:, None] * K) @ np.linalg.pinv(B)


def solve_link_relief(base_flow: np.ndarray, S: np.ndarray, cap: np.ndarray, pnom: np.ndarray):
    """Controllable-DC-link setpoints that minimise the maximum AC line loading.

    The model clears congestion with generation/demand redispatch AND the controllable
    HVDC links, but only the nodal (gen/demand) part is exported. The links start at zero
    in the pre-redispatch linear power flow (they are dispatched only inside the redispatch
    ``optimize``), so the exported pre-flows -- and hence ``base_flow`` = pre + PTDF @ net
    -- carry no link contribution. Each AC line flow is then ``base_flow + S @ f`` where
    ``f`` are the link flows (MW, bus0->bus1) and ``S = PTDF @ link_incidence``. We recover
    a physically valid post-redispatch state by solving the small LP

        min t   s.t.   -t*cap <= base_flow + S f <= t*cap,   -pnom <= f <= pnom

    i.e. the link setting that pushes the worst line as low as possible. Because the model
    found a feasible redispatch (hard line limits, solver converged) a solution with t<=1
    exists, so this reconstructs a post state in which congestion is cleared. Returns
    ``(f_star, post_loading)`` (per-unit |line flow| / cap); falls back to the no-link case
    if there are no links or SciPy/the solver is unavailable.
    """
    n = S.shape[1]
    if n == 0:
        return np.zeros(0), np.abs(base_flow) / cap
    try:
        from scipy.optimize import linprog
    except Exception:
        return np.zeros(n), np.abs(base_flow) / cap
    c = np.zeros(n + 1); c[-1] = 1.0
    A = np.vstack([np.hstack([S, -cap[:, None]]), np.hstack([-S, -cap[:, None]])])
    b = np.concatenate([-base_flow, base_flow])
    bounds = [(-pnom[k], pnom[k]) for k in range(n)] + [(0, None)]
    res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not res.success:
        return np.zeros(n), np.abs(base_flow) / cap
    f = res.x[:n]
    return f, np.abs(base_flow + S @ f) / cap


def grid_snapshot(case: str, family: str, year: int, archive_path: Path, ts) -> dict:
    """Line loading before/after redispatch and nodal redispatch for one hour.

    ``pre`` is the exported pre-redispatch loading. ``post`` is the true post-redispatch
    loading: generation/demand redispatch (PTDF @ net) PLUS the controllable HVDC links,
    whose setpoints are recovered by ``solve_link_relief`` (the model does not export them).
    ``post_nodal_only`` is the reconstruction from generation/demand redispatch alone, which
    on this HVDC grid generally does NOT clear every line -- the gap between it and ``post``
    is the relief the DC links carry. ``link_flows`` are the recovered link setpoints (MW,
    bus0->bus1); ``links`` carries the DC corridors so the map can draw them.
    """
    flows = load_line_flows(case, family, year, archive_path)
    rd = load_redispatch_nodal(case, family, year, archive_path)
    buses, lines = load_grid(case, family, year)
    links = load_links(case, family, year)
    lines = lines.loc[flows.columns]
    cap = lines["s_nom"].to_numpy()
    ts = pd.Timestamp(ts)
    net = rd[rd["start_time"] == ts].set_index("node")["net"].reindex(buses["name"]).fillna(0.0)
    full_lines = load_grid(case, family, year)[1]
    P = build_ptdf(buses, full_lines)
    row_idx = full_lines.index.get_indexer(flows.columns)
    pre_flow = flows.loc[ts].to_numpy()
    base_flow = pre_flow + (P @ net.to_numpy())[row_idx]           # gen/demand redispatch only (signed)
    # DC-link incidence (buses x links), then line-flow sensitivity S = (PTDF @ incidence)
    bus_idx = {name: i for i, name in enumerate(buses["name"])}
    M = np.zeros((len(buses), len(links)))
    for k, lk in enumerate(links.itertuples(index=False)):
        M[bus_idx[lk.bus0], k] -= 1.0
        M[bus_idx[lk.bus1], k] += 1.0
    S = (P @ M)[row_idx]
    link_flows, post_loading = solve_link_relief(base_flow, S, cap, links["p_nom"].to_numpy())
    d = _input_dir(case, family, year) / "demand_units.csv"
    du = pd.read_csv(d, usecols=["technology", "node"])
    plants = {
        "cement": du[du["technology"] == "cement plant da"]["node"].value_counts().to_dict(),
        "steel": du[du["technology"] == "steel plant da"]["node"].value_counts().to_dict(),
    }
    return {
        "buses": buses, "lines": lines, "links": links,
        "pre": np.abs(pre_flow) / cap,
        "post": post_loading,
        "post_nodal_only": np.abs(base_flow) / cap,
        "link_flows": pd.Series(link_flows, index=links["name"]) if len(links) else pd.Series(dtype=float),
        "net": net, "plants": plants, "ts": ts,
    }
