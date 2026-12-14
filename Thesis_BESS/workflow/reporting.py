"""
Reporting: figures and tables for the thesis.

Framework
    * Plots   functions registered with @plot("name"). Each receives the
              ReportContext and saves its figures with ctx.save(...).
    * Tables  functions registered with @report_table("name"). Each returns a
              DataFrame, written to <REPORT_DIR>/tables/<name>.csv.
    Plots and tables can be disabled in config.REPORT_DISABLED_PLOTS /
    config.REPORT_DISABLED_TABLES.

Add a plot: write one function with @plot("my_plot") and use the helpers of
ReportContext (storage_scenarios, benchmark, simulator, save). Nothing else
has to be changed.

Input: standardised tables from results.py and the analysis tables from
analysis.py. Series are taken from the storage zone of each case, using the
same definitions as analysis.py.

Thesis figures (Section 4.2/4.3)
    bench_price_effect       Fig. 1  benchmark MCP and price effect in Z1
    bench_absorption         Fig. 2  absorption of the BESS net demand
    bench_spillover_blocks   Fig. 3  spillover to Z2/Z3 and block changes
    soc_schedules            Fig. 4  SOC trajectories, benchmark vs. methods
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as cfg
from .analysis import build_benchmark_series, build_simulator_series, build_pairs
from .results import read_standardised

logger = logging.getLogger(__name__)

NO = cfg.NO_STORAGE

PLOTS: dict[str, Callable] = {}
REPORT_TABLES: dict[str, Callable] = {}

# Cases that represent the two delivery days in the capacity figures.
DAY_CASES = {"Baseline day": "fbmc", "Dunkelflaute day": "dunkelflaute"}
CAPACITY_COUNTS = (0, 1, 2, 3, 4)
SCHEDULE_COUNTS = (1, 4)
SOC_MODE = "own_dispatch"

METHOD_COLORS = {
    cfg.SIMULATOR_METHODS["base"]["label"]: "tab:blue",
    cfg.SIMULATOR_METHODS["cb"]["label"]: "tab:green",
    cfg.SIMULATOR_METHODS["mc"]["label"]: "tab:orange",
    cfg.SIMULATOR_METHODS["mc_cb"]["label"]: "tab:red",
}
CHANNELS = (
    ("share_simple", "Simple orders", "tab:blue"),
    ("share_blocks", "Block orders", "tab:green"),
    ("share_exchange", "Net imports", "tab:orange"),
)


def plot(name: str):
    def decorator(function: Callable) -> Callable:
        if name in PLOTS:
            raise ValueError(f"Plot '{name}' already registered.")
        PLOTS[name] = function
        return function
    return decorator


def report_table(name: str):
    def decorator(function: Callable) -> Callable:
        if name in REPORT_TABLES:
            raise ValueError(f"Report table '{name}' already registered.")
        REPORT_TABLES[name] = function
        return function
    return decorator


# =============================================================================
# Context
# =============================================================================
@dataclass
class ReportContext:
    results: dict
    analysis: dict                 # analysis tables (may be empty)
    cases: pd.DataFrame
    bench: pd.DataFrame            # benchmark storage-zone series (price, q_mw)
    sim: pd.DataFrame              # simulator storage-zone series (price, q_mw)
    pairs: pd.DataFrame            # paired benchmark/simulator rows per MTU
    out_dir: Path
    written: list[Path] = field(default_factory=list)

    # ---- data access -------------------------------------------------------
    def storage_scenarios(self) -> Iterator[tuple[object, str]]:
        """Yield (case row, scenario) for every benchmark scenario with storage."""
        for case in self.cases.itertuples(index=False):
            b = self.bench[self.bench["case"] == case.case]
            scenarios = sorted(set(b.loc[b["scenario"] != NO, "scenario"]),
                               key=lambda s: int(s.rsplit("_", 1)[1]))
            for scenario in scenarios:
                yield case, scenario

    def benchmark(self, case, scenario: str) -> pd.DataFrame:
        b = self.bench[(self.bench["case"] == case.case) & (self.bench["scenario"] == scenario)]
        return b.sort_values("time")

    def simulator(
            self,
            case,
            scenario: str,
            mode: str | None = None,
            method: str | None = None,
            ) -> tuple[str | None, pd.DataFrame]:
        """Preferred simulator series, optionally constrained to one method."""
        if self.sim.empty:
            return None, pd.DataFrame()

        selected_mode = cfg.REPORT_SIM_MODE if mode is None else mode
        s = self.sim[
            (self.sim["case"] == case.case)
            & (self.sim["scenario"] == scenario)
            & (self.sim["mode"] == selected_mode)
        ]

        if method is not None:
            part = s[s["method"] == method]
            return (
                (method, part.sort_values("time"))
                if not part.empty
                else (None, pd.DataFrame())
            )

        available = set(s["method"])
        for preferred in cfg.REPORT_SIM_METHOD_PREFERENCE:
            if preferred in available:
                return (
                    preferred,
                    s[s["method"] == preferred].sort_values("time"),
                )
        return None, pd.DataFrame()

    def table(self, name: str) -> pd.DataFrame:
        frame = self.analysis.get(name)
        return frame if frame is not None else pd.DataFrame()

    def case_row(self, name: str):
        rows = self.cases[self.cases["case"] == name]
        return next(rows.itertuples(index=False), None)

    # ---- output ------------------------------------------------------------
    def save(self, figure, subdir: str, filename: str) -> Path:
        import matplotlib.pyplot as plt

        folder = self.out_dir / subdir
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / _safe(filename)
        figure.savefig(path, dpi=cfg.REPORT_DPI)
        plt.close(figure)
        self.written.append(path)
        return path


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def build_context(results: dict, analysis_tables: dict | None = None) -> ReportContext:
    if results["prices"].empty:
        raise ValueError("No benchmark prices available. Run the 'results' stage first.")
    cases = results["cases"].copy()
    bench = build_benchmark_series(results, cases)
    sim = build_simulator_series(results, cases)    
    return ReportContext(
        results=results,
        analysis=analysis_tables or {},
        cases=cases,
        bench=bench,
        sim=sim,
        pairs=build_pairs(bench, sim),
        out_dir=Path(cfg.REPORT_DIR)
    )

# =============================================================================
# Plot helpers
# =============================================================================
def _step_xy(frame: pd.DataFrame, column: str):
    """Step data with the last MTU extended to its end (value valid for 15 min)."""
    times = frame["time"].tolist()
    values = frame[column].tolist()
    times.append(times[-1] + pd.Timedelta(hours=cfg.MTU_HOURS))
    values.append(values[-1])
    return times, values


def _format_time_axis(axis, frame: pd.DataFrame) -> None:
    import matplotlib.dates as mdates

    axis.set_xlim(frame["time"].min(), frame["time"].max() + pd.Timedelta(hours=cfg.MTU_HOURS))
    axis.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axis.grid(alpha=0.3)


def _note(axis, text: str) -> None:
    axis.text(0.01, 0.96, text, transform=axis.transAxes, va="top",
              bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.8})


def _capacity_colors(counts) -> dict[int, tuple]:
    """Colour gradient over the storage capacity (no storage = black)."""
    import matplotlib.pyplot as plt

    stored = [n for n in counts if n > 0]
    ramp = plt.cm.viridis(np.linspace(0.1, 0.9, max(len(stored), 1)))
    colors = {n: tuple(ramp[i]) for i, n in enumerate(stored)}
    colors[0] = (0.0, 0.0, 0.0, 1.0)
    return colors


def _capacity_label(count: int) -> str:
    return "no storage" if count == 0 else f"{count * cfg.ORDER_POWER_MW:.0f} MW ({count} orders)"


def _days(ctx: ReportContext) -> list[tuple[str, object]]:
    """(label, case row) of the configured delivery-day cases that exist."""
    found = []
    for label, name in DAY_CASES.items():
        row = ctx.case_row(name)
        if row is None or ctx.bench[ctx.bench["case"] == name].empty:
            logger.info("Case '%s' not available; omitted from capacity figures.", name)
            continue
        found.append((label, row))
    return found


def _stacked_shares(axis, data: pd.DataFrame, labels: list[str]) -> None:
    """Stacked bars of the channel shares; positive and negative parts stack separately."""
    x = np.arange(len(data))
    top, bottom = np.zeros(len(data)), np.zeros(len(data))
    for column, label, color in CHANNELS:
        values = data[column].fillna(0.0).to_numpy()
        pos, neg = np.clip(values, 0, None), np.clip(values, None, 0)
        axis.bar(x, pos, bottom=top, color=color, label=label)
        axis.bar(x, neg, bottom=bottom, color=color)
        top, bottom = top + pos, bottom + neg
    axis.axhline(0.0, color="black", linewidth=0.6)
    axis.axhline(1.0, color="grey", linestyle=":", linewidth=1)
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=0)
    axis.set_ylabel("Share of absolute net dispatch [-]")
    axis.grid(alpha=0.3, axis="y")
    for i, empty in enumerate(data[[c for c, _, _ in CHANNELS]].isna().all(axis=1)):
        if empty:
            axis.text(i, 0.02, "n/a", ha="center", va="bottom", fontsize=8)


def _grouped_bars(axis, categories: list[str], series: dict[str, list[float]], colors: dict) -> None:
    width = 0.8 / max(len(series), 1)
    x = np.arange(len(categories))
    for i, (label, values) in enumerate(series.items()):
        axis.bar(x + (i - (len(series) - 1) / 2) * width, values, width=width,
                 color=colors.get(label), label=label)
    axis.set_xticks(x)
    axis.set_xticklabels(categories)
    axis.grid(alpha=0.3, axis="y")


# =============================================================================
# Plots: benchmark mechanism and schedules
# =============================================================================
@plot("mcp_prices")
def plot_mcp_prices(ctx: ReportContext) -> None:
    """MCP of the storage zone: benchmark without/with storage and simulator."""
    import matplotlib.pyplot as plt

    for case, scenario in ctx.storage_scenarios():
        method, sim = ctx.simulator(case, scenario)
        if sim.empty and cfg.REPORT_REQUIRE_SIMULATOR:
            continue

        b0 = ctx.bench[(ctx.bench["case"] == case.case) & (ctx.bench["scenario"] == NO)].sort_values("time")
        b1 = ctx.benchmark(case, scenario)
        if b0.empty or b1.empty:
            continue

        figure, axis = plt.subplots(figsize=(11, 4.8))

        axis.step(*_step_xy(b0, "price"), where="post", color="black", linestyle="--",
                  linewidth=1.5, label="Benchmark: no storage")
        axis.step(*_step_xy(b1, "price"), where="post", color="tab:blue",
                  linewidth=1.8, label="Benchmark: storage")

        if not sim.empty:
            axis.step(*_step_xy(sim, "price"), where="post", color="tab:red",
                      linewidth=1.4, label=f"Simulator: {method}, storage")
        else:
            _note(axis, "Simulator result unavailable")

        if cfg.REPORT_SHOW_FIXED_DISPATCH:
            _, fixed = ctx.simulator(case, scenario, mode="fixed_dispatch", method=method)
            if not fixed.empty:
                axis.step(*_step_xy(fixed, "price"), where="post", color="tab:orange",
                          linestyle=":", linewidth=1.5, label="Simulator (fixed dispatch)")

        axis.set_title(f"MCP in {case.curve_zone}: {case.case}, {scenario}")
        axis.set_xlabel("Time of day")
        axis.set_ylabel("Price [EUR/MWh]")
        axis.legend()
        _format_time_axis(axis, b1)
        figure.tight_layout()

        ctx.save(figure, "mcp_prices", f"mcp_{case.case}_{scenario}.png")


@plot("bess_dispatch")
def plot_bess_dispatch(ctx: ReportContext) -> None:
    """Net BESS dispatch (discharge positive, charge negative): benchmark and simulator."""
    import matplotlib.pyplot as plt

    width = cfg.MTU_HOURS / 24.0      # matplotlib date units (days)

    for case, scenario in ctx.storage_scenarios():
        method, sim = ctx.simulator(case, scenario)
        if sim.empty and cfg.REPORT_REQUIRE_SIMULATOR:
            continue

        bench = ctx.benchmark(case, scenario)
        if bench.empty:
            continue

        power = int(bench["storage_order_count"].iloc[0]) * cfg.ORDER_POWER_MW
        panels = [("Benchmark", bench),
                  (f"Simulator: {method}" if method else "Simulator", sim)]

        figure, axes = plt.subplots(2, 1, sharex=True, sharey=True, figsize=(11, 6.5))
        for axis, (label, frame) in zip(axes, panels):
            if frame.empty or frame["q_mw"].isna().all():
                _note(axis, "Dispatch unavailable")
            else:
                q = frame["q_mw"].fillna(0.0)
                discharge, charge = q.clip(lower=0.0), q.clip(upper=0.0)
                axis.bar(frame["time"], discharge, width=width, align="edge",
                         color="tab:green", label="Discharge")
                axis.bar(frame["time"], charge, width=width, align="edge",
                         color="tab:red", label="Charge")
                axis.legend(loc="upper right", fontsize=8)

            axis.axhline(power, color="grey", linestyle=":", linewidth=1)
            axis.axhline(-power, color="grey", linestyle=":", linewidth=1)
            axis.axhline(0.0, color="black", linewidth=0.6)
            axis.set_title(label, loc="left", fontsize=9)
            axis.set_ylabel("Net dispatch [MW]")
            _format_time_axis(axis, bench)

        axes[-1].set_xlabel("Time of day")
        figure.suptitle(f"BESS dispatch: {case.case}, {scenario} ({power:.0f} MW)")
        figure.tight_layout()

        ctx.save(figure, "bess_dispatch", f"dispatch_{case.case}_{scenario}.png")


@plot("bench_price_effect")
def plot_bench_price_effect(ctx: ReportContext) -> None:
    """Fig. 1: benchmark MCP (top) and price effect (bottom) in the storage zone, n = 0-4."""
    import matplotlib.pyplot as plt

    days = _days(ctx)
    if not days:
        return

    colors = _capacity_colors(CAPACITY_COUNTS)
    figure, axes = plt.subplots(2, len(days), sharex="col", squeeze=False,
                                figsize=(6.5 * len(days), 7.5))

    for column, (label, case) in enumerate(days):
        b = ctx.bench[ctx.bench["case"] == case.case]
        base = b[b["scenario"] == NO].sort_values("time")
        if base.empty:
            continue
        top, bottom = axes[0][column], axes[1][column]

        for count in CAPACITY_COUNTS:
            part = b[b["storage_order_count"] == count].sort_values("time")
            if part.empty:
                continue
            top.step(*_step_xy(part, "price"), where="post", color=colors[count],
                     linestyle="--" if count == 0 else "-", linewidth=1.5,
                     label=_capacity_label(count))
            if count == 0:
                continue
            effect = part.merge(base[["time", "price"]], on="time", suffixes=("", "_0"))
            effect["dp"] = effect["price"] - effect["price_0"]
            bottom.step(*_step_xy(effect, "dp"), where="post", color=colors[count], linewidth=1.5)

        top.set_title(f"{label} ({case.case})", fontsize=10)
        top.set_ylabel("MCP [EUR/MWh]")
        bottom.axhline(0.0, color="black", linewidth=0.6)
        bottom.set_ylabel("Benchmark price effect [EUR/MWh]")
        bottom.set_xlabel("Time of day")
        _format_time_axis(top, base)
        _format_time_axis(bottom, base)
        if column == 0:
            top.legend(fontsize=8)

    figure.suptitle(f"Benchmark price and BESS price effect in {days[0][1].curve_zone}")
    figure.tight_layout()
    ctx.save(figure, "benchmark", "bench_price_effect.png")


@plot("bench_absorption")
def plot_bench_absorption(ctx: ReportContext) -> None:
    """Fig. 2: channels absorbing the BESS net demand, per capacity and per case at n = 1."""
    import matplotlib.pyplot as plt

    table = ctx.table("bench_absorption")
    if table.empty:
        logger.info("Plot 'bench_absorption' skipped: analysis table missing.")
        return

    # (a) over capacity, one panel per delivery day
    days = [(label, case) for label, case in _days(ctx) if (table["case"] == case.case).any()]
    if days:
        figure, axes = plt.subplots(1, len(days), sharey=True, squeeze=False,
                                    figsize=(5.5 * len(days), 4.5))
        for axis, (label, case) in zip(axes[0], days):
            part = table[table["case"] == case.case].sort_values("storage_order_count")
            _stacked_shares(axis, part, [f"{n * cfg.ORDER_POWER_MW:.0f} MW"
                                         for n in part["storage_order_count"]])
            axis.set_title(label, fontsize=10)
            axis.set_xlabel("Installed BESS power")
        axes[0][0].legend(fontsize=8, loc="best")
        figure.suptitle("Absorption of the BESS net demand (benchmark, storage zone)")
        figure.tight_layout()
        ctx.save(figure, "benchmark", "bench_absorption_capacity.png")

    # (b) per case at one order
    single = table[table["storage_order_count"] == 1]
    if not single.empty:
        order = [c.case for c in ctx.cases.itertuples(index=False) if c.case in set(single["case"])]
        single = single.set_index("case").loc[order].reset_index()
        figure, axis = plt.subplots(figsize=(max(6.0, 1.1 * len(single)), 4.5))
        _stacked_shares(axis, single, list(single["case"]))
        axis.tick_params(axis="x", rotation=45)
        axis.legend(fontsize=8)
        axis.set_title("Absorption of the BESS net demand, one storage order")
        figure.tight_layout()
        ctx.save(figure, "benchmark", "bench_absorption_cases.png")


@plot("bench_spillover_blocks")
def plot_bench_spillover_blocks(ctx: ReportContext) -> None:
    """Fig. 3: spillover to the other zones and block changes per zone."""
    import matplotlib.pyplot as plt

    # ---- spillover ---------------------------------------------------------
    spill = ctx.table("bench_spillover")
    if not spill.empty:
        other = spill[spill["zone"] != spill["storage_zone"]]
        zone_colors = {z: c for z, c in zip(sorted(other["zone"].unique()),
                                            ("tab:purple", "tab:brown", "tab:cyan", "tab:olive"))}
        figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        # (a) over capacity, FBMC cases of the two days
        for label, case in _days(ctx):
            part = other[other["case"] == case.case]
            for zone, g in part.groupby("zone"):
                g = g.sort_values("storage_order_count")
                axes[0].plot(g["storage_order_count"] * cfg.ORDER_POWER_MW,
                             g["relative_to_storage_zone"], marker="o",
                             color=zone_colors[zone],
                             linestyle="-" if case.case == "fbmc" else "--",
                             label=f"{zone}, {label}")
        axes[0].set_xlabel("Installed BESS power [MW]")
        axes[0].set_ylabel("Mean |price effect| relative to storage zone [-]")
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=8)

        # (b) per case at one order
        single = other[other["storage_order_count"] == 1]
        if not single.empty:
            cases = [c.case for c in ctx.cases.itertuples(index=False) if c.case in set(single["case"])]
            series = {z: [single[(single["case"] == c) & (single["zone"] == z)]
                          ["relative_to_storage_zone"].mean() for c in cases]
                      for z in sorted(single["zone"].unique())}
            _grouped_bars(axes[1], cases, series, zone_colors)
            axes[1].tick_params(axis="x", rotation=45)
            axes[1].set_ylabel("Mean |price effect| relative to storage zone [-]")
            axes[1].legend(fontsize=8)
        figure.suptitle("Benchmark price spillover to non-storage zones")
        figure.tight_layout()
        ctx.save(figure, "benchmark", "bench_spillover.png")
    else:
        logger.info("Spillover panel skipped: analysis table missing.")

    # ---- block changes per zone -------------------------------------------
    acceptance = ctx.results.get("block_acceptance", pd.DataFrame())
    volumes = ctx.results.get("block_volumes", pd.DataFrame())
    days = [(label, case) for label, case in _days(ctx)]
    if acceptance.empty or not days:
        return

    counts = [n for n in CAPACITY_COUNTS if n > 0]
    colors = {_capacity_label(n): c for n, c in _capacity_colors(counts).items()}
    figure, axes = plt.subplots(len(days), 3, squeeze=False, figsize=(15, 3.8 * len(days)))

    for row, (label, case) in enumerate(days):
        a = acceptance[acceptance["case"] == case.case]
        base = a[a["scenario"] == NO][["bid_id", "active"]].rename(columns={"active": "a0"})
        cur = a[a["scenario"] != NO].merge(base, on="bid_id", how="left")
        cur["a0"] = cur["a0"].fillna(False).astype(bool)
        cur["active"] = cur["active"].astype(bool)
        zones = sorted(a["zone"].unique())

        for column, (title, test) in enumerate((
                ("Activated block bids", lambda d: (~d["a0"]) & d["active"]),
                ("Deactivated block bids", lambda d: d["a0"] & (~d["active"])))):
            series = {}
            for n in counts:
                d = cur[cur["storage_order_count"] == n]
                if d.empty:
                    continue
                flags = test(d)
                series[_capacity_label(n)] = [int(flags[d["zone"] == z].sum()) for z in zones]
            if series:
                _grouped_bars(axes[row][column], zones, series, colors)
            axes[row][column].set_title(f"{label}: {title}", fontsize=9)
            axes[row][column].set_ylabel("Number of bids")
        axes[row][0].legend(fontsize=7)

        axis = axes[row][2]
        if not volumes.empty:
            v = volumes[volumes["case"] == case.case]
            energy = (v.groupby(["scenario", "storage_order_count", "zone"])["block_mw"]
                       .sum().mul(cfg.MTU_HOURS).rename("mwh").reset_index())
            zero = energy[energy["scenario"] == NO].set_index("zone")["mwh"]
            series = {}
            for n in counts:
                d = energy[energy["storage_order_count"] == n].set_index("zone")["mwh"]
                if d.empty or zero.empty:
                    continue
                series[_capacity_label(n)] = [float(d.get(z, np.nan) - zero.get(z, np.nan))
                                              for z in zones]
            if series:
                _grouped_bars(axis, zones, series, colors)
                axis.axhline(0.0, color="black", linewidth=0.6)
        axis.set_title(f"{label}: net change of accepted block energy", fontsize=9)
        axis.set_ylabel("Energy [MWh]")

    figure.suptitle("Benchmark block-order changes per zone")
    figure.tight_layout()
    ctx.save(figure, "benchmark", "bench_block_changes.png")


@plot("soc_schedules")
def plot_soc_schedules(ctx: ReportContext) -> None:
    """Fig. 4: SOC trajectories, benchmark vs. simulator methods (own dispatch)."""
    import matplotlib.pyplot as plt

    bench = ctx.results.get("storage_dispatch", pd.DataFrame())
    sim = ctx.results.get("sim_dispatch", pd.DataFrame())
    days = _days(ctx)
    if bench.empty or not days:
        return

    figure, axes = plt.subplots(len(SCHEDULE_COUNTS), len(days), sharex="col", squeeze=False,
                                figsize=(6.5 * len(days), 3.8 * len(SCHEDULE_COUNTS)))

    for column, (label, case) in enumerate(days):
        for row, count in enumerate(SCHEDULE_COUNTS):
            axis = axes[row][column]
            scenario = cfg.scenario_label(count)
            b = bench[(bench["case"] == case.case) & (bench["scenario"] == scenario)].sort_values("time")
            if b.empty:
                _note(axis, "Benchmark unavailable")
                continue

            axis.step(*_step_xy(b, "soc_mwh"), where="post", color="black",
                      linewidth=2.0, label="Benchmark")

            if not sim.empty:
                s = sim[(sim["case"] == case.case) & (sim["scenario"] == scenario)
                        & (sim["mode"] == SOC_MODE) & (sim["zone"] == case.report_zone)]
                for method, color in METHOD_COLORS.items():
                    m = s[s["method"] == method].sort_values("time")
                    if not m.empty:
                        axis.step(*_step_xy(m, "soc_mwh"), where="post", color=color,
                                  linewidth=1.3, label=method)

            axis.axhline(count * cfg.ORDER_ENERGY_MWH, color="grey", linestyle=":", linewidth=1)
            axis.set_title(f"{label}: {_capacity_label(count)}", fontsize=9)
            axis.set_ylabel("SOC [MWh]")
            _format_time_axis(axis, b)
            if row == len(SCHEDULE_COUNTS) - 1:
                axis.set_xlabel("Time of day")
            if row == 0 and column == 0:
                axis.legend(fontsize=7)

    figure.suptitle(f"State of charge: benchmark vs. simulator methods ({SOC_MODE})")
    figure.tight_layout()
    ctx.save(figure, "dispatch", "soc_schedules.png")


# =============================================================================
# ACCURACY FIGURES (Sect. 4.4), figures 5-10 -- paste block for reporting.py
#
# 1) Extend the existing import of reporting.py:
#        from .analysis import build_benchmark_series, build_pairs, build_simulator_series
# 2) Paste everything below after the existing plots (before the tables section).
#
# Uses the helpers _step_xy, _format_time_axis and _note of reporting.py,
# the analysis table rq1_accuracy (columns of analysis.py) and the paired
# benchmark/simulator series of analysis.build_pairs.
# =============================================================================

ACC_SUBDIR = "accuracy"
ACC_FIXED, ACC_OWN = "fixed_dispatch", "own_dispatch"
ACC_MODES = (ACC_FIXED, ACC_OWN)
ACC_MODE_STYLE = {
    ACC_FIXED: {"linestyle": "-", "fillstyle": "full"},
    ACC_OWN: {"linestyle": "--", "fillstyle": "none"},
}

# Method labels in the order shift, blocks, coupling, blocks_coupling.
ACC_METHODS = tuple(cfg.SIMULATOR_METHODS[k]["label"] for k in ("base", "cb", "mc", "mc_cb"))
ACC_COLORS = dict(zip(ACC_METHODS, ("#4c72b0", "#55a868", "#dd8452", "#c44e52")))
# 2x2 design of the parity plot: row = blocks off/on, column = coupling off/on.
ACC_GRID = {(0, 0): ACC_METHODS[0], (0, 1): ACC_METHODS[2],
            (1, 0): ACC_METHODS[1], (1, 1): ACC_METHODS[3]}

ACC_FOCUS_CASES = ("fbmc", "dunkelflaute")   # anatomy and error-by-state plots
ACC_FOCUS_COUNT = 2                          # storage orders of these plots
ACC_FRAMEWORK_COUNT = 1                      # common capacity of the cross-case plots
ACC_MAX_COUNT = 4                            # upper end of the capacity colour scale
ACC_PARITY_MODES = (ACC_FIXED,)
ACC_OWN_DISPATCH_LINES = (ACC_METHODS[0], ACC_METHODS[3])   # own schedules shown in the anatomy plot

ACC_REGIME_ORDER = ("isolated", "fbmc", "ntc", "copper_plate")
ACC_REGIME_LABELS = {"isolated": "isolated", "fbmc": "FBMC", "ntc": "NTC", "copper_plate": "copper plate"}
ACC_FAMILY_ORDER = ("baseline", "dunkelflaute", "coupling", "line_scaling")

ACC_DECOUPLED_TOL = 0.01      # EUR/MWh; zonal spread above this = decoupled MTU (no-storage benchmark)
ACC_SKILL_FLOOR = -2.0        # lower display limit of skill bars

_STATE_SPLITS = (
    ("dispatch_state", "benchmark dispatch state", ("discharge", "charge", "idle")),
    ("price_state", "no-storage price state", ("coupled", "decoupled")),
)


# ---- helpers -----------------------------------------------------------------
def _table(ctx: ReportContext, name: str, columns: tuple = ()) -> pd.DataFrame:
    frame = ctx.analysis.get(name)
    if frame is None or frame.empty or not set(columns) <= set(frame.columns):
        logger.warning("Plots skipped: analysis table '%s' missing or incomplete (run the analysis stage).", name)
        return pd.DataFrame()
    return frame


def _pairs(ctx: ReportContext) -> pd.DataFrame:
    """Paired benchmark/simulator rows per MTU (as in analysis.py), built once per context."""
    if getattr(ctx, "_pairs_cache", None) is None:
        ctx._pairs_cache = build_pairs(ctx.bench, ctx.sim)
    return ctx._pairs_cache


def _mode_tag(mode: str) -> str:
    return mode.replace("_dispatch", "")


def _decoupled_mtus(ctx: ReportContext) -> pd.DataFrame:
    """Price-based coupling state of every no-storage MTU (cases with at least two zones)."""
    empty = pd.DataFrame({"case": pd.Series(dtype="object"),
                          "time": pd.Series(dtype="datetime64[ns]"),
                          "decoupled": pd.Series(dtype="bool")})
    prices = ctx.results["prices"]
    p0 = prices.loc[prices["scenario"] == NO, ["case", "zone", "time", "price"]]
    zones = p0.groupby("case")["zone"].nunique()
    p0 = p0[p0["case"].isin(zones[zones > 1].index)]
    if p0.empty:
        return empty
    extremes = p0.groupby(["case", "time"])["price"].agg(["max", "min"])
    spread = (extremes["max"] - extremes["min"]).rename("spread").reset_index()
    spread["decoupled"] = spread["spread"] > ACC_DECOUPLED_TOL
    return spread[["case", "time", "decoupled"]]


def _decoupled_share(ctx: ReportContext) -> pd.Series:
    decoupled = _decoupled_mtus(ctx)
    if decoupled.empty:
        return pd.Series(dtype=float)
    return decoupled.groupby("case")["decoupled"].mean()


def _ordered_cases(acc: pd.DataFrame) -> list[str]:
    """Cases ordered: baseline, Dunkelflaute, coupling regimes, line scaling by factor."""
    info = acc.drop_duplicates("case").copy()
    family_rank = {f: i for i, f in enumerate(ACC_FAMILY_ORDER)}
    regime_rank = {c: i for i, c in enumerate(ACC_REGIME_ORDER)}
    info["rank_family"] = info["family"].map(family_rank).fillna(len(family_rank))
    info["rank_inner"] = np.where(info["family"] == "line_scaling",
                                  info["line_factor"].astype(float),
                                  info["case"].map(regime_rank).fillna(0).astype(float))
    return info.sort_values(["rank_family", "rank_inner"])["case"].tolist()


def _case_labels(acc: pd.DataFrame) -> dict[str, str]:
    labels = {}
    for row in acc.drop_duplicates("case").itertuples(index=False):
        if row.family == "line_scaling":
            labels[row.case] = f"lines \u00d7{float(row.line_factor):g}"
        elif row.case == "fbmc":
            labels[row.case] = "FBMC (baseline day)"
        elif row.case == "dunkelflaute":
            labels[row.case] = "FBMC (Dunkelflaute day)"
        else:
            labels[row.case] = ACC_REGIME_LABELS.get(row.case, str(row.case).replace("_", " "))
    return labels


def _by_method(acc: pd.DataFrame, case_name: str, mode: str, count: int, column: str) -> dict:
    """{method: value} of one case, mode and capacity; None if the method was not run."""
    part = acc[(acc["case"] == case_name) & (acc["mode"] == mode)
               & (acc["storage_order_count"] == count)]
    found = dict(zip(part["method"], part[column]))
    return {m: (float(found[m]) if m in found else None) for m in ACC_METHODS}


def _slot_x(n_categories: int, slot: int, total_width: float = 0.8) -> np.ndarray:
    """x positions of one method slot; slots are fixed so that panels stay aligned."""
    step = total_width / len(ACC_METHODS)
    return np.arange(n_categories) - total_width / 2 + step * (slot + 0.5)


def _grouped_bars(axis, values: dict, n_categories: int, floor: float | None = None) -> None:
    """Bars per category and method. values[method][i]: None = not run (no bar), NaN = undefined ('n/a')."""
    width = 0.8 / len(ACC_METHODS)
    for slot, method in enumerate(ACC_METHODS):
        entries = values.get(method, [None] * n_categories)
        for x, value in zip(_slot_x(n_categories, slot), entries):
            if value is None:
                continue
            if not np.isfinite(value):
                axis.text(x, 0.0, "n/a", rotation=90, ha="center", va="bottom", fontsize=7, color="grey")
                continue
            shown = value if floor is None else max(value, floor)
            clipped = shown != value
            axis.bar(x, shown, width=width * 0.95, color=ACC_COLORS[method],
                     hatch="//" if clipped else None, edgecolor="white" if clipped else None)
            if clipped:
                axis.text(x, shown, f"{value:.1f}", rotation=90, ha="center", va="bottom", fontsize=7)


def _method_handles() -> list:
    from matplotlib.patches import Patch

    return [Patch(facecolor=ACC_COLORS[m], label=m) for m in ACC_METHODS]


# =============================================================================
# Figure 5: anatomy of one scenario
# =============================================================================
@plot("anatomy")
def plot_anatomy(ctx: ReportContext) -> None:
    """One scenario in detail: MCP, price effect (benchmark and methods, fixed dispatch) and dispatch."""
    import matplotlib.pyplot as plt

    pairs = _pairs(ctx)
    if pairs.empty:
        return
    scenario = cfg.scenario_label(ACC_FOCUS_COUNT)
    power = ACC_FOCUS_COUNT * cfg.ORDER_POWER_MW
    width = cfg.MTU_HOURS / 24.0

    for case_name in ACC_FOCUS_CASES:
        part = pairs[(pairs["case"] == case_name) & (pairs["scenario"] == scenario)]
        fixed = part[part["mode"] == ACC_FIXED]
        own = part[part["mode"] == ACC_OWN]
        if fixed.empty:
            logger.info("Anatomy plot skipped: no fixed-dispatch results for %s/%s.", case_name, scenario)
            continue
        bench = fixed[fixed["method"] == fixed["method"].iloc[0]].sort_values("time")

        figure, (ax_price, ax_effect, ax_dispatch) = plt.subplots(
            3, 1, sharex=True, figsize=(11, 9.5), gridspec_kw={"height_ratios": (3, 3, 2)})

        # Row 1: MCP
        ax_price.step(*_step_xy(bench, "p0_b"), where="post", color="black", linestyle="--",
                      linewidth=1.5, label="Benchmark: no storage")
        ax_price.step(*_step_xy(bench, "p1_b"), where="post", color="black",
                      linewidth=1.8, label="Benchmark: storage")
        for method in ACC_METHODS:
            s = fixed[fixed["method"] == method].sort_values("time")
            if not s.empty:
                ax_price.step(*_step_xy(s, "p1_s"), where="post", color=ACC_COLORS[method],
                              linewidth=1.0, alpha=0.9, label=f"{method}")
        ax_price.set_ylabel("Price [EUR/MWh]")
        ax_price.legend(fontsize=8, ncol=3)

        # Row 2: price effect
        ax_effect.step(*_step_xy(bench, "dp_b"), where="post", color="black", linewidth=2.0,
                       label=f"Benchmark (mean |$\\Delta\\lambda$| = {bench['dp_b'].abs().mean():.1f})")
        for method in ACC_METHODS:
            s = fixed[fixed["method"] == method].sort_values("time")
            if s.empty:
                continue
            mae = (s["dp_s"] - s["dp_b"]).abs().mean()
            ax_effect.step(*_step_xy(s, "dp_s"), where="post", color=ACC_COLORS[method],
                           linewidth=1.2, label=f"{method} (MAE {mae:.1f})")
        ax_effect.axhline(0.0, color="grey", linewidth=0.6)
        ax_effect.set_ylabel(r"$\Delta\lambda$ [EUR/MWh]")
        ax_effect.legend(fontsize=8, ncol=2)

        # Row 3: dispatch (fixed mode uses the benchmark schedule)
        q = bench["q_b_mw"]
        if q.isna().all():
            _note(ax_dispatch, "Dispatch unavailable")
        else:
            q = q.fillna(0.0)
            ax_dispatch.bar(bench["time"], q.clip(lower=0.0), width=width, align="edge",
                            color="tab:green", label="Benchmark discharge (= fixed dispatch)")
            ax_dispatch.bar(bench["time"], q.clip(upper=0.0), width=width, align="edge",
                            color="tab:red", label="Benchmark charge (= fixed dispatch)")
        for method in ACC_OWN_DISPATCH_LINES:
            s = own[own["method"] == method].sort_values("time")
            if not s.empty and s["q_s_mw"].notna().any():
                ax_dispatch.step(*_step_xy(s, "q_s_mw"), where="post", color=ACC_COLORS[method],
                                 linewidth=1.3, label=f"{method}, own dispatch")
        for level in (power, -power):
            ax_dispatch.axhline(level, color="grey", linestyle=":", linewidth=1)
        ax_dispatch.axhline(0.0, color="black", linewidth=0.6)
        ax_dispatch.set_ylabel("Net dispatch [MW]")
        ax_dispatch.set_xlabel("Time of day")
        ax_dispatch.legend(fontsize=8, ncol=2, loc="upper right")

        for axis in (ax_price, ax_effect, ax_dispatch):
            _format_time_axis(axis, bench)
        figure.suptitle(f"{case_name}, {scenario} ({power:.0f} MW): benchmark vs. methods (fixed dispatch)")
        figure.tight_layout()
        ctx.save(figure, ACC_SUBDIR, f"anatomy_{case_name}_{scenario}.png")


# =============================================================================
# Figure 6: parity plot
# =============================================================================
@plot("parity")
def plot_parity(ctx: ReportContext) -> None:
    """Simulated vs. benchmark price effect per MTU in a 2x2 grid (blocks x coupling)."""
    import matplotlib.pyplot as plt

    pairs = _pairs(ctx)
    if pairs.empty:
        return
    cmap = plt.get_cmap("viridis")

    for mode in ACC_PARITY_MODES:
        for case_name, g in pairs[pairs["mode"] == mode].groupby("case", sort=False):
            limit = max(g["dp_b"].abs().max(), g["dp_s"].abs().max(), 1.0) * 1.05
            figure, axes = plt.subplots(2, 2, figsize=(8.5, 9.0), sharex=True, sharey=True)

            for (row, col), method in ACC_GRID.items():
                axis = axes[row, col]
                part = g[g["method"] == method]
                axis.plot([-limit, limit], [-limit, limit], color="black", linewidth=0.8)
                axis.axhline(0.0, color="grey", linewidth=0.5)
                axis.axvline(0.0, color="grey", linewidth=0.5)
                axis.set_title(f"{method}\n(blocks {'on' if row else 'off'}, coupling {'on' if col else 'off'})",
                               fontsize=9)
                if part.empty:
                    _note(axis, "not run")
                else:
                    for count, c in part.groupby("storage_order_count"):
                        shade = cmap(min((count - 1) / max(ACC_MAX_COUNT - 1, 1), 1.0))
                        axis.scatter(c["dp_b"], c["dp_s"], s=14, alpha=0.7, color=shade,
                                     label=f"{count * cfg.ORDER_POWER_MW:.0f} MW")
                    mae = (part["dp_s"] - part["dp_b"]).abs().mean()
                    _note(axis, f"MAE {mae:.1f} EUR/MWh\nn = {len(part)} MTUs")
                axis.set_xlim(-limit, limit)
                axis.set_ylim(-limit, limit)
                axis.set_aspect("equal", adjustable="box")
                axis.grid(alpha=0.3)

            for axis in axes[1, :]:
                axis.set_xlabel(r"Benchmark $\Delta\lambda$ [EUR/MWh]")
            for axis in axes[:, 0]:
                axis.set_ylabel(r"Simulator $\Delta\lambda$ [EUR/MWh]")

            handles, labels = [], []
            for axis in axes.ravel():
                handles, labels = axis.get_legend_handles_labels()
                if handles:
                    break
            if handles:
                figure.legend(handles, labels, loc="lower center", ncol=len(labels), title="Storage power")
            figure.suptitle(f"Price effect per MTU: {case_name} ({_mode_tag(mode)} dispatch)")
            figure.tight_layout(rect=(0, 0.06, 1, 0.97))
            ctx.save(figure, ACC_SUBDIR, f"parity_{_mode_tag(mode)}_{case_name}.png")


# =============================================================================
# Figure 7: accuracy vs. capacity
# =============================================================================
@plot("accuracy_capacity")
def plot_accuracy_capacity(ctx: ReportContext) -> None:
    """MAE of the price effect over capacity; the benchmark effect magnitude is the zero-effect error."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    acc = _table(ctx, "rq1_accuracy", ("case", "family", "line_factor", "method", "mode",
                                       "storage_power_mw", "mae_dp", "mean_abs_dp_bench"))
    if acc.empty:
        return
    cases = [c for c in _ordered_cases(acc)
             if acc.loc[acc["case"] == c, "storage_power_mw"].nunique() > 1]
    if not cases:
        logger.info("Accuracy-vs-capacity plot skipped: no case with several capacities.")
        return
    labels = _case_labels(acc)

    figure, axes = plt.subplots(1, len(cases), figsize=(5.8 * len(cases) + 1.0, 5.0),
                                sharey=True, squeeze=False)
    for axis, case_name in zip(axes[0], cases):
        g = acc[acc["case"] == case_name]
        bench = g.groupby("storage_power_mw")["mean_abs_dp_bench"].mean()
        axis.plot(bench.index, bench.values, color="black", marker="s", linewidth=1.8)
        for method in ACC_METHODS:
            for mode in ACC_MODES:
                s = g[(g["method"] == method) & (g["mode"] == mode)].sort_values("storage_power_mw")
                if not s.empty:
                    axis.plot(s["storage_power_mw"], s["mae_dp"], color=ACC_COLORS[method],
                              marker="o", linewidth=1.5, **ACC_MODE_STYLE[mode])
        axis.set_xticks(list(bench.index))
        axis.set_xticklabels([f"{p:.0f}\n(n={p / cfg.ORDER_POWER_MW:.0f})" for p in bench.index])
        axis.set_xlabel("Storage power [MW]")
        axis.set_title(labels[case_name])
        axis.grid(alpha=0.3)
    axes[0, 0].set_ylabel(r"MAE($e^{\Delta}$) / mean $|\Delta\lambda^{B}|$ [EUR/MWh]")

    methods = [Line2D([0], [0], color="black", marker="s",
                      label=r"Benchmark mean $|\Delta\lambda^{B}|$ (zero-effect error)")]
    methods += [Line2D([0], [0], color=ACC_COLORS[m], label=m) for m in ACC_METHODS]
    modes = [Line2D([0], [0], color="black", linestyle="-", label="fixed dispatch"),
             Line2D([0], [0], color="black", linestyle="--", label="own dispatch")]
    first = axes[0, 0].legend(handles=methods, loc="upper left", fontsize=8)
    axes[0, 0].add_artist(first)
    axes[0, 0].legend(handles=modes, loc="lower right", fontsize=8)
    figure.tight_layout()
    ctx.save(figure, ACC_SUBDIR, "accuracy_capacity.png")


# =============================================================================
# Figure 8: framework conditions at a common capacity
# =============================================================================
@plot("framework_conditions")
def plot_framework_conditions(ctx: ReportContext) -> None:
    """Skill vs. zero-effect over coupling regimes and line ratings, with decoupling and p0 error above."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    acc = _table(ctx, "rq1_accuracy", ("case", "family", "line_factor", "method", "mode",
                                       "storage_order_count", "skill_vs_zero_effect", "mae_p0"))
    if acc.empty:
        return
    share = _decoupled_share(ctx)
    count = ACC_FRAMEWORK_COUNT
    available = set(acc.loc[acc["storage_order_count"] == count, "case"])

    regimes = [c for c in ACC_REGIME_ORDER if c in available]
    lines = (acc.loc[(acc["family"] == "line_scaling") & acc["case"].isin(available),
                     ["case", "line_factor"]]
             .drop_duplicates().sort_values("line_factor"))
    groups = [
        ("Coupling regime", regimes, [ACC_REGIME_LABELS[c] for c in regimes]),
        ("Line rating factor (FBMC)", lines["case"].tolist(),
         [f"{float(f):g}\u00d7" for f in lines["line_factor"]]),
    ]
    groups = [grp for grp in groups if grp[1]]
    if not groups:
        logger.info("Framework-conditions plot skipped: no cases with %s storage order(s).", count)
        return

    for mode in ACC_MODES:
        names_all = [c for _, names, _ in groups for c in names]
        skill = {c: _by_method(acc, c, mode, count, "skill_vs_zero_effect") for c in names_all}
        p0 = {c: _by_method(acc, c, mode, count, "mae_p0") for c in names_all}
        finite = [v for d in skill.values() for v in d.values() if v is not None and np.isfinite(v)]
        floor = max(ACC_SKILL_FLOOR, min([-0.2] + finite) - 0.1)
        p0_finite = [v for d in p0.values() for v in d.values() if v is not None and np.isfinite(v)]
        p0_max = max(p0_finite + [1.0])

        figure = plt.figure(figsize=(3.2 + 1.9 * len(names_all), 6.8))
        grid = figure.add_gridspec(2, len(groups), height_ratios=(1, 3),
                                   width_ratios=[len(names) for _, names, _ in groups],
                                   hspace=0.08, wspace=0.2)
        for k, (title, names, tick_labels) in enumerate(groups):
            n = len(names)
            bottom = figure.add_subplot(grid[1, k])
            top = figure.add_subplot(grid[0, k], sharex=bottom)

            _grouped_bars(bottom, {m: [skill[c][m] for c in names] for m in ACC_METHODS}, n, floor=floor)
            bottom.axhline(0.0, color="black", linewidth=0.8)
            bottom.set_ylim(floor, 1.05)
            bottom.set_xticks(range(n))
            bottom.set_xticklabels(tick_labels)
            bottom.set_xlabel(title)
            bottom.grid(axis="y", alpha=0.3)

            for i, name in enumerate(names):
                value = share.get(name, np.nan)
                if np.isfinite(value):
                    top.bar(i, value, width=0.8, color="lightgrey", edgecolor="grey")
                else:
                    top.text(i, 0.03, "1 zone", rotation=90, ha="center", va="bottom",
                             fontsize=7, color="grey")
            top.set_ylim(0.0, 1.05)
            top.tick_params(labelbottom=False)
            top.grid(axis="y", alpha=0.3)

            twin = top.twinx()
            for slot, method in enumerate(ACC_METHODS):
                points = [(x, p0[c][method]) for x, c in zip(_slot_x(n, slot), names)
                          if p0[c][method] is not None and np.isfinite(p0[c][method])]
                if points:
                    twin.plot(*zip(*points), linestyle="none", marker="o", markersize=4,
                              color=ACC_COLORS[method])
            twin.set_yscale("symlog", linthresh=1.0)
            twin.set_ylim(0.0, p0_max * 1.3)

            if k == 0:
                top.set_ylabel("Share of\ndecoupled MTUs")
                bottom.set_ylabel(r"Skill$_0$ vs. zero-effect estimate")
            else:
                top.tick_params(labelleft=False)
                bottom.tick_params(labelleft=False)
            if k == len(groups) - 1:
                twin.set_ylabel(r"MAE of $p_0$ [EUR/MWh]")
            else:
                twin.tick_params(labelright=False)

        handles = _method_handles()
        handles.append(Patch(facecolor="lightgrey", edgecolor="grey", label="decoupled MTUs, no storage (left axis)"))
        handles.append(Line2D([0], [0], marker="o", linestyle="none", color="black",
                              label=r"MAE of $p_0$ per method (right axis)"))
        figure.legend(handles=handles, loc="lower center", ncol=3, fontsize=8)
        figure.suptitle(f"Framework conditions at n = {count} ({count * cfg.ORDER_POWER_MW:.0f} MW), "
                        f"{_mode_tag(mode)} dispatch")
        figure.tight_layout(rect=(0, 0.09, 1, 0.96))
        ctx.save(figure, ACC_SUBDIR, f"framework_{_mode_tag(mode)}.png")


# =============================================================================
# Figure 9: error by MTU state
# =============================================================================
@plot("error_by_state")
def plot_error_by_state(ctx: ReportContext) -> None:
    """MAE of the price effect by benchmark dispatch state and no-storage price state."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    pairs = _pairs(ctx)
    if pairs.empty:
        return
    decoupled = _decoupled_mtus(ctx)
    scenario = cfg.scenario_label(ACC_FOCUS_COUNT)
    tol = cfg.ANALYSIS_ACTION_TOL_MW

    for case_name in ACC_FOCUS_CASES:
        g = pairs[(pairs["case"] == case_name) & (pairs["scenario"] == scenario)]
        if g.empty:
            logger.info("Error-by-state plot skipped: no results for %s/%s.", case_name, scenario)
            continue
        g = g.merge(decoupled, on=["case", "time"], how="left")
        g["dispatch_state"] = np.select([g["q_b_mw"] > tol, g["q_b_mw"] < -tol],
                                        ["discharge", "charge"], default="idle")
        g.loc[g["q_b_mw"].isna(), "dispatch_state"] = np.nan
        g["price_state"] = g["decoupled"].map({True: "decoupled", False: "coupled"})
        g["abs_err"] = (g["dp_s"] - g["dp_b"]).abs()

        modes = [m for m in ACC_MODES if (g["mode"] == m).any()]
        bench = g.drop_duplicates("time")        # benchmark values and states are identical for all methods
        figure, axes = plt.subplots(len(modes), len(_STATE_SPLITS), sharey=True, squeeze=False,
                                    figsize=(11, 3.9 * len(modes) + 1.0))

        for r, mode in enumerate(modes):
            for c, (column, title, categories) in enumerate(_STATE_SPLITS):
                axis = axes[r, c]
                axis.set_title(f"{_mode_tag(mode)} dispatch: {title}", fontsize=9)
                if bench[column].isna().all():
                    _note(axis, "state not available (single zone or no dispatch data)")
                    continue
                values = {m: [] for m in ACC_METHODS}
                markers, counts = [], []
                for category in categories:
                    in_state = g[g[column] == category]
                    b_state = bench[bench[column] == category]
                    counts.append(len(b_state))
                    markers.append(b_state["dp_b"].abs().mean() if len(b_state) else np.nan)
                    for method in ACC_METHODS:
                        s = in_state[(in_state["mode"] == mode) & (in_state["method"] == method)]
                        values[method].append(float(s["abs_err"].mean()) if len(s) else None)

                _grouped_bars(axis, values, len(categories))
                axis.plot(range(len(categories)), markers, linestyle="none", marker="D", markersize=7,
                          color="black", zorder=5)
                axis.set_xticks(range(len(categories)))
                axis.set_xticklabels([f"{k}\n(n={n})" for k, n in zip(categories, counts)])
                axis.grid(axis="y", alpha=0.3)
                if c == 0:
                    axis.set_ylabel(r"MAE($e^{\Delta}$) [EUR/MWh]")

        handles = _method_handles()
        handles.append(Line2D([0], [0], marker="D", linestyle="none", color="black",
                              label=r"benchmark mean $|\Delta\lambda^{B}|$ of the subset"))
        figure.legend(handles=handles, loc="lower center", ncol=5, fontsize=8)
        figure.suptitle(f"Error by MTU state: {case_name}, {scenario} ({ACC_FOCUS_COUNT * cfg.ORDER_POWER_MW:.0f} MW)")
        figure.tight_layout(rect=(0, 0.06, 1, 0.96))
        ctx.save(figure, ACC_SUBDIR, f"error_by_state_{case_name}_{scenario}.png")


# =============================================================================
# Figure 10: overview heatmap
# =============================================================================
@plot("skill_heatmap")
def plot_skill_heatmap(ctx: ReportContext) -> None:
    """Skill vs. zero-effect for every case and capacity (rows) and method x mode (columns)."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import TwoSlopeNorm

    acc = _table(ctx, "rq1_accuracy", ("case", "family", "line_factor", "method", "mode",
                                       "storage_order_count", "skill_vs_zero_effect"))
    if acc.empty:
        return
    labels = _case_labels(acc)
    rows = [(c, int(n)) for c in _ordered_cases(acc)
            for n in sorted(acc.loc[acc["case"] == c, "storage_order_count"].unique())]
    columns = [(mode, method) for mode in ACC_MODES for method in ACC_METHODS]

    lookup = {(r.case, r.mode, r.method, int(r.storage_order_count)): r.skill_vs_zero_effect
              for r in acc.itertuples(index=False)}
    values = np.full((len(rows), len(columns)), np.nan)
    exists = np.zeros(values.shape, dtype=bool)
    for i, (case_name, n) in enumerate(rows):
        for j, (mode, method) in enumerate(columns):
            key = (case_name, mode, method, n)
            if key in lookup:
                exists[i, j] = True
                values[i, j] = lookup[key]

    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#d9d9d9")                      # undefined (n/a)
    norm = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    colors = cmap(norm(np.ma.masked_invalid(np.clip(values, -1.0, 1.0))))
    colors[~exists] = (1.0, 1.0, 1.0, 1.0)       # not run

    figure, axis = plt.subplots(figsize=(0.95 * len(columns) + 3.5, 0.32 * len(rows) + 2.4))
    axis.imshow(colors, aspect="auto", interpolation="nearest")
    for i in range(len(rows)):
        for j in range(len(columns)):
            if not exists[i, j]:
                continue
            value = values[i, j]
            text = f"{value:.2f}" if np.isfinite(value) else "n/a"
            dark = np.isfinite(value) and abs(value) > 0.6
            axis.text(j, i, text, ha="center", va="center", fontsize=7,
                      color="white" if dark else "black")

    axis.set_xticks(range(len(columns)))
    axis.set_xticklabels([method for _, method in columns], rotation=35, ha="right")
    axis.set_yticks(range(len(rows)))
    axis.set_yticklabels([f"{labels[c]} | {n * cfg.ORDER_POWER_MW:.0f} MW" for c, n in rows])
    axis.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    axis.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    axis.grid(which="minor", color="white", linewidth=0.8)
    axis.tick_params(which="minor", length=0)

    for i in range(1, len(rows)):                # separators between cases
        if rows[i][0] != rows[i - 1][0]:
            axis.axhline(i - 0.5, color="white", linewidth=3)
    for index, mode in enumerate(ACC_MODES):     # mode groups
        axis.text((index + 0.5) * len(ACC_METHODS) - 0.5, -0.9, f"{_mode_tag(mode)} dispatch",
                  ha="center", va="bottom", fontsize=9, fontweight="bold")
        if index:
            axis.axvline(index * len(ACC_METHODS) - 0.5, color="white", linewidth=3)

    colorbar = figure.colorbar(ScalarMappable(norm=norm, cmap=cmap), ax=axis, fraction=0.035, pad=0.02)
    colorbar.set_label("Skill vs. zero-effect estimate (colour clipped at -1)")
    figure.text(0.01, 0.01, "n/a: undefined (benchmark effect not above the activity threshold); blank: not run",
                fontsize=8)
    figure.tight_layout(rect=(0, 0.03, 1, 1))
    ctx.save(figure, ACC_SUBDIR, "skill_heatmap.png")


"""
Plots 11-16 for reporting.py (Section 4.5 methods, Section 4.6 spikes).

Not importable on its own: paste the block below into reporting.py, in the
plots section above the entry point (same place as plots 5-10). It relies on
names that reporting.py already defines: cfg, np, pd, logger, NO, plot,
ReportContext (with the fields bench, sim, cases, analysis and the method
ctx.save).

Name check: this block defines the constants FIXED, OWN, MODES, MODE_LABEL,
METHODS, METHOD_COLORS, BENCH_COLOR, CAPACITY_CASES, CASE_LABELS and the helpers
_load_table, _case_label, _day_title, _power_label, _order_axis. If one of them
already exists in reporting.py, keep your definition and delete the copy here.
The method colours must be identical in all figures of the thesis.

Input: analysis tables written by analysis.py (run the analysis stage first).

    Fig. 11  effect_magnitude              rq1_accuracy
    Fig. 12  attenuation_skill_capacity    rq2_methods
             attenuation_skill_cases       rq2_methods
    Fig. 13  decomposition_waterfall       rq2_decomposition, rq1_accuracy
    Fig. 14  price_duration_curves         ctx.bench, ctx.sim
    Fig. 15  spike_metrics                 rq3_spikes
    Fig. 16  initial_spike_set             rq3_paired_spike_sensitivity
"""

# =============================================================================
# Plots 11-16: methods (Section 4.5) and spikes (Section 4.6)
# =============================================================================
FIXED, OWN = "fixed_dispatch", "own_dispatch"
MODES = (FIXED, OWN)
MODE_LABEL = {FIXED: "fixed dispatch", OWN: "own dispatch"}

METHODS = tuple(cfg.SIMULATOR_METHODS[k]["label"] for k in ("base", "cb", "mc", "mc_cb"))
SHIFT_LABEL, BLOCKS_LABEL, COUPLING_LABEL, BOTH_LABEL = METHODS
EXTENSIONS = METHODS[1:]                      # methods compared against shift
METHOD_COLORS = dict(zip(METHODS, ("tab:blue", "tab:orange", "tab:green", "tab:red")))
BENCH_COLOR = "black"

CAPACITY_CASES = ("fbmc", "dunkelflaute")     # cases with several storage counts
CASE_ORDER_N1 = ("isolated", "fbmc", "ntc", "copper_plate", "lines_0p50", "lines_0p75",
                 "lines_1p00", "lines_1p50", "lines_2p00", "dunkelflaute")
CASE_LABELS = {
    "isolated": "Isolated", "fbmc": "FBMC", "ntc": "NTC", "copper_plate": "Copper plate",
    "lines_0p50": "Lines 0.50", "lines_0p75": "Lines 0.75", "lines_1p00": "Lines 1.00",
    "lines_1p50": "Lines 1.50", "lines_2p00": "Lines 2.00", "dunkelflaute": "Dunkelflaute",
}
N1_SCENARIO = cfg.scenario_label(1)

MIN_DENOM = cfg.ANALYSIS_EFFECT_TOL           # EUR/MWh; same minimum denominator as analysis.py
BAR_ATTENUATION_LOW = -1.0                    # bars below are clipped and labelled with their value
BAR_SKILL_LOW = -1.5

WATERFALL_CASE = "fbmc"                       # waterfall shown in the main text
WATERFALL_SCENARIO = cfg.scenario_label(2)
WATERFALL_APPENDIX = True                     # one figure per remaining case and capacity

PDC_TOP_SHARE = 0.25                          # share of the sorted prices shown in the duration curves
PDC_METHOD = BOTH_LABEL                       # simulator method in the duration curves (fixed dispatch)
THRESHOLD_STYLES = (":", "-.", "--")

# Simulator side of the 'resolved' share. The common-set definition counts only
# MTUs in which the simulator itself was at or above the threshold before storage
# (Section 3.6.5). Alternative: "share_simulator_below_on_initial_spikes".
SPIKE_RESOLVED_COLUMN = "share_simulator_initial_spikes_resolved_on_common_set"


# ---- helpers ----------------------------------------------------------------
def _load_table(ctx: ReportContext, name: str, need=()) -> pd.DataFrame | None:
    """Analysis table or None (logged) if it is missing or lacks required columns."""
    frame = ctx.analysis.get(name)
    if frame is None or frame.empty:
        logger.info("Plot skipped: analysis table '%s' is not available.", name)
        return None
    frame = frame.loc[:, ~frame.columns.duplicated()]      # rq2_methods can carry 'case' twice
    missing = [c for c in need if c not in frame.columns]
    if missing:
        logger.warning("Plot skipped: table '%s' misses columns %s.", name, missing)
        return None
    return frame


def _case_label(case: str) -> str:
    return CASE_LABELS.get(case, case)


def _day_title(ctx: ReportContext, case: str) -> str:
    row = ctx.cases[ctx.cases["case"] == case]
    day = row["day"].iloc[0] if not row.empty else case
    return f"{day} day ({case})"


def _power_label(power: float) -> str:
    n = int(round(power / cfg.ORDER_POWER_MW))
    return f"{n} order{'s' if n != 1 else ''}\n{power:.0f} MW"


def _order_axis(axis, powers) -> None:
    """x axis in MW with a secondary axis in storage orders."""
    step = cfg.ORDER_POWER_MW
    powers = sorted({float(p) for p in powers})
    axis.set_xticks(powers)
    secondary = axis.secondary_xaxis("top", functions=(lambda x: x / step, lambda x: x * step))
    secondary.set_xticks(sorted({int(round(p / step)) for p in powers}))
    secondary.set_xlabel("Storage orders")


# =============================================================================
# Fig. 11: effect magnitude
# =============================================================================
@plot("effect_magnitude")
def plot_effect_magnitude(ctx: ReportContext) -> None:
    """M = mean |dLambda| in the storage zone versus BESS power: benchmark and methods."""
    import matplotlib.pyplot as plt

    acc = _load_table(ctx, "rq1_accuracy", ["case", "method", "mode", "storage_power_mw",
                                           "mean_abs_dp_bench", "mean_abs_dp_sim"])
    if acc is None:
        return
    cases = [c for c in CAPACITY_CASES if c in set(acc["case"])]
    if not cases:
        logger.info("Plot 'effect_magnitude' skipped: no capacity case in rq1_accuracy.")
        return

    figure, axes = plt.subplots(len(cases), len(MODES), sharey="row", squeeze=False,
                                figsize=(5.4 * len(MODES), 3.9 * len(cases)))
    for i, case in enumerate(cases):
        of_case = acc[acc["case"] == case]
        bench = of_case.groupby("storage_power_mw")["mean_abs_dp_bench"].first().sort_index()

        for j, mode in enumerate(MODES):
            axis = axes[i][j]
            axis.plot(bench.index, bench.values, color=BENCH_COLOR, marker="o", linewidth=2.4,
                      label="Benchmark", zorder=5)
            for method in METHODS:
                part = of_case[(of_case["mode"] == mode) & (of_case["method"] == method)]
                if part.empty:
                    continue
                part = part.sort_values("storage_power_mw")
                axis.plot(part["storage_power_mw"], part["mean_abs_dp_sim"], color=METHOD_COLORS[method],
                          marker="o", markersize=4, linewidth=1.6, label=method)

            axis.set_title(f"{_day_title(ctx, case)}, {MODE_LABEL[mode]}", fontsize=10)
            axis.set_ylim(bottom=0.0)
            axis.grid(alpha=0.3)
            if j == 0:
                axis.set_ylabel(r"Mean absolute price effect $M$ [EUR/MWh]")
            if i == len(cases) - 1:
                axis.set_xlabel("BESS power [MW]")
            if i == 0:
                _order_axis(axis, bench.index)

    axes[0][0].legend(fontsize=8)
    figure.tight_layout()
    ctx.save(figure, "methods", "effect_magnitude.png")


# =============================================================================
# Fig. 12: attenuation and skill versus shift
# =============================================================================
def _methods_reference(ctx: ReportContext) -> pd.DataFrame | None:
    """rq2_methods plus the shift reference (M and MAE of shift) and R* of each group."""
    tab = _load_table(ctx, "rq2_methods", ["case", "mode", "scenario", "method", "storage_power_mw",
                                          "mean_abs_dp_bench", "mean_abs_dp_sim", "mae_dp",
                                          "attenuation_vs_shift", "skill_vs_shift"])
    if tab is None:
        return None

    keys = ["case", "mode", "scenario"]
    ref = tab.loc[tab["method"] == SHIFT_LABEL, keys + ["mean_abs_dp_sim", "mae_dp"]].rename(
        columns={"mean_abs_dp_sim": "m_shift", "mae_dp": "mae_shift"})
    out = tab.merge(ref, on=keys, how="left")
    # Attenuation that would reproduce the benchmark effect magnitude.
    defined = out["m_shift"] > MIN_DENOM
    out["r_star"] = np.where(defined, 1.0 - out["mean_abs_dp_bench"] / out["m_shift"].where(defined), np.nan)
    return out


def _grouped_bars(axis, frame: pd.DataFrame, groups: list, value: str, low: float) -> None:
    """Bars per group and extension method. Undefined values are marked n/a, extremes are clipped."""
    lookup = {(g, m): v for g, m, v in zip(frame["group"], frame["method"], frame[value])}
    width = 0.8 / len(EXTENSIONS)

    for gi, (key, _) in enumerate(groups):
        for mi, method in enumerate(EXTENSIONS):
            x = gi + (mi - (len(EXTENSIONS) - 1) / 2) * width
            v = lookup.get((key, method), np.nan)
            if v is None or not np.isfinite(v):
                axis.text(x, 0.02, "n/a", rotation=90, ha="center", va="bottom", fontsize=7, color="grey")
                continue
            shown = max(float(v), low)
            axis.bar(x, shown, width=0.92 * width, color=METHOD_COLORS[method], zorder=3)
            if shown != v:
                axis.text(x, shown, f"{v:.1f}", ha="center", va="top", fontsize=7)

    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylim(low - 0.2, 1.1)
    axis.set_xlim(-0.6, len(groups) - 0.4)
    axis.grid(axis="y", alpha=0.3)


def _vs_shift_figure(ctx: ReportContext, panels: list, filename: str, title: str) -> None:
    """Two rows (attenuation R_m, skill versus shift), one column per panel."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    n_groups = max(len(groups) for _, _, groups in panels)
    rotation = 40 if n_groups > 5 else 0
    figure, axes = plt.subplots(2, len(panels), sharey="row", squeeze=False,
                                figsize=(max(4.6, 0.85 * n_groups + 1.5) * len(panels), 6.8))

    for j, (heading, frame, groups) in enumerate(panels):
        top, bottom = axes[0][j], axes[1][j]
        _grouped_bars(top, frame, groups, "attenuation_vs_shift", BAR_ATTENUATION_LOW)
        _grouped_bars(bottom, frame, groups, "skill_vs_shift", BAR_SKILL_LOW)

        info = frame.drop_duplicates("group").set_index("group")
        labels = []
        for gi, (key, label) in enumerate(groups):
            r_star = info["r_star"].get(key, np.nan)
            if np.isfinite(r_star):
                top.hlines(max(r_star, BAR_ATTENUATION_LOW), gi - 0.42, gi + 0.42,
                           colors=BENCH_COLOR, linewidth=2.4, zorder=5)
            mae = info["mae_shift"].get(key, np.nan)
            labels.append(f"{label}\nMAE shift {mae:.1f}" if np.isfinite(mae) else label)

        top.set_title(heading, fontsize=10)
        top.set_xticks(range(len(groups)))
        top.set_xticklabels([])
        bottom.set_xticks(range(len(groups)))
        bottom.set_xticklabels(labels, fontsize=8, rotation=rotation,
                               ha="right" if rotation else "center")

    axes[0][0].set_ylabel(r"Attenuation $R_m$ [-]")
    axes[1][0].set_ylabel("Skill versus shift [-]")

    handles = [Patch(color=METHOD_COLORS[m], label=m) for m in EXTENSIONS]
    handles.append(Line2D([], [], color=BENCH_COLOR, linewidth=2.4,
                          label=r"$R^{*}=1-M^{B}/M^{S}_{\mathrm{shift}}$ (benchmark effect)"))
    figure.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=8)
    figure.suptitle(title, fontsize=11)
    figure.tight_layout(rect=(0, 0.05, 1, 0.95))
    ctx.save(figure, "methods", filename)


@plot("attenuation_skill_capacity")
def plot_attenuation_skill_capacity(ctx: ReportContext) -> None:
    """R_m and skill versus shift over storage capacity; one column per day and dispatch mode."""
    tab = _methods_reference(ctx)
    if tab is None:
        return

    panels = []
    for case in CAPACITY_CASES:
        for mode in MODES:
            sub = tab[(tab["case"] == case) & (tab["mode"] == mode)].copy()
            if sub.empty:
                continue
            sub["group"] = sub["scenario"]
            order = sub.drop_duplicates("scenario").sort_values("storage_power_mw")
            groups = [(r.scenario, _power_label(r.storage_power_mw)) for r in order.itertuples()]
            panels.append((f"{_day_title(ctx, case)}, {MODE_LABEL[mode]}", sub, groups))

    if not panels:
        logger.info("Plot 'attenuation_skill_capacity' skipped: no capacity case in rq2_methods.")
        return
    _vs_shift_figure(ctx, panels, "attenuation_skill_vs_shift_capacity.png",
                     "Effect attenuation and skill relative to the shift method")


@plot("attenuation_skill_cases")
def plot_attenuation_skill_cases(ctx: ReportContext) -> None:
    """R_m and skill versus shift for all cases at one storage order; one column per dispatch mode."""
    tab = _methods_reference(ctx)
    if tab is None:
        return

    at_n1 = tab[tab["scenario"] == N1_SCENARIO]
    present = [c for c in CASE_ORDER_N1 if c in set(at_n1["case"])]
    if not present:
        logger.info("Plot 'attenuation_skill_cases' skipped: no case with one storage order.")
        return
    groups = [(c, _case_label(c)) for c in present]

    panels = []
    for mode in MODES:
        sub = at_n1[at_n1["mode"] == mode].copy()
        if sub.empty:
            continue
        sub["group"] = sub["case"]
        panels.append((MODE_LABEL[mode].capitalize(), sub, groups))
    _vs_shift_figure(ctx, panels, "attenuation_skill_vs_shift_cases.png",
                     f"Effect attenuation and skill relative to the shift method ({cfg.ORDER_POWER_MW:.0f} MW)")


# =============================================================================
# Fig. 13: 2x2 decomposition as waterfall
# =============================================================================
DECOMPOSITION_QUANTITIES = (
    ("mean_abs_effect", r"Mean absolute price effect $M$ [EUR/MWh]"),
    ("mae_dp", r"$\mathrm{MAE}(e^{\Delta})$ [EUR/MWh]"),
)


def _waterfall(axis, row, reference: float | None = None) -> bool:
    """shift -> + blocks -> + coupling -> interaction -> blocks_coupling. False if values are missing."""
    names = ("shift", "blocks_effect", "coupling_effect", "interaction", "blocks_coupling")
    values = [float(row[c]) for c in names]
    if not np.all(np.isfinite(values)):
        return False
    shift, d_blocks, d_coupling, d_interaction, total = values

    axis.bar(0, shift, color=METHOD_COLORS[SHIFT_LABEL], zorder=3)
    axis.text(0, shift, f"{shift:.1f}", ha="center", va="bottom" if shift >= 0 else "top", fontsize=8)

    level = shift
    steps = ((d_blocks, METHOD_COLORS[BLOCKS_LABEL]), (d_coupling, METHOD_COLORS[COUPLING_LABEL]),
             (d_interaction, "tab:purple"))
    for x, (delta, colour) in enumerate(steps, start=1):
        axis.plot([x - 1 + 0.4, x - 0.4], [level, level], color="grey", linewidth=0.8, zorder=2)
        axis.bar(x, delta, bottom=level, color=colour, zorder=3)
        axis.text(x, level + delta, f"{delta:+.1f}", ha="center", va="bottom" if delta >= 0 else "top", fontsize=8)
        level += delta

    if abs(level - total) > 1e-6 * max(1.0, abs(total)):
        logger.warning("Waterfall does not close: %.6f vs %.6f.", level, total)
    axis.plot([3.4, 3.6], [level, level], color="grey", linewidth=0.8, zorder=2)
    axis.bar(4, total, color=METHOD_COLORS[BOTH_LABEL], zorder=3)
    axis.text(4, total, f"{total:.1f}", ha="center", va="bottom" if total >= 0 else "top", fontsize=8)

    if reference is not None and np.isfinite(reference):
        axis.axhline(reference, color=BENCH_COLOR, linestyle="--", linewidth=1.3, zorder=4,
                     label=r"Benchmark $M^{B}$")
        axis.legend(fontsize=8, loc="upper right")

    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(range(5))
    axis.set_xticklabels(["shift", "+ blocks", "+ coupling", "interaction", "blocks +\ncoupling"], fontsize=8)
    axis.grid(axis="y", alpha=0.3)
    return True


def _decomposition_figure(ctx: ReportContext, dec: pd.DataFrame, acc: pd.DataFrame | None,
                          case: str, scenario: str):
    import matplotlib.pyplot as plt

    sub = dec[(dec["case"] == case) & (dec["scenario"] == scenario)]
    if sub.empty:
        return None

    bench = np.nan
    if acc is not None:
        bench = acc.loc[(acc["case"] == case) & (acc["scenario"] == scenario), "mean_abs_dp_bench"].mean()

    figure, axes = plt.subplots(len(DECOMPOSITION_QUANTITIES), len(MODES), sharey="row", squeeze=False,
                                figsize=(5.6 * len(MODES), 3.9 * len(DECOMPOSITION_QUANTITIES)))
    drawn = False
    for i, (quantity, ylabel) in enumerate(DECOMPOSITION_QUANTITIES):
        for j, mode in enumerate(MODES):
            axis = axes[i][j]
            row = sub[(sub["quantity"] == quantity) & (sub["mode"] == mode)]
            reference = bench if quantity == "mean_abs_effect" else None
            if row.empty or not _waterfall(axis, row.iloc[0], reference):
                axis.text(0.5, 0.5, "not available", transform=axis.transAxes,
                          ha="center", va="center", color="grey")
            else:
                drawn = True
            if i == 0:
                note = " (schedules differ between methods)" if mode == OWN else ""
                axis.set_title(MODE_LABEL[mode].capitalize() + note, fontsize=10)
            if j == 0:
                axis.set_ylabel(ylabel)

    if not drawn:
        plt.close(figure)
        return None
    figure.suptitle(f"2x2 decomposition (blocks x coupling): {_day_title(ctx, case)}, "
                    f"{_power_label(sub['scenario'].map(lambda s: int(s.rsplit('_', 1)[1])).iloc[0] * cfg.ORDER_POWER_MW).replace(chr(10), ', ')}",
                    fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    return figure


@plot("decomposition_waterfall")
def plot_decomposition_waterfall(ctx: ReportContext) -> None:
    """Waterfall of M and MAE from shift to blocks_coupling; main figure plus appendix figures."""
    dec = _load_table(ctx, "rq2_decomposition", ["case", "mode", "scenario", "quantity", "shift",
                                                "blocks_effect", "coupling_effect", "interaction",
                                                "blocks_coupling"])
    if dec is None:
        return
    acc = _load_table(ctx, "rq1_accuracy", ["case", "scenario", "mean_abs_dp_bench"])

    targets = [(WATERFALL_CASE, WATERFALL_SCENARIO, "methods")]
    if WATERFALL_APPENDIX:
        seen = dec[["case", "scenario"]].drop_duplicates()
        targets += [(c, s, "methods/appendix") for c, s in zip(seen["case"], seen["scenario"])
                    if (c, s) != (WATERFALL_CASE, WATERFALL_SCENARIO)]

    for case, scenario, folder in targets:
        figure = _decomposition_figure(ctx, dec, acc, case, scenario)
        if figure is None:
            logger.info("Waterfall skipped for %s/%s: not all four methods available.", case, scenario)
            continue
        ctx.save(figure, folder, f"decomposition_{case}_{scenario}.png")


# =============================================================================
# Fig. 14: price duration curves
# =============================================================================
@plot("price_duration_curves")
def plot_price_duration_curves(ctx: ReportContext) -> None:
    """Highest prices of the day for n = 0..N: benchmark (solid) and simulator (dashed, fixed dispatch)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if ctx.bench.empty:
        return
    cases = [c for c in CAPACITY_CASES if c in set(ctx.bench["case"])]
    if not cases:
        logger.info("Plot 'price_duration_curves' skipped: no capacity case in the benchmark series.")
        return

    multiples = sorted({float(cfg.SPIKE_N_STD),
                        *(float(k) for k in getattr(cfg, "SPIKE_SENSITIVITY_N_STDS", ()))})
    empty_sim = pd.DataFrame(columns=["storage_order_count", "price"])

    figure, axes = plt.subplots(1, len(cases), squeeze=False, figsize=(6.4 * len(cases), 5.0))
    for axis, case in zip(axes[0], cases):
        bench = ctx.bench[ctx.bench["case"] == case]
        base = bench.loc[bench["scenario"] == NO, "price"].dropna()
        if base.empty:
            continue
        mean, std = base.mean(), base.std(ddof=cfg.SPIKE_STD_DDOF)

        sim = empty_sim
        if not ctx.sim.empty:
            sim = ctx.sim[(ctx.sim["case"] == case) & (ctx.sim["method"] == PDC_METHOD)
                          & (ctx.sim["mode"] == FIXED)]

        counts = sorted(bench["storage_order_count"].unique())
        colours = plt.get_cmap("viridis")(np.linspace(0.0, 0.85, len(counts)))
        shown = []
        for n, colour in zip(counts, colours):
            for frame, style, width in ((bench, "-", 1.9), (sim, "--", 1.5)):
                series = (frame.loc[frame["storage_order_count"] == n, "price"]
                          .dropna().sort_values(ascending=False).to_numpy())
                if not len(series):
                    continue
                top = max(int(round(PDC_TOP_SHARE * len(series))), 1)
                prices = series[:top]
                hours = np.r_[0.0, (np.arange(top) + 1) * cfg.MTU_HOURS]
                axis.step(hours, np.r_[prices[0], prices], where="pre", color=colour,
                          linestyle=style, linewidth=width)
                shown.append(prices)

        handles = [Line2D([], [], color=colour, linewidth=2,
                          label="No storage" if n == 0 else f"{n * cfg.ORDER_POWER_MW:.0f} MW")
                   for n, colour in zip(counts, colours)]
        handles.append(Line2D([], [], color="0.3", linestyle="-", label="Benchmark"))
        if not sim.empty:
            handles.append(Line2D([], [], color="0.3", linestyle="--",
                                  label=f"Simulator: {PDC_METHOD}, {MODE_LABEL[FIXED]}"))

        for i, k in enumerate(multiples):
            theta = mean + k * std
            style = THRESHOLD_STYLES[i % len(THRESHOLD_STYLES)]
            axis.axhline(theta, color="0.35", linestyle=style, linewidth=1.1)
            handles.append(Line2D([], [], color="0.35", linestyle=style,
                                  label=rf"$\theta$ ($k={k:g}$): {theta:.0f} EUR/MWh"))

        if shown:                         # threshold lines must not stretch the axis
            low = min(p.min() for p in shown)
            high = max(p.max() for p in shown)
            pad = 0.05 * (high - low if high > low else 1.0)
            axis.set_ylim(low - pad, high + pad)
        axis.set_xlim(0.0, PDC_TOP_SHARE * cfg.EXPECTED_MTUS * cfg.MTU_HOURS)
        axis.set_title(_day_title(ctx, case), fontsize=10)
        axis.set_xlabel("Duration with price at or above y [h]")
        axis.set_ylabel("Price [EUR/MWh]")
        axis.grid(alpha=0.3)
        axis.legend(handles=handles, fontsize=7.5, loc="upper right")

    figure.tight_layout()
    ctx.save(figure, "spikes", "price_duration_curves.png")


# =============================================================================
# Fig. 15: spike metrics versus capacity
# =============================================================================
SPIKE_PANELS = (
    ("spike_hours", "Spike duration [h]"),
    ("peak_price", "Peak price [EUR/MWh]"),
    ("mean_exceedance_conditional", "Mean exceedance in spike MTUs [EUR/MWh]"),
)


@plot("spike_metrics")
def plot_spike_metrics(ctx: ReportContext) -> None:
    """Spike hours, peak price and conditional exceedance versus BESS power; one file per dispatch mode."""
    import matplotlib.pyplot as plt

    spikes = _load_table(ctx, "rq3_spikes", ["case", "source", "mode", "storage_power_mw", "spike_threshold",
                                            "n_spike_mtus"] + [c for c, _ in SPIKE_PANELS])
    if spikes is None:
        return
    cases = [c for c in CAPACITY_CASES if c in set(spikes["case"])]
    if not cases:
        logger.info("Plot 'spike_metrics' skipped: no capacity case in rq3_spikes.")
        return

    for mode in MODES:
        figure, axes = plt.subplots(len(SPIKE_PANELS), len(cases), sharex="col", squeeze=False,
                                    figsize=(5.4 * len(cases), 3.3 * len(SPIKE_PANELS)))
        has_methods = False

        for j, case in enumerate(cases):
            of_case = spikes[spikes["case"] == case]
            bench = of_case[of_case["source"] == "benchmark"].sort_values("storage_power_mw")

            for i, (column, ylabel) in enumerate(SPIKE_PANELS):
                axis = axes[i][j]
                axis.plot(bench["storage_power_mw"], bench[column], color=BENCH_COLOR, marker="o",
                          linewidth=2.4, label="Benchmark", zorder=5)
                for method in METHODS:
                    part = of_case[(of_case["source"] == method) & (of_case["mode"] == mode)]
                    if part.empty:
                        continue
                    has_methods = True
                    part = part.sort_values("storage_power_mw")
                    axis.plot(part["storage_power_mw"], part[column], color=METHOD_COLORS[method],
                              marker="o", markersize=4, linewidth=1.5, label=method)

                if column == "peak_price" and bench["spike_threshold"].notna().any():
                    axis.axhline(bench["spike_threshold"].dropna().iloc[0], color="0.4", linestyle=":",
                                 linewidth=1.1, label=r"Threshold $\theta$")
                if column == "mean_exceedance_conditional":
                    for row in bench.itertuples():
                        if np.isfinite(row.mean_exceedance_conditional) and np.isfinite(row.n_spike_mtus):
                            axis.annotate(f"n={int(row.n_spike_mtus)}",
                                          (row.storage_power_mw, row.mean_exceedance_conditional),
                                          textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7)
                    axis.text(0.02, 0.96, "n: benchmark spike MTUs", transform=axis.transAxes,
                              va="top", fontsize=7)
                if column == "spike_hours":
                    axis.set_ylim(bottom=0.0)

                axis.grid(alpha=0.3)
                if j == 0:
                    axis.set_ylabel(ylabel)
                if i == 0:
                    axis.set_title(_day_title(ctx, case), fontsize=10)
                    _order_axis(axis, bench["storage_power_mw"])
                if i == len(SPIKE_PANELS) - 1:
                    axis.set_xlabel("BESS power [MW]")

        if not has_methods:
            plt.close(figure)
            logger.info("Plot 'spike_metrics' skipped for %s: no simulator results.", mode)
            continue

        axes[0][0].legend(fontsize=8)
        figure.suptitle(rf"Spike metrics, {MODE_LABEL[mode]}; $\theta=\mu+{cfg.SPIKE_N_STD:g}\sigma$ of the "
                        "benchmark no-storage price", fontsize=11)
        figure.tight_layout(rect=(0, 0, 1, 0.96))
        ctx.save(figure, "spikes", f"spike_metrics_{mode}.png")


# =============================================================================
# Fig. 16: initial spike set
# =============================================================================
@plot("initial_spike_set")
def plot_initial_spike_set(ctx: ReportContext) -> None:
    """Share of initial benchmark spike MTUs resolved and mean price change on them, per threshold."""
    import matplotlib.pyplot as plt

    tab = _load_table(ctx, "rq3_paired_spike_sensitivity", [
        "case", "method", "mode", "storage_order_count", "threshold_std_multiple", "spike_threshold_usable",
        "n_benchmark_initial_spikes_paired", "n_simulator_initial_spikes_on_benchmark_set",
        "share_benchmark_below_on_initial_spikes", "mean_dp_benchmark_on_initial_spikes",
        "mean_dp_simulator_on_initial_spikes", SPIKE_RESOLVED_COLUMN])
    if tab is None:
        return
    tab = tab[tab["spike_threshold_usable"].astype(bool)].copy()
    tab["storage_power_mw"] = tab["storage_order_count"] * cfg.ORDER_POWER_MW

    rows = ((SPIKE_RESOLVED_COLUMN, "share_benchmark_below_on_initial_spikes",
             "Share of initial spike MTUs below threshold [-]"),
            ("mean_dp_simulator_on_initial_spikes", "mean_dp_benchmark_on_initial_spikes",
             r"Mean price change $\Delta\lambda$ on these MTUs [EUR/MWh]"))

    for case in [c for c in CAPACITY_CASES if c in set(tab["case"])]:
        of_case = tab[tab["case"] == case]
        for k in sorted(of_case["threshold_std_multiple"].unique()):
            sub = of_case[np.isclose(of_case["threshold_std_multiple"], k)]
            n_bench = sub["n_benchmark_initial_spikes_paired"].max()
            if not n_bench > 0:
                logger.info("Initial spike set skipped for %s, k=%g: no benchmark spike MTUs.", case, k)
                continue

            bench = (sub.groupby("storage_power_mw")
                     [[rows[0][1], rows[1][1]]].first().sort_index())
            figure, axes = plt.subplots(len(rows), len(MODES), sharex=True, sharey="row", squeeze=False,
                                        figsize=(5.4 * len(MODES), 7.0))

            for j, mode in enumerate(MODES):
                of_mode = sub[sub["mode"] == mode]
                common = of_mode["n_simulator_initial_spikes_on_benchmark_set"].dropna()
                n_text = (f"{int(common.min())}-{int(common.max())}" if len(common) else "n/a")
                axes[0][j].set_title(f"{MODE_LABEL[mode].capitalize()}\n"
                                     f"n(benchmark) = {int(n_bench)}, n(simulator, common set) = {n_text}",
                                     fontsize=9)

                for i, (sim_column, bench_column, ylabel) in enumerate(rows):
                    axis = axes[i][j]
                    axis.plot(bench.index, bench[bench_column], color=BENCH_COLOR, marker="o",
                              linewidth=2.4, label="Benchmark", zorder=5)
                    for method in METHODS:
                        part = of_mode[of_mode["method"] == method].sort_values("storage_power_mw")
                        if part.empty:
                            continue
                        axis.plot(part["storage_power_mw"], part[sim_column], color=METHOD_COLORS[method],
                                  marker="o", markersize=4, linewidth=1.5, label=method)
                    if i == 0:
                        axis.set_ylim(-0.05, 1.05)
                    else:
                        axis.axhline(0.0, color="black", linewidth=0.8)
                    axis.grid(alpha=0.3)
                    if j == 0:
                        axis.set_ylabel(ylabel)
                    if i == len(rows) - 1:
                        axis.set_xlabel("BESS power [MW]")
                if j == 0:
                    _order_axis(axes[0][j], bench.index)

            primary = " (primary)" if np.isclose(k, cfg.SPIKE_N_STD) else ""
            axes[0][0].legend(fontsize=8)
            figure.suptitle(rf"Initial benchmark spike set: {_day_title(ctx, case)}, "
                            rf"$\theta=\mu+{k:g}\sigma${primary}", fontsize=11)
            figure.tight_layout(rect=(0, 0, 1, 0.95))
            ctx.save(figure, "spikes", f"initial_spike_set_{case}_k{k:g}.png")


# =============================================================================
# Tables (none yet). Example:
#
# @report_table("rq1_summary")
# def rq1_summary(ctx: ReportContext) -> pd.DataFrame:
#     table = ctx.analysis.get("rq1_accuracy", pd.DataFrame())
#     return table[["case", "method", "scenario", "mae_p1", "mae_dp"]]
# =============================================================================


# =============================================================================
# Entry point
# =============================================================================
def run_reporting(
    results: dict | None = None,
    analysis_tables: dict | None = None,
    only=None,
) -> list[Path]:
    """
    Create all enabled plots and tables. Returns the written files.

    results=None reads the standardised CSV files. analysis_tables=None reads
    the CSV files of the analysis stage if they exist.
    """
    import matplotlib

    matplotlib.use("Agg")

    results = results if results is not None else read_standardised()

    if analysis_tables is None:
        analysis_tables = {}
        folder = Path(cfg.ANALYSIS_DIR)
        if folder.exists():
            analysis_tables = {p.stem: pd.read_csv(p) for p in folder.glob("*.csv")}

    ctx = build_context(results, analysis_tables)

    for name, function in PLOTS.items():
        if name in cfg.REPORT_DISABLED_PLOTS or (only is not None and name not in only):
            continue
        logger.info("Report plot '%s'.", name)
        function(ctx)

    for name, function in REPORT_TABLES.items():
        if name in cfg.REPORT_DISABLED_TABLES or (only is not None and name not in only):
            continue
        logger.info("Report table '%s'.", name)
        frame = function(ctx)
        if frame is None or frame.empty:
            continue
        folder = ctx.out_dir / "tables"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f"{_safe(name)}.csv"
        frame.to_csv(path, index=False)
        ctx.written.append(path)

    logger.info("Reporting finished: %s files written to %s.", len(ctx.written), ctx.out_dir)
    return ctx.written
