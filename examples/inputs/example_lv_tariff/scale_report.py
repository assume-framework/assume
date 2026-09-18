# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Turn ``scale_benchmark.py``'s ``scaling.csv`` into tables and fitted exponents.

Reports, per aggregator count, the wall clock of the run and where it went, fits
``t ~ n^k`` by least squares on the logs so the growth rate is a number rather
than an impression, and puts the two solve modes side by side.

The fit runs over the points at ``FIT_FROM`` vehicles or more.  The smallest runs
are dominated by a fixed per-solve cost that has nothing to do with the fleet --
constructing the solver, handing over the model -- and including them drags every
exponent towards zero.

The LP/MILP comparison has two halves, and they answer different questions:

* ``forced_milp / lp_first`` on time is what solving the relaxation first buys.
* ``objective_first`` is whether the two modes agree on the *answer*.  It is the
  first round's objective, not the sum over the run: both modes start round one
  from the same state, whereas later rounds inherit whatever dispatch was
  committed, so two modes that value every round identically can still drift
  apart by choosing differently among ties.

Usage::

    python examples/inputs/example_lv_tariff/scale_report.py
    python examples/inputs/example_lv_tariff/scale_report.py --csv path/to/scaling.csv
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
DEFAULT_CSV = REPO_ROOT / "examples" / "outputs" / "ev_scaling" / "scaling.csv"

#: Points below this fleet size are excluded from the exponent fits; see the
#: module docstring.
FIT_FROM = 10


def ok_rows(frame):
    """Only the points that actually completed."""
    if "status" not in frame:
        return frame
    return frame[frame.status == "ok"].copy()


def exponent(sizes, values):
    """Least-squares slope of log(values) against log(sizes), or ``nan``."""
    pairs = [
        (s, v)
        for s, v in zip(sizes, values)
        if s >= FIT_FROM and v is not None and not pd.isna(v) and v > 0
    ]
    if len(pairs) < 3:
        return float("nan")
    x = np.log([s for s, _ in pairs])
    y = np.log([v for _, v in pairs])
    return float(np.polyfit(x, y, 1)[0])


def grid(frame, column, title, fmt="{:.1f}"):
    """Markdown table of *column*, fleet size down and aggregator count across."""
    lines = [f"### {title}", ""]
    aggregators = sorted(frame.n_aggregators.unique())
    lines.append("| EVs | " + " | ".join(f"{a} agg" for a in aggregators) + " |")
    lines.append("|" + "---|" * (len(aggregators) + 1))
    for n in sorted(frame.n_evs.unique()):
        cells = []
        for a in aggregators:
            row = frame[(frame.n_evs == n) & (frame.n_aggregators == a)]
            if row.empty:
                cells.append("--")
                continue
            row = row.iloc[0]
            if row.get("status", "ok") != "ok":
                cells.append(str(row.get("status")))
                continue
            value = row.get(column)
            cells.append("--" if pd.isna(value) else fmt.format(value))
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def exponents(frame, metrics):
    """Fitted growth exponent of each metric, per aggregator count."""
    lines = [f"### Fitted exponents, t ~ n^k, fitted over n >= {FIT_FROM}", ""]
    aggregators = sorted(frame.n_aggregators.unique())
    lines.append("| metric | " + " | ".join(f"{a} agg" for a in aggregators) + " |")
    lines.append("|" + "---|" * (len(aggregators) + 1))
    for column, label in metrics:
        cells = []
        for a in aggregators:
            subset = frame[frame.n_aggregators == a].sort_values("n_evs")
            k = exponent(subset.n_evs.tolist(), subset.get(column, pd.Series()).tolist())
            cells.append("--" if math.isnan(k) else f"{k:.2f}")
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines.append("")
    return lines


def lp_versus_milp(frame):
    """Cost and agreement of forcing the MILP instead of relaxing first."""
    lines = ["## LP relaxation first versus forced MILP", ""]
    lp = frame[frame["mode"] == "lp_first"]
    milp = frame[frame["mode"] == "forced_milp"]
    if lp.empty or milp.empty:
        return lines + ["Both modes are needed for this comparison.", ""]

    keys = ["n_evs", "n_aggregators"]
    merged = lp.merge(milp, on=keys, suffixes=("_lp", "_milp"))
    merged["run_ratio"] = merged.run_seconds_milp / merged.run_seconds_lp
    merged["solve_ratio"] = merged.solve_seconds_milp / merged.solve_seconds_lp
    merged["objective_gap"] = (
        merged.objective_first_milp - merged.objective_first_lp
    ).abs()

    lines += grid(
        merged.assign(n_aggregators=merged.n_aggregators),
        "solve_ratio",
        "Solver time, forced MILP / LP first",
        fmt="{:.2f}x",
    )
    lines += grid(merged, "run_ratio", "Whole run, forced MILP / LP first", fmt="{:.2f}x")

    worst = merged.objective_gap.max()
    lines += [
        "### Do the two modes agree on the answer?",
        "",
        f"Largest absolute difference in the first round's objective: **{worst:.3g}** "
        f"EUR over {len(merged)} points.",
        "",
    ]
    drift = (merged.objective_total_milp - merged.objective_total_lp).abs().max()
    lines += [
        f"Largest difference in the objective summed over the whole run: "
        f"**{drift:.3g}** EUR.  A gap here with none above is tie-breaking, not "
        "disagreement: the modes value round one identically but can pick "
        "different schedules among equal-cost optima, and every later round "
        "inherits the dispatch that was committed.",
        "",
    ]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    args = parser.parse_args()

    frame = pd.read_csv(args.csv)
    if "mode" not in frame:
        frame["mode"] = "lp_first"
    done = ok_rows(frame)

    lines = []
    for mode in ("lp_first", "forced_milp"):
        subset = frame[frame["mode"] == mode]
        if subset.empty:
            continue
        title = (
            "LP relaxation first (shipped behaviour)"
            if mode == "lp_first"
            else "Forced MILP (ev_force_milp: true)"
        )
        lines += [f"## {title}", ""]
        lines += grid(subset, "run_seconds", "Wall clock of World.run(), seconds")
        lines += grid(subset, "solve_seconds", "of which: HiGHS, seconds")
        lines += grid(subset, "build_seconds", "of which: building the model, seconds")
        lines += grid(
            subset,
            "outside_strategy_seconds",
            "of which: markets and messaging, seconds",
        )
        lines += grid(subset, "peak_rss_mb", "Peak memory, MB", fmt="{:.0f}")
        lines += grid(subset, "solve_mean_ms", "Mean time per solve, ms", fmt="{:.0f}")
        lines += grid(
            subset, "model_variables", "Variables in the first model", fmt="{:.0f}"
        )
        lines += exponents(
            ok_rows(subset),
            [
                ("run_seconds", "whole run"),
                ("solve_seconds", "HiGHS"),
                ("build_seconds", "model building"),
                ("outside_strategy_seconds", "markets and messaging"),
                ("peak_rss_mb", "peak memory"),
            ],
        )

    lines += lp_versus_milp(done)

    text = "\n".join(lines)
    print(text)
    target = Path(args.csv).parent / "scaling_report.md"
    target.write_text(text)
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
