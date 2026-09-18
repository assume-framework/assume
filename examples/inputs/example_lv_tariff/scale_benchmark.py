# SPDX-FileCopyrightText: ASSUME Developers
#
# SPDX-License-Identifier: AGPL-3.0-or-later

"""How the ``example_lv_tariff`` scenario scales with fleet size and aggregator count.

One study case (``tou_tariff`` by default) is run end to end through
``World.run()`` for every point of a *fleet size x aggregator count* grid.  The
fleet size is the **total** number of vehicles: at three aggregators a
500-vehicle point is three portfolios of ~167, not three of 500, so the physical
system is the same down each column of the grid and the only thing that changes
is how many MILPs it is cut into.

Each point gets its own generated input folder (``generate_inputs.generate``,
same seed, so EV *i* has the same trips at every size) and runs in its own
subprocess, so a point that exhausts memory or hits the timeout does not take the
batch with it.

Timing is reported in two layers, because they do not scale alike:

``run_seconds``
    Wall clock of ``World.run()`` -- markets, agent messaging and the portfolio
    optimisation together.  This is what a user waits for.
``optimize_seconds``
    Time inside :meth:`EVPortfolioStrategy.optimize`, summed over every call by
    every aggregator, split further into Pyomo model building (``build_seconds``)
    and solver time (``solve_seconds``).

Run from anywhere::

    python examples/inputs/example_lv_tariff/scale_benchmark.py
    python examples/inputs/example_lv_tariff/scale_benchmark.py --sizes 1,5,10 --aggregators 1,3
    python examples/inputs/example_lv_tariff/scale_benchmark.py --reuse   # skip finished points
"""

import argparse
import json
import logging
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
# Running the file by path puts this directory on sys.path instead of the
# repository root, so `assume` is not importable without help.
for entry in (str(REPO_ROOT), str(HERE)):
    if entry not in sys.path:
        sys.path.insert(0, entry)

DEFAULT_SIZES = (1, 5, 10, 20, 50, 100, 200, 500)
DEFAULT_AGGREGATORS = (1, 3, 5)
DEFAULT_CASE = "tou_tariff"
DEFAULT_DAYS = 1
RESULT_FILE = "scale_point.json"

#: The two ways the strategy can reach a schedule.  ``lp_first`` is the shipped
#: behaviour -- solve the LP relaxation, re-solve as a MILP only if the relaxed
#: solution actually charges and discharges a vehicle at once.  ``forced_milp``
#: is ``ev_force_milp: true``, which skips the relaxation.
MODES = ("lp_first", "forced_milp")


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------


def build_inputs(target, n_evs, n_aggregators, case, days, mode, seed=42):
    """Write a scenario folder with *n_evs* vehicles spread over *n_aggregators*.

    Everything but the two operator-facing CSVs and ``config.yaml`` comes
    straight from ``generate_inputs.generate``, so the vehicles, their trips, the
    merit order and the household background are the scenario's own.  The
    vehicles are then dealt round-robin to the operators -- round-robin rather
    than in blocks because departure and return times are drawn per vehicle, so
    contiguous blocks would hand one aggregator a systematically different fleet
    from the next.

    ``config.yaml`` is read, the study case is shortened to *days* and given
    ``ev_force_milp`` when *mode* asks for it, and the result is written back
    expanded.  Expanding is safe here because only the requested study case is
    ever loaded from this copy; the scenario's own file keeps its anchors.
    """
    import generate_inputs

    target = Path(target)
    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)
    # The scenario ships four days of profiles.  A longer run needs longer
    # inputs, and one extra day beyond the simulated window so the look-ahead
    # never runs off the end of the data.  The per-vehicle draws are two per
    # vehicle whatever the length, so EV *i* keeps the same trips at every
    # duration.
    start = pd.Timestamp(generate_inputs.START)
    generate_inputs.END = (start + pd.Timedelta(days=days + 1)).strftime(
        "%Y-%m-%d %H:%M"
    )
    generate_inputs.generate(output_dir=target, n_evs=n_evs, seed=seed)

    operators = [f"aggregator_operator_{k}" for k in range(n_aggregators)]
    evs = pd.read_csv(target / "electric_vehicle_units.csv", index_col="name")
    evs["unit_operator"] = [operators[i % n_aggregators] for i in range(len(evs))]
    evs.to_csv(target / "electric_vehicle_units.csv")

    pd.DataFrame(
        [
            {
                "name": name,
                "bidding_EOM": "units_operator_ev",
                "bidding_GridTariff": "units_operator_ev",
            }
            for name in operators
        ]
    ).set_index("name").to_csv(target / "unit_operators.csv")
    pd.DataFrame(
        [{"name": name, "bidding_EOM": "units_operator_ev"} for name in operators]
    ).set_index("name").to_csv(target / "unit_operators_no_tariff.csv")

    config = yaml.safe_load((HERE / "config.yaml").read_text())
    if case not in config:
        raise ValueError(f"unknown study case {case!r}")
    study = config[case]
    start = pd.Timestamp(study["start_date"])
    study["end_date"] = (start + pd.Timedelta(days=days)).strftime("%Y-%m-%d %H:%M")
    if mode == "forced_milp":
        study.setdefault("bidding_strategy_params", {})["ev_force_milp"] = True
    elif mode != "lp_first":
        raise ValueError(f"unknown mode {mode!r}")
    (target / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return target


# ---------------------------------------------------------------------------
# instrumentation
# ---------------------------------------------------------------------------


class _Probe:
    """Wall-clock and size accounting around the portfolio optimisation.

    ``optimize`` is wrapped rather than timed from outside because it is the one
    place the fleet size enters the cost of a market round; everything else in
    the run scales with the number of units and the number of products, not with
    the MILP.
    """

    #: Helper methods of the strategy that are timed individually.  They are all
    #: called from ``calculate_bids`` *outside* ``optimize``, and all of them walk
    #: the whole portfolio, so at large fleet sizes they would otherwise vanish
    #: into an unattributed "overhead" figure.
    HELPERS = ("_horizon_end", "_realised_peak", "_background", "_connection_fees")

    def __init__(self, n_aggregators=1):
        # One market round is one optimize call per aggregator, so the number of
        # aggregators is what turns a list of calls back into rounds.
        self.n_aggregators = n_aggregators
        self.optimize = []
        self.build = []
        self.solve = []
        self.bids = []
        self.helpers = {name: [] for name in self.HELPERS}
        self.relaxed_solves = 0
        self.milp_solves = 0
        self.model_size = None
        self.objectives = []
        # (horizon start, portfolio key, objective) per optimize call.
        self.rounds = []
        self._solve_in_call = 0.0
        self._last_objective = None

    def install(self):
        from assume.strategies.ev_aggregator import EVPortfolioStrategy

        probe = self
        original_optimize = EVPortfolioStrategy.optimize
        original_solve = EVPortfolioStrategy._solve

        def optimize(self, units, start, end, *args, **kwargs):
            started = time.perf_counter()
            probe._solve_in_call = 0.0
            probe._last_objective = None
            try:
                return original_optimize(self, units, start, end, *args, **kwargs)
            finally:
                total = time.perf_counter() - started
                probe.optimize.append(total)
                probe.build.append(total - probe._solve_in_call)
                if probe._last_objective is not None:
                    probe.objectives.append(probe._last_objective)
                    # Key the portfolio by a member rather than by the strategy
                    # object: an aggregator is asked once per market per round,
                    # so calls are neither one-per-round nor in a fixed order.
                    probe.rounds.append(
                        (start, units[0].id if units else None, probe._last_objective)
                    )

        import pyomo.environ as pyo

        def solve(self, model, relaxed):
            if probe.model_size is None:
                probe.model_size = {
                    "variables": model.nvariables(),
                    "constraints": model.nconstraints(),
                }
            started = time.perf_counter()
            try:
                return original_solve(self, model, relaxed)
            finally:
                # The objective of whatever solve ran last in this call is the
                # plan the strategy actually returns, so summing it over the run
                # gives one number that LP-first and forced-MILP must agree on
                # if the relaxation really is tight.
                try:
                    probe._last_objective = float(pyo.value(model.objective))
                except Exception:
                    probe._last_objective = None
                elapsed = time.perf_counter() - started
                probe.solve.append(elapsed)
                probe._solve_in_call += elapsed
                if relaxed:
                    probe.relaxed_solves += 1
                else:
                    probe.milp_solves += 1

        original_bids = EVPortfolioStrategy.calculate_bids

        def calculate_bids(self, *args, **kwargs):
            started = time.perf_counter()
            try:
                return original_bids(self, *args, **kwargs)
            finally:
                probe.bids.append(time.perf_counter() - started)

        EVPortfolioStrategy.optimize = optimize
        EVPortfolioStrategy._solve = solve
        EVPortfolioStrategy.calculate_bids = calculate_bids

        def timed(name, original):
            def wrapper(self, *args, **kwargs):
                started = time.perf_counter()
                try:
                    return original(self, *args, **kwargs)
                finally:
                    probe.helpers[name].append(time.perf_counter() - started)

            return wrapper

        for name in self.HELPERS:
            setattr(
                EVPortfolioStrategy, name, timed(name, getattr(EVPortfolioStrategy, name))
            )

    def first_round_objective(self):
        """Objective of the earliest round, summed over every portfolio.

        Both modes enter round one from the same state, so this is the number
        that has to match if the LP relaxation really is tight.  Later rounds
        inherit committed dispatch and are not comparable across runs.  Repeated
        calls for the same (round, portfolio) solve the same model and agree, so
        collapsing them by key is safe.
        """
        if not self.rounds:
            return None
        first = min(start for start, _, _ in self.rounds)
        by_portfolio = {
            key: value for start, key, value in self.rounds if start == first
        }
        if len(by_portfolio) != self.n_aggregators:
            return None
        return round(sum(by_portfolio.values()), 6)

    def summary(self):
        def stats(name, values):
            if not values:
                return {f"{name}_calls": 0, f"{name}_seconds": 0.0}
            return {
                f"{name}_calls": len(values),
                f"{name}_seconds": round(sum(values), 3),
                f"{name}_mean_ms": round(1000 * statistics.fmean(values), 2),
                f"{name}_median_ms": round(1000 * statistics.median(values), 2),
                f"{name}_max_ms": round(1000 * max(values), 2),
            }

        out = {}
        out.update(stats("bids", self.bids))
        out.update(stats("optimize", self.optimize))
        out.update(stats("solve", self.solve))
        out["build_seconds"] = round(sum(self.build), 3)
        # Work that replays the run so far -- reconstructing battery state, the
        # realised peak -- costs more in the last round than the first, and that
        # shows up as drift between the two ends of the run rather than in any
        # total.  Deciles rather than single rounds, so one slow solve does not
        # decide the answer.
        for name, values in (("optimize", self.optimize), ("build", self.build)):
            if len(values) >= 20:
                width = max(1, len(values) // 10)
                out[f"{name}_first_decile_ms"] = round(
                    1000 * statistics.fmean(values[:width]), 2
                )
                out[f"{name}_last_decile_ms"] = round(
                    1000 * statistics.fmean(values[-width:]), 2
                )
        for name, values in self.helpers.items():
            out[f"{name.strip('_')}_seconds"] = round(sum(values), 3)
        out["relaxed_solves"] = self.relaxed_solves
        out["milp_solves"] = self.milp_solves
        out["model_variables"] = (self.model_size or {}).get("variables")
        out["model_constraints"] = (self.model_size or {}).get("constraints")
        out["objective_total"] = (
            round(sum(self.objectives), 6) if self.objectives else None
        )
        # The sum over a rolling run is a weak equivalence test: two modes that
        # agree on every round's *value* can still pick different optima among
        # ties, dispatch differently and drift apart from round two onwards.
        # Round one starts from identical state in both modes, so its objective
        # is the number that has to match if the relaxation is really tight.
        # It is summed over every aggregator: which of them bids first is up to
        # the agent scheduler, so a single call is not a stable quantity once the
        # fleet is split into portfolios of unequal size.
        out["objective_first"] = self.first_round_objective()
        return out


class _ErrorWatcher(logging.Handler):
    """Count logged errors: an agent that stops scheduling still ends the run 'fine'."""

    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.errors = 0
        self.warnings = 0
        self.warning_samples = []
        self.first_error = None

    def emit(self, record):
        if record.levelno >= logging.ERROR:
            self.errors += 1
            if self.first_error is None:
                self.first_error = f"{record.name}: {record.getMessage()}"
        else:
            self.warnings += 1
            if len(self.warning_samples) < 5:
                self.warning_samples.append(f"{record.name}: {record.getMessage()}")


def peak_rss_mb():
    """Peak resident/working set of this process in MB, or ``None`` if unavailable."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        # argtypes matter here: the pseudo-handle is -1, and without them ctypes
        # passes it as a 32-bit int, which the 64-bit ABI leaves half-undefined
        # and the call quietly fails.
        get_current_process = ctypes.windll.kernel32.GetCurrentProcess
        get_current_process.restype = wintypes.HANDLE
        get_memory_info = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory_info.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(Counters),
            wintypes.DWORD,
        ]
        get_memory_info.restype = wintypes.BOOL

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if not get_memory_info(
            get_current_process(), ctypes.byref(counters), counters.cb
        ):
            return None
        return round(counters.PeakWorkingSetSize / 1024 / 1024, 1)
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# one point
# ---------------------------------------------------------------------------


def run_point(n_evs, n_aggregators, case, workdir, export_csv, days, mode):
    """Run one grid point in this process and return its measurements."""
    from assume import World
    from assume.scenario.loader_csv import load_scenario_folder

    workdir = Path(workdir)
    inputs = workdir / "inputs"
    setup_started = time.perf_counter()
    build_inputs(inputs, n_evs, n_aggregators, case, days, mode)
    generate_seconds = time.perf_counter() - setup_started

    probe = _Probe(n_aggregators)
    probe.install()
    watcher = _ErrorWatcher()
    logging.getLogger().addHandler(watcher)
    try:
        export_path = str(workdir / "csv") if export_csv else ""
        world = World(database_uri=None, export_csv_path=export_path)
        started = time.perf_counter()
        load_scenario_folder(
            world,
            inputs_path=str(inputs.parent),
            scenario=inputs.name,
            study_case=case,
        )
        load_seconds = time.perf_counter() - started
        started = time.perf_counter()
        world.run()
        run_seconds = time.perf_counter() - started
    finally:
        logging.getLogger().removeHandler(watcher)

    result = {
        "n_evs": n_evs,
        "n_aggregators": n_aggregators,
        "evs_per_aggregator": round(n_evs / n_aggregators, 2),
        "case": case,
        "mode": mode,
        "days": days,
        "generate_seconds": round(generate_seconds, 2),
        "load_seconds": round(load_seconds, 2),
        "run_seconds": round(run_seconds, 2),
        "peak_rss_mb": peak_rss_mb(),
        "logged_errors": watcher.errors,
        "logged_warnings": watcher.warnings,
        "warning_samples": watcher.warning_samples,
        "first_error": watcher.first_error,
    }
    result.update(probe.summary())
    # The generated inputs are reproducible from the seed and nothing downstream
    # reads them back, so do not leave a copy per grid point on disk.
    shutil.rmtree(inputs, ignore_errors=True)
    # What the run spent outside the EV strategy altogether: markets, clearing,
    # the other agents and the messaging that carries them.
    result["outside_strategy_seconds"] = round(
        run_seconds - result.get("bids_seconds", 0.0), 2
    )
    return result


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def point_dir(output_dir, case, n_evs, n_aggregators, mode, days):
    return (
        Path(output_dir) / f"{case}_{mode}_{days}d_n{n_evs:04d}_a{n_aggregators}"
    )


def drive(sizes, aggregators, modes, case, output_dir, timeout, reuse, export_csv, days):
    """Run the grid, one subprocess per point, and collect the rows."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    # Fleet size outermost so every aggregator count and mode is measured at the
    # cheap sizes before any of the expensive ones; a batch cut short by a time
    # budget then still holds complete curves up to wherever it stopped.
    for n_evs in sizes:
        for n_aggregators in aggregators:
            if n_aggregators > n_evs:
                continue
            for mode in modes:
                workdir = point_dir(output_dir, case, n_evs, n_aggregators, mode, days)
                target = workdir / RESULT_FILE
                label = f"{n_evs:>4} EV / {n_aggregators} agg / {mode:<11}"
                if reuse and target.exists():
                    rows.append(json.loads(target.read_text()))
                    print(f"{label}: reused", flush=True)
                    continue
                workdir.mkdir(parents=True, exist_ok=True)
                command = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--run-one",
                    "--n-evs",
                    str(n_evs),
                    "--aggregators",
                    str(n_aggregators),
                    "--case",
                    case,
                    "--modes",
                    mode,
                    "--days",
                    str(days),
                    "--workdir",
                    str(workdir),
                ]
                if export_csv:
                    command.append("--export-csv")
                started = time.perf_counter()
                try:
                    completed = subprocess.run(
                        command, timeout=timeout, capture_output=True, text=True
                    )
                except subprocess.TimeoutExpired:
                    row = {
                        "n_evs": n_evs,
                        "n_aggregators": n_aggregators,
                        "case": case,
                        "mode": mode,
                        "days": days,
                        "status": "timeout",
                        "run_seconds": timeout,
                    }
                    rows.append(row)
                    target.write_text(json.dumps(row, indent=2) + "\n")
                    print(f"{label}: TIMEOUT after {timeout:.0f}s", flush=True)
                    continue
                if completed.returncode != 0 or not target.exists():
                    tail = (
                        (completed.stderr or completed.stdout or "").strip().splitlines()
                    )
                    row = {
                        "n_evs": n_evs,
                        "n_aggregators": n_aggregators,
                        "case": case,
                        "mode": mode,
                        "days": days,
                        "status": "failed",
                        "error": tail[-1] if tail else f"exit {completed.returncode}",
                    }
                    rows.append(row)
                    target.write_text(json.dumps(row, indent=2) + "\n")
                    print(f"{label}: FAILED -- {row['error']}", flush=True)
                    continue
                row = json.loads(target.read_text())
                rows.append(row)
                print(
                    f"{label}: {row['run_seconds']:>8.1f}s run "
                    f"({row.get('optimize_seconds', 0):.1f}s optimise, "
                    f"{row.get('solve_seconds', 0):.1f}s solve, "
                    f"{row.get('milp_solves', 0)}/{row.get('solve_calls', 0)} MILP, "
                    f"{row.get('peak_rss_mb')} MB peak) "
                    f"[{time.perf_counter() - started:.0f}s wall]",
                    flush=True,
                )
    frame = pd.DataFrame(rows)
    frame.to_csv(output_dir / "scaling.csv", index=False)
    print(f"\nwrote {output_dir / 'scaling.csv'}")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default=",".join(str(s) for s in DEFAULT_SIZES))
    parser.add_argument(
        "--aggregators", default=",".join(str(a) for a in DEFAULT_AGGREGATORS)
    )
    parser.add_argument(
        "--modes",
        default=",".join(MODES),
        help="lp_first, forced_milp, or both (comma separated)",
    )
    parser.add_argument("--case", default=DEFAULT_CASE)
    parser.add_argument(
        "--days",
        type=int,
        default=DEFAULT_DAYS,
        help="simulated days; the scenario ships with 4, and the cost of a run is "
        "the number of market rounds times the cost of one, so a shorter run "
        "measures the same growth in fleet size for a fraction of the wall clock",
    )
    parser.add_argument(
        "--output-dir", default=str(REPO_ROOT / "examples" / "outputs" / "ev_scaling")
    )
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument(
        "--export-csv",
        action="store_true",
        help="write the simulation's CSV outputs; off by default so disk writing "
        "does not sit inside the measured run time",
    )
    # worker mode
    parser.add_argument("--run-one", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--n-evs", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--workdir", help=argparse.SUPPRESS)
    args = parser.parse_args()

    modes = [m for m in args.modes.split(",") if m]
    unknown = [m for m in modes if m not in MODES]
    if unknown:
        parser.error(f"unknown mode(s): {', '.join(unknown)}")

    if args.run_one:
        result = run_point(
            args.n_evs,
            int(args.aggregators),
            args.case,
            args.workdir,
            args.export_csv,
            args.days,
            modes[0],
        )
        result["status"] = "ok"
        (Path(args.workdir) / RESULT_FILE).write_text(
            json.dumps(result, indent=2) + "\n"
        )
        return

    drive(
        sizes=[int(s) for s in args.sizes.split(",") if s],
        aggregators=[int(a) for a in args.aggregators.split(",") if a],
        modes=modes,
        case=args.case,
        output_dir=args.output_dir,
        timeout=args.timeout,
        reuse=args.reuse,
        export_csv=args.export_csv,
        days=args.days,
    )


if __name__ == "__main__":
    main()
