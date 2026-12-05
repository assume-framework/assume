# SPDX-License-Identifier: AGPL-3.0-or-later
"""FINAL corrected baseline re-run: steel_base (6 families x 4 years = 24),
study_case base_case_<year> (full year), with ALL validated fixes baked in:
  - lignite efficiency fix + CO2->Ariadne + waste-NaN fix (inputs)
  - storage cross-market: capacity_neg sign fix + aFRR-energy opportunity-cost
    pricing + German D-1 staggered market timing (code + configs)
  - per-interconnector cross-border IMPORT PRICES (exchange_prices_df.csv)
  - NOT included: aFRR-neg capacity for conventional plants (validated -> escalated
    with 87% phantom reserve -> reverted).

steel_base is the canonical no-actor BASE price signal. Outputs -> compressed
tar.gz per scenario in examples/outputs/steel_base/ (run_one skips any already done).
"""
import os, sys, time, argparse
import multiprocessing as mp
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TQDM_DISABLE", "1")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_batch_8cases import run_one, OUTPUTS_ROOT  # noqa: E402
import pandas as pd  # noqa: E402

CASE = "steel_base"
FAMILIES = ["aktuellepolitiken", "fokusH2", "fokusstrom",
            "hohenachfrage", "niedrigenachfrage", "technologiemix"]
YEARS = [2030, 2035, 2040, 2045]
LOG_SUMMARY = OUTPUTS_ROOT / "resim_final_baseline_summary.csv"


def build_jobs():
    return [(CASE, f, y) for f in FAMILIES for y in YEARS]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    jobs = build_jobs()
    if args.list:
        for j in jobs:
            print(j)
        print(f"{len(jobs)} jobs")
        sys.exit(0)

    os.chdir(HERE.parent)
    print(f"=== FINAL baseline re-run: {len(jobs)} steel_base scenarios, "
          f"{args.workers} workers ===", flush=True)
    rows = []
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
            rows.append(row)
            status = "OK" if row["error"] is None else "FAILED"
            print(f"[{i}/{len(jobs)}] {status:7s} {row['name']:30s} "
                  f"{row['sim_seconds']/60:6.1f}min  {row['note']}"
                  + (f"  ERROR: {row['error']}" if row["error"] else ""), flush=True)
            pd.DataFrame(rows).to_csv(LOG_SUMMARY, index=False)

    dt = (time.perf_counter() - t0) / 3600
    ok = sum(1 for r in rows if r["error"] is None)
    print(f"=== DONE: {ok}/{len(jobs)} OK in {dt:.2f}h -> {LOG_SUMMARY} ===", flush=True)
