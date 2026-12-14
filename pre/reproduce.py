"""Run the experiments for the confined spring network article from any directory."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENV = dict(
    os.environ,
    PYTHONDONTWRITEBYTECODE="1",
    OPENBLAS_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)


def run(script, *args, computed=False):
    print(f"\nRunning {script}.py {' '.join(args)}", flush=True)
    subprocess.run(
        [sys.executable, str(ROOT / "src" / (script + ".py")), *args],
        cwd=ROOT,
        check=True,
        env=dict(ENV, PLOT_RERUN=str(int(computed))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        nargs="?",
        default="verify",
        choices=("verify", "figures", "networks", "all"),
        help="Check the archive, redraw from saved results, repeat Figure 6, "
        "or repeat all calculations and figures.",
    )
    args = parser.parse_args()
    run("check_results")
    if args.task == "verify":
        return
    if args.task == "all":
        for script in ("fixed_graph_contacts", "wall_response", "geometry", "spatial"):
            run(script)
    if args.task in ("networks", "all"):
        run("networks")
        opts = ("--networks-only",) if args.task == "networks" else ()
        run("check_results", *opts, computed=True)
    plots = ["plot_networks"]
    if args.task != "networks":
        plots.extend(("plot_regimes", "plot_response", "plot_results"))
    for script in plots:
        run(script, computed=args.task != "figures")
    print("\nFigures written to", ROOT / "output" / "figures")


if __name__ == "__main__":
    main()
