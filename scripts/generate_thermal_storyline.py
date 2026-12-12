"""CLI runner to generate the 3-act With-vs-Without ThermalPondOperator storyline figures and report."""

from __future__ import annotations

import argparse
from pathlib import Path

from mosartwmpy.thermal_pond.storyline import generate_thermal_storyline


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate 4 storyline figures and Markdown report comparing mosartwmpy "
            "with and without mosartwmpy.thermal_pond."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("docs/figures"),
        help="Directory where storyline PNG figures and JSON metrics will be written.",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path("docs/THERMAL_STORYLINE.md"),
        help="Output path for the narrative Markdown storyline report.",
    )
    parser.add_argument(
        "--n-steps",
        type=int,
        default=8,
        help="Number of 3-hour CONUS timesteps per scenario (default: 8 = 1 full day).",
    )
    parser.add_argument(
        "--no-ml",
        action="store_true",
        help="Skip optional [thermal] ThermalPondOperator v2 run.",
    )
    args = parser.parse_args()

    metrics = generate_thermal_storyline(
        output_dir=args.output_dir,
        report_path=args.report_path,
        n_steps=args.n_steps,
        include_ml=not args.no_ml,
    )
    sev = metrics["severe_summary"]
    perf = metrics["perf"]
    print(f"Generated {len(metrics['figures'])} storyline figures in {args.output_dir}")
    print(f"Wrote narrative report to {args.report_path}")
    print(
        f"Severe (+4 C, -25% Q): {sev['total_derate_gw']:.2f} GW lost "
        f"({sev['n_tripped']} trips), evap={sev['total_evap_m3s'] + sev['total_water_deficit_m3s']:.1f} m3/s"
    )
    print(
        f"Wall time: without={perf['ms_without_thermal']:.1f} ms/step, "
        f"numba_2w={perf['ms_with_thermal_numba']:.1f} ms/step, "
        f"ml_2w={perf['ms_with_thermal_ml']:.1f} ms/step ({perf['ml_overhead_pct']:+.1f}%)"
    )


if __name__ == "__main__":
    main()
