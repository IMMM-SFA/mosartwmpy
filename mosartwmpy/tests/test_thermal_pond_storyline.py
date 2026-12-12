"""Headless smoke test verifying the With-vs-Without ThermalPondOperator storyline generator."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from mosartwmpy.thermal_pond.storyline import generate_thermal_storyline

try:
    import thermal  # noqa: F401
    import torch  # noqa: F401

    HAS_THERMAL_ML = True
except ImportError:
    HAS_THERMAL_ML = False


class ThermalPondStorylineTest(unittest.TestCase):
    """Ensure all 4 cooling-pond storyline figures, metrics JSON, and Markdown report render cleanly."""

    def test_storyline_pipeline_generates_all_figures_and_report(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fig_dir = Path(tmpdir) / "figures"
            report_path = Path(tmpdir) / "THERMAL_STORYLINE.md"
            metrics = generate_thermal_storyline(
                output_dir=fig_dir,
                report_path=report_path,
                n_steps=2,
                include_ml=HAS_THERMAL_ML,
            )

            self.assertEqual(len(metrics["figures"]), 4)
            for fp in metrics["figures"]:
                p = Path(fp)
                self.assertTrue(p.exists(), f"Missing storyline figure: {p}")
                self.assertGreater(p.stat().st_size, 25_000)

            self.assertTrue((fig_dir / "storyline_metrics.json").exists())
            self.assertTrue(report_path.exists())
            text = report_path.read_text(encoding="utf-8")
            self.assertIn("Act 1", text)
            self.assertIn("Act 3", text)
            self.assertIn("ThermalPondOperator", text)

            # Physical sign sanity checks from live storyline runs
            self.assertGreater(metrics["severe_summary"]["total_derate_gw"], 5.0)
            self.assertGreater(
                metrics["act3"]["severe_rc_loss_pct"],
                metrics["act3"]["severe_oc_loss_pct"],
            )


if __name__ == "__main__":
    unittest.main()
