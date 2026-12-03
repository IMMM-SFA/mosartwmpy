"""Tests for optional ``[thermal]`` neural-operator adapters (GeoThermalOperator & RiverThermalGNO)."""

from __future__ import annotations

import datetime
import importlib.resources
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import yaml

from mosartwmpy import Model
from mosartwmpy.grid.grid import Grid

try:
    import thermal  # noqa: F401
    import torch  # noqa: F401

    HAS_THERMAL_ML = True
except ImportError:
    HAS_THERMAL_ML = False


@unittest.skipUnless(HAS_THERMAL_ML, "optional [thermal] dependencies not installed")
class HeatMLOperatorsTest(unittest.TestCase):
    """Verify pretrained 8x8 GeoThermalOperator and Upper Illinois RiverThermalGNO inside Model."""

    TESTS = importlib.resources.files("mosartwmpy").joinpath("tests")
    GRID_FILE = str(TESTS.joinpath("grid.zip"))

    def test_geothermal_8x8_and_river_gno_hybrid_model_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "simulation": {
                    "name": "heat_ml_hybrid",
                    "start_date": datetime.date(1981, 1, 1),
                    "end_date": datetime.date(1981, 1, 2),
                    "output_path": tmpdir,
                    "log_to_std_out": False,
                    "log_to_file": False,
                },
                "runoff": {"path": str(self.TESTS.joinpath("runoff_1981_01_01.nc"))},
                "water_management": {
                    "demand": {
                        "path": str(self.TESTS.joinpath("demand_1981_01_01.nc")),
                        "farmer_abm": {"enabled": False},
                    },
                    "reservoirs": {
                        "parameters": {"path": str(self.TESTS.joinpath("reservoirs.nc"))},
                        "dependencies": {
                            "path": str(self.TESTS.joinpath("dependency_database.parquet"))
                        },
                        "streamflow": {"path": str(self.TESTS.joinpath("mean_flow.parquet"))},
                        "demand": {"path": str(self.TESTS.joinpath("mean_demand.parquet"))},
                    },
                },
                "heat": {
                    "enabled": True,
                    "two_way_coupling": True,
                    "pond_model": "geothermal_operator",
                    "river_model": "gno_hybrid",
                    "meteorology": {
                        "format": "complex_table",
                        "path": None,
                        "delta_air_temp_c": 2.0,
                    },
                    "output": {"write_complex_timeseries": False},
                },
            }
            cfg_path = Path(tmpdir) / "ml_config.yaml"
            cfg_path.write_text(yaml.safe_dump(config))

            model = Model()
            model.initialize(str(cfg_path), grid=Grid.from_files(self.GRID_FILE))
            try:
                self.assertIsNotNone(model.heat.geo_adapter)
                self.assertIsNotNone(model.heat.gno_adapter)
                self.assertGreater(len(model.heat.geo_adapter.matched_fleet_idx), 70)
                self.assertGreater(len(model.heat.gno_adapter.corridor_cells), 0)

                t0 = time.perf_counter()
                model.update()
                model.update()
                elapsed = time.perf_counter() - t0
                self.assertLess(elapsed, 30.0)

                # Verify 8x8 sub-grid plumes produced with physically bounded intake <= hotspot
                plumes = model.heat.last_subgrid_plumes
                self.assertGreater(len(plumes), 70)
                self.assertIn("CPLX_IL_06022", plumes)  # Braidwood
                self.assertEqual(plumes["CPLX_IL_06022"].shape, (8, 8))

                k_bw = model.heat.fleet.complex_ids.index("CPLX_IL_06022")
                self.assertTrue(np.isfinite(model.heat.t_pond_intake_c[k_bw]))
                self.assertGreaterEqual(
                    model.heat.t_pond_hotspot_c[k_bw],
                    model.heat.t_pond_intake_c[k_bw],
                )

                # Verify showcase 64x64 vs 8x8 inference consistency for Braidwood
                show = model.heat.geo_adapter.predict_highres_showcase(
                    "CPLX_IL_06022",
                    model.current_time,
                    model.state,
                    model.heat.t_pond_bulk_c,
                    model.heat.cx_q_reject_mwth,
                    model.heat.cx_k_s_eff,
                )
                self.assertIsNotNone(show)
                self.assertEqual(show["plume_64"].shape, (64, 64))
                self.assertEqual(show["plume_8"].shape, (8, 8))
                self.assertLess(abs(show["p15_64"] - show["p15_8"]), 3.5)

                # Verify GNO residuals stay strictly bounded within +/- 0.5 C/h
                self.assertLessEqual(float(np.max(np.abs(model.heat.gno_residual_c_per_h))), 0.501)
            finally:
                model.finalize()


if __name__ == "__main__":
    unittest.main()
