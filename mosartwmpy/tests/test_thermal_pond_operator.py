"""Tests for the optional ``[thermal]`` ``ThermalPondOperator`` v2 diurnal adapter."""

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
class ThermalPondOperatorTest(unittest.TestCase):
    """Verify pretrained 8x8 diurnal ``ThermalPondOperator`` v2 inside ``mosartwmpy.Model``."""

    TESTS = importlib.resources.files("mosartwmpy").joinpath("tests")
    GRID_FILE = str(TESTS.joinpath("grid.zip"))

    def _build_config(self, tmpdir: str, name: str, tp_cfg: dict) -> str:
        config = {
            "simulation": {
                "name": name,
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
            "thermal_pond": tp_cfg,
        }
        cfg_path = Path(tmpdir) / f"{name}.yaml"
        cfg_path.write_text(yaml.safe_dump(config))
        return str(cfg_path)

    def test_thermal_pond_operator_v2_8x8_and_64x64_model_run(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = self._build_config(
                tmpdir,
                "thermal_pond_v2_ml",
                {
                    "enabled": True,
                    "two_way_coupling": True,
                    "pond_model": "thermal_pond_operator",
                    "meteorology": {
                        "format": "complex_table",
                        "path": None,
                        "delta_air_temp_c": 2.0,
                    },
                    "output": {"write_complex_timeseries": False},
                },
            )

            model = Model()
            model.initialize(cfg_path, grid=Grid.from_files(self.GRID_FILE))
            try:
                adapter = model.thermal_pond.pond_adapter
                self.assertIsNotNone(adapter)
                self.assertEqual(model.thermal_pond.active_pond_model, "thermal_pond_operator")
                self.assertEqual(adapter.forcing_dim, 40)
                self.assertEqual(adapter.n_params, 28064)
                self.assertIn("ecostress-c2", adapter.sensors)
                self.assertIn("epacamd-cems-hourly-hybrid_tau", adapter.operational_forcing)
                self.assertGreater(len(adapter.matched_fleet_idx), 70)

                t0 = time.perf_counter()
                model.update()
                model.update()
                elapsed = time.perf_counter() - t0
                self.assertLess(elapsed, 30.0)

                # Verify 8x8 sub-grid plumes produced with physically bounded intake <= hotspot
                plumes = model.thermal_pond.last_subgrid_plumes
                self.assertGreater(len(plumes), 70)
                self.assertIn("CPLX_IL_06022", plumes)  # Braidwood
                self.assertEqual(plumes["CPLX_IL_06022"].shape, (8, 8))

                k_bw = model.thermal_pond.fleet.complex_ids.index("CPLX_IL_06022")
                self.assertTrue(np.isfinite(model.thermal_pond.t_pond_intake_c[k_bw]))
                self.assertGreaterEqual(
                    model.thermal_pond.t_pond_hotspot_c[k_bw],
                    model.thermal_pond.t_pond_intake_c[k_bw],
                )

                # Verify showcase 64x64 vs 8x8 inference consistency for Braidwood
                show = adapter.predict_highres_showcase(
                    "CPLX_IL_06022",
                    model.current_time,
                    model.state,
                    model.thermal_pond.t_pond_bulk_c,
                    model.thermal_pond.cx_q_reject_mwth,
                    model.thermal_pond.cx_k_s_eff,
                )
                self.assertIsNotNone(show)
                self.assertEqual(show["plume_64"].shape, (64, 64))
                self.assertEqual(show["plume_8"].shape, (8, 8))
                self.assertLess(abs(show["p15_64"] - show["p15_8"]), 3.5)
                self.assertGreaterEqual(show["local_solar_hour"], 0.0)
                self.assertLess(show["local_solar_hour"], 24.0)
            finally:
                model.finalize()

    def test_auto_mode_and_24h_diurnal_cycle_sensitivity(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg_path = self._build_config(
                tmpdir,
                "thermal_pond_diurnal",
                {
                    "enabled": True,
                    "two_way_coupling": False,
                    "pond_model": "auto",
                    "meteorology": {
                        "read_from_file": False,
                    },
                    "output": {"write_complex_timeseries": False},
                },
            )

            model = Model()
            model.initialize(cfg_path, grid=Grid.from_files(self.GRID_FILE))
            try:
                self.assertEqual(model.thermal_pond.active_pond_model, "thermal_pond_operator")
                adapter = model.thermal_pond.pond_adapter
                self.assertIsNotNone(adapter)
                k_bw = model.thermal_pond.fleet.complex_ids.index("CPLX_IL_06022")

                # Advance 8 x 3-hour steps (full 24h diurnal cycle) pushing synthetic diurnal met via BMI
                # Braidwood lon ~ -88.2 deg => UTC 09:00 ~ 03:00 solar (night), UTC 21:00 ~ 15:00 solar (afternoon)
                intake_series = []
                hotspot_series = []
                n_grid = model.get_grid_size()
                for step in range(8):
                    utc_hr = (step * 3) % 24
                    solar_approx = (utc_hr - 6) % 24
                    sw = (
                        max(0.0, 820.0 * np.sin(np.pi * (solar_approx - 6.0) / 12.0))
                        if 6 <= solar_approx <= 18
                        else 0.0
                    )
                    air = 28.0 + 6.0 * np.sin(2.0 * np.pi * (solar_approx - 9.0) / 24.0)
                    model.set_value("air_temperature", np.full(n_grid, air, dtype=np.float64))
                    model.set_value("relative_humidity", np.full(n_grid, 58.0, dtype=np.float64))
                    model.set_value("wind_speed", np.full(n_grid, 2.8, dtype=np.float64))
                    model.set_value("shortwave_radiation", np.full(n_grid, sw, dtype=np.float64))
                    model.update()
                    intake_series.append(float(model.thermal_pond.t_pond_intake_c[k_bw]))
                    hotspot_series.append(float(model.thermal_pond.t_pond_hotspot_c[k_bw]))

                self.assertTrue(np.all(np.isfinite(intake_series)))
                self.assertTrue(np.all(np.isfinite(hotspot_series)))
                # Diurnal thermal modulation is non-trivial across the 24h cycle
                self.assertGreater(max(hotspot_series) - min(hotspot_series), 0.3)
            finally:
                model.finalize()


if __name__ == "__main__":
    unittest.main()
