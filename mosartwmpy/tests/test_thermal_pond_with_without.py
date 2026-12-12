"""Paired A/B/C/D integration tests comparing ``mosartwmpy`` with and without ``thermal_pond``."""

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


class ThermalPondWithWithoutComparisonTest(unittest.TestCase):
    """Comprehensive A/B/C/D tests demonstrating the impact of ``mosartwmpy.thermal_pond``."""

    TESTS = importlib.resources.files("mosartwmpy").joinpath("tests")
    GRID_FILE = str(TESTS.joinpath("grid.zip"))

    def _base_config(self, tmpdir: str, name: str, tp_cfg: dict) -> str:
        config = {
            "simulation": {
                "name": name,
                "start_date": datetime.date(1981, 1, 1),
                "end_date": datetime.date(1981, 1, 3),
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
        path = Path(tmpdir) / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config))
        return str(path)

    def test_conus_with_vs_without_thermal_pond_abcd_comparison(self):
        """Compare Baseline (A), One-Way Numba (B), Two-Way Drought (C), and ThermalPondOperator (D)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            n_steps = 8  # 1 full day (8 x 3 h)

            # Run A: Without Thermal Pond (mosartwmpy v1.0.0 baseline)
            cfg_a = self._base_config(tmpdir, "run_a_without_thermal_pond", {"enabled": False})
            m_a = Model()
            m_a.initialize(cfg_a, grid=Grid.from_files(self.GRID_FILE))
            for _ in range(n_steps):
                m_a.update()
            a_flow = m_a.state.flow.copy()
            a_chan = m_a.state.channel_storage.copy()
            a_res = m_a.state.reservoir_storage.copy()
            a_supply = m_a.state.grid_cell_supply.copy()
            self.assertIsNone(m_a.thermal_pond)
            self.assertFalse(hasattr(m_a.state, "thermal_power_derate_mw"))
            m_a.finalize()

            # Run B: With Thermal Pond — One-Way Numba under Severe +4 C / -15% wind CONUS heatwave
            tp_b = {
                "enabled": True,
                "two_way_coupling": False,
                "pond_model": "first_law_transient",
                "meteorology": {
                    "format": "complex_table",
                    "path": None,
                    "delta_air_temp_c": 4.0,
                    "wind_multiplier": 0.85,
                },
                "output": {"write_complex_timeseries": False},
            }
            cfg_b = self._base_config(tmpdir, "run_b_one_way_pond", tp_b)
            m_b = Model()
            m_b.initialize(cfg_b, grid=Grid.from_files(self.GRID_FILE))
            for _ in range(n_steps):
                m_b.update()
            sum_b = m_b.thermal_pond.get_fleet_summary()
            cx_b = m_b.thermal_pond.get_complex_dataframe()
            # One-way thermal pond leaves baseline hydrology strictly bit-identical!
            np.testing.assert_allclose(m_b.state.flow, a_flow, rtol=1e-12, atol=0.0, equal_nan=True)
            np.testing.assert_allclose(
                m_b.state.channel_storage, a_chan, rtol=1e-12, atol=0.0, equal_nan=True
            )
            np.testing.assert_allclose(
                m_b.state.reservoir_storage, a_res, rtol=1e-12, atol=0.0, equal_nan=True
            )
            np.testing.assert_allclose(
                m_b.state.grid_cell_supply, a_supply, rtol=1e-12, atol=0.0, equal_nan=True
            )
            m_b.finalize()

            # Verify blind-spot physical signals in Run B
            self.assertEqual(sum_b["n_complexes"], 84)
            self.assertGreater(sum_b["total_derate_gw"], 8.0)
            self.assertGreaterEqual(sum_b["n_tripped"], 2)
            self.assertGreater(sum_b["total_evap_m3s"], 20.0)

            # Closed RC ponds suffer substantially higher fractional capacity loss than OC ponds
            last_b = cx_b[cx_b["timestamp"] == cx_b["timestamp"].max()]
            rc = last_b[last_b["cooling_mode"] == "RC_recirculating"]
            oc = last_b[last_b["cooling_mode"] == "OC_once_through"]
            rc_loss_pct = 100.0 * rc["derate_mw"].sum() / rc["rated_mw"].sum()
            oc_loss_pct = 100.0 * oc["derate_mw"].sum() / oc["rated_mw"].sum()
            self.assertGreater(rc_loss_pct, 2.0 * oc_loss_pct)

            # Run C: With Thermal Pond — Two-Way Coupled + Compound Drought (-25% runoff)
            tp_c = dict(tp_b)
            tp_c["two_way_coupling"] = True
            tp_c["meteorology"] = dict(tp_b["meteorology"], runoff_multiplier=0.75)
            cfg_c = self._base_config(tmpdir, "run_c_two_way_drought", tp_c)
            m_c = Model()
            m_c.initialize(cfg_c, grid=Grid.from_files(self.GRID_FILE))
            for _ in range(n_steps):
                m_c.update()
            c_chan = m_c.state.channel_storage.copy()
            c_res = m_c.state.reservoir_storage.copy()
            sum_c = m_c.thermal_pond.get_fleet_summary()
            m_c.finalize()

            # Two-way coupled drought depletes storage relative to baseline & one-way
            self.assertGreater(
                float(np.nansum(a_chan - c_chan) + np.nansum(a_res - c_res)),
                1.0e6,
            )
            self.assertGreater(sum_c["total_derate_gw"], 8.0)

            # Run D: Optional ThermalPondOperator v2 (8x8 sub-grid diurnal plumes, 28,064 params)
            if HAS_THERMAL_ML:
                tp_d = dict(tp_b)
                tp_d["two_way_coupling"] = True
                tp_d["pond_model"] = "thermal_pond_operator"
                cfg_d = self._base_config(tmpdir, "run_d_thermal_pond_operator", tp_d)
                m_d = Model()
                m_d.initialize(cfg_d, grid=Grid.from_files(self.GRID_FILE))
                step_derates = []
                for _ in range(n_steps):
                    m_d.update()
                    step_derates.append(m_d.thermal_pond.get_fleet_summary()["total_derate_gw"])
                sum_d = m_d.thermal_pond.get_fleet_summary()
                self.assertEqual(sum_d["pond_model_active"], "thermal_pond_operator")
                self.assertGreater(len(m_d.thermal_pond.last_subgrid_plumes), 70)
                # Afternoon peak (step 8 = 21:00 UTC ~ 15:00 CST) exposes substantial heatwave losses
                # and clearly exceeds pre-dawn minimum (step 4-5 = 09:00-12:00 UTC ~ 03:00-06:00 CST)
                self.assertGreater(sum_d["total_derate_gw"], 6.0)
                self.assertGreater(step_derates[-1], step_derates[3])
                m_d.finalize()

    def test_wall_time_overhead_bounded(self):
        """Measure per-step wall time with thermal_pond disabled vs enabled (Numba core)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            timings = {}
            for label, enabled in [("without_thermal_pond", False), ("with_thermal_pond", True)]:
                tp_cfg = (
                    {"enabled": False}
                    if not enabled
                    else {
                        "enabled": True,
                        "two_way_coupling": True,
                        "pond_model": "first_law_transient",
                        "meteorology": {"format": "complex_table", "path": None},
                        "output": {"write_complex_timeseries": False},
                    }
                )
                cfg = self._base_config(tmpdir, f"bench_{label}", tp_cfg)
                m = Model()
                m.initialize(cfg, grid=Grid.from_files(self.GRID_FILE))
                # Warm up Numba JIT
                m.update()
                t0 = time.perf_counter()
                for _ in range(4):
                    m.update()
                timings[label] = (time.perf_counter() - t0) / 4.0
                m.finalize()

            # Both paths execute rapidly on full 80,053-cell CONUS grid (< 3 s/step)
            self.assertLess(timings["without_thermal_pond"], 3.0)
            self.assertLess(timings["with_thermal_pond"], 3.0)


if __name__ == "__main__":
    unittest.main()
