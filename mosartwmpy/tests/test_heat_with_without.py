"""Paired A/B/C/D integration tests comparing ``mosartwmpy`` with and without ``thermal`` models."""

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


class HeatWithWithoutComparisonTest(unittest.TestCase):
    """Comprehensive A/B/C/D tests demonstrating the impact of including thermal models."""

    TESTS = importlib.resources.files("mosartwmpy").joinpath("tests")
    GRID_FILE = str(TESTS.joinpath("grid.zip"))

    def _base_config(self, tmpdir: str, name: str, heat_cfg: dict) -> str:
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
            "heat": heat_cfg,
        }
        path = Path(tmpdir) / f"{name}.yaml"
        path.write_text(yaml.safe_dump(config))
        return str(path)

    def test_conus_with_vs_without_thermal_ab_comparison(self):
        """Compare Baseline (A), One-Way Thermal (B), Two-Way Thermal (C), and GeoThermalOp (D)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            n_steps = 8  # 1 full day (8 x 3 h)

            # Run A: Without Thermal (mosartwmpy v1.0.0 baseline)
            cfg_a = self._base_config(tmpdir, "run_a_without_thermal", {"enabled": False})
            m_a = Model()
            m_a.initialize(cfg_a, grid=Grid.from_files(self.GRID_FILE))
            for _ in range(n_steps):
                m_a.update()
            a_flow = m_a.state.flow.copy()
            a_chan = m_a.state.channel_storage.copy()
            a_res = m_a.state.reservoir_storage.copy()
            a_supply = m_a.state.grid_cell_supply.copy()
            self.assertIsNone(m_a.heat)
            self.assertFalse(hasattr(m_a.state, "thermal_power_derate_mw"))
            m_a.finalize()

            # Run B: With Thermal — One-Way under Severe +4 C / -15% wind CONUS heatwave
            heat_b = {
                "enabled": True,
                "two_way_coupling": False,
                "pond_model": "first_law_transient",
                "river_model": "physics_ode",
                "meteorology": {
                    "format": "complex_table",
                    "path": None,
                    "delta_air_temp_c": 4.0,
                    "wind_multiplier": 0.85,
                },
                "output": {"write_complex_timeseries": False},
            }
            cfg_b = self._base_config(tmpdir, "run_b_one_way_thermal", heat_b)
            m_b = Model()
            m_b.initialize(cfg_b, grid=Grid.from_files(self.GRID_FILE))
            for _ in range(n_steps):
                m_b.update()
            sum_b = m_b.heat.get_fleet_summary()
            cx_b = m_b.heat.get_complex_dataframe()
            # One-way thermal leaves baseline hydrology strictly bit-identical!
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

            # Run C: With Thermal — Two-Way Coupled + Compound Drought (-25% runoff)
            heat_c = dict(heat_b)
            heat_c["two_way_coupling"] = True
            heat_c["meteorology"] = dict(heat_b["meteorology"], runoff_multiplier=0.75)
            cfg_c = self._base_config(tmpdir, "run_c_two_way_drought", heat_c)
            m_c = Model()
            m_c.initialize(cfg_c, grid=Grid.from_files(self.GRID_FILE))
            for _ in range(n_steps):
                m_c.update()
            c_chan = m_c.state.channel_storage.copy()
            c_res = m_c.state.reservoir_storage.copy()
            sum_c = m_c.heat.get_fleet_summary()
            m_c.finalize()

            # Two-way coupled drought depletes storage relative to baseline & one-way
            self.assertGreater(
                float(np.nansum(a_chan - c_chan) + np.nansum(a_res - c_res)),
                1.0e6,
            )
            self.assertGreater(sum_c["total_derate_gw"], 8.0)

            # Run D: Optional GeoThermalOperator 8x8 + RiverThermalGNO hybrid
            if HAS_THERMAL_ML:
                heat_d = dict(heat_b)
                heat_d["two_way_coupling"] = True
                heat_d["pond_model"] = "geothermal_operator"
                heat_d["river_model"] = "gno_hybrid"
                cfg_d = self._base_config(tmpdir, "run_d_geothermal_ml", heat_d)
                m_d = Model()
                m_d.initialize(cfg_d, grid=Grid.from_files(self.GRID_FILE))
                for _ in range(4):
                    m_d.update()
                sum_d = m_d.heat.get_fleet_summary()
                self.assertGreater(len(m_d.heat.last_subgrid_plumes), 70)
                self.assertGreater(sum_d["total_derate_gw"], 5.0)
                m_d.finalize()

    def test_illinois_river_ambient_vs_coupled_plants_plume_and_drought(self):
        """Show that coupled plants heat the Illinois River above ambient and drought amplifies it."""
        with tempfile.TemporaryDirectory() as tmpdir:
            n_steps = 8

            def run_case(name: str, fleet_on: bool, delta_air: float, runoff_mult: float):
                heat_cfg = {
                    "enabled": True,
                    "two_way_coupling": True,
                    "meteorology": {
                        "format": "complex_table",
                        "path": None,
                        "delta_air_temp_c": delta_air,
                        "wind_multiplier": 0.90 if delta_air > 0 else 1.0,
                        "runoff_multiplier": runoff_mult,
                    },
                    "fleet": {"enabled": fleet_on},
                    "output": {"write_complex_timeseries": False},
                }
                cfg_path = self._base_config(tmpdir, name, heat_cfg)
                m = Model()
                m.initialize(cfg_path, grid=Grid.from_files(self.GRID_FILE))
                for _ in range(n_steps):
                    m.update()

                # Locate Dresden cell (41.39, -88.27) on active grid
                dists = Grid.haversine(m.grid.latitude, m.grid.longitude, 41.39, -88.27)
                dresden_ci = int(np.argmin(dists))
                t_dresden = float(m.state.channel_water_temperature_c[dresden_ci])
                q_inj = float(m.state.river_heat_injection_mwth[dresden_ci])
                # Follow 1 cell downstream (towards Seneca)
                dn_gid = int(m.grid.downstream_id[dresden_ci])
                dn_matches = np.flatnonzero(m.grid.id == dn_gid)
                t_downstream = (
                    float(m.state.channel_water_temperature_c[int(dn_matches[0])])
                    if dn_matches.size > 0
                    else t_dresden
                )
                dresden_derate = 0.0
                if fleet_on:
                    cx = m.heat.get_complex_dataframe()
                    last = cx[cx["timestamp"] == cx["timestamp"].max()]
                    row = last[last["pond_complex_id"] == "CPLX_IL_00869"]
                    if len(row) > 0:
                        dresden_derate = float(row["derate_mw"].iloc[0])
                m.finalize()
                return t_dresden, t_downstream, q_inj, dresden_derate

            t_amb, t_amb_dn, q_amb, _ = run_case("il_ambient", False, 0.0, 1.0)
            t_pl, t_pl_dn, q_pl, der_base = run_case("il_plants_base", True, 0.0, 1.0)
            t_dr, t_dr_dn, _, der_dr = run_case("il_plants_heat_drought", True, 4.0, 0.60)

            self.assertEqual(q_amb, 0.0)
            self.assertGreater(q_pl, 500.0)
            # Coupled power plant injects measurable thermal plume at Dresden and downstream
            self.assertGreater(t_pl, t_amb + 0.1)
            self.assertGreater(t_pl_dn, t_amb_dn)
            # Compound +4 C heatwave + -40% runoff warms river further & escalates Dresden derate
            self.assertGreater(t_dr, t_pl + 2.0)
            self.assertGreater(t_dr_dn, t_pl_dn + 2.0)
            self.assertGreater(der_dr, der_base)

    def test_wall_time_overhead_bounded(self):
        """Measure per-step wall time with heat disabled vs enabled (Numba core)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            timings = {}
            for label, enabled in [("without_thermal", False), ("with_thermal", True)]:
                heat_cfg = (
                    {"enabled": False}
                    if not enabled
                    else {
                        "enabled": True,
                        "two_way_coupling": True,
                        "meteorology": {"format": "complex_table", "path": None},
                        "output": {"write_complex_timeseries": False},
                    }
                )
                cfg = self._base_config(tmpdir, f"bench_{label}", heat_cfg)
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
            self.assertLess(timings["without_thermal"], 3.0)
            self.assertLess(timings["with_thermal"], 3.0)


if __name__ == "__main__":
    unittest.main()
