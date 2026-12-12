"""Integration tests for opt-in ``thermal_pond.river_heat`` and river-pond thermal coupling."""

from __future__ import annotations

import datetime
import importlib.resources
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr
import yaml

from mosartwmpy import Model
from mosartwmpy.grid.grid import Grid

try:
    import thermal  # noqa: F401
    import torch  # noqa: F401

    HAS_THERMAL_ML = True
except ImportError:
    HAS_THERMAL_ML = False


class ThermalPondRiverHeatTest(unittest.TestCase):
    """Verify optional 1D river heat transport, downstream plume cascading, and mode switching."""

    TESTS = importlib.resources.files("mosartwmpy").joinpath("tests")
    GRID_FILE = str(TESTS.joinpath("grid.zip"))

    def _write_config(
        self,
        tmpdir: str,
        name: str,
        tp_cfg: dict,
        outputs: list[dict] | None = None,
        restart_file: str | None = None,
    ) -> str:
        sim_cfg: dict = {
            "name": name,
            "start_date": datetime.date(1981, 1, 1),
            "end_date": datetime.date(1981, 1, 2),
            "output_path": tmpdir,
            "log_to_std_out": False,
            "log_to_file": False,
            "restart_file_frequency": "daily",
        }
        if outputs is not None:
            sim_cfg["output"] = outputs
        if restart_file is not None:
            sim_cfg["restart_file"] = restart_file

        config = {
            "simulation": sim_cfg,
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

    def test_ambient_vs_coupled_plants_plume_cascading_and_drought(self):
        """Coupled plants warm the Illinois River above ambient and drought amplifies the plume."""
        with tempfile.TemporaryDirectory() as tmpdir:
            n_steps = 8

            def run_case(name: str, fleet_on: bool, delta_air: float, runoff_mult: float):
                tp_cfg = {
                    "enabled": True,
                    "two_way_coupling": True,
                    "pond_model": "first_law_transient",
                    "river_heat": {"enabled": True},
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
                cfg_path = self._write_config(tmpdir, name, tp_cfg)
                m = Model()
                m.initialize(cfg_path, grid=Grid.from_files(self.GRID_FILE))
                try:
                    for _ in range(n_steps):
                        m.update()

                    # Locate Dresden Nuclear cell (41.39, -88.27) on active CONUS grid
                    dists = Grid.haversine(m.grid.latitude, m.grid.longitude, 41.39, -88.27)
                    dresden_ci = int(np.argmin(dists))
                    t_dresden = float(m.state.channel_water_temperature_c[dresden_ci])
                    q_inj = float(m.state.river_heat_injection_mwth[dresden_ci])
                    dn_gid = int(m.grid.downstream_id[dresden_ci])
                    dn_matches = np.flatnonzero(m.grid.id == dn_gid)
                    t_downstream = (
                        float(m.state.channel_water_temperature_c[int(dn_matches[0])])
                        if dn_matches.size > 0
                        else t_dresden
                    )
                    summary = m.thermal_pond.get_fleet_summary()
                    self.assertTrue(summary["river_heat_enabled"])
                    self.assertIn("max_river_temp_c", summary)

                    dresden_derate = 0.0
                    if fleet_on:
                        cx = m.thermal_pond.get_complex_dataframe()
                        last = cx[cx["timestamp"] == cx["timestamp"].max()]
                        row = last[last["pond_complex_id"] == "CPLX_IL_00869"]
                        if len(row) > 0:
                            dresden_derate = float(row["derate_mw"].iloc[0])
                            self.assertTrue(np.isfinite(float(row["t_river_c"].iloc[0])))
                    return t_dresden, t_downstream, q_inj, dresden_derate
                finally:
                    m.finalize()

            t_amb, t_amb_dn, q_amb, _ = run_case("il_ambient", False, 0.0, 1.0)
            t_pl, t_pl_dn, q_pl, der_base = run_case("il_plants_base", True, 0.0, 1.0)
            t_dr, t_dr_dn, _, der_dr = run_case("il_plants_drought", True, 4.0, 0.60)

            self.assertEqual(q_amb, 0.0)
            self.assertGreater(q_pl, 500.0)
            # Coupled plants inject measurable thermal plume at Dresden and downstream
            self.assertGreater(t_pl, t_amb + 0.1)
            self.assertGreater(t_pl_dn, t_amb_dn)
            # Compound +4 C heatwave + -40% runoff warms river further & escalates Dresden derate
            self.assertGreater(t_dr, t_pl + 2.0)
            self.assertGreater(t_dr_dn, t_pl_dn + 2.0)
            self.assertGreater(der_dr, der_base)

    def test_coupled_river_heat_with_thermal_pond_operator_netcdf_and_cross_mode_restart(self):
        """Verify river_heat + ThermalPondOperator v2 NetCDF output and pond-only->river restart."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # 1. Start in pond-only mode (river_heat.enabled=False) for 1 full day to write restart
            cfg_pond = self._write_config(
                tmpdir,
                "pond_only_day1",
                {
                    "enabled": True,
                    "two_way_coupling": True,
                    "pond_model": (
                        "thermal_pond_operator" if HAS_THERMAL_ML else "first_law_transient"
                    ),
                    "river_heat": {"enabled": False},
                    "meteorology": {
                        "format": "complex_table",
                        "path": None,
                        "delta_air_temp_c": 2.0,
                    },
                    "output": {"write_complex_timeseries": False},
                },
            )
            m1 = Model()
            m1.initialize(cfg_pond, grid=Grid.from_files(self.GRID_FILE))
            try:
                self.assertFalse(m1.thermal_pond.river_heat_enabled)
                self.assertIsNone(m1.thermal_pond.topology)
                for _ in range(8):
                    m1.update()
                sum_pond = m1.thermal_pond.get_fleet_summary()
                self.assertNotIn("max_river_temp_c", sum_pond)
            finally:
                m1.finalize()

            restart_files = sorted((Path(tmpdir) / "pond_only_day1" / "restart_files").glob("*.nc"))
            self.assertGreater(len(restart_files), 0)

            # 2. Resume from the pond-only restart file with river_heat.enabled=True + NetCDF outputs
            outputs = [
                {
                    "variable": "channel_water_temperature_c",
                    "name": "RIVER_TEMP_C",
                    "long_name": "Main channel water temperature",
                    "units": "degC",
                    "aggregation": "mean",
                },
                {
                    "variable": "pond_intake_temperature_c",
                    "name": "POND_INTAKE_C",
                    "long_name": "Cooling pond intake temperature",
                    "units": "degC",
                    "aggregation": "mean",
                },
            ]
            cfg_coupled = self._write_config(
                tmpdir,
                "coupled_river_day2",
                {
                    "enabled": True,
                    "two_way_coupling": True,
                    "pond_model": (
                        "thermal_pond_operator" if HAS_THERMAL_ML else "first_law_transient"
                    ),
                    "river_heat": {"enabled": True},
                    "meteorology": {
                        "format": "complex_table",
                        "path": None,
                        "delta_air_temp_c": 2.0,
                    },
                    "output": {"write_complex_timeseries": False},
                },
                outputs=outputs,
                restart_file=str(restart_files[-1]),
            )
            m2 = Model()
            m2.initialize(cfg_coupled, grid=Grid.from_files(self.GRID_FILE))
            try:
                self.assertTrue(m2.thermal_pond.river_heat_enabled)
                for _ in range(8):
                    m2.update()
                self.assertTrue(np.all(np.isfinite(m2.state.channel_water_temperature_c)))
                sum_coupled = m2.thermal_pond.get_fleet_summary()
                self.assertTrue(sum_coupled["river_heat_enabled"])
                self.assertGreater(sum_coupled["max_river_temp_c"], 25.0)
                self.assertGreater(sum_coupled["total_q_river_gwth"], 10.0)
                if HAS_THERMAL_ML:
                    self.assertEqual(sum_coupled["pond_model_active"], "thermal_pond_operator")
                    self.assertGreater(len(m2.thermal_pond.last_subgrid_plumes), 70)
            finally:
                m2.finalize()

            nc_file = Path(tmpdir) / "coupled_river_day2" / "coupled_river_day2_1981_01.nc"
            self.assertTrue(nc_file.exists())
            with xr.open_dataset(nc_file) as ds:
                self.assertIn("RIVER_TEMP_C", ds.data_vars)
                self.assertIn("POND_INTAKE_C", ds.data_vars)
                self.assertEqual(ds["RIVER_TEMP_C"].attrs.get("units"), "degC")


if __name__ == "__main__":
    unittest.main()
