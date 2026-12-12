"""End-to-end integration tests for two-way hydrology-pond coupling, NetCDF output, and restart."""

from __future__ import annotations

import datetime
import importlib.resources
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import yaml

from mosartwmpy import Model
from mosartwmpy.grid.grid import Grid
from mosartwmpy.thermal_pond.feedback import apply_thermal_evaporation_feedback_numba


class ThermalPondTwoWayCouplingTest(unittest.TestCase):
    """Verify exact two-way water mass conservation, NetCDF output, and restart continuity."""

    TESTS = importlib.resources.files("mosartwmpy").joinpath("tests")
    GRID_FILE = str(TESTS.joinpath("grid.zip"))

    def _write_config(self, tmpdir: str, name: str, two_way: bool, extra_tp: dict | None = None):
        tp_cfg = {
            "enabled": True,
            "two_way_coupling": two_way,
            "pond_model": "first_law_transient",
            "meteorology": {
                "format": "complex_table",
                "path": None,
                "delta_air_temp_c": 2.0,
                "wind_multiplier": 0.90,
            },
            "output": {"write_complex_timeseries": True, "complex_output_format": "csv"},
        }
        if extra_tp:
            tp_cfg.update(extra_tp)
        config = {
            "simulation": {
                "name": name,
                "start_date": datetime.date(1981, 1, 1),
                "end_date": datetime.date(1981, 1, 2),
                "output_path": tmpdir,
                "log_to_std_out": False,
                "log_to_file": False,
                "restart_file_frequency": "daily",
                "output": [
                    {
                        "variable": "flow",
                        "name": "channel_outflow",
                        "long_name": "Main channel outflow",
                        "units": "m3/s",
                        "aggregation": "mean",
                    },
                    {
                        "variable": "pond_bulk_temperature_c",
                        "name": "POND_BULK_C",
                        "long_name": "Cooling pond bulk temperature",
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
                    {
                        "variable": "pond_hotspot_temperature_c",
                        "name": "POND_HOTSPOT_C",
                        "long_name": "Cooling pond hotspot temperature",
                        "units": "degC",
                        "aggregation": "mean",
                    },
                    {
                        "variable": "thermal_power_derate_mw",
                        "name": "THERMAL_DERATE_MW",
                        "long_name": "Thermoelectric power derate",
                        "units": "MWe",
                        "aggregation": "mean",
                    },
                    {
                        "variable": "thermal_evaporative_loss_m3s",
                        "name": "THERMAL_EVAP_M3S",
                        "long_name": "Thermoelectric forced evaporation",
                        "units": "m3/s",
                        "aggregation": "mean",
                    },
                ],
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

    def test_feedback_kernel_exact_mass_conservation(self):
        n = 3
        dt = 10800.0
        area = np.array([1.0e8, 1.0e8, 1.0e8])
        dfrac = np.array([1.0, 1.0, 1.0])
        res_id = np.array([101.0, np.nan, np.nan])
        res_min = np.array([1.0e6, 0.0, 0.0])
        res_stor = np.array([5.0e6, 0.0, 0.0])
        chan_stor = np.array([2.0e5, 1.0e6, 1.0e3])
        sub_stor = np.zeros(n)
        hill_stor = np.zeros(n)
        tot_stor = chan_stor.copy()

        req_evap = np.array([2.0, 1.5, 5.0])  # cell 2 exceeds 25% of channel storage -> deficit!
        act_evap = np.zeros(n)
        deficit = np.zeros(n)

        res_before = res_stor.copy()
        chan_before = chan_stor.copy()

        n_mod = apply_thermal_evaporation_feedback_numba(
            n,
            dt,
            True,
            0.25,
            area,
            dfrac,
            res_id,
            res_min,
            res_stor,
            chan_stor,
            sub_stor,
            hill_stor,
            tot_stor,
            req_evap,
            act_evap,
            deficit,
        )
        self.assertEqual(n_mod, 2)  # cells 1 and 2 drew from channel; cell 0 drew from reservoir

        # Exact per-cell water conservation
        removed_vol = (res_before - res_stor) + (chan_before - chan_stor)
        np.testing.assert_allclose(removed_vol / dt + deficit, req_evap, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(removed_vol / dt, act_evap, rtol=1e-12, atol=1e-12)
        # Cell 2 capped cleanly at 25% of 1000 m3 = 250 m3
        self.assertAlmostEqual(chan_before[2] - chan_stor[2], 250.0, places=6)
        self.assertGreater(deficit[2], 0.0)

    def test_one_way_vs_two_way_end_to_end_netcdf_and_restart(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # One-way run (8 steps = 1 full day)
            cfg_1w = self._write_config(tmpdir, "pond_1w", two_way=False)
            m1 = Model()
            m1.initialize(cfg_1w, grid=Grid.from_files(self.GRID_FILE))
            for _ in range(8):
                m1.update()
            s1_chan = m1.state.channel_storage.copy()
            s1_res = m1.state.reservoir_storage.copy()
            sum1 = m1.thermal_pond.get_fleet_summary()
            m1.finalize()

            # Two-way run (8 steps = 1 full day)
            cfg_2w = self._write_config(tmpdir, "pond_2w", two_way=True)
            m2 = Model()
            m2.initialize(cfg_2w, grid=Grid.from_files(self.GRID_FILE))
            for _ in range(8):
                m2.update()
            s2_chan = m2.state.channel_storage.copy()
            s2_res = m2.state.reservoir_storage.copy()
            sum2 = m2.thermal_pond.get_fleet_summary()
            m2.finalize()

            # Both runs produce non-zero fleet derating, rejected heat, and forced evaporation
            self.assertEqual(sum1["n_complexes"], 84)
            self.assertGreater(sum1["total_derate_gw"], 1.0)
            self.assertGreater(sum1["total_evap_m3s"], 20.0)
            self.assertGreater(sum2["total_evap_m3s"], 10.0)
            self.assertGreater(
                sum2["total_evap_m3s"] + sum2["total_water_deficit_m3s"],
                20.0,
            )

            # Two-way run deducts real water volume relative to one-way run without negative storage or new NaNs
            total_diff_m3 = float(np.nansum(s1_chan - s2_chan) + np.nansum(s1_res - s2_res))
            self.assertGreater(total_diff_m3, 1.0e5)
            self.assertEqual(int(np.isnan(s2_chan).sum()), int(np.isnan(s1_chan).sum()))
            self.assertTrue(np.all(s2_chan[np.isfinite(s2_chan)] >= 0.0))

            # Daily NetCDF output contains cooling-pond variables with expected metadata
            nc_file = Path(tmpdir) / "pond_2w" / "pond_2w_1981_01.nc"
            self.assertTrue(nc_file.exists())
            with xr.open_dataset(nc_file) as ds:
                for var in (
                    "POND_BULK_C",
                    "POND_INTAKE_C",
                    "POND_HOTSPOT_C",
                    "THERMAL_DERATE_MW",
                    "THERMAL_EVAP_M3S",
                ):
                    self.assertIn(var, ds.data_vars)
                self.assertEqual(ds["POND_INTAKE_C"].attrs.get("units"), "degC")
                self.assertGreater(float(ds["THERMAL_DERATE_MW"].sum().values), 1000.0)

            # Complex timeseries CSV written cleanly on finalize()
            cx_csv = Path(tmpdir) / "pond_2w" / "thermal_pond_complex_timeseries.csv"
            self.assertTrue(cx_csv.exists())
            cx_df = pd.read_csv(cx_csv)
            self.assertEqual(cx_df["pond_complex_id"].nunique(), 84)
            self.assertEqual(len(cx_df), 84 * 8)
            self.assertIn("local_solar_hour", cx_df.columns)

            # Restart file contains pond state and reloads cleanly for a subsequent step
            restart_files = sorted((Path(tmpdir) / "pond_2w" / "restart_files").glob("*.nc"))
            self.assertGreater(len(restart_files), 0)
            cfg_res = self._write_config(
                tmpdir,
                "pond_2w_restart",
                two_way=True,
            )
            cfg_dict = yaml.safe_load(Path(cfg_res).read_text())
            cfg_dict["simulation"]["restart_file"] = str(restart_files[-1])
            Path(cfg_res).write_text(yaml.safe_dump(cfg_dict))

            m_res = Model()
            m_res.initialize(cfg_res, grid=Grid.from_files(self.GRID_FILE))
            try:
                self.assertTrue(np.any(np.isfinite(m_res.state.pond_bulk_temperature_c)))
                m_res.update()
                self.assertTrue(np.any(np.isfinite(m_res.state.pond_intake_temperature_c)))
                self.assertTrue(np.any(np.isfinite(m_res.state.pond_hotspot_temperature_c)))
            finally:
                m_res.finalize()


if __name__ == "__main__":
    unittest.main()
