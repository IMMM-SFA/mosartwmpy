"""Unit tests for CONUS cooling-pond fleet snapping and meteorological forcing loaders."""

from __future__ import annotations

import datetime
import importlib.resources
import tempfile
import unittest
from pathlib import Path

import numpy as np
import xarray as xr

from mosartwmpy.config.config import get_config
from mosartwmpy.grid.grid import Grid
from mosartwmpy.state.state import State
from mosartwmpy.thermal_pond.fleet import load_thermal_fleet
from mosartwmpy.thermal_pond.forcing import ThermalForcingLoader


class ThermalPondFleetAndForcingTest(unittest.TestCase):
    """Tests for many-to-one CONUS fleet snapping, subdomain filtering, and forcing modes."""

    TESTS = importlib.resources.files("mosartwmpy").joinpath("tests")
    GRID_FILE = str(TESTS.joinpath("grid.zip"))

    @classmethod
    def setUpClass(cls):
        raw_grid = Grid.from_files(cls.GRID_FILE)
        cls.mask = raw_grid.mosart_mask > 0
        # Trim grid arrays exactly as Model.initialize does
        n = cls.mask.size
        for key in [k for k in dir(raw_grid) if isinstance(getattr(raw_grid, k), np.ndarray)]:
            if getattr(raw_grid, key).size == n:
                setattr(raw_grid, key, getattr(raw_grid, key)[cls.mask])
        cls.grid = raw_grid

    def test_conus_fleet_snapping_and_many_to_one_aggregation(self):
        cfg = get_config(None)
        cfg["thermal_pond.enabled"] = True
        cfg["thermal_pond.fleet.include_retired"] = False
        fleet = load_thermal_fleet(self.grid, cfg)

        # 84 active complexes covering 88 active plants (~97.8 GW)
        self.assertEqual(fleet.n_complexes, 84)
        self.assertAlmostEqual(float(fleet.rated_mw.sum()) / 1000.0, 97.82, delta=0.5)
        self.assertLessEqual(float(fleet.snap_distance_km.max()), 15.0)

        # Verify Polk (CPLX_FL_07242) and Midulla (CPLX_FL_07380) share a single cell cleanly
        idx_polk = fleet.complex_ids.index("CPLX_FL_07242")
        idx_mid = fleet.complex_ids.index("CPLX_FL_07380")
        shared_cell = int(fleet.cell_idx[idx_polk])
        self.assertEqual(shared_cell, int(fleet.cell_idx[idx_mid]))
        attached = fleet.cell_complex_indices[
            fleet.cell_indptr[shared_cell] : fleet.cell_indptr[shared_cell + 1]
        ]
        self.assertEqual(set(attached.tolist()), {idx_polk, idx_mid})

        # Verify Braidwood and LaSalle snap to mainstem cells with >= 5 upstream cells
        idx_braid = fleet.complex_ids.index("CPLX_IL_06022")
        idx_lasalle = fleet.complex_ids.index("CPLX_IL_06026")
        self.assertGreaterEqual(
            int(self.grid.upstream_cell_count[fleet.river_cell_idx[idx_braid]]), 5
        )
        self.assertGreaterEqual(
            int(self.grid.upstream_cell_count[fleet.river_cell_idx[idx_lasalle]]), 5
        )

        # Including retired plants yields all 94 complexes (~104.6 GW)
        cfg["thermal_pond.fleet.include_retired"] = True
        fleet_all = load_thermal_fleet(self.grid, cfg)
        self.assertEqual(fleet_all.n_complexes, 94)

    def test_forcing_constant_complex_table_and_netcdf_with_perturbations(self):
        n_active = len(self.grid.id)
        t0 = datetime.datetime(2024, 7, 15, 12, 0)

        # 1. Constant mode + climate perturbation
        cfg = get_config(None)
        cfg["thermal_pond.enabled"] = True
        cfg["thermal_pond.meteorology.format"] = "constant"
        cfg["thermal_pond.meteorology.constant_values.air_temperature_c"] = 30.0
        cfg["thermal_pond.meteorology.constant_values.wind_speed_ms"] = 4.0
        cfg["thermal_pond.meteorology.delta_air_temp_c"] = 4.0
        cfg["thermal_pond.meteorology.wind_multiplier"] = 0.85

        state = State(empty=True)
        state.initialize_thermal_pond_state(n_active)
        loader = ThermalForcingLoader(self.grid, cfg, self.mask)
        loader.load(state, t0)
        np.testing.assert_allclose(state.air_temperature_c, 34.0)
        np.testing.assert_allclose(state.wind_speed_ms, 3.4)

        # 2. Bundled CONUS JJA p95 heatwave complex_table mode
        cfg2 = get_config(None)
        cfg2["thermal_pond.enabled"] = True
        cfg2["thermal_pond.meteorology.format"] = "complex_table"
        cfg2["thermal_pond.meteorology.path"] = None
        loader2 = ThermalForcingLoader(self.grid, cfg2, self.mask)
        loader2.load(state, t0)
        self.assertTrue(np.all(np.isfinite(state.air_temperature_c)))
        self.assertGreater(float(state.air_temperature_c.mean()), 22.0)
        self.assertLess(float(state.air_temperature_c.mean()), 42.0)
        # Spatial variability preserved across CONUS
        self.assertGreater(float(state.air_temperature_c.std()), 1.0)

        # 3. Gridded NetCDF forcing mode
        with tempfile.TemporaryDirectory() as tmpdir:
            nc_path = Path(tmpdir) / "met_2024.nc"
            lats = self.grid.unique_latitudes
            lons = self.grid.unique_longitudes
            shape = (1, lats.size, lons.size)
            ds = xr.Dataset(
                {
                    "AirTemp_C": (("time", "lat", "lon"), np.full(shape, 31.0, dtype=np.float32)),
                    "RH_pct": (("time", "lat", "lon"), np.full(shape, 55.0, dtype=np.float32)),
                    "Wind_ms": (("time", "lat", "lon"), np.full(shape, 2.5, dtype=np.float32)),
                    "Shortwave_Wm2": (
                        ("time", "lat", "lon"),
                        np.full(shape, 310.0, dtype=np.float32),
                    ),
                },
                coords={"time": [np.datetime64("2024-07-15T00:00:00")], "lat": lats, "lon": lons},
            )
            ds.to_netcdf(nc_path)

            cfg3 = get_config(None)
            cfg3["thermal_pond.enabled"] = True
            cfg3["thermal_pond.meteorology.format"] = "netcdf"
            cfg3["thermal_pond.meteorology.path"] = str(Path(tmpdir) / "met_{Y}.nc")
            loader3 = ThermalForcingLoader(self.grid, cfg3, self.mask)
            loader3.load(state, t0)
            np.testing.assert_allclose(state.air_temperature_c, 31.0)
            np.testing.assert_allclose(state.relative_humidity_pct, 55.0)
            np.testing.assert_allclose(state.wind_speed_ms, 2.5)
            np.testing.assert_allclose(state.shortwave_radiation_wm2, 310.0)


if __name__ == "__main__":
    unittest.main()
