"""Parity guard verifying that ``thermal_pond.enabled: false`` is bit-identical to v1.0.0."""

from __future__ import annotations

import datetime
import importlib.resources
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from mosartwmpy import Model
from mosartwmpy.grid.grid import Grid
from mosartwmpy.input_output_variables import IO


class ThermalPondDisabledParityTest(unittest.TestCase):
    """When ``thermal_pond.enabled`` is False (default), model state, BMI, and cache are unchanged."""

    TESTS = importlib.resources.files("mosartwmpy").joinpath("tests")
    GRID_FILE = str(TESTS.joinpath("grid.zip"))
    REFERENCE_FILE = str(TESTS.joinpath("regulated_flow_reference.npz"))

    def test_disabled_thermal_pond_matches_regulated_flow_reference_and_bmi(self):
        reference = np.load(self.REFERENCE_FILE)
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "simulation": {
                    "name": "thermal_pond_disabled_parity",
                    "start_date": datetime.date(1981, 1, 1),
                    "end_date": datetime.date(1981, 1, 31),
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
                "thermal_pond": {"enabled": False},
            }
            cfg_path = Path(tmpdir) / "config.yaml"
            cfg_path.write_text(yaml.safe_dump(config))

            model = Model()
            model.initialize(str(cfg_path), grid=Grid.from_files(self.GRID_FILE))
            try:
                self.assertEqual(Grid.CACHE_VERSION, 1)
                self.assertIsNone(model.thermal_pond)
                self.assertFalse(hasattr(model.state, "pond_bulk_temperature_c"))
                self.assertFalse(hasattr(model.state, "channel_water_temperature_c"))
                self.assertEqual(model.get_input_item_count(), len(IO.inputs))
                self.assertEqual(model.get_output_item_count(), len(IO.outputs))
                self.assertNotIn("cooling_pond_intake_temperature", model.get_output_var_names())
                self.assertNotIn("river_water_temperature", model.get_output_var_names())
                self.assertNotIn("air_temperature", model.get_input_var_names())

                for _ in range(int(reference["steps"])):
                    model.update()

                for name in (
                    "grid_cell_supply",
                    "grid_cell_deficit",
                    "channel_outflow_downstream",
                    "reservoir_storage",
                ):
                    np.testing.assert_allclose(
                        getattr(model.state, name),
                        reference[name],
                        rtol=1e-9,
                        atol=0.0,
                        equal_nan=True,
                    )

                restart_df = model.state.to_dataframe(model.mask)
                self.assertNotIn("pond_bulk_temperature_c", restart_df.columns)
                self.assertNotIn("channel_water_temperature_c", restart_df.columns)
            finally:
                model.finalize()

    def test_enabled_thermal_pond_exposes_bmi_and_state_arrays_without_river_temp(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "simulation": {
                    "name": "thermal_pond_enabled_bmi",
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
                "thermal_pond": {
                    "enabled": True,
                    "pond_model": "first_law_transient",
                },
            }
            cfg_path = Path(tmpdir) / "config.yaml"
            cfg_path.write_text(yaml.safe_dump(config))

            model = Model()
            model.initialize(str(cfg_path), grid=Grid.from_files(self.GRID_FILE))
            try:
                self.assertEqual(
                    model.get_input_item_count(),
                    len(IO.inputs) + len(IO.thermal_pond_inputs),
                )
                self.assertEqual(
                    model.get_output_item_count(),
                    len(IO.outputs) + len(IO.thermal_pond_outputs),
                )
                self.assertIn("air_temperature", model.get_input_var_names())
                self.assertIn("cooling_pond_intake_temperature", model.get_output_var_names())
                self.assertIn("cooling_pond_hotspot_temperature", model.get_output_var_names())
                self.assertEqual(model.get_var_units("cooling_pond_intake_temperature"), "degC")

                # River temperature model is intentionally excluded from mosartwmpy.thermal_pond
                self.assertNotIn("river_water_temperature", model.get_output_var_names())
                self.assertFalse(hasattr(model.state, "channel_water_temperature_c"))
                self.assertFalse(hasattr(model.state, "reservoir_water_temperature_c"))
                self.assertFalse(hasattr(model.state, "river_heat_injection_mwth"))

                # Verify BMI set_value / get_value round-trip on meteorological input
                full_air = np.full(model.get_grid_size(), 31.5, dtype=np.float64)
                rc = model.set_value("air_temperature", full_air)
                self.assertEqual(rc, 0)
                dest = np.empty_like(full_air)
                self.assertEqual(model.get_value("air_temperature", dest), 0)
                np.testing.assert_allclose(dest[model.mask], 31.5)
            finally:
                model.finalize()

    def test_enabled_river_heat_opt_in_exposes_river_bmi_and_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            config = {
                "simulation": {
                    "name": "thermal_pond_river_heat_bmi",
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
                "thermal_pond": {
                    "enabled": True,
                    "pond_model": "first_law_transient",
                    "river_heat": {"enabled": True},
                },
            }
            cfg_path = Path(tmpdir) / "config.yaml"
            cfg_path.write_text(yaml.safe_dump(config))

            model = Model()
            model.initialize(str(cfg_path), grid=Grid.from_files(self.GRID_FILE))
            try:
                self.assertTrue(model.thermal_pond.river_heat_enabled)
                self.assertIsNotNone(model.thermal_pond.topology)
                self.assertEqual(
                    model.get_input_item_count(),
                    len(IO.inputs) + len(IO.thermal_pond_inputs),
                )
                self.assertEqual(
                    model.get_output_item_count(),
                    len(IO.outputs) + len(IO.thermal_pond_outputs) + len(IO.river_heat_outputs),
                )
                self.assertIn("river_water_temperature", model.get_output_var_names())
                self.assertIn("reservoir_water_temperature", model.get_output_var_names())
                self.assertIn("river_thermal_heat_injection", model.get_output_var_names())
                self.assertEqual(model.get_var_units("river_water_temperature"), "degC")
                self.assertTrue(hasattr(model.state, "channel_water_temperature_c"))
                self.assertTrue(hasattr(model.state, "reservoir_water_temperature_c"))
                self.assertTrue(hasattr(model.state, "river_heat_injection_mwth"))
            finally:
                model.finalize()


if __name__ == "__main__":
    unittest.main()
