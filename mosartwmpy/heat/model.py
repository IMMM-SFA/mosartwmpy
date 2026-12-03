"""Top-level ``HeatModel`` subsystem orchestrating thermal transport and thermoelectric coupling."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mosartwmpy.heat.feedback import apply_thermal_evaporation_feedback_numba
from mosartwmpy.heat.fleet import ThermalFleet, load_thermal_fleet
from mosartwmpy.heat.forcing import HeatForcingLoader
from mosartwmpy.heat.pond import (
    initialize_pond_temperatures_numba,
    step_cooling_ponds_numba,
)
from mosartwmpy.heat.river import (
    RiverDAGTopology,
    build_river_dag_topology,
    route_river_temperature_numba,
)
from mosartwmpy.heat.thermodynamics import edinger_surface_exchange_grid
from mosartwmpy.update.update import _update_channel_geometry

logger = logging.getLogger(__name__)


class HeatModel:
    """Coupled river-heat, cooling-pond, and Rankine power-plant subsystem for ``Model``."""

    def __init__(self, model: Any):
        self.model = model
        self.config = model.config
        self.grid = model.grid
        self.state = model.state
        self.parameters = model.parameters
        self.n_active = len(self.grid.id)

        self.two_way_coupling = bool(self.config.get("heat.two_way_coupling", True))
        self.pond_model = str(self.config.get("heat.pond_model", "first_law_transient")).lower()
        self.river_model = str(self.config.get("heat.river_model", "physics_ode")).lower()
        self.pond_intake_offset_c = float(self.config.get("heat.pond_intake_offset_c", 1.27))
        self.max_evap_storage_fraction = float(
            self.config.get("heat.max_evap_storage_fraction", 0.25)
        )
        self.water_scarcity_curtailment = bool(
            self.config.get("heat.water_scarcity_curtailment", True)
        )
        self.fixed_thermal_input = bool(self.config.get("heat.fleet.fixed_thermal_input", True))
        self.runoff_multiplier = float(self.config.get("heat.meteorology.runoff_multiplier", 1.0))

        # 1. Build river DAG topological sort once
        self.topology: RiverDAGTopology = build_river_dag_topology(self.grid)

        # 2. Load and snap CONUS (or custom) cooling-pond fleet
        self.fleet: ThermalFleet = load_thermal_fleet(self.grid, self.config)

        # 3. Initialize meteorological forcing loader
        self.forcing = HeatForcingLoader(self.grid, self.config, model.mask)

        # 4. Complex-level dynamic state arrays (length K)
        k = self.fleet.n_complexes
        self.t_pond_bulk_c = np.full(k, np.nan, dtype=np.float64)
        self.t_pond_intake_c = np.full(k, np.nan, dtype=np.float64)
        self.t_pond_hotspot_c = np.full(k, np.nan, dtype=np.float64)
        self.cx_delivered_mw = np.zeros(k, dtype=np.float64)
        self.cx_derate_mw = np.zeros(k, dtype=np.float64)
        self.cx_scarcity_derate_mw = np.zeros(k, dtype=np.float64)
        self.cx_q_reject_mwth = np.zeros(k, dtype=np.float64)
        self.cx_q_river_mwth = np.zeros(k, dtype=np.float64)
        self.cx_evap_loss_m3s = np.zeros(k, dtype=np.float64)
        self.cx_tripped = np.zeros(k, dtype=np.int8)
        self.cx_k_s_eff = np.full(k, 30.0, dtype=np.float64)
        self.ml_intake_override_c = np.full(k, np.nan, dtype=np.float64)
        self.last_subgrid_plumes: dict[str, np.ndarray] = {}

        # Optional GNO river residual per active cell [degC/h]
        self.gno_residual_c_per_h = np.zeros(self.n_active, dtype=np.float64)

        # Optional neural-operator backends (populated in M5 when selected)
        self.geo_adapter: Any | None = None
        self.gno_adapter: Any | None = None
        self._init_ml_backends()

        # Scratch buffer for requested evaporative demand before feedback capping
        self._requested_evap_m3s = np.zeros(self.n_active, dtype=np.float64)

        # Ensure fallback reservoir arrays exist even when water_management.enabled is False
        self._empty_nan_res = np.full(self.n_active, np.nan, dtype=np.float64)
        self._empty_zero_res = np.zeros(self.n_active, dtype=np.float64)

        self._initialized_temps = bool(np.any(np.isfinite(self.state.channel_water_temperature_c)))
        self._complex_history: list[dict[str, Any]] = []
        self._last_recorded_day: str | None = None
        self._step_count = 0

    def _init_ml_backends(self) -> None:
        if self.pond_model == "geothermal_operator":
            from mosartwmpy.heat.ml_operators import GeoThermalPondAdapter

            self.geo_adapter = GeoThermalPondAdapter(self.fleet, self.config)
        elif self.pond_model != "first_law_transient":
            raise ValueError(
                f"Unsupported `heat.pond_model: {self.pond_model}`; expected "
                f"'first_law_transient' or 'geothermal_operator'."
            )

        if self.river_model == "gno_hybrid":
            from mosartwmpy.heat.ml_operators import RiverGNOResidualAdapter

            self.gno_adapter = RiverGNOResidualAdapter(self.grid, self.config)
        elif self.river_model != "physics_ode":
            raise ValueError(
                f"Unsupported `heat.river_model: {self.river_model}`; expected "
                f"'physics_ode' or 'gno_hybrid'."
            )

    def _reservoir_arrays(self):
        wm_on = bool(self.config.get("water_management.enabled", False))
        if wm_on and self.grid.reservoir_id.size == self.n_active:
            return (
                True,
                self.grid.reservoir_id,
                self.state.reservoir_storage,
                self.grid.reservoir_minimum_storage,
                self.grid.reservoir_surface_area,
            )
        return (
            False,
            self._empty_nan_res,
            self._empty_zero_res,
            self._empty_zero_res,
            self._empty_zero_res,
        )

    def _cold_start_temperatures(self) -> None:
        init_t = self.config.get("heat.initial_water_temp_c", None)
        min_t = float(self.parameters.min_river_temp_c)
        max_t = float(self.parameters.max_river_temp_c)
        if init_t is not None:
            t0 = float(np.clip(float(init_t), min_t, max_t))
            self.state.channel_water_temperature_c[:] = t0
            self.state.reservoir_water_temperature_c[:] = t0
        else:
            t_eq = np.clip(self.state.equilibrium_temperature_c, min_t, max_t)
            self.state.channel_water_temperature_c[:] = t_eq
            self.state.reservoir_water_temperature_c[:] = t_eq

        if self.fleet.n_complexes > 0:
            initialize_pond_temperatures_numba(
                self.fleet.n_complexes,
                self.fleet.cell_idx,
                self.fleet.river_cell_idx,
                self.state.air_temperature_c,
                self.state.wet_bulb_temperature_c,
                self.state.surface_heat_exchange_coeff,
                self.state.equilibrium_temperature_c,
                self.state.wind_speed_ms,
                self.state.channel_water_temperature_c,
                self.fleet.pond_area_m2,
                self.fleet.is_once_through,
                self.fleet.has_helper_tower,
                self.fleet.is_primary_tower,
                self.fleet.design_withdraw_m3s,
                self.fleet.design_discharge_m3s,
                self.fleet.river_flush_fraction,
                self.fleet.river_blowdown_heat_fraction,
                self.fleet.rated_mw,
                self.fleet.steam_fraction,
                self.fleet.base_eff,
                self.fleet.q_pond_share,
                self.pond_intake_offset_c,
                self.t_pond_bulk_c,
                self.t_pond_intake_c,
            )
            self.t_pond_hotspot_c[:] = self.t_pond_bulk_c + 2.5

        self._initialized_temps = True

    def step(self, current_time: datetime) -> None:
        """Advance heat, cooling-pond, Rankine dispatch, and optional two-way feedback one step."""
        dt_sec = float(self.config.get("simulation.timestep"))
        st = self.state
        gr = self.grid
        wm_on, res_id, res_stor, res_min, res_area = self._reservoir_arrays()

        # 1. Load/perturb meteorology and evaluate Edinger surface heat exchange across grid
        self.forcing.load(st, current_time)
        edinger_surface_exchange_grid(
            self.n_active,
            st.air_temperature_c,
            st.relative_humidity_pct,
            st.wind_speed_ms,
            st.shortwave_radiation_wm2,
            st.channel_water_temperature_c,
            st.wet_bulb_temperature_c,
            st.dew_point_temperature_c,
            st.surface_heat_exchange_coeff,
            st.equilibrium_temperature_c,
        )

        # 2. Cold-start initialization if starting fresh (restart files keep their finite temps)
        if not self._initialized_temps:
            self._cold_start_temperatures()
        elif self.fleet.n_complexes > 0 and np.any(~np.isfinite(self.t_pond_bulk_c)):
            # Restarted state restores cell temps; seed complex bulk temps from cell pond/river temps
            for k in range(self.fleet.n_complexes):
                if not np.isfinite(self.t_pond_bulk_c[k]):
                    ci = self.fleet.cell_idx[k]
                    tb = st.pond_bulk_temperature_c[ci]
                    self.t_pond_bulk_c[k] = (
                        tb if np.isfinite(tb) else st.channel_water_temperature_c[ci]
                    )
                    ti = st.pond_intake_temperature_c[ci]
                    self.t_pond_intake_c[k] = (
                        ti
                        if np.isfinite(ti)
                        else max(
                            self.t_pond_bulk_c[k] - self.pond_intake_offset_c,
                            st.equilibrium_temperature_c[ci],
                        )
                    )

        # 3. Cooling ponds & Rankine condenser dispatch
        if self.fleet.n_complexes > 0:
            cfs = self.fleet.capacity_factors_for_time(current_time)

            # Optional GeoThermalOperator 8x8 sub-grid intake/plume prediction
            self.ml_intake_override_c[:] = np.nan
            if self.geo_adapter is not None:
                p15, p95, plumes = self.geo_adapter.predict_intake_and_plumes(
                    current_time=current_time,
                    state=st,
                    t_pond_bulk_c=self.t_pond_bulk_c,
                    cx_q_reject_mwth=self.cx_q_reject_mwth,
                    cx_k_s_eff=self.cx_k_s_eff,
                )
                self.ml_intake_override_c[:] = p15
                self.t_pond_hotspot_c[:] = p95
                self.last_subgrid_plumes = plumes
            else:
                self.t_pond_hotspot_c[:] = self.t_pond_bulk_c + np.where(
                    self.fleet.is_primary_tower == 1, 0.0, 2.5
                )

            step_cooling_ponds_numba(
                self.fleet.n_complexes,
                dt_sec,
                self.pond_intake_offset_c,
                self.fixed_thermal_input,
                self.two_way_coupling and self.water_scarcity_curtailment,
                gr.land_mask,
                gr.channel_length,
                st.flow,
                res_id,
                res_stor,
                res_min,
                st.air_temperature_c,
                st.wet_bulb_temperature_c,
                st.surface_heat_exchange_coeff,
                st.equilibrium_temperature_c,
                st.wind_speed_ms,
                st.channel_water_temperature_c,
                self.fleet.cell_idx,
                self.fleet.river_cell_idx,
                self.fleet.pond_area_m2,
                self.fleet.pond_depth_m,
                self.fleet.is_once_through,
                self.fleet.has_helper_tower,
                self.fleet.is_primary_tower,
                self.fleet.design_withdraw_m3s,
                self.fleet.design_discharge_m3s,
                self.fleet.river_flush_fraction,
                self.fleet.river_blowdown_heat_fraction,
                self.fleet.rated_mw,
                self.fleet.steam_fraction,
                self.fleet.base_eff,
                self.fleet.design_temp_c,
                self.fleet.trip_temp_c,
                self.fleet.q_pond_share,
                cfs,
                self.ml_intake_override_c,
                self.t_pond_bulk_c,
                self.t_pond_intake_c,
                self.cx_delivered_mw,
                self.cx_derate_mw,
                self.cx_scarcity_derate_mw,
                self.cx_q_reject_mwth,
                self.cx_q_river_mwth,
                self.cx_evap_loss_m3s,
                self.cx_tripped,
                self.cx_k_s_eff,
                st.pond_bulk_temperature_c,
                st.pond_intake_temperature_c,
                st.thermal_power_rated_mw,
                st.thermal_power_delivered_mw,
                st.thermal_power_derate_mw,
                st.thermal_heat_rejected_mwth,
                st.thermal_tripped_capacity_mw,
                st.river_heat_injection_mwth,
                self._requested_evap_m3s,
            )
        else:
            st.river_heat_injection_mwth[:] = 0.0
            self._requested_evap_m3s[:] = 0.0

        # 4. Optional RiverThermalGNO bounded residual [degC/h]
        self.gno_residual_c_per_h[:] = 0.0
        if self.gno_adapter is not None:
            self.gno_adapter.compute_cell_residuals(
                current_time=current_time,
                state=st,
                topology=self.topology,
                out_residual_c_per_h=self.gno_residual_c_per_h,
            )

        # 5. Topological 1D river & GRanD reservoir thermal routing
        route_river_temperature_numba(
            dt_sec,
            float(self.parameters.min_river_temp_c),
            float(self.parameters.max_river_temp_c),
            self.topology.topo_order,
            self.topology.up_indptr,
            self.topology.up_indices,
            gr.channel_length,
            gr.channel_width,
            st.channel_depth,
            st.channel_storage,
            st.flow,
            st.lateral_flow_hillslope_average,
            res_id,
            res_stor,
            res_area,
            st.air_temperature_c,
            st.surface_heat_exchange_coeff,
            st.equilibrium_temperature_c,
            st.river_heat_injection_mwth,
            self.gno_residual_c_per_h,
            st.channel_water_temperature_c,
            st.reservoir_water_temperature_c,
        )

        # 6. Two-way hydrologic feedback (or one-way diagnostic recording)
        if self.two_way_coupling and self.fleet.n_complexes > 0:
            n_mod = apply_thermal_evaporation_feedback_numba(
                self.n_active,
                dt_sec,
                wm_on,
                self.max_evap_storage_fraction,
                gr.area,
                gr.drainage_fraction,
                res_id,
                res_min,
                res_stor,
                st.channel_storage,
                st.subnetwork_storage,
                st.hillslope_storage,
                st.storage,
                self._requested_evap_m3s,
                st.thermal_evaporative_loss_m3s,
                st.thermal_water_deficit_m3s,
            )
            if n_mod > 0:
                _update_channel_geometry(
                    self.n_active,
                    gr.mosart_mask,
                    st.euler_mask,
                    gr.channel_length,
                    gr.grid_channel_depth,
                    gr.channel_width,
                    gr.channel_floodplain_width,
                    st.channel_storage,
                    st.channel_cross_section_area,
                    st.channel_depth,
                    st.channel_wetness_perimeter,
                    st.channel_hydraulic_radii,
                    self.parameters.tiny_value,
                    self.parameters.slope_1_def,
                    self.parameters.inverse_sin_atan_slope_1_def,
                )
        else:
            st.thermal_evaporative_loss_m3s[:] = self._requested_evap_m3s
            st.thermal_water_deficit_m3s[:] = 0.0

        self._step_count += 1
        self._record_complex_snapshot(current_time)

    def _record_complex_snapshot(self, current_time: datetime) -> None:
        if self.fleet.n_complexes == 0:
            return
        # Record one snapshot per calendar day (end of day or every step if < 1 day run)
        day_str = current_time.strftime("%Y-%m-%d")
        st = self.state
        for k in range(self.fleet.n_complexes):
            ci = self.fleet.cell_idx[k]
            ri = self.fleet.river_cell_idx[k]
            self._complex_history.append(
                {
                    "timestamp": current_time.isoformat(),
                    "date": day_str,
                    "pond_complex_id": self.fleet.complex_ids[k],
                    "rep_plant_name": self.fleet.rep_plant_names[k],
                    "state": self.fleet.states[k],
                    "climate_region": self.fleet.climate_regions[k],
                    "primary_fuel_group": self.fleet.primary_fuel_groups[k],
                    "cooling_mode": self.fleet.cooling_modes[k],
                    "rated_mw": float(self.fleet.rated_mw[k]),
                    "delivered_mw": float(self.cx_delivered_mw[k]),
                    "derate_mw": float(self.cx_derate_mw[k]),
                    "scarcity_derate_mw": float(self.cx_scarcity_derate_mw[k]),
                    "q_reject_mwth": float(self.cx_q_reject_mwth[k]),
                    "q_river_mwth": float(self.cx_q_river_mwth[k]),
                    "evap_loss_m3s": float(self.cx_evap_loss_m3s[k]),
                    "tripped": int(self.cx_tripped[k]),
                    "t_air_c": float(st.air_temperature_c[ci]),
                    "t_eq_c": float(st.equilibrium_temperature_c[ci]),
                    "t_river_c": float(st.channel_water_temperature_c[ri]),
                    "q_river_m3s": float(st.flow[ri]),
                    "t_pond_bulk_c": float(self.t_pond_bulk_c[k]),
                    "t_pond_intake_c": float(self.t_pond_intake_c[k]),
                    "t_pond_hotspot_c": float(self.t_pond_hotspot_c[k]),
                }
            )
        self._last_recorded_day = day_str

    def get_complex_dataframe(self) -> pd.DataFrame:
        """Return recorded per-complex simulation time series as a DataFrame."""
        if not self._complex_history:
            return pd.DataFrame()
        return pd.DataFrame(self._complex_history)

    def get_fleet_summary(self) -> dict[str, Any]:
        """Return instantaneous fleet-wide thermal and power reliability KPIs."""
        st = self.state
        if self.fleet.n_complexes == 0:
            return {
                "n_complexes": 0,
                "total_rated_gw": 0.0,
                "total_delivered_gw": 0.0,
                "total_derate_gw": 0.0,
                "tripped_gw": 0.0,
                "n_tripped": 0,
                "total_evap_m3s": 0.0,
                "total_water_deficit_m3s": 0.0,
                "max_river_temp_c": float(np.nanmax(st.channel_water_temperature_c)),
            }
        return {
            "n_complexes": int(self.fleet.n_complexes),
            "total_rated_gw": float(self.fleet.rated_mw.sum() / 1.0e3),
            "total_delivered_gw": float(self.cx_delivered_mw.sum() / 1.0e3),
            "total_derate_gw": float(self.cx_derate_mw.sum() / 1.0e3),
            "scarcity_derate_gw": float(self.cx_scarcity_derate_mw.sum() / 1.0e3),
            "tripped_gw": float(self.fleet.rated_mw[self.cx_tripped == 1].sum() / 1.0e3),
            "n_tripped": int((self.cx_tripped == 1).sum()),
            "n_intake_ge_35c": int((self.t_pond_intake_c >= 35.0).sum()),
            "mean_intake_temp_c": float(np.nanmean(self.t_pond_intake_c)),
            "p90_intake_temp_c": float(np.nanpercentile(self.t_pond_intake_c, 90)),
            "total_q_reject_gwth": float(self.cx_q_reject_mwth.sum() / 1.0e3),
            "total_q_river_gwth": float(self.cx_q_river_mwth.sum() / 1.0e3),
            "total_evap_m3s": float(st.thermal_evaporative_loss_m3s.sum()),
            "total_water_deficit_m3s": float(st.thermal_water_deficit_m3s.sum()),
            "max_river_temp_c": float(np.nanmax(st.channel_water_temperature_c)),
        }

    def finalize(self) -> Path | None:
        """Write optional per-complex time-series summary to the simulation output directory."""
        if not self.config.get("heat.output.write_complex_timeseries", True):
            return None
        df = self.get_complex_dataframe()
        if df.empty:
            return None
        out_dir = Path(f"{self.config.get('simulation.output_path')}/{self.model.name}")
        out_dir.mkdir(parents=True, exist_ok=True)
        fmt = str(self.config.get("heat.output.complex_output_format", "csv")).lower()
        if fmt == "parquet":
            out_path = out_dir / "thermal_complex_timeseries.parquet"
            df.to_parquet(out_path, index=False)
        else:
            out_path = out_dir / "thermal_complex_timeseries.csv"
            df.to_csv(out_path, index=False)
        return out_path
