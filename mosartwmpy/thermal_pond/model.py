"""Top-level ``ThermalPondModel`` subsystem orchestrating cooling-pond & optional river-heat coupling."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mosartwmpy.thermal_pond.feedback import apply_thermal_evaporation_feedback_numba
from mosartwmpy.thermal_pond.fleet import ThermalFleet, load_thermal_fleet
from mosartwmpy.thermal_pond.forcing import ThermalForcingLoader
from mosartwmpy.thermal_pond.ml_operators import compute_local_solar_hour
from mosartwmpy.thermal_pond.pond import (
    initialize_pond_temperatures_numba,
    step_cooling_ponds_numba,
)
from mosartwmpy.thermal_pond.river import (
    RiverDAGTopology,
    build_river_dag_topology,
    route_river_temperature_numba,
)
from mosartwmpy.thermal_pond.thermodynamics import (
    edinger_surface_exchange_grid,
    ryan_harleman_k_s_eff_scalar,
)
from mosartwmpy.update.update import _update_channel_geometry

logger = logging.getLogger(__name__)


class ThermalPondModel:
    """Coupled sub-grid cooling-pond, ``ThermalPondOperator``, Rankine, and optional river-heat model."""

    def __init__(self, model: Any):
        self.model = model
        self.config = model.config
        self.grid = model.grid
        self.state = model.state
        self.parameters = model.parameters
        self.n_active = len(self.grid.id)

        self.two_way_coupling = bool(self.config.get("thermal_pond.two_way_coupling", True))
        self.pond_model = str(self.config.get("thermal_pond.pond_model", "auto")).lower()
        self.pond_intake_offset_c = float(
            self.config.get("thermal_pond.pond_intake_offset_c", 1.27)
        )
        self.max_evap_storage_fraction = float(
            self.config.get("thermal_pond.max_evap_storage_fraction", 0.25)
        )
        self.water_scarcity_curtailment = bool(
            self.config.get("thermal_pond.water_scarcity_curtailment", True)
        )
        self.fixed_thermal_input = bool(
            self.config.get("thermal_pond.fleet.fixed_thermal_input", True)
        )
        self.runoff_multiplier = float(
            self.config.get("thermal_pond.meteorology.runoff_multiplier", 1.0)
        )

        # Optional 1D river & GRanD reservoir thermal routing (off by default)
        self.river_heat_enabled = bool(self.config.get("thermal_pond.river_heat.enabled", False))
        self.min_river_temp_c = float(
            self.config.get("thermal_pond.river_heat.min_temp_c", self.parameters.min_river_temp_c)
        )
        self.max_river_temp_c = float(
            self.config.get("thermal_pond.river_heat.max_temp_c", self.parameters.max_river_temp_c)
        )
        self.topology: RiverDAGTopology | None = None
        if self.river_heat_enabled:
            self.topology = build_river_dag_topology(self.grid)
            # Support restarting a river_heat run from a pond-only or hydrology-only restart file
            if not hasattr(self.state, "channel_water_temperature_c"):
                self.state.channel_water_temperature_c = np.full(
                    self.n_active, np.nan, dtype=np.float64
                )
            if not hasattr(self.state, "reservoir_water_temperature_c"):
                self.state.reservoir_water_temperature_c = np.full(
                    self.n_active, np.nan, dtype=np.float64
                )
            if not hasattr(self.state, "river_heat_injection_mwth"):
                self.state.river_heat_injection_mwth = np.zeros(self.n_active, dtype=np.float64)

        # 1. Load and snap CONUS (or custom) cooling-pond fleet onto active MOSART cells
        self.fleet: ThermalFleet = load_thermal_fleet(self.grid, self.config)

        # 2. Initialize meteorological forcing loader
        self.forcing = ThermalForcingLoader(self.grid, self.config, model.mask)

        # 3. Complex-level dynamic state arrays (length K)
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
        self.ml_hotspot_override_c = np.full(k, np.nan, dtype=np.float64)
        self.last_subgrid_plumes: dict[str, np.ndarray] = {}

        # 4. Optional ThermalPondOperator neural-operator backend
        self.pond_adapter: Any | None = None
        self.active_pond_model: str = "first_law_transient"
        self._init_ml_backend()

        # Scratch buffers for requested evaporative demand and unused river heat in pond-only mode
        self._requested_evap_m3s = np.zeros(self.n_active, dtype=np.float64)
        self._scratch_river_heat_mwth = np.zeros(self.n_active, dtype=np.float64)

        # Fallback reservoir arrays when water_management.enabled is False
        self._empty_nan_res = np.full(self.n_active, np.nan, dtype=np.float64)
        self._empty_zero_res = np.zeros(self.n_active, dtype=np.float64)

        has_pond_restart = bool(np.any(np.isfinite(self.state.pond_bulk_temperature_c)))
        has_river_restart = self.river_heat_enabled and bool(
            np.any(np.isfinite(self.state.channel_water_temperature_c))
        )
        self._initialized_temps = has_pond_restart or has_river_restart
        self._complex_history: list[dict[str, Any]] = []
        self._last_recorded_day: str | None = None
        self._step_count = 0

    def _init_ml_backend(self) -> None:
        if self.pond_model == "thermal_pond_operator":
            from mosartwmpy.thermal_pond.ml_operators import ThermalPondAdapter

            self.pond_adapter = ThermalPondAdapter(self.fleet, self.config)
            self.active_pond_model = "thermal_pond_operator"
        elif self.pond_model == "auto":
            try:
                from mosartwmpy.thermal_pond.ml_operators import ThermalPondAdapter

                self.pond_adapter = ThermalPondAdapter(self.fleet, self.config)
                self.active_pond_model = "thermal_pond_operator"
            except (ImportError, FileNotFoundError) as exc:
                logger.info(
                    "ThermalPondOperator unavailable (%s); falling back to pure-Numba "
                    "`first_law_transient` cooling-pond backend.",
                    exc,
                )
                self.pond_adapter = None
                self.active_pond_model = "first_law_transient"
        elif self.pond_model == "first_law_transient":
            self.pond_adapter = None
            self.active_pond_model = "first_law_transient"
        else:
            raise ValueError(
                f"Unsupported `thermal_pond.pond_model: {self.pond_model}`; expected "
                f"'auto', 'thermal_pond_operator', or 'first_law_transient'."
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
        st = self.state
        if self.river_heat_enabled:
            init_riv = self.config.get("thermal_pond.river_heat.initial_water_temp_c", None)
            if init_riv is not None:
                t_r0 = float(np.clip(float(init_riv), self.min_river_temp_c, self.max_river_temp_c))
                st.channel_water_temperature_c[:] = t_r0
                st.reservoir_water_temperature_c[:] = t_r0
            else:
                t_eq_clamped = np.clip(
                    st.equilibrium_temperature_c, self.min_river_temp_c, self.max_river_temp_c
                )
                st.channel_water_temperature_c[:] = t_eq_clamped
                st.reservoir_water_temperature_c[:] = t_eq_clamped

        ambient_ref = (
            st.channel_water_temperature_c
            if self.river_heat_enabled
            else st.equilibrium_temperature_c
        )

        if self.fleet.n_complexes > 0:
            init_t = self.config.get("thermal_pond.initial_pond_temp_c", None)
            if init_t is not None:
                t0 = float(np.clip(float(init_t), 0.5, 46.0))
                self.t_pond_bulk_c[:] = t0
                self.t_pond_intake_c[:] = np.maximum(t0 - self.pond_intake_offset_c, 0.5)
                for k in range(self.fleet.n_complexes):
                    ci = self.fleet.cell_idx[k]
                    self.cx_k_s_eff[k] = ryan_harleman_k_s_eff_scalar(
                        t0,
                        float(st.air_temperature_c[ci]),
                        float(st.surface_heat_exchange_coeff[ci]),
                        float(st.wind_speed_ms[ci]),
                        bool(self.fleet.has_helper_tower[k] == 1),
                    )
            else:
                initialize_pond_temperatures_numba(
                    self.fleet.n_complexes,
                    self.fleet.cell_idx,
                    self.fleet.river_cell_idx,
                    st.air_temperature_c,
                    st.wet_bulb_temperature_c,
                    st.surface_heat_exchange_coeff,
                    st.equilibrium_temperature_c,
                    st.wind_speed_ms,
                    ambient_ref,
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
                    self.cx_k_s_eff,
                )
            self.t_pond_hotspot_c[:] = self.t_pond_bulk_c + np.where(
                self.fleet.is_primary_tower == 1, 0.0, 2.5
            )
        self._initialized_temps = True

    def step(self, current_time: datetime) -> None:
        """Advance cooling ponds, optional ThermalPondOperator, optional river heat, and feedback."""
        dt_sec = float(self.config.get("simulation.timestep"))
        st = self.state
        gr = self.grid
        wm_on, res_id, res_stor, res_min, res_area = self._reservoir_arrays()

        # 1. Load/perturb meteorology and evaluate Edinger surface heat exchange across grid
        self.forcing.load(st, current_time)
        edinger_ref = (
            st.channel_water_temperature_c if self.river_heat_enabled else st.air_temperature_c
        )
        edinger_surface_exchange_grid(
            self.n_active,
            st.air_temperature_c,
            st.relative_humidity_pct,
            st.wind_speed_ms,
            st.shortwave_radiation_wm2,
            edinger_ref,
            st.wet_bulb_temperature_c,
            st.dew_point_temperature_c,
            st.surface_heat_exchange_coeff,
            st.equilibrium_temperature_c,
        )

        # 2. Cold-start initialization (or restore complex/river temperatures from restart state)
        if not self._initialized_temps:
            self._cold_start_temperatures()
        else:
            if self.river_heat_enabled and not np.any(np.isfinite(st.channel_water_temperature_c)):
                t_eq_clamped = np.clip(
                    st.equilibrium_temperature_c, self.min_river_temp_c, self.max_river_temp_c
                )
                st.channel_water_temperature_c[:] = t_eq_clamped
                st.reservoir_water_temperature_c[:] = t_eq_clamped
            if self.fleet.n_complexes > 0 and np.any(~np.isfinite(self.t_pond_bulk_c)):
                ambient_ref = (
                    st.channel_water_temperature_c
                    if self.river_heat_enabled
                    else st.equilibrium_temperature_c
                )
                for k in range(self.fleet.n_complexes):
                    if not np.isfinite(self.t_pond_bulk_c[k]):
                        ci = self.fleet.cell_idx[k]
                        tb = st.pond_bulk_temperature_c[ci]
                        fallback_tb = (
                            ambient_ref[ci]
                            if (self.river_heat_enabled and np.isfinite(ambient_ref[ci]))
                            else st.equilibrium_temperature_c[ci] + 3.0
                        )
                        self.t_pond_bulk_c[k] = tb if np.isfinite(tb) else fallback_tb
                        ti = st.pond_intake_temperature_c[ci]
                        self.t_pond_intake_c[k] = (
                            ti
                            if np.isfinite(ti)
                            else max(
                                self.t_pond_bulk_c[k] - self.pond_intake_offset_c,
                                st.equilibrium_temperature_c[ci],
                            )
                        )
                        th = st.pond_hotspot_temperature_c[ci]
                        self.t_pond_hotspot_c[k] = (
                            th if np.isfinite(th) else self.t_pond_bulk_c[k] + 2.5
                        )
                        self.cx_k_s_eff[k] = ryan_harleman_k_s_eff_scalar(
                            float(self.t_pond_bulk_c[k]),
                            float(st.air_temperature_c[ci]),
                            float(st.surface_heat_exchange_coeff[ci]),
                            float(st.wind_speed_ms[ci]),
                            bool(self.fleet.has_helper_tower[k] == 1),
                        )

        ambient_water_temp = (
            st.channel_water_temperature_c
            if self.river_heat_enabled
            else st.equilibrium_temperature_c
        )
        river_heat_target = (
            st.river_heat_injection_mwth
            if self.river_heat_enabled
            else self._scratch_river_heat_mwth
        )

        # 3. Cooling ponds, optional ThermalPondOperator 8x8 plumes, and Rankine condenser dispatch
        if self.fleet.n_complexes > 0:
            cfs = self.fleet.capacity_factors_for_time(current_time)

            self.ml_intake_override_c[:] = np.nan
            self.ml_hotspot_override_c[:] = np.nan
            if self.pond_adapter is not None:
                p15, p95, plumes = self.pond_adapter.predict_intake_and_plumes(
                    current_time=current_time,
                    state=st,
                    t_pond_bulk_c=self.t_pond_bulk_c,
                    cx_q_reject_mwth=self.cx_q_reject_mwth,
                    cx_k_s_eff=self.cx_k_s_eff,
                    dt_hours=dt_sec / 3600.0,
                )
                self.ml_intake_override_c[:] = p15
                self.ml_hotspot_override_c[:] = p95
                self.last_subgrid_plumes = plumes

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
                ambient_water_temp,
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
                self.ml_hotspot_override_c,
                self.t_pond_bulk_c,
                self.t_pond_intake_c,
                self.t_pond_hotspot_c,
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
                st.pond_hotspot_temperature_c,
                st.thermal_power_rated_mw,
                st.thermal_power_delivered_mw,
                st.thermal_power_derate_mw,
                st.thermal_heat_rejected_mwth,
                st.thermal_tripped_capacity_mw,
                river_heat_target,
                self._requested_evap_m3s,
            )
        else:
            river_heat_target[:] = 0.0
            self._requested_evap_m3s[:] = 0.0

        # 4. Optional topological 1D river & GRanD reservoir thermal routing
        if self.river_heat_enabled:
            assert self.topology is not None
            route_river_temperature_numba(
                dt_sec,
                self.min_river_temp_c,
                self.max_river_temp_c,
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
                st.channel_water_temperature_c,
                st.reservoir_water_temperature_c,
            )

        # 5. Two-way hydrologic feedback (or one-way diagnostic recording)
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
        day_str = current_time.strftime("%Y-%m-%d")
        st = self.state
        for k in range(self.fleet.n_complexes):
            ci = self.fleet.cell_idx[k]
            ri = self.fleet.river_cell_idx[k]
            t_riv = (
                float(st.channel_water_temperature_c[ri])
                if self.river_heat_enabled
                else float("nan")
            )
            self._complex_history.append(
                {
                    "timestamp": current_time.isoformat(),
                    "date": day_str,
                    "local_solar_hour": compute_local_solar_hour(
                        current_time, float(self.fleet.longitude[k])
                    ),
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
                    "t_river_c": t_riv,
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
        """Return instantaneous fleet-wide cooling-pond, power, and optional river-heat KPIs."""
        st = self.state
        summary: dict[str, Any]
        if self.fleet.n_complexes == 0:
            summary = {
                "pond_model_active": self.active_pond_model,
                "river_heat_enabled": self.river_heat_enabled,
                "n_complexes": 0,
                "total_rated_gw": 0.0,
                "total_delivered_gw": 0.0,
                "total_derate_gw": 0.0,
                "scarcity_derate_gw": 0.0,
                "tripped_gw": 0.0,
                "n_tripped": 0,
                "n_intake_ge_35c": 0,
                "mean_bulk_temp_c": float("nan"),
                "mean_intake_temp_c": float("nan"),
                "p90_intake_temp_c": float("nan"),
                "mean_hotspot_temp_c": float("nan"),
                "max_hotspot_temp_c": float("nan"),
                "total_q_reject_gwth": 0.0,
                "total_evap_m3s": 0.0,
                "total_water_deficit_m3s": 0.0,
            }
        else:
            summary = {
                "pond_model_active": self.active_pond_model,
                "river_heat_enabled": self.river_heat_enabled,
                "n_complexes": int(self.fleet.n_complexes),
                "total_rated_gw": float(self.fleet.rated_mw.sum() / 1.0e3),
                "total_delivered_gw": float(self.cx_delivered_mw.sum() / 1.0e3),
                "total_derate_gw": float(self.cx_derate_mw.sum() / 1.0e3),
                "scarcity_derate_gw": float(self.cx_scarcity_derate_mw.sum() / 1.0e3),
                "tripped_gw": float(self.fleet.rated_mw[self.cx_tripped == 1].sum() / 1.0e3),
                "n_tripped": int((self.cx_tripped == 1).sum()),
                "n_intake_ge_35c": int((self.t_pond_intake_c >= 35.0).sum()),
                "mean_bulk_temp_c": float(np.nanmean(self.t_pond_bulk_c)),
                "mean_intake_temp_c": float(np.nanmean(self.t_pond_intake_c)),
                "p90_intake_temp_c": float(np.nanpercentile(self.t_pond_intake_c, 90)),
                "mean_hotspot_temp_c": float(np.nanmean(self.t_pond_hotspot_c)),
                "max_hotspot_temp_c": float(np.nanmax(self.t_pond_hotspot_c)),
                "total_q_reject_gwth": float(self.cx_q_reject_mwth.sum() / 1.0e3),
                "total_evap_m3s": float(st.thermal_evaporative_loss_m3s.sum()),
                "total_water_deficit_m3s": float(st.thermal_water_deficit_m3s.sum()),
            }
        if self.river_heat_enabled:
            summary["total_q_river_gwth"] = float(self.cx_q_river_mwth.sum() / 1.0e3)
            summary["mean_river_temp_c"] = float(np.nanmean(st.channel_water_temperature_c))
            summary["max_river_temp_c"] = float(np.nanmax(st.channel_water_temperature_c))
        return summary

    def finalize(self) -> Path | None:
        """Write optional per-complex time-series summary to the simulation output directory."""
        if not self.config.get("thermal_pond.output.write_complex_timeseries", True):
            return None
        df = self.get_complex_dataframe()
        if df.empty:
            return None
        out_dir = Path(f"{self.config.get('simulation.output_path')}/{self.model.name}")
        out_dir.mkdir(parents=True, exist_ok=True)
        fmt = str(self.config.get("thermal_pond.output.complex_output_format", "csv")).lower()
        if fmt == "parquet":
            out_path = out_dir / "thermal_pond_complex_timeseries.parquet"
            df.to_parquet(out_path, index=False)
        else:
            out_path = out_dir / "thermal_pond_complex_timeseries.csv"
            df.to_csv(out_path, index=False)
        return out_path
