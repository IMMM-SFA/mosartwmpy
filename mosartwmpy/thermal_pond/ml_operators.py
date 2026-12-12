"""Optional ``[thermal]`` neural-operator adapter for ``mosartwmpy.thermal_pond``.

Lazily imports ``torch`` and ``thermal`` so base ``mosartwmpy`` installations remain lightweight.
Provides ``ThermalPondAdapter``: runs the pretrained 28,064-parameter CONUS
``ThermalPondOperator`` v2 diurnal model (trained on fused Landsat 8/9 + NASA/JPL ECOSTRESS
Collection 2 with NRC daily nuclear + EPA CAMD hourly CEMS fossil heat input) at MOSART-WM ``8x8``
sub-grid scale to resolve cool-end condenser intake (p15), outfall hotspot (p95), and full 2D
sub-grid cooling-pond plumes across the full 24-hour solar cycle.
"""

from __future__ import annotations

import importlib.resources
import logging
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from benedict.dicts import benedict as Benedict

from mosartwmpy.state.state import State
from mosartwmpy.thermal_pond.fleet import ThermalFleet

logger = logging.getLogger(__name__)


def _require_thermal_ml():
    try:
        import torch
        from thermal.operators_2d import ThermalPondOperator
    except ImportError as exc:
        raise ImportError(
            "Using `thermal_pond.pond_model: thermal_pond_operator` requires the optional "
            "`[thermal]` dependencies (`torch` and `thermal`). "
            'Install them with `pip install -e ".[thermal]"`.'
        ) from exc
    return torch, ThermalPondOperator


def _default_data_path(filename: str) -> Path:
    return Path(str(importlib.resources.files("mosartwmpy.thermal_pond.data").joinpath(filename)))


def compute_local_solar_hour(current_time: datetime, lon_deg: float) -> float:
    """Compute local solar hour in ``[0, 24)`` from naive UTC ``current_time`` and longitude."""
    utc_hr = (
        float(current_time.hour)
        + float(current_time.minute) / 60.0
        + float(current_time.second) / 3600.0
    )
    lon = float(lon_deg) if np.isfinite(lon_deg) else -95.0
    return float((utc_hr + lon / 15.0) % 24.0)


class ThermalPondAdapter:
    """Batch ``8x8`` sub-grid cooling-pond surrogate backed by ``thermal.ThermalPondOperator`` v2."""

    def __init__(self, fleet: ThermalFleet, config: Benedict):
        torch, ThermalPondOperator = _require_thermal_ml()
        self.torch = torch
        self.fleet = fleet
        self.device = torch.device(str(config.get("thermal_pond.ml_operators.device", "cpu")))
        self.sensor_calibration = str(
            config.get("thermal_pond.ml_operators.sensor_calibration", "landsat")
        ).lower()
        if self.sensor_calibration not in ("landsat", "ecostress"):
            raise ValueError(
                f"Unsupported `thermal_pond.ml_operators.sensor_calibration: "
                f"{self.sensor_calibration}`; expected 'landsat' or 'ecostress'."
            )

        ckpt_cfg = config.get("thermal_pond.ml_operators.checkpoint_path", None)
        geom_cfg = config.get("thermal_pond.ml_operators.pond_geometries_path", None)
        if ckpt_cfg:
            ckpt_path = Path(ckpt_cfg)
        else:
            cems_default = _default_data_path("thermal_pond_conus_diurnal_v2_cems.pt")
            ckpt_path = (
                cems_default
                if cems_default.exists()
                else _default_data_path("thermal_pond_conus_diurnal_v2.pt")
            )
        geom_path = (
            Path(geom_cfg) if geom_cfg else _default_data_path("conus_pond_geometries_8x8.npz")
        )
        if not ckpt_path.exists():
            raise FileNotFoundError(f"ThermalPondOperator checkpoint not found: {ckpt_path}")
        if not geom_path.exists():
            raise FileNotFoundError(f"CONUS pond geometry pack not found: {geom_path}")

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        # Support packaged v2 nested `config` schema as well as flat custom checkpoints
        cfg_dict = ckpt.get("config", ckpt)
        self.in_channels = int(cfg_dict["in_channels"])
        self.forcing_dim = int(cfg_dict["forcing_dim"])
        self.model = ThermalPondOperator(
            in_channels=self.in_channels,
            forcing_dim=self.forcing_dim,
            modes=int(cfg_dict["modes"]),
            width=int(cfg_dict["width"]),
            n_layers=int(cfg_dict["n_layers"]),
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        raw_mu = ckpt["forcing_mean"] if "forcing_mean" in ckpt else ckpt["f_mu"]
        raw_sd = ckpt["forcing_std"] if "forcing_std" in ckpt else ckpt["f_sd"]
        self.f_mu = np.asarray(raw_mu, dtype=np.float32).reshape(-1)
        self.f_sd = np.asarray(raw_sd, dtype=np.float32).reshape(-1)
        self.f_sd = np.where(self.f_sd < 1e-6, 1.0, self.f_sd).astype(np.float32)
        self.forcing_names: list[str] = list(ckpt.get("forcing_names", []))
        self.sensors: list[str] = list(ckpt.get("sensors", ["landsat-8", "landsat-9"]))
        self.operational_forcing: list[str] = list(ckpt.get("operational_forcing", []))
        self.n_params = int(sum(p.numel() for p in self.model.parameters()))
        self.validation_metrics: dict[str, Any] = ckpt.get("validation_metrics", {})
        self.metrics_by_res: dict[str, dict[str, float]] = (
            self.validation_metrics.get("landsat_by_res") or ckpt.get("metrics_by_res") or {}
        )
        self.combined_metrics_by_res: dict[str, dict[str, float]] = self.validation_metrics.get(
            "combined_by_res", {}
        )
        self.ecostress_metrics_by_res: dict[str, dict[str, float]] = self.validation_metrics.get(
            "ecostress_by_res", {}
        )

        geom = np.load(geom_path, allow_pickle=False)
        self._geom_npz = {k: geom[k] for k in geom.files}
        cid_to_gidx = {str(c): idx for idx, c in enumerate(geom["complex_ids"].tolist())}

        matched_fleet_idx: list[int] = []
        matched_geom_idx: list[int] = []
        for k, cid in enumerate(fleet.complex_ids):
            if fleet.is_primary_tower[k] == 1:
                continue
            gidx = cid_to_gidx.get(cid)
            if gidx is not None:
                matched_fleet_idx.append(k)
                matched_geom_idx.append(gidx)

        self.matched_fleet_idx = np.array(matched_fleet_idx, dtype=np.int64)
        self.matched_cids = [fleet.complex_ids[k] for k in matched_fleet_idx]
        b_size = len(matched_geom_idx)
        if b_size > 0:
            g_arr = np.array(matched_geom_idx, dtype=np.int64)
            s8_all = geom["spatial8"][g_arr].astype(np.float32)
            # Support both 7-channel (full calibrated) and 4-channel (zero-shot) checkpoints cleanly
            if s8_all.shape[1] > self.in_channels:
                s8_all = s8_all[:, : self.in_channels]
            self.spatial8 = torch.from_numpy(s8_all).to(self.device)
            self.mask8_np = geom["mask8"][g_arr].astype(np.float32)
            self.pde_anom8_np = geom["pde_anom8"][g_arr].astype(np.float32)
            self.bias_cal_np = geom["bias_cal_c"][g_arr].astype(np.float32)
            self.dx_m_np = geom["dx_m"][g_arr].astype(np.float32)
        else:
            self.spatial8 = None
            self.mask8_np = np.empty((0, 8, 8), dtype=np.float32)
            self.pde_anom8_np = np.empty((0, 8, 8), dtype=np.float32)
            self.bias_cal_np = np.empty(0, dtype=np.float32)
            self.dx_m_np = np.empty(0, dtype=np.float32)

        # Rolling meteorological EMA memory (24h, 72h, 168h) per matched complex
        # Enables genuine multi-day synoptic inertia and diurnal air anomaly on transient runs
        self._ema_initialized = False
        self._ema_24h = np.zeros((b_size, 6), dtype=np.float64)  # air, wb, teq, ks, sw, wind
        self._ema_72h = np.zeros((b_size, 5), dtype=np.float64)  # air, wb, teq, ks, sw
        self._ema_168h = np.zeros((b_size, 2), dtype=np.float64)  # air, teq

        logger.info(
            "Loaded ThermalPondOperator (%d params, %d-dim forcing, sensors=%s) for %d/%d "
            "active pond complexes at 8x8 scale.",
            self.n_params,
            self.forcing_dim,
            ",".join(self.sensors),
            b_size,
            fleet.n_complexes,
        )

    def _update_meteorology_ema(self, state: State, dt_hours: float) -> None:
        """Update per-complex 24h / 72h / 168h meteorological EMAs once per MOSART step."""
        b_size = len(self.matched_fleet_idx)
        if b_size == 0:
            return
        inst = np.empty((b_size, 6), dtype=np.float64)
        for j, k in enumerate(self.matched_fleet_idx):
            ci = int(self.fleet.cell_idx[k])
            inst[j, 0] = float(state.air_temperature_c[ci])
            inst[j, 1] = float(state.wet_bulb_temperature_c[ci])
            inst[j, 2] = float(state.equilibrium_temperature_c[ci])
            inst[j, 3] = float(state.surface_heat_exchange_coeff[ci])
            inst[j, 4] = float(state.shortwave_radiation_wm2[ci])
            inst[j, 5] = float(state.wind_speed_ms[ci])

        if not self._ema_initialized:
            self._ema_24h[:] = inst
            self._ema_72h[:] = inst[:, :5]
            self._ema_168h[:, 0] = inst[:, 0]
            self._ema_168h[:, 1] = inst[:, 2]
            self._ema_initialized = True
            return

        dt_h = max(float(dt_hours), 0.25)
        a24 = 1.0 - math.exp(-dt_h / 24.0)
        a72 = 1.0 - math.exp(-dt_h / 72.0)
        a168 = 1.0 - math.exp(-dt_h / 168.0)
        self._ema_24h[:] = (1.0 - a24) * self._ema_24h + a24 * inst
        self._ema_72h[:] = (1.0 - a72) * self._ema_72h + a72 * inst[:, :5]
        self._ema_168h[:, 0] = (1.0 - a168) * self._ema_168h[:, 0] + a168 * inst[:, 0]
        self._ema_168h[:, 1] = (1.0 - a168) * self._ema_168h[:, 1] + a168 * inst[:, 2]

    def _build_forcing_vector(
        self,
        j: int,
        k: int,
        dx_m: float,
        current_time: datetime,
        state: State,
        t_pond_bulk: float,
        q_reject_mwth: float,
        k_s_eff: float,
    ) -> np.ndarray:
        ci = int(self.fleet.cell_idx[k])
        air = float(state.air_temperature_c[ci])
        wb = float(state.wet_bulb_temperature_c[ci])
        teq = float(state.equilibrium_temperature_c[ci])
        ks = float(state.surface_heat_exchange_coeff[ci])
        sw = float(state.shortwave_radiation_wm2[ci])
        wind = float(state.wind_speed_ms[ci])

        if self._ema_initialized and j < len(self._ema_24h):
            air_24, wb_24, teq_24, ks_24, sw_24, w_24 = self._ema_24h[j]
            air_72, wb_72, teq_72, ks_72, sw_72 = self._ema_72h[j]
            air_168, teq_168 = self._ema_168h[j]
        else:
            air_24, wb_24, teq_24, ks_24, sw_24, w_24 = air, wb, teq, ks, sw, wind
            air_72, wb_72, teq_72, ks_72, sw_72 = air, wb, teq, ks, sw
            air_168, teq_168 = air, teq

        doy = float(current_time.timetuple().tm_yday)
        doy_ang = 2.0 * math.pi * doy / 365.25
        area_m2 = max(float(self.fleet.pond_area_m2[k]), 5.0e4)
        area_km2 = area_m2 / 1.0e6
        depth_m = float(self.fleet.pond_depth_m[k])
        q_rej = max(float(q_reject_mwth), 0.0)
        if q_rej <= 1.0:
            # First step before Rankine dispatch: use nominal design waste heat
            q_rej = float(
                self.fleet.rated_mw[k]
                * self.fleet.steam_fraction[k]
                * (1.0 / max(float(self.fleet.base_eff[k]), 0.2) - 1.0)
            )
        actual_flux = (q_rej * 1.0e6) / area_m2
        eff_flux = actual_flux * float(self.fleet.q_pond_share[k])
        is_oc = float(self.fleet.is_once_through[k])
        has_ht = float(self.fleet.has_helper_tower[k])
        flush = float(self.fleet.river_flush_fraction[k])
        cap_mw = max(float(self.fleet.rated_mw[k]), 0.0)
        is_nuc = 1.0 if self.fleet.primary_fuel_groups[k] in ("NUC", "NUCLEAR") else 0.0
        fl_excess = float(t_pond_bulk - teq_72) if np.isfinite(t_pond_bulk) else 3.0

        # Base 34 features matching thermal.conus_dataset._extract_forcing_matrix
        base_feats = [
            air,
            wb,
            teq,
            ks,
            sw,
            wind,  # inst (6)
            float(air_24),
            float(wb_24),
            float(teq_24),
            float(ks_24),
            float(sw_24),
            float(w_24),  # 24h (6)
            float(air_72),
            float(wb_72),
            float(teq_72),
            float(ks_72),
            float(sw_72),  # 72h (5)
            float(air_168),
            float(teq_168),
            math.sin(doy_ang),
            math.cos(doy_ang),  # 168h + doy (4)
            math.log1p(q_rej),
            math.log1p(actual_flux),
            math.log1p(eff_flux),
            math.log1p(area_km2),
            depth_m,
            is_oc,
            has_ht,
            flush,
            math.log1p(cap_mw),
            is_nuc,
            fl_excess,
            float(k_s_eff),
            math.log2(max(dx_m, 15.0) / 60.0),
        ]

        if self.forcing_dim >= 40:
            # Append 6 ECOSTRESS diurnal/sensor scalars (indices 34..39)
            solar_hr = compute_local_solar_hour(current_time, float(self.fleet.longitude[k]))
            solar_ang = 2.0 * math.pi * solar_hr / 24.0
            is_daytime = 1.0 if sw > 10.0 else 0.0
            skin_warm_proxy = math.log1p(max(sw, 0.0) / max(wind, 0.5))
            diurnal_air_anom = air - float(air_24)
            is_ecostress = 1.0 if self.sensor_calibration == "ecostress" else 0.0
            base_feats.extend(
                [
                    math.sin(solar_ang),
                    math.cos(solar_ang),
                    is_daytime,
                    skin_warm_proxy,
                    diurnal_air_anom,
                    is_ecostress,
                ]
            )

        vec = np.asarray(base_feats[: self.forcing_dim], dtype=np.float32)
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def predict_intake_and_plumes(
        self,
        current_time: datetime,
        state: State,
        t_pond_bulk_c: np.ndarray,
        cx_q_reject_mwth: np.ndarray,
        cx_k_s_eff: np.ndarray,
        dt_hours: float = 3.0,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Run vectorized ``8x8`` ThermalPondOperator inference for all matched active ponds."""
        k_total = self.fleet.n_complexes
        p15_out = np.full(k_total, np.nan, dtype=np.float64)
        p95_out = np.full(k_total, np.nan, dtype=np.float64)
        plumes: dict[str, np.ndarray] = {}

        if self.spatial8 is None or len(self.matched_fleet_idx) == 0:
            return p15_out, p95_out, plumes

        self._update_meteorology_ema(state, dt_hours)

        b_size = len(self.matched_fleet_idx)
        f_raw = np.empty((b_size, self.forcing_dim), dtype=np.float32)
        anchors = np.empty((b_size, 1, 8, 8), dtype=np.float32)

        for j, k in enumerate(self.matched_fleet_idx):
            ci = int(self.fleet.cell_idx[k])
            tb = (
                float(t_pond_bulk_c[k])
                if np.isfinite(t_pond_bulk_c[k])
                else float(state.equilibrium_temperature_c[ci]) + 3.0
            )
            f_raw[j] = self._build_forcing_vector(
                j,
                int(k),
                float(self.dx_m_np[j]),
                current_time,
                state,
                tb,
                float(cx_q_reject_mwth[k]),
                float(cx_k_s_eff[k]),
            )
            # Anchor 8x8 field on live transient First-Law bulk temperature + PDE plume anomaly
            if self.in_channels >= 7:
                anchors[j, 0] = tb + self.pde_anom8_np[j] + 0.5 * self.bias_cal_np[j]
            else:
                anchors[j, 0] = tb

        f_z = (f_raw - self.f_mu[None, :]) / self.f_sd[None, :]
        with self.torch.no_grad():
            f_t = self.torch.from_numpy(f_z).to(self.device)
            a_t = self.torch.from_numpy(anchors).to(self.device)
            pred = self.model(self.spatial8, f_t, anchor=a_t).cpu().numpy()[:, 0]  # (B, 8, 8)

        pred = np.clip(pred, 0.5, 46.0)
        for j, k in enumerate(self.matched_fleet_idx):
            mask = self.mask8_np[j] > 0.5
            vals = pred[j][mask] if mask.any() else pred[j].ravel()
            p15_val = float(np.percentile(vals, 15))
            p95_val = float(np.percentile(vals, 95))
            p15_out[k] = p15_val
            p95_out[k] = max(p95_val, p15_val)
            plumes[self.matched_cids[j]] = np.where(mask, pred[j], np.nan)

        return p15_out, p95_out, plumes

    def predict_highres_showcase(
        self,
        complex_id: str,
        current_time: datetime,
        state: State,
        t_pond_bulk_c: np.ndarray,
        cx_q_reject_mwth: np.ndarray,
        cx_k_s_eff: np.ndarray,
    ) -> dict[str, Any] | None:
        """Predict both ``64x64`` and ``8x8`` ThermalPondOperator plumes for showcase ponds."""
        key_s = f"spatial64_{complex_id}"
        if key_s not in self._geom_npz or complex_id not in self.matched_cids:
            return None
        j = self.matched_cids.index(complex_id)
        k = int(self.matched_fleet_idx[j])
        ci = int(self.fleet.cell_idx[k])
        tb = (
            float(t_pond_bulk_c[k])
            if np.isfinite(t_pond_bulk_c[k])
            else float(state.equilibrium_temperature_c[ci]) + 3.0
        )
        f_raw = self._build_forcing_vector(
            j,
            k,
            float(self.dx_m_np[j]),
            current_time,
            state,
            tb,
            float(cx_q_reject_mwth[k]),
            float(cx_k_s_eff[k]),
        )
        f_z = ((f_raw - self.f_mu) / self.f_sd)[None, :]
        s64 = self._geom_npz[key_s][None, : self.in_channels, ...].astype(np.float32)
        m64 = self._geom_npz[f"mask64_{complex_id}"] > 0.5
        pa64 = self._geom_npz[f"pde_anom64_{complex_id}"]
        if self.in_channels >= 7:
            a64 = (tb + pa64 + 0.5 * self.bias_cal_np[j])[None, None, ...].astype(np.float32)
            a8 = (tb + self.pde_anom8_np[j] + 0.5 * self.bias_cal_np[j])[None, None, ...].astype(
                np.float32
            )
        else:
            a64 = np.full((1, 1, 64, 64), tb, dtype=np.float32)
            a8 = np.full((1, 1, 8, 8), tb, dtype=np.float32)
        m8 = self.mask8_np[j] > 0.5

        with self.torch.no_grad():
            f_t = self.torch.from_numpy(f_z).to(self.device)
            p64 = (
                self.model(
                    self.torch.from_numpy(s64).to(self.device),
                    f_t,
                    anchor=self.torch.from_numpy(a64).to(self.device),
                )
                .cpu()
                .numpy()[0, 0]
            )
            p8 = (
                self.model(
                    self.spatial8[j : j + 1],
                    f_t,
                    anchor=self.torch.from_numpy(a8).to(self.device),
                )
                .cpu()
                .numpy()[0, 0]
            )

        p64 = np.clip(p64, 0.5, 46.0)
        p8 = np.clip(p8, 0.5, 46.0)
        return {
            "plume_64": np.where(m64, p64, np.nan),
            "plume_8": np.where(m8, p8, np.nan),
            "mask_64": m64,
            "mask_8": m8,
            "p15_64": float(np.percentile(p64[m64], 15)),
            "p95_64": float(np.percentile(p64[m64], 95)),
            "p15_8": float(np.percentile(p8[m8], 15)),
            "p95_8": float(np.percentile(p8[m8], 95)),
            "local_solar_hour": compute_local_solar_hour(
                current_time, float(self.fleet.longitude[k])
            ),
        }
