"""Optional ``[thermal]`` neural-operator adapters for ``mosartwmpy.heat``.

Lazily imports ``torch`` and ``thermal`` so base ``mosartwmpy`` installations remain lightweight.
Provides:
  - ``GeoThermalPondAdapter``: Runs the pretrained 27.7k-parameter CONUS ``GeoThermalOperator``
    at MOSART-WM ``8x8`` sub-grid scale (0.00 degC coarsening drift) to resolve cool-end intake
    (p15), outfall hotspot (p95), and full 2D sub-grid cooling-pond plumes.
  - ``RiverGNOResidualAdapter``: Applies bounded (<= 0.5 degC/h) ``SharedEdgeThermalOperator``
    edge residuals from the pretrained Upper Illinois ``RiverThermalGNO`` along matched river
    corridor cells.
"""

from __future__ import annotations

import importlib.resources
import logging
import math
from datetime import datetime
from pathlib import Path

import numpy as np
from benedict.dicts import benedict as Benedict

from mosartwmpy.grid.grid import Grid
from mosartwmpy.heat.fleet import ThermalFleet
from mosartwmpy.heat.river import RiverDAGTopology
from mosartwmpy.heat.thermodynamics import CP_WATER_J_KG_K, RHO_WATER_KG_M3
from mosartwmpy.state.state import State

logger = logging.getLogger(__name__)


def _require_thermal_ml():
    try:
        import torch
        from thermal.operators_2d import GeoThermalOperator
        from thermal.river_graph import SharedEdgeThermalOperator
    except ImportError as exc:
        raise ImportError(
            "Using `heat.pond_model: geothermal_operator` or `heat.river_model: gno_hybrid` "
            "requires the optional `[thermal]` dependencies (`torch` and `thermal`). "
            'Install them with `pip install -e ".[thermal]"`.'
        ) from exc
    return torch, GeoThermalOperator, SharedEdgeThermalOperator


def _default_data_path(filename: str) -> Path:
    return Path(str(importlib.resources.files("mosartwmpy.heat.data").joinpath(filename)))


class GeoThermalPondAdapter:
    """Batch ``8x8`` sub-grid cooling-pond surrogate backed by ``thermal.GeoThermalOperator``."""

    def __init__(self, fleet: ThermalFleet, config: Benedict):
        torch, GeoThermalOperator, _ = _require_thermal_ml()
        self.torch = torch
        self.fleet = fleet
        self.device = torch.device(str(config.get("heat.ml_operators.device", "cpu")))

        ckpt_cfg = config.get("heat.ml_operators.geothermal_checkpoint_path", None)
        geom_cfg = config.get("heat.ml_operators.pond_geometries_path", None)
        ckpt_path = Path(ckpt_cfg) if ckpt_cfg else _default_data_path("geothermal_conus_27k.pt")
        geom_path = (
            Path(geom_cfg) if geom_cfg else _default_data_path("conus_pond_geometries_8x8.npz")
        )
        if not ckpt_path.exists():
            raise FileNotFoundError(f"GeoThermalOperator checkpoint not found: {ckpt_path}")
        if not geom_path.exists():
            raise FileNotFoundError(f"CONUS pond geometry pack not found: {geom_path}")

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model = GeoThermalOperator(
            in_channels=int(ckpt["in_channels"]),
            forcing_dim=int(ckpt["forcing_dim"]),
            modes=int(ckpt["modes"]),
            width=int(ckpt["width"]),
            n_layers=int(ckpt["n_layers"]),
        ).to(self.device)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

        self.f_mu = np.asarray(ckpt["f_mu"], dtype=np.float32)
        self.f_sd = np.asarray(ckpt["f_sd"], dtype=np.float32)
        self.n_params = int(ckpt.get("n_params", sum(p.numel() for p in self.model.parameters())))
        self.metrics_by_res = ckpt.get("metrics_by_res", {})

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
        if matched_geom_idx:
            g_arr = np.array(matched_geom_idx, dtype=np.int64)
            self.spatial8 = torch.from_numpy(geom["spatial8"][g_arr]).to(self.device)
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

        logger.info(
            "Loaded GeoThermalOperator (%d params) for %d/%d active pond complexes at 8x8 scale.",
            self.n_params,
            len(self.matched_fleet_idx),
            fleet.n_complexes,
        )

    def _build_forcing_vector(
        self,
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

        doy = float(current_time.timetuple().tm_yday)
        ang = 2.0 * math.pi * doy / 365.25
        area_m2 = max(float(self.fleet.pond_area_m2[k]), 5.0e4)
        area_km2 = area_m2 / 1.0e6
        depth_m = float(self.fleet.pond_depth_m[k])
        q_rej = max(float(q_reject_mwth), 0.0)
        if q_rej <= 1.0:
            # First step before dispatch: use nominal design heat rejection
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
        fl_excess = float(t_pond_bulk - teq) if np.isfinite(t_pond_bulk) else 3.0

        # Exact 34-feature order matching thermal.conus_dataset._extract_forcing_matrix
        vec = np.array(
            [
                air,
                wb,
                teq,
                ks,
                sw,
                wind,  # inst (6)
                air,
                wb,
                teq,
                ks,
                sw,
                wind,  # 24h (6)
                air,
                wb,
                teq,
                ks,
                sw,  # 72h (5)
                air,
                teq,
                math.sin(ang),
                math.cos(ang),  # 168h + doy (4)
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
            ],
            dtype=np.float32,
        )
        return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)

    def predict_intake_and_plumes(
        self,
        current_time: datetime,
        state: State,
        t_pond_bulk_c: np.ndarray,
        cx_q_reject_mwth: np.ndarray,
        cx_k_s_eff: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Run vectorized ``8x8`` GeoThermalOperator inference for all matched active ponds."""
        k_total = self.fleet.n_complexes
        p15_out = np.full(k_total, np.nan, dtype=np.float64)
        p95_out = np.full(k_total, np.nan, dtype=np.float64)
        plumes: dict[str, np.ndarray] = {}

        if self.spatial8 is None or len(self.matched_fleet_idx) == 0:
            return p15_out, p95_out, plumes

        b_size = len(self.matched_fleet_idx)
        f_raw = np.empty((b_size, len(self.f_mu)), dtype=np.float32)
        anchors = np.empty((b_size, 1, 8, 8), dtype=np.float32)

        for j, k in enumerate(self.matched_fleet_idx):
            ci = int(self.fleet.cell_idx[k])
            tb = (
                float(t_pond_bulk_c[k])
                if np.isfinite(t_pond_bulk_c[k])
                else float(state.equilibrium_temperature_c[ci]) + 3.0
            )
            f_raw[j] = self._build_forcing_vector(
                int(k),
                float(self.dx_m_np[j]),
                current_time,
                state,
                tb,
                float(cx_q_reject_mwth[k]),
                float(cx_k_s_eff[k]),
            )
            # Anchor 8x8 field on live transient First-Law bulk temperature + PDE plume anomaly
            anchors[j, 0] = tb + self.pde_anom8_np[j] + 0.5 * self.bias_cal_np[j]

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
    ) -> dict[str, np.ndarray] | None:
        """Predict both ``64x64`` and ``8x8`` GeoThermalOperator plumes for showcase ponds."""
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
            k,
            float(self.dx_m_np[j]),
            current_time,
            state,
            tb,
            float(cx_q_reject_mwth[k]),
            float(cx_k_s_eff[k]),
        )
        f_z = ((f_raw - self.f_mu) / self.f_sd)[None, :]
        s64 = self._geom_npz[key_s][None, ...]
        m64 = self._geom_npz[f"mask64_{complex_id}"] > 0.5
        pa64 = self._geom_npz[f"pde_anom64_{complex_id}"]
        a64 = (tb + pa64 + 0.5 * self.bias_cal_np[j])[None, None, ...]

        a8 = (tb + self.pde_anom8_np[j] + 0.5 * self.bias_cal_np[j])[None, None, ...]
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
        }


class RiverGNOResidualAdapter:
    """Applies pretrained Upper Illinois ``RiverThermalGNO`` bounded edge residuals."""

    def __init__(self, grid: Grid, config: Benedict):
        torch, _, SharedEdgeThermalOperator = _require_thermal_ml()
        self.torch = torch
        self.grid = grid
        self.device = torch.device(str(config.get("heat.ml_operators.device", "cpu")))

        ckpt_cfg = config.get("heat.ml_operators.river_gno_checkpoint_path", None)
        ckpt_path = Path(ckpt_cfg) if ckpt_cfg else _default_data_path("river_gno_illinois.pt")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"RiverThermalGNO checkpoint not found: {ckpt_path}")

        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.edge_op = SharedEdgeThermalOperator(hidden_dim=int(ckpt.get("hidden_dim", 32))).to(
            self.device
        )
        self.edge_op.load_state_dict(ckpt["edge_op_state_dict"])
        self.edge_op.eval()
        self.holdout_metrics = ckpt.get("holdout_2024_metrics", {})

        # Match mainstem cells along the validated Upper Illinois River corridor
        lats = np.asarray(grid.latitude, dtype=np.float64)
        lons = np.asarray(grid.longitude, dtype=np.float64)
        ups = np.asarray(grid.upstream_cell_count, dtype=np.int64)
        corridor = (
            (lats >= 41.15) & (lats <= 41.60) & (lons >= -89.15) & (lons <= -88.00) & (ups >= 15)
        )
        self.corridor_cells = np.flatnonzero(corridor).astype(np.int64)
        logger.info(
            "Loaded RiverThermalGNO edge operator for %d active Upper Illinois corridor cells.",
            len(self.corridor_cells),
        )

    def compute_cell_residuals(
        self,
        current_time: datetime,
        state: State,
        topology: RiverDAGTopology,
        out_residual_c_per_h: np.ndarray,
    ) -> None:
        """Populate bounded GNO residual rates [degC/h] on matched Upper Illinois corridor cells."""
        out_residual_c_per_h[:] = 0.0
        if len(self.corridor_cells) == 0:
            return

        doy = float(current_time.timetuple().tm_yday)
        ang = 2.0 * math.pi * doy / 365.25
        doy_sin = math.sin(ang)
        doy_cos = math.cos(ang)
        rho_cp = RHO_WATER_KG_M3 * CP_WATER_J_KG_K

        feats = np.empty((len(self.corridor_cells), 8), dtype=np.float32)
        for j, ci in enumerate(self.corridor_cells):
            i = int(ci)
            t_cur = (
                float(state.channel_water_temperature_c[i])
                if np.isfinite(state.channel_water_temperature_c[i])
                else float(state.equilibrium_temperature_c[i])
            )
            # Mass-weighted upstream temperature
            s0, s1 = int(topology.up_indptr[i]), int(topology.up_indptr[i + 1])
            q_up = 0.0
            qt_up = 0.0
            for ptr in range(s0, s1):
                u = int(topology.up_indices[ptr])
                qu = max(float(state.flow[u]), 0.0)
                tu = (
                    float(state.channel_water_temperature_c[u])
                    if np.isfinite(state.channel_water_temperature_c[u])
                    else float(state.equilibrium_temperature_c[u])
                )
                q_up += qu
                qt_up += qu * tu
            t_up = (qt_up / q_up) if q_up > 1e-3 else t_cur
            t_eq = float(state.equilibrium_temperature_c[i])
            ks = float(state.surface_heat_exchange_coeff[i])
            l_km = max(float(self.grid.channel_length[i]) / 1000.0, 1.0)
            q_m3s = max(float(state.flow[i]), 10.0)
            dt_plant = min(
                max((float(state.river_heat_injection_mwth[i]) * 1.0e6) / (rho_cp * q_m3s), 0.0),
                12.0,
            )
            feats[j] = [
                (t_cur - t_up) / 5.0,
                (t_cur - t_eq) / 10.0,
                math.log(l_km / 30.0),
                math.log(min(max(q_m3s / 250.0, 0.05), 20.0)),
                (ks - 25.0) / 15.0,
                dt_plant / 5.0,
                doy_sin,
                doy_cos,
            ]

        with self.torch.no_grad():
            f_t = self.torch.from_numpy(feats).to(self.device)
            res = (
                (
                    self.edge_op.max_edge_res_c_per_h
                    * self.torch.tanh(self.edge_op.msg_net(f_t).squeeze(-1))
                )
                .cpu()
                .numpy()
            )

        out_residual_c_per_h[self.corridor_cells] = res.astype(np.float64)
