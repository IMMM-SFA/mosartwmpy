"""Export compact pretrained neural-operator artifacts from ``thermal`` into ``mosartwmpy/heat/data/``.

Reads verified archived datasets from the companion ``thermal`` repository (strictly read-only),
trains deterministic reference checkpoints matching ``thermal``'s CONUS Exp E (2018-2023 train,
2024-2025 holdout) and Upper Illinois River Exp 3B (2021-2023 train, 2024-2025 holdout), and
writes compact self-contained weights and 8x8 static pond geometry packs under
``mosartwmpy/heat/data/``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from thermal.conus_dataset import (
    build_chronological_physics_channels,
    downsample_batch_masked,
    evaluate_predictions_np,
    load_conus_scene_dataset,
)
from thermal.operators_2d import (
    GeoThermalOperator,
    masked_water_huber,
    masked_water_mse,
)
from thermal.river_data import build_illinois_cascade_dataset
from thermal.river_graph import RiverThermalGNO, prepare_graph_tensors
from thermal.river_models import evaluate_1d_metrics


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_geothermal_conus(thermal_root: Path, out_dir: Path, epochs: int = 32) -> dict[str, Any]:
    """Train & export the 27.7k-param CONUS GeoThermalOperator and 8x8 pond geometry pack."""
    data_dir = thermal_root / "data" / "conus_cooling_ponds"
    raw_dir = thermal_root / "data" / "archive" / "raw"

    ds = load_conus_scene_dataset(data_dir=data_dir, raw_dir=raw_dir, min_scenes=8)
    df = ds["df"]

    qual_cids = {
        cid
        for cid, g in df.groupby("pond_complex_id")
        if (g["year"] <= 2023).sum() >= 2 and (g["year"] >= 2024).sum() >= 1
    }
    keep = df["pond_complex_id"].isin(qual_cids).to_numpy()
    tr_all = (df["year"] <= 2023).to_numpy() & keep
    te_all = (df["year"] >= 2024).to_numpy() & keep

    extra3, pde_a, cal_pde_a, _tpl_raw = build_chronological_physics_channels(ds, tr_all)
    spatial7 = np.concatenate([ds["spatial4"], extra3], axis=1).astype(np.float32)

    f_tr_raw = ds["forcing"][tr_all]
    f_te_raw = ds["forcing"][te_all]
    f_mu = f_tr_raw.mean(axis=0, keepdims=True).astype(np.float32)
    f_sd = np.where(
        f_tr_raw.std(axis=0, keepdims=True) < 1e-6, 1.0, f_tr_raw.std(axis=0, keepdims=True)
    ).astype(np.float32)
    f_tr_z = ((f_tr_raw - f_mu) / f_sd).astype(np.float32)
    f_te_z = ((f_te_raw - f_mu) / f_sd).astype(np.float32)

    s_tr = torch.from_numpy(spatial7[tr_all])
    f_tr = torch.from_numpy(f_tr_z)
    y_tr = torch.from_numpy(ds["temps"][tr_all])
    m_tr = torch.from_numpy(ds["water_masks"][tr_all])
    a_tr = torch.from_numpy(cal_pde_a[tr_all])

    torch.manual_seed(204)
    np.random.seed(204)
    model = GeoThermalOperator(
        in_channels=int(s_tr.shape[1]),
        forcing_dim=int(f_tr.shape[1]),
        modes=8,
        width=20,
        n_layers=3,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

    n = len(s_tr)
    res_choices = (64, 64, 32, 16)
    rng = np.random.default_rng(204)
    batch_size = 64

    model.train()
    for ep in range(epochs):
        perm = torch.from_numpy(rng.permutation(n))
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            sb, fb, yb, mb, ab = s_tr[idx], f_tr[idx], y_tr[idx], m_tr[idx], a_tr[idx]
            sz = int(res_choices[(ep * 7 + start) % len(res_choices)])
            if sz != 64:
                sb, yb, mb, ab = downsample_batch_masked(sb, yb, mb, ab, sz)
            opt.zero_grad(set_to_none=True)
            pred = model(sb, fb, anchor=ab)
            loss = 0.5 * masked_water_mse(pred, yb, mb) + 0.5 * masked_water_huber(
                pred, yb, mb, delta=1.5
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
        sched.step()

    model.eval()
    s_te = torch.from_numpy(spatial7[te_all])
    f_te = torch.from_numpy(f_te_z)
    y_te = torch.from_numpy(ds["temps"][te_all])
    m_te = torch.from_numpy(ds["water_masks"][te_all])
    a_te = torch.from_numpy(cal_pde_a[te_all])

    metrics_by_res: dict[str, dict[str, float]] = {}
    with torch.no_grad():
        for sz in (64, 32, 16, 8):
            sc, yc, mc, ac = downsample_batch_masked(s_te, y_te, m_te, a_te, sz)
            chunks = [
                model(sc[i : i + 128], f_te[i : i + 128], anchor=ac[i : i + 128])
                for i in range(0, len(sc), 128)
            ]
            p_c = torch.cat(chunks, dim=0).numpy().astype(np.float32)
            metrics_by_res[f"{sz}x{sz}"] = evaluate_predictions_np(p_c, yc.numpy(), mc.numpy())

    ckpt_path = out_dir / "geothermal_conus_27k.pt"
    torch.save(
        {
            "arch": "GeoThermalOperator",
            "in_channels": int(s_tr.shape[1]),
            "forcing_dim": int(f_tr.shape[1]),
            "modes": 8,
            "width": 20,
            "n_layers": 3,
            "n_params": int(sum(p.numel() for p in model.parameters())),
            "forcing_names": ds["forcing_names"],
            "f_mu": f_mu.squeeze(0),
            "f_sd": f_sd.squeeze(0),
            "state_dict": model.state_dict(),
            "metrics_by_res": metrics_by_res,
        },
        ckpt_path,
    )

    # Export compact static 8x8 geometry tensors per complex (plus 4 showcase 64x64 complexes)
    showcase_cids = {
        "CPLX_IL_06022",  # Braidwood (IL)
        "CPLX_TX_06145",  # Comanche Peak (TX)
        "CPLX_TX_03470",  # W A Parish (TX)
        "CPLX_NC_02712",  # Roxboro (NC)
    }
    geom_pack: dict[str, Any] = {}
    cids_saved = []
    spatial_8_list = []
    mask_8_list = []
    pde_anom_8_list = []
    bias_cal_list = []
    dx_m_list = []

    for cid, idxs in df.groupby("pond_complex_id").groups.items():
        idx_arr = np.asarray(list(idxs), dtype=np.int64)
        tr_idx = idx_arr[tr_all[idx_arr]]
        if len(tr_idx) == 0:
            tr_idx = idx_arr
        # Representative consensus spatial7 averaged over training water masks
        rep_s = spatial7[tr_idx].mean(axis=0, keepdims=True)  # (1, 7, 64, 64)
        cons = ds["consensus_by_cx"][str(cid)].astype(np.float32)
        rep_s[0, 0] = cons
        for ch in range(1, 7):
            rep_s[0, ch] = rep_s[0, ch] * cons
        rep_m = cons[None, None, :, :]

        # Average train-only PDE plume anomaly & bias calibration
        pde_anom_64 = (pde_a[tr_idx] - ds["fl_anchor"][tr_idx]).mean(axis=0, keepdims=True)
        bias_c = float((cal_pde_a[tr_idx[0], 0] - pde_a[tr_idx[0], 0]).mean())

        s8, _, m8, pa8 = downsample_batch_masked(
            torch.from_numpy(rep_s),
            torch.from_numpy(pde_anom_64),
            torch.from_numpy(rep_m),
            torch.from_numpy(pde_anom_64),
            8,
        )
        cids_saved.append(str(cid))
        spatial_8_list.append(s8.numpy()[0])
        mask_8_list.append(m8.numpy()[0, 0])
        pde_anom_8_list.append(pa8.numpy()[0, 0])
        bias_cal_list.append(bias_c)
        dx_m_list.append(float(df.loc[idx_arr[0], "dx_m"]))

        if str(cid) in showcase_cids:
            geom_pack[f"spatial64_{cid}"] = rep_s[0].astype(np.float32)
            geom_pack[f"mask64_{cid}"] = cons.astype(np.float32)
            geom_pack[f"pde_anom64_{cid}"] = pde_anom_64[0, 0].astype(np.float32)

    geom_pack["complex_ids"] = np.array(cids_saved)
    geom_pack["spatial8"] = np.stack(spatial_8_list, axis=0).astype(np.float32)
    geom_pack["mask8"] = np.stack(mask_8_list, axis=0).astype(np.float32)
    geom_pack["pde_anom8"] = np.stack(pde_anom_8_list, axis=0).astype(np.float32)
    geom_pack["bias_cal_c"] = np.array(bias_cal_list, dtype=np.float32)
    geom_pack["dx_m"] = np.array(dx_m_list, dtype=np.float32)

    geom_path = out_dir / "conus_pond_geometries_8x8.npz"
    np.savez_compressed(geom_path, **geom_pack)

    return {
        "ckpt_path": ckpt_path,
        "geom_path": geom_path,
        "metrics_by_res": metrics_by_res,
        "n_complexes": len(cids_saved),
    }


def export_river_gno_illinois(
    thermal_root: Path, out_dir: Path, epochs: int = 100
) -> dict[str, Any]:
    """Train & export Upper Illinois RiverThermalGNO checkpoint and 2024 validation series."""
    usgs_cache = str(thermal_root / "artifacts" / "usgs_cache")
    met_cache = str(thermal_root / "artifacts" / "met_cache")

    df, _report = build_illinois_cascade_dataset(
        start_date="2021-10-01",
        end_date="2025-04-01",
        service="dv",
        include_downstream_cascade=True,
        include_meteorology=True,
        cache_dir=usgs_cache,
        met_cache_dir=met_cache,
    )
    train_df = df.loc[:"2023-12-31"]
    test_df = df.loc["2024-01-05":]

    tr_t = prepare_graph_tensors(train_df)
    te_t = prepare_graph_tensors(test_df)

    torch.manual_seed(42)
    gno = RiverThermalGNO(hidden_dim=24)
    opt = torch.optim.AdamW(gno.parameters(), lr=1.5e-2, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-3)

    gno.train()
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        out = gno(
            t_kankakee=tr_t["t_kankakee"],
            q_kankakee_m3s=tr_t["q_kankakee_m3s"],
            t_desplaines=tr_t["t_desplaines"],
            q_desplaines_m3s=tr_t["q_desplaines_m3s"],
            q_marseilles_m3s=tr_t["q_marseilles_m3s"],
            t_eq=tr_t["t_eq"],
            k_s=tr_t["k_s"],
            doy_sin=tr_t["doy_sin"],
            doy_cos=tr_t["doy_cos"],
            dt_hours=24.0,
        )
        loss = (
            torch.mean((out["DesPlaines_Channahon_Temp_C"] - tr_t["target_channahon"]) ** 2)
            + torch.mean((out["Seneca_Temp_C"] - tr_t["target_seneca"]) ** 2)
            + torch.mean((out["StarvedRock_Temp_C"] - tr_t["target_starved"]) ** 2)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gno.parameters(), 2.0)
        opt.step()
        sched.step()

    gno.eval()
    with torch.no_grad():
        te_out = gno(
            t_kankakee=te_t["t_kankakee"],
            q_kankakee_m3s=te_t["q_kankakee_m3s"],
            t_desplaines=te_t["t_desplaines"],
            q_desplaines_m3s=te_t["q_desplaines_m3s"],
            q_marseilles_m3s=te_t["q_marseilles_m3s"],
            t_eq=te_t["t_eq"],
            k_s=te_t["k_s"],
            doy_sin=te_t["doy_sin"],
            doy_cos=te_t["doy_cos"],
            dt_hours=24.0,
        )

    metrics = {
        "channahon": evaluate_1d_metrics(
            te_out["DesPlaines_Channahon_Temp_C"], te_t["target_channahon"]
        ),
        "seneca": evaluate_1d_metrics(te_out["Seneca_Temp_C"], te_t["target_seneca"]),
        "starved_rock": evaluate_1d_metrics(te_out["StarvedRock_Temp_C"], te_t["target_starved"]),
    }

    ckpt_path = out_dir / "river_gno_illinois.pt"
    torch.save(
        {
            "arch": "RiverThermalGNO",
            "hidden_dim": 24,
            "state_dict": gno.state_dict(),
            "edge_op_state_dict": gno.edge_op.state_dict(),
            "plant_river_fractions": gno.plant_river_fractions(),
            "holdout_2024_metrics": metrics,
        },
        ckpt_path,
    )

    # Save compact Summer 2024 Upper Illinois daily validation dataset for Act 2 storyline
    summer = test_df.loc["2024-06-01":"2024-09-30"].copy()
    mask_s = (test_df.index >= "2024-06-01") & (test_df.index <= "2024-09-30")
    val_df = pd.DataFrame(
        {
            "date": summer.index.strftime("%Y-%m-%d"),
            "AirTemp_C": summer["AirTemp_C"].to_numpy(),
            "RH_pct": summer["RH_pct"].to_numpy(),
            "Wind_ms": summer["Wind_ms"].to_numpy(),
            "Shortwave_Wm2": summer["Shortwave_Wm2"].to_numpy(),
            "T_eq_C": summer["T_eq_C"].to_numpy(),
            "K_s_W_m2_K": summer["K_s_W_m2_K"].to_numpy(),
            "Kankakee_Temp_C": summer["Kankakee_Temp_C"].to_numpy(),
            "DesPlaines_Temp_C": summer["DesPlaines_Temp_C"].to_numpy(),
            "Channahon_Obs_C": summer["DesPlaines_Channahon_Temp_C"].to_numpy(),
            "Seneca_Obs_C": summer["Seneca_Temp_C"].to_numpy(),
            "StarvedRock_Obs_C": summer["StarvedRock_Temp_C"].to_numpy(),
            "Marseilles_Flow_m3s": summer["Marseilles_Discharge_cfs"].to_numpy() * 0.0283168466,
            "Channahon_GNO_C": te_out["DesPlaines_Channahon_Temp_C"].numpy()[mask_s],
            "Seneca_GNO_C": te_out["Seneca_Temp_C"].numpy()[mask_s],
            "StarvedRock_GNO_C": te_out["StarvedRock_Temp_C"].numpy()[mask_s],
            "Dresden_GNO_Pressure_inHg": te_out["dresden_pressure_inhg"].numpy()[mask_s],
            "Dresden_GNO_Derate_MW": te_out["dresden_derate_mw"].numpy()[mask_s],
        }
    )
    val_path = out_dir / "illinois_usgs_validation_2024.csv"
    val_df.to_csv(val_path, index=False)

    return {
        "ckpt_path": ckpt_path,
        "val_path": val_path,
        "metrics": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export pretrained thermal neural operators.")
    parser.add_argument(
        "--thermal-root",
        type=Path,
        default=Path("/Users/d3y010/repos/github/thermal"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("mosartwmpy/heat/data"),
    )
    parser.add_argument(
        "--skip-geo",
        action="store_true",
        help="Skip GeoThermalOperator training if checkpoint & geometry pack already exist.",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    exported_files = []
    if not args.skip_geo:
        print(
            "1/2 Exporting CONUS GeoThermalOperator (27.7k params) + 8x8 geometries...", flush=True
        )
        geo_res = export_geothermal_conus(args.thermal_root, args.out_dir)
        for res_key, m in geo_res["metrics_by_res"].items():
            print(
                f"  GeoThermalOperator {res_key}: RMSE={m['water_rmse_c']:.2f} C, "
                f"p15_MAE={m['intake_p15_mae_c']:.2f} C, R2={m['spatial_r2']:.3f}",
                flush=True,
            )
        exported_files.extend([geo_res["ckpt_path"], geo_res["geom_path"]])
    else:
        exported_files.extend(
            [
                args.out_dir / "geothermal_conus_27k.pt",
                args.out_dir / "conus_pond_geometries_8x8.npz",
            ]
        )

    print(
        "2/2 Exporting Upper Illinois RiverThermalGNO + Summer 2024 USGS validation...", flush=True
    )
    gno_res = export_river_gno_illinois(args.thermal_root, args.out_dir)
    for node, m in gno_res["metrics"].items():
        print(
            f"  RiverThermalGNO {node:14s}: RMSE={m['rmse_c']:.2f} C, R2={m['r2']:.4f}", flush=True
        )
    exported_files.extend([gno_res["ckpt_path"], gno_res["val_path"]])

    print("\nArtifact sizes & SHA-256:")
    for fp in exported_files:
        if fp.exists():
            print(f"  {fp.name:36s} {fp.stat().st_size:8d} bytes  sha256={_sha256(fp)}")


if __name__ == "__main__":
    main()
