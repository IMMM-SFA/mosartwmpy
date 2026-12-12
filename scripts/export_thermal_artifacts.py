"""Export compact pretrained ``ThermalPondOperator`` v2 artifacts into ``mosartwmpy/thermal_pond/data/``.

Reads the cryptographically verified Landsat 8/9 + NASA/JPL ECOSTRESS Collection 2 + EPA CAMD
hourly CEMS archive and packaged v2 diurnal checkpoint from the companion ``thermal`` repository
(strictly read-only):
  1. Copies ``thermal/checkpoints/thermal_pond_conus_<variant>.pt`` (default
     ``thermal_pond_conus_diurnal_v2_cems.pt``; 28,064 params, 40-dim diurnal forcing) byte-for-byte
     into ``mosartwmpy/thermal_pond/data/``.
  2. Exports static consensus ``8x8`` sub-grid pond geometry tensors, PDE plume anomalies, and
     train-only (<= 2023) bias calibration terms for all qualified CONUS complexes (plus 4
     ``64x64`` showcase complexes) into ``conus_pond_geometries_8x8.npz``.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from thermal.conus_dataset import (
    build_chronological_physics_channels,
    downsample_batch_masked,
    load_conus_scene_dataset,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_thermal_pond_v2(
    thermal_root: Path,
    out_dir: Path,
    variant: str = "diurnal_v2_cems",
    cems_mode: str = "hybrid_tau",
) -> dict[str, Any]:
    """Copy packaged v2 diurnal ``ThermalPondOperator`` checkpoint and export 8x8 geometries."""
    ckpt_name = f"thermal_pond_conus_{variant}.pt"
    src_ckpt = thermal_root / "thermal" / "checkpoints" / ckpt_name
    if not src_ckpt.exists():
        raise FileNotFoundError(f"Packaged ThermalPondOperator v2 checkpoint not found: {src_ckpt}")

    ckpt_path = out_dir / ckpt_name
    shutil.copy2(src_ckpt, ckpt_path)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    if ckpt.get("model_class") != "ThermalPondOperator" or int(cfg["forcing_dim"]) != 40:
        raise ValueError(
            f"Unexpected checkpoint schema in {src_ckpt}: "
            f"model_class={ckpt.get('model_class')}, config={cfg}"
        )

    # Build fused Landsat 8/9 + ECOSTRESS C2 (+ EPA CAMD CEMS) geometry & physics on <=2023 train
    use_cems = "cems" in variant
    data_dir = thermal_root / "data" / "conus_cooling_ponds"
    raw_dir = thermal_root / "data" / "archive" / "raw"
    ds = load_conus_scene_dataset(
        data_dir=data_dir,
        raw_dir=raw_dir,
        min_scenes=8,
        include_ecostress=True,
        include_diurnal_features=True,
        use_cems=use_cems,
        cems_mode=cems_mode,
    )
    df = ds["df"]

    qual_cids = {
        cid
        for cid, g in df.groupby("pond_complex_id")
        if (g["year"] <= 2023).sum() >= 2 and (g["year"] >= 2024).sum() >= 1
    }
    keep = df["pond_complex_id"].isin(qual_cids).to_numpy()
    tr_all = (df["year"] <= 2023).to_numpy() & keep

    extra3, pde_a, cal_pde_a, _tpl_raw = build_chronological_physics_channels(ds, tr_all)
    spatial7 = np.concatenate([ds["spatial4"], extra3], axis=1).astype(np.float32)

    showcase_cids = {
        "CPLX_IL_06022",  # Braidwood (IL)
        "CPLX_TX_06145",  # Comanche Peak (TX)
        "CPLX_TX_03470",  # W A Parish (TX)
        "CPLX_NC_02712",  # Roxboro (NC)
    }
    geom_pack: dict[str, Any] = {}
    cids_saved: list[str] = []
    spatial_8_list: list[np.ndarray] = []
    mask_8_list: list[np.ndarray] = []
    pde_anom_8_list: list[np.ndarray] = []
    bias_cal_list: list[float] = []
    dx_m_list: list[float] = []

    for cid, idxs in df.groupby("pond_complex_id").groups.items():
        idx_arr = np.asarray(list(idxs), dtype=np.int64)
        tr_idx = idx_arr[tr_all[idx_arr]]
        if len(tr_idx) == 0:
            tr_idx = idx_arr

        # Consensus shoreline derived from optical Landsat water masks in `ds["consensus_by_cx"]`
        cons = ds["consensus_by_cx"][str(cid)].astype(np.float32)
        rep_s = spatial7[tr_idx].mean(axis=0, keepdims=True)  # (1, 7, 64, 64)
        rep_s[0, 0] = cons
        for ch in range(1, 7):
            rep_s[0, ch] = rep_s[0, ch] * cons
        rep_m = cons[None, None, :, :]

        # Average train-only PDE plume anomaly & scalar bias calibration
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
        "validation_metrics": ckpt.get("validation_metrics", {}),
        "n_complexes": len(cids_saved),
        "n_train_scenes": int(ckpt.get("n_train_scenes", tr_all.sum())),
        "n_test_scenes": int(ckpt.get("n_test_scenes", 0)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export pretrained ThermalPondOperator v2 diurnal artifacts for mosartwmpy."
    )
    parser.add_argument(
        "--thermal-root",
        type=Path,
        default=Path("/Users/d3y010/repos/github/thermal"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("mosartwmpy/thermal_pond/data"),
    )
    parser.add_argument(
        "--variant",
        choices=("diurnal_v2_cems", "diurnal_v2"),
        default="diurnal_v2_cems",
        help="Packaged checkpoint variant from thermal/checkpoints/ (default: diurnal_v2_cems).",
    )
    parser.add_argument(
        "--cems-mode",
        default="hybrid_tau",
        help="EPA CAMD CEMS operational heat-input mode for CEMS variants (default: hybrid_tau).",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Exporting ThermalPondOperator v2 ({args.variant}, 28,064 params, "
        f"Landsat+ECOSTRESS+CEMS diurnal) + 8x8 CONUS geometries...",
        flush=True,
    )
    res = export_thermal_pond_v2(
        args.thermal_root,
        args.out_dir,
        variant=args.variant,
        cems_mode=args.cems_mode,
    )
    vm = res["validation_metrics"]
    for split_key, label in [
        ("landsat_by_res", "Landsat 2024-25"),
        ("ecostress_by_res", "ECOSTRESS 2024-25"),
        ("combined_by_res", "Combined 2024-25"),
    ]:
        for rkey in ("64x64", "8x8"):
            m = vm.get(split_key, {}).get(rkey)
            if m:
                print(
                    f"  {label:18s} {rkey}: RMSE={m['water_rmse_c']:.2f} C, "
                    f"p15_MAE={m['intake_p15_mae_c']:.2f} C, R2={m['spatial_r2']:.3f}",
                    flush=True,
                )

    print(f"\nExported {res['n_complexes']} CONUS pond geometry packs.")
    print("Artifact sizes & SHA-256:")
    for fp in (res["ckpt_path"], res["geom_path"]):
        print(f"  {fp.name:36s} {fp.stat().st_size:8d} bytes  sha256={_sha256(fp)}")


if __name__ == "__main__":
    main()
