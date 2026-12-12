"""Audited CONUS thermoelectric cooling-pond fleet registry and MOSART grid snapping.

Maps the 99-plant / 94-complex CONUS cooling-pond catalog (with EIA-860 multi-unit pond-area
duplication fixes already reconciled) onto any active ``mosartwmpy`` CONUS or subdomain grid.
Supports many-to-one complex-to-cell aggregation (e.g., Polk and Midulla sharing cell 10088)
and optional mainstem river snapping for off-stem cooling lakes (e.g., Braidwood and LaSalle).
"""

from __future__ import annotations

import importlib.resources
import logging
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from benedict.dicts import benedict as Benedict

from mosartwmpy.grid.grid import Grid

logger = logging.getLogger(__name__)

ACRES_TO_M2: float = 4046.8564224
GPM_TO_M3_S: float = 6.30901964e-5

PRIMARY_TOWER_CODES = frozenset({"RI", "RN", "RF"})
ACTIVE_TIERS = frozenset({"tier1_primary_active", "tier2_extended_active"})

FUEL_DEFAULT_EFF: dict[str, float] = {
    "NUC": 0.33,
    "COAL": 0.36,
    "NG_STEAM": 0.35,
    "NGCC": 0.38,
    "SOLAR_CSP": 0.35,
    "OIL_OTHER": 0.34,
}


def _default_data_path(filename: str) -> Path:
    return Path(str(importlib.resources.files("mosartwmpy.thermal_pond.data").joinpath(filename)))


def _build_csr_mapping(n_cells: int, cell_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Build CSR indptr/indices arrays mapping each active cell to its attached complex indices."""
    counts = np.zeros(n_cells, dtype=np.int64)
    for c in cell_indices:
        counts[int(c)] += 1
    indptr = np.zeros(n_cells + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    indices = np.empty(len(cell_indices), dtype=np.int64)
    cursor = indptr[:-1].copy()
    for k, c in enumerate(cell_indices):
        ci = int(c)
        indices[cursor[ci]] = k
        cursor[ci] += 1
    return indptr, indices


@dataclass
class ThermalFleet:
    """Compact indexed thermoelectric cooling-pond fleet aligned to active MOSART grid cells."""

    n_complexes: int
    complex_ids: list[str]
    rep_plant_names: list[str]
    states: list[str]
    climate_regions: list[str]
    primary_fuel_groups: list[str]
    cooling_modes: list[str]

    # Active-grid indices (0 .. n_active - 1)
    cell_idx: np.ndarray
    river_cell_idx: np.ndarray
    snap_distance_km: np.ndarray
    river_snap_distance_km: np.ndarray

    # CSR mappings (active cell -> complex indices)
    cell_indptr: np.ndarray
    cell_complex_indices: np.ndarray
    river_cell_indptr: np.ndarray
    river_cell_complex_indices: np.ndarray

    # Physical & operational parameters (length K)
    pond_area_m2: np.ndarray
    pond_depth_m: np.ndarray
    is_once_through: np.ndarray  # int8 (0/1)
    has_helper_tower: np.ndarray  # int8 (0/1)
    is_primary_tower: np.ndarray  # int8 (0/1)
    is_hybrid_pond_tower: np.ndarray  # int8 (0/1)
    design_withdraw_m3s: np.ndarray
    design_discharge_m3s: np.ndarray
    river_flush_fraction: np.ndarray
    river_blowdown_heat_fraction: np.ndarray
    rated_mw: np.ndarray
    steam_fraction: np.ndarray
    base_eff: np.ndarray
    design_temp_c: np.ndarray
    trip_temp_c: np.ndarray
    q_pond_share: np.ndarray
    latitude: np.ndarray
    longitude: np.ndarray

    # Optional time-indexed capacity factor table: {(complex_id, 'YYYY-MM'): cf}
    monthly_cf_lookup: dict[tuple[str, str], float]

    def capacity_factors_for_time(self, current_time: datetime) -> np.ndarray:
        """Return per-complex operational capacity factor in [0, 1] for ``current_time``."""
        if not self.monthly_cf_lookup or self.n_complexes == 0:
            return np.ones(self.n_complexes, dtype=np.float64)
        ym = current_time.strftime("%Y-%m")
        out = np.ones(self.n_complexes, dtype=np.float64)
        for k, cid in enumerate(self.complex_ids):
            val = self.monthly_cf_lookup.get((cid, ym))
            if val is not None and np.isfinite(val):
                out[k] = float(np.clip(val, 0.0, 1.05))
        return out


def _empty_fleet(n_cells: int) -> ThermalFleet:
    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0, dtype=np.float64)
    empty_b = np.empty(0, dtype=np.int8)
    indptr = np.zeros(n_cells + 1, dtype=np.int64)
    return ThermalFleet(
        n_complexes=0,
        complex_ids=[],
        rep_plant_names=[],
        states=[],
        climate_regions=[],
        primary_fuel_groups=[],
        cooling_modes=[],
        cell_idx=empty_i,
        river_cell_idx=empty_i,
        snap_distance_km=empty_f,
        river_snap_distance_km=empty_f,
        cell_indptr=indptr,
        cell_complex_indices=empty_i,
        river_cell_indptr=indptr.copy(),
        river_cell_complex_indices=empty_i,
        pond_area_m2=empty_f,
        pond_depth_m=empty_f,
        is_once_through=empty_b,
        has_helper_tower=empty_b,
        is_primary_tower=empty_b,
        is_hybrid_pond_tower=empty_b,
        design_withdraw_m3s=empty_f,
        design_discharge_m3s=empty_f,
        river_flush_fraction=empty_f,
        river_blowdown_heat_fraction=empty_f,
        rated_mw=empty_f,
        steam_fraction=empty_f,
        base_eff=empty_f,
        design_temp_c=empty_f,
        trip_temp_c=empty_f,
        q_pond_share=empty_f,
        latitude=empty_f,
        longitude=empty_f,
        monthly_cf_lookup={},
    )


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Thermal fleet file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(f"Unsupported thermal fleet file format `{suffix}` for `{path}`.")


def load_thermal_fleet(grid: Grid, config: Benedict) -> ThermalFleet:
    """Load the CONUS (or custom) cooling-pond fleet and snap complexes onto active grid cells."""
    n_cells = len(grid.id)
    if not config.get("thermal_pond.fleet.enabled", True) or n_cells == 0:
        return _empty_fleet(n_cells)

    cx_cfg = config.get("thermal_pond.fleet.complexes_path", None)
    pl_cfg = config.get("thermal_pond.fleet.plants_path", None)
    cx_path = Path(cx_cfg) if cx_cfg else _default_data_path("conus_pond_complexes.csv")
    pl_path = Path(pl_cfg) if pl_cfg else _default_data_path("conus_plant_catalog.csv")

    cx_df = _read_table(cx_path)
    pl_df = _read_table(pl_path) if pl_path.exists() else None

    include_retired = bool(config.get("thermal_pond.fleet.include_retired", False))
    snap_to_mainstem = bool(config.get("thermal_pond.fleet.snap_to_mainstem", True))
    snap_radius_km = float(config.get("thermal_pond.fleet.snap_radius_km", 20.0))
    max_snap_km = float(config.get("thermal_pond.fleet.max_snap_km", 25.0))
    min_mainstem_up = int(config.get("thermal_pond.fleet.min_mainstem_upstream_cells", 5))
    trip_temp_c = float(config.get("thermal_pond.fleet.trip_temp_c", 40.0))

    if pl_df is not None and "pond_complex_id" in pl_df.columns:
        if not include_retired and "fleet_tier" in pl_df.columns:
            pl_use = pl_df[pl_df["fleet_tier"].isin(ACTIVE_TIERS)].copy()
        else:
            pl_use = pl_df.copy()
    else:
        pl_use = None

    if not include_retired and "has_active_plant" in cx_df.columns:
        cx_use = cx_df[cx_df["has_active_plant"].astype(bool)].copy()
    else:
        cx_use = cx_df.copy()

    grid_lats = np.asarray(grid.latitude, dtype=np.float64)
    grid_lons = np.asarray(grid.longitude, dtype=np.float64)
    up_counts = np.asarray(grid.upstream_cell_count, dtype=np.int64)

    records: list[dict[str, object]] = []

    for _, row in cx_use.iterrows():
        cid = str(row["pond_complex_id"])
        lat = float(row["plant_latitude"])
        lon = float(row["plant_longitude"])
        if not (np.isfinite(lat) and np.isfinite(lon)):
            continue

        dists = Grid.haversine(grid_lats, grid_lons, lat, lon)
        nearest_idx = int(np.argmin(dists))
        nearest_dist = float(dists[nearest_idx])
        if nearest_dist > max_snap_km:
            # Outside current subdomain
            continue

        # Optional mainstem river snapping for off-stem lakes (e.g., Braidwood, LaSalle)
        river_idx = nearest_idx
        river_dist = nearest_dist
        if snap_to_mainstem and up_counts[nearest_idx] < min_mainstem_up:
            cand = np.flatnonzero((dists <= snap_radius_km) & (up_counts >= min_mainstem_up))
            if cand.size > 0:
                # Prefer highest upstream drainage within close range, balanced by distance
                scores = dists[cand] - 0.15 * np.log1p(up_counts[cand])
                best_pos = int(np.argmin(scores))
                river_idx = int(cand[best_pos])
                river_dist = float(dists[river_idx])

        # Aggregate member-plant attributes for exact cooling-duty allocation
        if pl_use is not None:
            members = pl_use[pl_use["pond_complex_id"] == cid]
        else:
            members = pd.DataFrame()

        if len(members) > 0:
            caps = members["summer_capacity_mw"].fillna(0.0).to_numpy(dtype=np.float64)
            rated_mw = float(caps.sum())
            if rated_mw <= 0.0:
                continue
            weights = caps / rated_mw
            fuels = members["primary_fuel_group"].astype(str).tolist()
            c1s = members["cooling_type_1"].fillna("").astype(str).tolist()
            c2s = members["cooling_type_2"].fillna("").astype(str).tolist()

            steam_frac = float(
                sum(w * (0.35 if f == "NGCC" else 1.0) for w, f in zip(weights, fuels))
            )
            base_eff = float(sum(w * FUEL_DEFAULT_EFF.get(f, 0.35) for w, f in zip(weights, fuels)))
            primary_tower_w = sum(w for w, c1 in zip(weights, c1s) if c1 in PRIMARY_TOWER_CODES)
            hybrid_w = sum(
                w
                for w, c1, c2 in zip(weights, c1s, c2s)
                if c1 not in PRIMARY_TOWER_CODES and c2 in PRIMARY_TOWER_CODES
            )
            is_primary_tower = primary_tower_w >= 0.5
            is_hybrid = (not is_primary_tower) and (hybrid_w >= 0.5)
            q_pond_share = 0.0 if is_primary_tower else (0.50 if is_hybrid else 1.0)
            has_on_code = any(c1 in ("ON", "OC") for c1 in c1s)
        else:
            cap_col = (
                "total_active_capacity_mw"
                if (not include_retired and "total_active_capacity_mw" in row.index)
                else "total_all_capacity_mw"
            )
            rated_mw = float(row.get(cap_col, 0.0) or 0.0)
            if rated_mw <= 0.0:
                continue
            fuel = str(row.get("primary_fuel_group", "COAL"))
            c1 = str(row.get("cooling_type_1", "RC"))
            steam_frac = 0.35 if fuel == "NGCC" else 1.0
            base_eff = FUEL_DEFAULT_EFF.get(fuel, 0.35)
            is_primary_tower = c1 in PRIMARY_TOWER_CODES
            is_hybrid = False
            q_pond_share = 0.0 if is_primary_tower else 1.0
            has_on_code = c1 in ("ON", "OC")

        is_oc = bool(row.get("is_once_through_pond", False)) or has_on_code
        has_ht = bool(row.get("has_helper_tower", False)) or is_hybrid
        area_m2 = float(row.get("reconciled_pond_area_m2", 5.0e6) or 5.0e6)
        sat_ac = row.get("sat_water_area_acres", np.nan)
        if is_oc and pd.notna(sat_ac) and float(sat_ac) > 0.0:
            area_m2 = max(area_m2, float(sat_ac) * ACRES_TO_M2)
        area_m2 = max(area_m2, 5.0e4)

        depth_m = float(row.get("eia_pond_depth_m", 3.5) or 3.5)
        if not np.isfinite(depth_m) or depth_m <= 0.5:
            depth_m = 3.5
        depth_m = float(np.clip(depth_m, 1.0, 25.0))

        w_gpm = float(row.get("mean_withdraw_gpm", 0.0) or 0.0)
        d_gpm = float(row.get("mean_discharge_gpm", 0.0) or 0.0)
        w_m3s = max(w_gpm * GPM_TO_M3_S, 0.0)
        d_m3s = max(d_gpm * GPM_TO_M3_S, 0.0)
        flush_frac = float(np.clip(float(row.get("river_flush_fraction", 0.0) or 0.0), 0.0, 0.98))

        if is_primary_tower:
            cooling_mode = "Tower_aux_pond"
            riv_heat_frac = 0.02 if d_m3s > 0.01 else 0.0
        elif is_oc:
            cooling_mode = "OC_once_through"
            # Once-through ponds reject residual warm plume downstream proportional to river flush
            riv_heat_frac = float(np.clip(max(flush_frac, 0.25), 0.10, 0.85))
        else:
            cooling_mode = "RC_recirculating"
            # Closed ponds reject most waste heat to atmosphere; small river blowdown if discharging
            riv_heat_frac = float(np.clip(0.5 * flush_frac, 0.0, 0.25)) if d_m3s > 0.05 else 0.0

        records.append(
            {
                "complex_id": cid,
                "rep_plant_name": str(row.get("rep_plant_name", cid)),
                "state": str(row.get("state", "US")),
                "climate_region": str(row.get("climate_region", "CONUS")),
                "primary_fuel_group": str(row.get("primary_fuel_group", "COAL")),
                "cooling_mode": cooling_mode,
                "cell_idx": nearest_idx,
                "river_cell_idx": river_idx,
                "snap_distance_km": nearest_dist,
                "river_snap_distance_km": river_dist,
                "pond_area_m2": area_m2,
                "pond_depth_m": depth_m,
                "is_once_through": 1 if is_oc else 0,
                "has_helper_tower": 1 if has_ht else 0,
                "is_primary_tower": 1 if is_primary_tower else 0,
                "is_hybrid_pond_tower": 1 if is_hybrid else 0,
                "design_withdraw_m3s": w_m3s,
                "design_discharge_m3s": d_m3s,
                "river_flush_fraction": flush_frac,
                "river_blowdown_heat_fraction": riv_heat_frac,
                "rated_mw": rated_mw,
                "steam_fraction": steam_frac,
                "base_eff": base_eff,
                "design_temp_c": 20.0,
                "trip_temp_c": trip_temp_c,
                "q_pond_share": q_pond_share,
                "latitude": lat,
                "longitude": lon,
            }
        )

    if not records:
        return _empty_fleet(n_cells)

    rdf = pd.DataFrame(records)
    cell_idx = rdf["cell_idx"].to_numpy(dtype=np.int64)
    river_cell_idx = rdf["river_cell_idx"].to_numpy(dtype=np.int64)
    cell_indptr, cell_cx_indices = _build_csr_mapping(n_cells, cell_idx)
    riv_indptr, riv_cx_indices = _build_csr_mapping(n_cells, river_cell_idx)

    # Optional monthly operational load table
    monthly_cf: dict[tuple[str, str], float] = {}
    ops_cfg = config.get("thermal_pond.fleet.operations_path", None)
    if ops_cfg:
        ops_df = _read_table(Path(ops_cfg))
        if {"pond_complex_id", "report_date", "capacity_factor"}.issubset(ops_df.columns):
            ops_df = ops_df.copy()
            ops_df["_ym"] = pd.to_datetime(ops_df["report_date"]).dt.strftime("%Y-%m")
            grp = ops_df.groupby(["pond_complex_id", "_ym"])["capacity_factor"].mean()
            for (cid, ym), cf in grp.items():
                if np.isfinite(cf):
                    monthly_cf[(str(cid), str(ym))] = float(cf)

    logger.info(
        "Loaded thermal fleet: %d active cooling-pond complexes (%.2f GW) mapped onto %d MOSART cells.",
        len(rdf),
        float(rdf["rated_mw"].sum()) / 1000.0,
        int(np.unique(cell_idx).size),
    )

    return ThermalFleet(
        n_complexes=len(rdf),
        complex_ids=rdf["complex_id"].tolist(),
        rep_plant_names=rdf["rep_plant_name"].tolist(),
        states=rdf["state"].tolist(),
        climate_regions=rdf["climate_region"].tolist(),
        primary_fuel_groups=rdf["primary_fuel_group"].tolist(),
        cooling_modes=rdf["cooling_mode"].tolist(),
        cell_idx=cell_idx,
        river_cell_idx=river_cell_idx,
        snap_distance_km=rdf["snap_distance_km"].to_numpy(dtype=np.float64),
        river_snap_distance_km=rdf["river_snap_distance_km"].to_numpy(dtype=np.float64),
        cell_indptr=cell_indptr,
        cell_complex_indices=cell_cx_indices,
        river_cell_indptr=riv_indptr,
        river_cell_complex_indices=riv_cx_indices,
        pond_area_m2=rdf["pond_area_m2"].to_numpy(dtype=np.float64),
        pond_depth_m=rdf["pond_depth_m"].to_numpy(dtype=np.float64),
        is_once_through=rdf["is_once_through"].to_numpy(dtype=np.int8),
        has_helper_tower=rdf["has_helper_tower"].to_numpy(dtype=np.int8),
        is_primary_tower=rdf["is_primary_tower"].to_numpy(dtype=np.int8),
        is_hybrid_pond_tower=rdf["is_hybrid_pond_tower"].to_numpy(dtype=np.int8),
        design_withdraw_m3s=rdf["design_withdraw_m3s"].to_numpy(dtype=np.float64),
        design_discharge_m3s=rdf["design_discharge_m3s"].to_numpy(dtype=np.float64),
        river_flush_fraction=rdf["river_flush_fraction"].to_numpy(dtype=np.float64),
        river_blowdown_heat_fraction=rdf["river_blowdown_heat_fraction"].to_numpy(dtype=np.float64),
        rated_mw=rdf["rated_mw"].to_numpy(dtype=np.float64),
        steam_fraction=rdf["steam_fraction"].to_numpy(dtype=np.float64),
        base_eff=rdf["base_eff"].to_numpy(dtype=np.float64),
        design_temp_c=rdf["design_temp_c"].to_numpy(dtype=np.float64),
        trip_temp_c=rdf["trip_temp_c"].to_numpy(dtype=np.float64),
        q_pond_share=rdf["q_pond_share"].to_numpy(dtype=np.float64),
        latitude=rdf["latitude"].to_numpy(dtype=np.float64),
        longitude=rdf["longitude"].to_numpy(dtype=np.float64),
        monthly_cf_lookup=monthly_cf,
    )
