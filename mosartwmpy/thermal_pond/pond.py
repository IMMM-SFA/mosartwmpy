"""Transient nonlinear Ryan-Harleman cooling-pond energy balance and Rankine dispatch.

Couples live MOSART-WM streamflow and reservoir availability into each active CONUS
cooling-pond complex, advancing pond thermal storage via unconditionally stable exact
exponential Euler integration and evaluating condenser backpressure, derating, safety trips,
and forced evaporative water loss. Acts both as the standalone pure-Numba backend
(``pond_model: first_law_transient``) and as the physical bulk-temperature, Rankine, and
evaporation anchor beneath ``ThermalPondOperator`` (``pond_model: thermal_pond_operator`` / ``auto``).
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

from mosartwmpy.thermal_pond.thermodynamics import (
    CP_WATER_J_KG_K,
    RHO_WATER_KG_M3,
    forced_evaporation_m3s_scalar,
    rankine_condenser_dispatch_scalar,
    ryan_harleman_k_s_eff_scalar,
)


@nb.njit(cache=True)
def solve_pond_steady_equilibrium_scalar(
    t_air_c: float,
    t_eq_base_c: float,
    k_s_base: float,
    wind_ms: float,
    t_ambient_water_c: float,
    q_pond_mwth: float,
    pond_area_m2: float,
    is_once_through: int,
    q_flush_m3s: float,
    q_blowdown_m3s: float,
    river_flush_frac: float,
    has_helper_tower: int,
) -> tuple[float, float]:
    """Fixed-point nonlinear Ryan-Harleman steady equilibrium pond temperature [degC].

    Returns ``(t_pond_eq_c, k_s_eff_w_m2_k)``. Matches
    ``thermal.conus_fleet.solve_first_law_pond_equilibrium_general``.
    """
    area = max(pond_area_m2, 5.0e4)
    q_w = max(q_pond_mwth, 0.0) * 1.0e6
    flush = min(max(river_flush_frac, 0.0), 0.98)

    t_lake = t_eq_base_c + 4.0
    k_s_eff = max(k_s_base, 12.0)

    for _ in range(12):
        k_s_eff = ryan_harleman_k_s_eff_scalar(
            t_lake,
            t_air_c,
            k_s_base,
            wind_ms,
            has_helper_tower == 1,
        )
        if is_once_through == 1:
            q_eff = max(q_flush_m3s, 3.0)
            c_flush = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * q_eff
            ntu = (k_s_eff * area) / c_flush
            plug_mean_frac = (1.0 - math.exp(-ntu)) / max(ntu, 1.0e-4)
            dt_boost = (q_w / (c_flush + k_s_eff * area)) * plug_mean_frac * (1.0 - 0.85 * flush)
            dt_boost = min(max(dt_boost, 0.0), 18.0)
            t_base = (k_s_eff * area * t_eq_base_c + c_flush * t_ambient_water_c) / (
                k_s_eff * area + c_flush
            )
            t_lake_new = min(max(t_base + dt_boost, 0.5), 46.0)
        else:
            c_blowdown = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * max(q_blowdown_m3s, 0.0)
            total_sink = k_s_eff * area + c_blowdown
            t_base = (k_s_eff * area * t_eq_base_c + c_blowdown * t_ambient_water_c) / total_sink
            dt_boost = min(max(q_w / total_sink, 0.0), 20.0)
            t_lake_new = min(max(t_base + dt_boost, 0.5), 46.0)
        t_lake = 0.5 * t_lake + 0.5 * t_lake_new

    return t_lake, k_s_eff


@nb.njit(cache=True)
def initialize_pond_temperatures_numba(
    n_complexes: int,
    cell_idx: np.ndarray,
    river_cell_idx: np.ndarray,
    air_temp_c: np.ndarray,
    wet_bulb_c: np.ndarray,
    k_s_base: np.ndarray,
    t_eq_c: np.ndarray,
    wind_ms: np.ndarray,
    ambient_water_temp_c: np.ndarray,
    pond_area_m2: np.ndarray,
    is_once_through: np.ndarray,
    has_helper_tower: np.ndarray,
    is_primary_tower: np.ndarray,
    design_withdraw_m3s: np.ndarray,
    design_discharge_m3s: np.ndarray,
    river_flush_fraction: np.ndarray,
    river_blowdown_heat_fraction: np.ndarray,
    rated_mw: np.ndarray,
    steam_fraction: np.ndarray,
    base_eff: np.ndarray,
    q_pond_share: np.ndarray,
    pond_intake_offset_c: float,
    out_t_pond_bulk: np.ndarray,
    out_t_pond_intake: np.ndarray,
    out_k_s_eff: np.ndarray,
) -> None:
    """Warm-start cooling-pond bulk/intake temperatures and Ryan-Harleman K_s_eff at equilibrium."""
    for k in range(n_complexes):
        ci = cell_idx[k]
        ri = river_cell_idx[k]
        t_air = air_temp_c[ci]
        t_wb = wet_bulb_c[ci]
        ks = k_s_base[ci]
        teq = t_eq_c[ci]
        w = wind_ms[ci]
        t_amb = ambient_water_temp_c[ri] if np.isfinite(ambient_water_temp_c[ri]) else teq

        if is_primary_tower[k] == 1:
            t_b = t_wb + 7.0
            out_t_pond_bulk[k] = t_b
            out_t_pond_intake[k] = t_b
            out_k_s_eff[k] = max(ks, 20.0)
            continue

        # Nominal design condenser waste heat [MWth]
        q_nom_rej = rated_mw[k] * steam_fraction[k] * (1.0 / max(base_eff[k], 0.2) - 1.0)
        q_pond = q_nom_rej * (1.0 - river_blowdown_heat_fraction[k]) * q_pond_share[k]
        t_eq_pond, ks_eq = solve_pond_steady_equilibrium_scalar(
            t_air,
            teq,
            ks,
            w,
            t_amb,
            q_pond,
            pond_area_m2[k],
            is_once_through[k],
            max(design_withdraw_m3s[k], 3.0),
            design_discharge_m3s[k],
            river_flush_fraction[k],
            has_helper_tower[k],
        )
        out_t_pond_bulk[k] = t_eq_pond
        out_t_pond_intake[k] = max(t_eq_pond - pond_intake_offset_c, min(teq, t_amb))
        out_k_s_eff[k] = ks_eq


@nb.njit(cache=True)
def step_cooling_ponds_numba(
    n_complexes: int,
    dt_sec: float,
    pond_intake_offset_c: float,
    fixed_thermal_input: bool,
    water_scarcity_curtailment: bool,
    # Grid / hydraulic arrays (length n_active)
    land_mask: np.ndarray,
    channel_length: np.ndarray,
    flow_m3s: np.ndarray,
    reservoir_id: np.ndarray,
    reservoir_storage: np.ndarray,
    reservoir_minimum_storage: np.ndarray,
    air_temp_c: np.ndarray,
    wet_bulb_c: np.ndarray,
    k_s_base: np.ndarray,
    t_eq_c: np.ndarray,
    wind_ms: np.ndarray,
    ambient_water_temp_c: np.ndarray,
    # Complex static arrays (length K)
    cell_idx: np.ndarray,
    river_cell_idx: np.ndarray,
    pond_area_m2: np.ndarray,
    pond_depth_m: np.ndarray,
    is_once_through: np.ndarray,
    has_helper_tower: np.ndarray,
    is_primary_tower: np.ndarray,
    design_withdraw_m3s: np.ndarray,
    design_discharge_m3s: np.ndarray,
    river_flush_fraction: np.ndarray,
    river_blowdown_heat_fraction: np.ndarray,
    rated_mw: np.ndarray,
    steam_fraction: np.ndarray,
    base_eff: np.ndarray,
    design_temp_c: np.ndarray,
    trip_temp_c: np.ndarray,
    q_pond_share: np.ndarray,
    capacity_factors: np.ndarray,
    ml_intake_override_c: np.ndarray,
    ml_hotspot_override_c: np.ndarray,
    # Complex dynamic states (mutated in place, length K)
    t_pond_bulk: np.ndarray,
    t_pond_intake: np.ndarray,
    t_pond_hotspot: np.ndarray,
    cx_delivered_mw: np.ndarray,
    cx_derate_mw: np.ndarray,
    cx_scarcity_derate_mw: np.ndarray,
    cx_q_reject_mwth: np.ndarray,
    cx_q_river_mwth: np.ndarray,
    cx_evap_loss_m3s: np.ndarray,
    cx_tripped: np.ndarray,
    cx_k_s_eff: np.ndarray,
    # Cell-level aggregated output arrays (length n_active, overwritten)
    cell_pond_bulk_c: np.ndarray,
    cell_pond_intake_c: np.ndarray,
    cell_pond_hotspot_c: np.ndarray,
    cell_rated_mw: np.ndarray,
    cell_delivered_mw: np.ndarray,
    cell_derate_mw: np.ndarray,
    cell_q_reject_mwth: np.ndarray,
    cell_tripped_mw: np.ndarray,
    cell_river_heat_mwth: np.ndarray,
    cell_evap_loss_m3s: np.ndarray,
) -> None:
    """Advance all cooling-pond complexes one timestep and aggregate onto active MOSART cells."""
    n_active = len(flow_m3s)
    for i in range(n_active):
        cell_pond_bulk_c[i] = np.nan
        cell_pond_intake_c[i] = np.nan
        cell_pond_hotspot_c[i] = np.nan
        cell_rated_mw[i] = 0.0
        cell_delivered_mw[i] = 0.0
        cell_derate_mw[i] = 0.0
        cell_q_reject_mwth[i] = 0.0
        cell_tripped_mw[i] = 0.0
        cell_river_heat_mwth[i] = 0.0
        cell_evap_loss_m3s[i] = 0.0

    # Temporary weight accumulators for capacity-weighted cell temperatures
    temp_weight = np.zeros(n_active, dtype=np.float64)
    bulk_sum = np.zeros(n_active, dtype=np.float64)
    intake_sum = np.zeros(n_active, dtype=np.float64)
    hotspot_sum = np.zeros(n_active, dtype=np.float64)

    for k in range(n_complexes):
        ci = cell_idx[k]
        ri = river_cell_idx[k]

        t_air = air_temp_c[ci]
        t_wb = wet_bulb_c[ci]
        ks = k_s_base[ci]
        teq = t_eq_c[ci]
        w = wind_ms[ci]
        # Ambient makeup/flushing water temperature (routed river T when river_heat is enabled, else T_eq)
        t_amb = ambient_water_temp_c[ri] if np.isfinite(ambient_water_temp_c[ri]) else teq
        q_riv = max(flow_m3s[ri], 0.0)

        # Coastal/bay/canal outlet cells (land_mask >= 2 or tiny channel_length) draw from
        # open bay/estuary/municipal water rather than inland river streamflow alone
        is_coastal_or_outlet = (land_mask[ri] >= 2) or (channel_length[ri] <= 50.0)
        has_active_res = np.isfinite(reservoir_id[ri]) and (
            reservoir_storage[ri] > reservoir_minimum_storage[ri] + 1.0e5
        )

        # Effective flushing & drought water-scarcity availability from MOSART-WM streamflow
        eff_rated = rated_mw[k] * max(capacity_factors[k], 0.0)
        avail_frac = 1.0
        flush_eff = river_flush_fraction[k]

        if is_once_through[k] == 1:
            # EIA-923 mean_withdraw_gpm is condenser circulation drawn from the cooling lake;
            # MOSART streamflow modulates net throughflow flushing and makeup availability.
            q_des_circ = max(design_withdraw_m3s[k], 3.0)
            q_flush_eff = q_des_circ
            if (not is_coastal_or_outlet) and (not has_active_res):
                q_flush_ref = max(0.35 * q_des_circ * max(river_flush_fraction[k], 0.1), 1.0)
                if q_riv > 0.1:
                    flush_scale = min(max(q_riv / q_flush_ref, 0.35), 1.0)
                    flush_eff = river_flush_fraction[k] * flush_scale
                if water_scarcity_curtailment and q_riv > 0.05:
                    min_makeup = max(0.03 * q_des_circ, 0.25)
                    if q_riv < min_makeup:
                        avail_frac = min(max(q_riv / min_makeup, 0.70), 1.0)
            q_blowdown_eff = min(design_discharge_m3s[k], q_flush_eff)
        else:
            q_flush_eff = 0.0
            q_blowdown_eff = max(design_discharge_m3s[k], 0.0)
            if (
                water_scarcity_curtailment
                and (not is_coastal_or_outlet)
                and (not has_active_res)
                and is_primary_tower[k] == 0
                and q_riv > 0.05
            ):
                # Closed ponds carry multi-week storage buffer; only curtail under extreme dry-up
                min_makeup = 0.15 * max(eff_rated * 0.0004, 0.10)
                if q_riv < min_makeup:
                    avail_frac = min(max(q_riv / max(min_makeup, 0.05), 0.80), 1.0)

        avail_rated = eff_rated * avail_frac
        scarcity_derate = eff_rated - avail_rated

        # Determine condenser intake temperature (ThermalPondOperator p15 override when available)
        if is_primary_tower[k] == 1:
            t_in = t_wb + 7.0
        elif np.isfinite(ml_intake_override_c[k]):
            t_in = ml_intake_override_c[k]
        elif is_once_through[k] == 1:
            t_cool_end = max(t_pond_bulk[k] - pond_intake_offset_c, min(teq, t_amb))
            w_amb = 0.5 * min(max(flush_eff, 0.0), 1.0)
            t_in = (1.0 - w_amb) * t_cool_end + w_amb * t_amb
        else:
            t_in = max(t_pond_bulk[k] - pond_intake_offset_c, teq)

        # Rankine condenser dispatch
        _, _, _, delivered, rankine_derate, _, q_rej, tripped = rankine_condenser_dispatch_scalar(
            t_in,
            avail_rated,
            steam_fraction[k],
            design_temp_c[k],
            base_eff[k],
            10.0,
            3.0,
            0.014,
            0.004,
            trip_temp_c[k],
            fixed_thermal_input,
        )

        if tripped == 1:
            delivered = 0.0
            total_derate = eff_rated
            scarcity_derate = 0.0
            q_rej = 0.0
            tripped_mw = eff_rated
        else:
            total_derate = rankine_derate + scarcity_derate
            tripped_mw = 0.0

        # First-Law partitioning of rejected waste heat between throughflow/blowdown, pond, and towers
        flush_heat_frac = river_blowdown_heat_fraction[k]
        if is_once_through[k] == 1 and (not is_coastal_or_outlet):
            flush_ratio = min(max(flush_eff / max(river_flush_fraction[k], 0.05), 0.35), 1.0)
            flush_heat_frac = flush_heat_frac * flush_ratio
        q_flushed_mwth = q_rej * flush_heat_frac
        q_non_flushed = q_rej - q_flushed_mwth
        q_pond_mwth = q_non_flushed * q_pond_share[k]
        q_tower_mwth = q_non_flushed - q_pond_mwth

        # Transient nonlinear Ryan-Harleman pond thermal update (unconditionally stable exp-Euler)
        if is_primary_tower[k] == 1:
            t_pond_next = t_wb + 7.0
            ks_eff = max(ks, 20.0)
            t_hot = t_pond_next
        else:
            t_cur = t_pond_bulk[k] if np.isfinite(t_pond_bulk[k]) else teq
            ks_eff = ryan_harleman_k_s_eff_scalar(
                t_cur,
                t_air,
                ks,
                w,
                has_helper_tower[k] == 1,
            )
            area = max(pond_area_m2[k], 5.0e4)
            depth = max(pond_depth_m[k], 1.0)
            c_pond_j_k = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * depth * area
            q_pond_w = q_pond_mwth * 1.0e6

            if is_once_through[k] == 1:
                c_fl = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * max(q_flush_eff, 0.5)
                g_tot = ks_eff * area + c_fl
                ntu = (ks_eff * area) / c_fl
                plug_frac = (1.0 - math.exp(-ntu)) / max(ntu, 1.0e-4)
                dt_b = (q_pond_w / g_tot) * plug_frac * (1.0 - 0.85 * flush_eff)
                dt_b = min(max(dt_b, 0.0), 18.0)
                t_base = (ks_eff * area * teq + c_fl * t_amb) / g_tot
                t_inf = min(max(t_base + dt_b, 0.5), 46.0)
            else:
                c_fl = RHO_WATER_KG_M3 * CP_WATER_J_KG_K * q_blowdown_eff
                g_tot = ks_eff * area + c_fl
                t_base = (ks_eff * area * teq + c_fl * t_amb) / g_tot
                dt_b = min(max(q_pond_w / g_tot, 0.0), 20.0)
                t_inf = min(max(t_base + dt_b, 0.5), 46.0)

            tau_sec = max(c_pond_j_k / max(g_tot, 1.0), 60.0)
            decay = math.exp(-dt_sec / tau_sec)
            t_pond_next = min(max(t_inf + (t_cur - t_inf) * decay, 0.5), 46.0)

            if np.isfinite(ml_hotspot_override_c[k]):
                t_hot = max(ml_hotspot_override_c[k], t_in)
            else:
                t_hot = max(t_pond_next + 2.5, t_in)

        # Forced evaporative water loss [m3/s]
        evap_pond = forced_evaporation_m3s_scalar(q_pond_mwth, t_pond_next, w, ks_eff, False)
        evap_tower = forced_evaporation_m3s_scalar(q_tower_mwth, t_wb + 7.0, w, ks_eff, True)
        evap_total = evap_pond + evap_tower

        # Record complex-level states
        t_pond_bulk[k] = t_pond_next
        t_pond_intake[k] = t_in
        t_pond_hotspot[k] = t_hot
        cx_delivered_mw[k] = delivered
        cx_derate_mw[k] = total_derate
        cx_scarcity_derate_mw[k] = scarcity_derate
        cx_q_reject_mwth[k] = q_rej
        cx_q_river_mwth[k] = q_flushed_mwth
        cx_evap_loss_m3s[k] = evap_total
        cx_tripped[k] = tripped
        cx_k_s_eff[k] = ks_eff

        # Aggregate onto grid cells (handles many-to-one plants per cell cleanly)
        wt = max(eff_rated, 1.0)
        temp_weight[ci] += wt
        bulk_sum[ci] += wt * t_pond_next
        intake_sum[ci] += wt * t_in
        hotspot_sum[ci] += wt * t_hot
        cell_rated_mw[ci] += eff_rated
        cell_delivered_mw[ci] += delivered
        cell_derate_mw[ci] += total_derate
        cell_q_reject_mwth[ci] += q_rej
        cell_tripped_mw[ci] += tripped_mw

        # Exported blowdown/throughflow heat and forced evaporation map to connected river cell
        cell_river_heat_mwth[ri] += q_flushed_mwth
        cell_evap_loss_m3s[ri] += evap_total

    for i in range(n_active):
        if temp_weight[i] > 0.0:
            cell_pond_bulk_c[i] = bulk_sum[i] / temp_weight[i]
            cell_pond_intake_c[i] = intake_sum[i] / temp_weight[i]
            cell_pond_hotspot_c[i] = hotspot_sum[i] / temp_weight[i]
