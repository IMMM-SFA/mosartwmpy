"""Numba-compiled surface heat exchange, Rankine condenser, and evaporation thermodynamics.

Maintains numerical parity (< 1e-5) with ``thermal.thermodynamics`` while avoiding any hard
dependency on PyTorch inside the core ``mosartwmpy`` package.
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np

# Physical constants (matched to thermal.thermodynamics)
RHO_WATER_KG_M3: float = 998.0
CP_WATER_J_KG_K: float = 4184.0
LATENT_HEAT_VAP_J_KG: float = 2.44e6
STEFAN_BOLTZMANN_W_M2_K4: float = 5.670374419e-8
WATER_EMISSIVITY: float = 0.97
WATER_ALBEDO: float = 0.06
KPA_TO_INHG: float = 0.29529983
HPA_TO_MMHG: float = 0.75006168
BOWEN_MMHG_PER_C: float = 0.47


@nb.njit(cache=True)
def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


@nb.njit(cache=True)
def wet_bulb_stull_c(air_temp_c: float, rh_pct: float) -> float:
    """Stull (2011) wet-bulb temperature approximation in degC."""
    rh = _clamp(rh_pct, 1.0, 100.0)
    return (
        air_temp_c * math.atan(0.151977 * math.sqrt(rh + 8.313659))
        + math.atan(air_temp_c + rh)
        - math.atan(rh - 1.676331)
        + 0.00391838 * (rh**1.5) * math.atan(0.023101 * rh)
        - 4.686035
    )


@nb.njit(cache=True)
def sat_vapor_pressure_hpa(temp_c: float) -> float:
    """Magnus-Tetens saturation vapor pressure over liquid water in hPa."""
    return 6.1094 * math.exp((17.625 * temp_c) / (temp_c + 243.04))


@nb.njit(cache=True)
def sat_vapor_pressure_slope_hpa_per_c(temp_c: float) -> float:
    """Analytical derivative d(e_s)/dT in hPa/degC."""
    es = sat_vapor_pressure_hpa(temp_c)
    denom = temp_c + 243.04
    return es * (17.625 * 243.04) / (denom * denom)


@nb.njit(cache=True)
def dew_point_c(air_temp_c: float, rh_pct: float) -> float:
    """Dew-point temperature in degC from air temperature and relative humidity (%)."""
    rh = _clamp(rh_pct, 1.0, 100.0)
    gamma = math.log(rh / 100.0) + (17.625 * air_temp_c) / (air_temp_c + 243.04)
    return (243.04 * gamma) / (17.625 - gamma)


@nb.njit(cache=True)
def brady_wind_function_w_m2_mmhg(wind_ms: float) -> float:
    """Brady, Graves & Geyer (1969) empirical wind function f(w) in W/(m^2*mmHg)."""
    w = _clamp(wind_ms, 0.0, 35.0)
    return 9.2 + 0.46 * w * w


@nb.njit(cache=True)
def edinger_surface_exchange_scalar(
    air_temp_c: float,
    rh_pct: float,
    wind_ms: float,
    shortwave_wm2: float,
    water_temp_ref_c: float,
) -> tuple[float, float, float, float]:
    """Linearized Edinger, Duttweiler & Geyer (1968) surface heat exchange.

    Returns ``(wet_bulb_c, dew_point_c, k_s_w_m2_k, t_eq_c)``.
    """
    rh = _clamp(rh_pct, 1.0, 100.0)
    w = _clamp(wind_ms, 0.0, 35.0)
    r_sw = max(0.0, shortwave_wm2)

    t_wb = wet_bulb_stull_c(air_temp_c, rh)
    t_d = dew_point_c(air_temp_c, rh)
    t_star = 0.5 * (t_d + water_temp_ref_c)

    e_a_hpa = sat_vapor_pressure_hpa(air_temp_c) * (rh / 100.0)
    beta_mmhg = sat_vapor_pressure_slope_hpa_per_c(t_star) * HPA_TO_MMHG
    f_w = brady_wind_function_w_m2_mmhg(w)

    t_star_k = t_star + 273.15
    t_a_k = air_temp_c + 273.15
    t_d_k = t_d + 273.15

    k_lw = 4.0 * WATER_EMISSIVITY * STEFAN_BOLTZMANN_W_M2_K4 * (t_star_k**3)
    e_a_safe = max(0.1, e_a_hpa)
    eps_air = _clamp(0.605 + 0.048 * math.sqrt(e_a_safe), 0.55, 0.98)
    net_lw_at_td = WATER_EMISSIVITY * STEFAN_BOLTZMANN_W_M2_K4 * (eps_air * (t_a_k**4) - (t_d_k**4))
    net_sw = (1.0 - WATER_ALBEDO) * r_sw
    sensible_at_td = BOWEN_MMHG_PER_C * f_w * (air_temp_c - t_d)

    k_s = k_lw + (beta_mmhg + BOWEN_MMHG_PER_C) * f_w
    k_s = max(k_s, 5.0)
    t_eq = t_d + (net_sw + net_lw_at_td + sensible_at_td) / k_s
    return t_wb, t_d, k_s, t_eq


@nb.njit(parallel=True, cache=True)
def edinger_surface_exchange_grid(
    n: int,
    air_temp_c: np.ndarray,
    rh_pct: np.ndarray,
    wind_ms: np.ndarray,
    shortwave_wm2: np.ndarray,
    water_temp_ref_c: np.ndarray,
    out_twb: np.ndarray,
    out_td: np.ndarray,
    out_ks: np.ndarray,
    out_teq: np.ndarray,
) -> None:
    """Compute Edinger surface exchange coefficients across all active grid cells."""
    for i in nb.prange(n):
        t_ref = water_temp_ref_c[i]
        if not np.isfinite(t_ref):
            t_ref = air_temp_c[i]
        t_wb, t_d, k_s, t_eq = edinger_surface_exchange_scalar(
            air_temp_c[i],
            rh_pct[i],
            wind_ms[i],
            shortwave_wm2[i],
            t_ref,
        )
        out_twb[i] = t_wb
        out_td[i] = t_d
        out_ks[i] = k_s
        out_teq[i] = t_eq


@nb.njit(cache=True)
def condenser_pressure_inhg_scalar(
    intake_temp_c: float,
    condenser_dt_c: float = 10.0,
    ttd_c: float = 3.0,
) -> float:
    """Condenser absolute saturation backpressure in inHgA via Magnus-Tetens."""
    t_cond = intake_temp_c + condenser_dt_c + ttd_c
    p_kpa = 0.1 * sat_vapor_pressure_hpa(t_cond)
    return p_kpa * KPA_TO_INHG


@nb.njit(cache=True)
def rankine_condenser_dispatch_scalar(
    intake_temp_c: float,
    rated_mw: float,
    steam_fraction: float = 1.0,
    design_temp_c: float = 20.0,
    base_eff: float = 0.35,
    condenser_dt_c: float = 10.0,
    ttd_c: float = 3.0,
    c1: float = 0.014,
    c2: float = 0.004,
    trip_temp_c: float = 40.0,
    fixed_thermal_input: bool = True,
) -> tuple[float, float, float, float, float, float, float, int]:
    """Physically grounded Rankine steam-condenser dispatch and waste-heat rejection.

    For combined-cycle units (``steam_fraction < 1.0``, e.g., 0.35 for NGCC), condenser
    backpressure derates only the steam-turbine bottoming cycle during normal operation, while
    exceeding ``trip_temp_c`` trips the full unit cleanly with zero rejected heat.

    Returns ``(pressure_inhg, efficiency, penalty_pct, delivered_mw, derate_mw,
    thermal_input_mwth, rejected_heat_mwth, tripped_flag)``.
    """
    p_design = condenser_pressure_inhg_scalar(design_temp_c, condenser_dt_c, ttd_c)
    p_cond = condenser_pressure_inhg_scalar(intake_temp_c, condenser_dt_c, ttd_c)

    delta_p = p_cond - p_design
    delta_p = max(delta_p, 0.0)
    penalty_frac = _clamp(c1 * delta_p + c2 * delta_p * delta_p, 0.0, 0.50)
    penalty_pct = 100.0 * penalty_frac

    tripped = 1 if intake_temp_c >= trip_temp_c else 0
    if tripped == 1 or rated_mw <= 0.0:
        return p_cond, 0.0, penalty_pct, 0.0, max(rated_mw, 0.0), 0.0, 0.0, tripped

    eta = base_eff * (1.0 - penalty_frac)
    eta = max(eta, 0.0)

    sf = _clamp(steam_fraction, 0.0, 1.0)
    target_steam_mw = rated_mw * sf
    non_steam_mw = rated_mw - target_steam_mw
    design_q_th = target_steam_mw / base_eff

    if fixed_thermal_input:
        q_th = design_q_th
        delivered_steam = q_th * eta
    else:
        max_q_th = 1.10 * design_q_th
        eta_safe = max(0.0001, eta)
        req_q_th = target_steam_mw / eta_safe
        q_th = min(max_q_th, req_q_th)
        delivered_steam = q_th * eta

    rejected_heat = q_th - delivered_steam
    rejected_heat = max(rejected_heat, 0.0)

    delivered_total = non_steam_mw + delivered_steam
    derate_mw = rated_mw - delivered_total
    derate_mw = max(derate_mw, 0.0)

    return p_cond, eta, penalty_pct, delivered_total, derate_mw, q_th, rejected_heat, 0


@nb.njit(cache=True)
def ryan_harleman_k_s_eff_scalar(
    t_lake_c: float,
    t_air_c: float,
    k_s_base: float,
    wind_ms: float,
    has_helper_tower: bool = False,
) -> float:
    """Nonlinear Ryan-Harleman (1974) buoyancy-enhanced surface heat transfer coefficient."""
    dt_warm = t_lake_c - t_air_c
    dt_warm = max(dt_warm, 0.0)
    beta_lake = sat_vapor_pressure_slope_hpa_per_c(t_lake_c)
    beta_amb = sat_vapor_pressure_slope_hpa_per_c(t_air_c)
    f_w_hpa = brady_wind_function_w_m2_mmhg(wind_ms) * HPA_TO_MMHG
    f_buoy_hpa = 2.7 * ((dt_warm + 0.1) ** (1.0 / 3.0)) * HPA_TO_MMHG
    k_s_eff = k_s_base + (beta_lake - beta_amb) * f_w_hpa + (beta_lake + 0.35) * f_buoy_hpa
    k_s_eff = _clamp(k_s_eff, 12.0, 115.0)
    if has_helper_tower:
        k_s_eff = k_s_eff * 1.20
    return k_s_eff


@nb.njit(cache=True)
def evaporative_heat_fraction_scalar(
    t_water_c: float,
    wind_ms: float,
    k_s_eff: float,
) -> float:
    """Fraction of atmospheric surface heat dissipation carried by latent evaporation."""
    beta_mmhg = sat_vapor_pressure_slope_hpa_per_c(t_water_c) * HPA_TO_MMHG
    f_w = brady_wind_function_w_m2_mmhg(wind_ms)
    denom = max(5.0, k_s_eff)
    return _clamp((beta_mmhg * f_w) / denom, 0.45, 0.85)


@nb.njit(cache=True)
def forced_evaporation_m3s_scalar(
    q_atm_mwth: float,
    t_water_c: float,
    wind_ms: float,
    k_s_eff: float,
    is_cooling_tower: bool = False,
) -> float:
    """Consumptive forced evaporative water loss [m3/s] from waste-heat rejection [MWth]."""
    if q_atm_mwth <= 0.0:
        return 0.0
    f_evap = (
        0.80 if is_cooling_tower else evaporative_heat_fraction_scalar(t_water_c, wind_ms, k_s_eff)
    )
    return (f_evap * q_atm_mwth * 1.0e6) / (RHO_WATER_KG_M3 * LATENT_HEAT_VAP_J_KG)
