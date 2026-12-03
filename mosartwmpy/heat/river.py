"""Topological 1D river-network and GRanD reservoir thermal routing for ``mosartwmpy``.

Builds a cycle-free upstream-to-downstream execution order once at initialization via Kahn's
algorithm, then propagates water temperature through every active channel and GRanD reservoir
each timestep via unconditionally stable exponential-Euler integration of advection, lateral
inflow mixing, anthropogenic power-plant heat injection, and Edinger surface cooling.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numba as nb
import numpy as np

from mosartwmpy.grid.grid import Grid
from mosartwmpy.heat.thermodynamics import CP_WATER_J_KG_K, RHO_WATER_KG_M3


@dataclass
class RiverDAGTopology:
    """Topological ordering and CSR upstream adjacency on active MOSART cells."""

    n_active: int
    topo_order: np.ndarray  # int64[n_active]
    downstream_active: np.ndarray  # int64[n_active], -1 for outlets
    up_indptr: np.ndarray  # int64[n_active + 1]
    up_indices: np.ndarray  # int64[n_edges]


def build_river_dag_topology(grid: Grid) -> RiverDAGTopology:
    """Compute Kahn topological sort and CSR upstream adjacency on active cells."""
    ids = np.asarray(grid.id, dtype=np.int64)
    dn_global = np.asarray(grid.downstream_id, dtype=np.int64)
    n = ids.size

    global_to_active = {int(gid): idx for idx, gid in enumerate(ids)}
    downstream_active = np.full(n, -1, dtype=np.int64)
    in_degree = np.zeros(n, dtype=np.int64)

    for i in range(n):
        dn = int(dn_global[i])
        if dn >= 0:
            target = global_to_active.get(dn, -1)
            if target >= 0 and target != i:
                downstream_active[i] = target
                in_degree[target] += 1

    # Build CSR upstream adjacency (cell -> upstream tributary indices)
    up_indptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(in_degree, out=up_indptr[1:])
    up_indices = np.empty(int(up_indptr[-1]), dtype=np.int64)
    cursor = up_indptr[:-1].copy()
    for i in range(n):
        target = int(downstream_active[i])
        if target >= 0:
            up_indices[cursor[target]] = i
            cursor[target] += 1

    # Kahn topological sort (upstream headwaters -> downstream outlets)
    deg = in_degree.copy()
    q = deque(int(i) for i in range(n) if deg[i] == 0)
    topo = np.empty(n, dtype=np.int64)
    pos = 0
    while q:
        u = q.popleft()
        topo[pos] = u
        pos += 1
        v = int(downstream_active[u])
        if v >= 0:
            deg[v] -= 1
            if deg[v] == 0:
                q.append(v)

    if pos != n:
        raise ValueError(
            f"Cycle detected in active MOSART river network: sorted {pos} of {n} cells."
        )

    return RiverDAGTopology(
        n_active=n,
        topo_order=topo,
        downstream_active=downstream_active,
        up_indptr=up_indptr,
        up_indices=up_indices,
    )


@nb.njit(cache=True)
def route_river_temperature_numba(
    dt_sec: float,
    min_temp_c: float,
    max_temp_c: float,
    topo_order: np.ndarray,
    up_indptr: np.ndarray,
    up_indices: np.ndarray,
    # Hydraulic & grid geometry arrays (length n_active)
    channel_length: np.ndarray,
    channel_width: np.ndarray,
    channel_depth: np.ndarray,
    channel_storage: np.ndarray,
    flow_m3s: np.ndarray,
    lateral_flow_m3s: np.ndarray,
    reservoir_id: np.ndarray,
    reservoir_storage: np.ndarray,
    reservoir_surface_area_km2: np.ndarray,
    # Meteorological & thermal forcing (length n_active)
    air_temp_c: np.ndarray,
    k_s_w_m2_k: np.ndarray,
    t_eq_c: np.ndarray,
    river_heat_injection_mwth: np.ndarray,
    gno_residual_c_per_h: np.ndarray,
    # Mutated temperature state arrays (length n_active)
    channel_temp_c: np.ndarray,
    reservoir_temp_c: np.ndarray,
) -> None:
    """Advance main-channel and GRanD reservoir water temperatures in topological DAG order.

    Integrates:
        dT/dt = k_adv * (T_in + dT_plant - T) - k_cool * (T - T_eq) + r_gno
    via exact exponential Euler so results remain unconditionally stable and energy-consistent
    for any timestep ``dt_sec`` (1 h, 3 h, 6 h, 24 h).
    """
    n = len(topo_order)
    rho_cp = RHO_WATER_KG_M3 * CP_WATER_J_KG_K
    q_tiny = 1.0e-3

    for idx_pos in range(n):
        i = topo_order[idx_pos]

        t_eq = t_eq_c[i]
        k_s = max(k_s_w_m2_k[i], 5.0)

        # Cold-start initialization at equilibrium if NaN
        t_cur = channel_temp_c[i]
        if not np.isfinite(t_cur):
            t_cur = min(max(t_eq, min_temp_c), max_temp_c)

        # 1. Exact mass-weighted upstream tributary confluence mixing
        q_up_sum = 0.0
        qt_up_sum = 0.0
        start = up_indptr[i]
        end = up_indptr[i + 1]
        for ptr in range(start, end):
            u = up_indices[ptr]
            qu = max(flow_m3s[u], 0.0)
            if qu > 0.0:
                tu = channel_temp_c[u]
                if not np.isfinite(tu):
                    tu = t_eq_c[u]
                q_up_sum += qu
                qt_up_sum += qu * tu

        # 2. Lateral hillslope / subsurface runoff mixing (damped groundwater + equilibrium)
        q_lat = max(lateral_flow_m3s[i], 0.0)
        t_ground_proxy = min(max(0.5 * air_temp_c[i] + 7.5, 4.0), 26.0)
        t_lat = 0.65 * t_eq + 0.35 * t_ground_proxy

        q_in_total = q_up_sum + q_lat
        if q_in_total > q_tiny:
            t_in = (qt_up_sum + q_lat * t_lat) / q_in_total
        else:
            t_in = t_eq

        # 3. Channel hydraulic scale and anthropogenic power-plant heat injection
        q_out = max(flow_m3s[i], 0.0)
        q_eff = max(q_out, q_in_total)
        h_eff = max(channel_depth[i], 0.35)
        rlen = max(channel_length[i], 100.0)
        rwid = max(channel_width[i], 5.0)
        vol_geom = rlen * rwid * h_eff
        vol_chan = max(channel_storage[i], vol_geom * 0.25)
        vol_chan = max(vol_chan, 5.0e3)

        q_plant_w = max(river_heat_injection_mwth[i], 0.0) * 1.0e6
        if q_plant_w > 0.0:
            dt_plant = q_plant_w / (rho_cp * max(q_eff, 5.0))
            dt_plant = min(max(dt_plant, 0.0), 15.0)
        else:
            dt_plant = 0.0

        # Advection rate [1/s] and Edinger surface cooling rate [1/s]
        k_adv = q_eff / vol_chan
        k_cool = k_s / (rho_cp * h_eff)

        # Optional bounded GNO residual [degC/s]
        r_gno_per_s = gno_residual_c_per_h[i] / 3600.0

        total_rate = k_adv + k_cool
        if total_rate > 1.0e-12:
            t_inf = (k_adv * (t_in + dt_plant) + k_cool * t_eq) / total_rate
            decay = math.exp(-total_rate * dt_sec)
            phi1 = (1.0 - decay) / total_rate
            t_chan_next = t_inf + (t_cur - t_inf) * decay + phi1 * r_gno_per_s
        else:
            t_chan_next = t_eq

        t_chan_next = min(max(t_chan_next, min_temp_c), max_temp_c)

        # 4. GRanD reservoir thermal buffering (mixed reservoir storage pool)
        if (
            np.isfinite(reservoir_id[i])
            and reservoir_storage[i] > 1.0e4
            and reservoir_surface_area_km2[i] > 1.0e-4
        ):
            t_res_cur = reservoir_temp_c[i]
            if not np.isfinite(t_res_cur):
                t_res_cur = t_chan_next

            vol_res = reservoir_storage[i]
            area_res = reservoir_surface_area_km2[i] * 1.0e6
            h_res = min(max(vol_res / max(area_res, 1.0e4), 1.5), 60.0)

            k_adv_res = max(q_eff, 0.1) / vol_res
            k_cool_res = k_s / (rho_cp * h_res)
            r_res = k_adv_res + k_cool_res
            t_inf_res = (k_adv_res * t_chan_next + k_cool_res * t_eq) / r_res
            dec_res = math.exp(-r_res * dt_sec)
            t_res_next = min(
                max(t_inf_res + (t_res_cur - t_inf_res) * dec_res, min_temp_c),
                max_temp_c,
            )
            reservoir_temp_c[i] = t_res_next
            channel_temp_c[i] = t_res_next
        else:
            channel_temp_c[i] = t_chan_next
