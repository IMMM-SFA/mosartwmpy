"""Two-way hydrologic feedback from thermoelectric forced evaporation into MOSART-WM storage."""

from __future__ import annotations

import numba as nb
import numpy as np


@nb.njit(cache=True)
def apply_thermal_evaporation_feedback_numba(
    n_active: int,
    dt_sec: float,
    water_management_enabled: bool,
    max_evap_storage_fraction: float,
    area: np.ndarray,
    drainage_fraction: np.ndarray,
    reservoir_id: np.ndarray,
    reservoir_minimum_storage: np.ndarray,
    # Mutated hydrologic storage arrays
    reservoir_storage: np.ndarray,
    channel_storage: np.ndarray,
    subnetwork_storage: np.ndarray,
    hillslope_storage: np.ndarray,
    storage: np.ndarray,
    # Thermal evaporative demand & feedback outputs
    requested_evap_m3s: np.ndarray,
    actual_evap_m3s: np.ndarray,
    water_deficit_m3s: np.ndarray,
) -> int:
    """Deduct thermoelectric forced evaporation from reservoir/channel storage cleanly.

    Draws first from active GRanD reservoir storage above ``reservoir_minimum_storage`` (if a
    reservoir sits on the cell), then from ``channel_storage`` (capped per step at
    ``max_evap_storage_fraction`` to avoid dry-cell instability), and records any shortfall in
    ``water_deficit_m3s``. Exact water conservation holds cell-by-cell:
        ``(take_res + take_chan) / dt_sec + water_deficit_m3s == requested_evap_m3s``.

    Returns the number of cells whose ``channel_storage`` was modified (so the caller can
    synchronize channel geometry via ``_update_channel_geometry``).
    """
    chan_modified = 0
    frac = min(max(max_evap_storage_fraction, 0.0), 0.9)

    for i in range(n_active):
        req_rate = requested_evap_m3s[i]
        if req_rate <= 0.0:
            actual_evap_m3s[i] = 0.0
            water_deficit_m3s[i] = 0.0
            continue

        req_vol = req_rate * dt_sec
        take_res = 0.0
        rem = req_vol

        if (
            water_management_enabled
            and np.isfinite(reservoir_id[i])
            and reservoir_storage[i] > reservoir_minimum_storage[i]
        ):
            res_headroom = reservoir_storage[i] - reservoir_minimum_storage[i]
            res_avail = frac * res_headroom
            take_res = min(rem, res_avail)
            reservoir_storage[i] = reservoir_storage[i] - take_res
            rem -= take_res

        take_chan = 0.0
        if rem > 0.0 and channel_storage[i] > 0.0:
            chan_avail = frac * channel_storage[i]
            take_chan = min(rem, chan_avail)
            channel_storage[i] = channel_storage[i] - take_chan
            rem -= take_chan
            if take_chan > 0.0:
                chan_modified += 1
                storage[i] = (
                    channel_storage[i] + subnetwork_storage[i] + hillslope_storage[i] * area[i]
                ) * drainage_fraction[i]

        actual_evap_m3s[i] = (take_res + take_chan) / dt_sec
        water_deficit_m3s[i] = max(rem, 0.0) / dt_sec

    return chan_modified
