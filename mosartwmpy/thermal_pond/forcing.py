"""Meteorological forcing loaders for ``mosartwmpy.thermal_pond``.

Supports three input modes:
  1. ``constant``: Spatially uniform (or constant-value) meteorology for controlled unit tests.
  2. ``complex_table``: Station/complex CSV/Parquet meteorology (e.g., bundled CONUS JJA p95
     heatwave archive or directory of ERA5 hourly parquets) interpolated onto active MOSART cells
     via inverse-distance-weighted ``cKDTree`` lookup.
  3. ``netcdf``: Gridded 2D ``(time, lat, lon)`` NetCDF meteorology mirroring ``input/runoff.py``.
  4. BMI push mode (``read_from_file: false``): leaves externally set ``state`` forcing intact
     while still supporting optional scenario perturbations.
"""

from __future__ import annotations

import importlib.resources
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import regex as re
import xarray as xr
from benedict.dicts import benedict as Benedict
from scipy.spatial import cKDTree

from mosartwmpy.grid.grid import Grid
from mosartwmpy.state.state import State


def _default_jja_met_path() -> Path:
    return Path(
        str(
            importlib.resources.files("mosartwmpy.thermal_pond.data").joinpath(
                "conus_jja_p95_heatwave_met.csv"
            )
        )
    )


class ThermalForcingLoader:
    """Populates per-cell meteorological forcing arrays on ``state`` each timestep."""

    def __init__(self, grid: Grid, config: Benedict, mask: np.ndarray):
        self.grid = grid
        self.config = config
        self.mask = mask
        self.n_active = len(grid.id)

        self.read_from_file = bool(config.get("thermal_pond.meteorology.read_from_file", True))
        self.fmt = str(config.get("thermal_pond.meteorology.format", "constant")).lower()
        self.delta_air_temp_c = float(config.get("thermal_pond.meteorology.delta_air_temp_c", 0.0))
        self.wind_multiplier = float(config.get("thermal_pond.meteorology.wind_multiplier", 1.0))

        self.var_air = str(
            config.get("thermal_pond.meteorology.variables.air_temperature", "AirTemp_C")
        )
        self.var_rh = str(
            config.get("thermal_pond.meteorology.variables.relative_humidity", "RH_pct")
        )
        self.var_wind = str(config.get("thermal_pond.meteorology.variables.wind_speed", "Wind_ms"))
        self.var_sw = str(
            config.get("thermal_pond.meteorology.variables.shortwave_radiation", "Shortwave_Wm2")
        )

        # Precomputed structures for complex_table interpolation
        self._idw_idx: np.ndarray | None = None
        self._idw_weights: np.ndarray | None = None
        self._static_station_fields: dict[str, np.ndarray] | None = None
        self._time_station_frames: dict[str, pd.DataFrame] | None = None
        self._station_ids: list[str] | None = None

        if self.read_from_file and self.fmt == "complex_table":
            self._init_complex_table()

    def _build_idw(self, st_lats: np.ndarray, st_lons: np.ndarray) -> None:
        n_st = len(st_lats)
        k = min(4, n_st)
        tree = cKDTree(np.column_stack([st_lats, st_lons]))
        grid_pts = np.column_stack(
            [
                np.asarray(self.grid.latitude, dtype=np.float64),
                np.asarray(self.grid.longitude, dtype=np.float64),
            ]
        )
        dists, idx = tree.query(grid_pts, k=k)
        if k == 1:
            dists = dists[:, None]
            idx = idx[:, None]
        inv = 1.0 / np.maximum(dists, 1.0e-4) ** 2
        weights = inv / np.sum(inv, axis=1, keepdims=True)
        self._idw_idx = idx.astype(np.int64)
        self._idw_weights = weights.astype(np.float64)

    def _interpolate_station_values(self, vals: np.ndarray) -> np.ndarray:
        assert self._idw_idx is not None and self._idw_weights is not None
        return np.sum(vals[self._idw_idx] * self._idw_weights, axis=1)

    def _init_complex_table(self) -> None:
        path_cfg = self.config.get("thermal_pond.meteorology.path", None)
        path = Path(path_cfg) if path_cfg else _default_jja_met_path()
        if not path.exists():
            raise FileNotFoundError(f"Meteorology complex_table path not found: {path}")

        if path.is_dir():
            # Directory of per-complex ERA5 parquet files (`{cid}_era5_hourly_*.parquet`)
            cx_path_cfg = self.config.get("thermal_pond.fleet.complexes_path", None)
            cx_path = (
                Path(cx_path_cfg)
                if cx_path_cfg
                else Path(
                    str(
                        importlib.resources.files("mosartwmpy.thermal_pond.data").joinpath(
                            "conus_pond_complexes.csv"
                        )
                    )
                )
            )
            cx_df = pd.read_csv(cx_path).set_index("pond_complex_id")
            st_ids: list[str] = []
            st_lats: list[float] = []
            st_lons: list[float] = []
            frames: dict[str, pd.DataFrame] = {}
            for pq in sorted(path.glob("*_era5_hourly_*.parquet")):
                cid = pq.name.split("_era5_hourly_")[0]
                if cid not in cx_df.index:
                    continue
                df = pd.read_parquet(pq)[[self.var_air, self.var_rh, self.var_wind, self.var_sw]]
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index)
                if df.index.tz is not None:
                    df.index = df.index.tz_convert("UTC").tz_localize(None)
                frames[cid] = df.sort_index()
                st_ids.append(cid)
                st_lats.append(float(cx_df.loc[cid, "plant_latitude"]))
                st_lons.append(float(cx_df.loc[cid, "plant_longitude"]))
            if not st_ids:
                raise ValueError(f"No matching ERA5 complex parquet files found in `{path}`.")
            self._station_ids = st_ids
            self._time_station_frames = frames
            self._build_idw(np.array(st_lats), np.array(st_lons))
            return

        df = pd.read_parquet(path) if path.suffix.lower() == ".parquet" else pd.read_csv(path)
        lat_col = "latitude" if "latitude" in df.columns else "lat"
        lon_col = "longitude" if "longitude" in df.columns else "lon"
        if lat_col not in df.columns or lon_col not in df.columns:
            raise KeyError(
                f"Meteorology table `{path}` must contain `{lat_col}` and `{lon_col}` columns."
            )

        time_col = self.config.get("thermal_pond.meteorology.time", "time")
        if time_col in df.columns:
            # Time-varying station table
            id_col = "pond_complex_id" if "pond_complex_id" in df.columns else None
            if id_col is None:
                df = df.copy()
                df["_sid"] = (
                    df[lat_col].round(4).astype(str) + "_" + df[lon_col].round(4).astype(str)
                )
                id_col = "_sid"
            df[time_col] = pd.to_datetime(df[time_col])
            if df[time_col].dt.tz is not None:
                df[time_col] = df[time_col].dt.tz_convert("UTC").tz_localize(None)
            st_meta = df.groupby(id_col)[[lat_col, lon_col]].first()
            st_ids = st_meta.index.astype(str).tolist()
            frames = {}
            for sid in st_ids:
                sub = (
                    df[df[id_col].astype(str) == sid]
                    .set_index(time_col)[[self.var_air, self.var_rh, self.var_wind, self.var_sw]]
                    .sort_index()
                )
                frames[sid] = sub
            self._station_ids = st_ids
            self._time_station_frames = frames
            self._build_idw(
                st_meta[lat_col].to_numpy(dtype=np.float64),
                st_meta[lon_col].to_numpy(dtype=np.float64),
            )
        else:
            # Static snapshot table (e.g., bundled CONUS JJA p95 heatwave climatology)
            self._build_idw(
                df[lat_col].to_numpy(dtype=np.float64),
                df[lon_col].to_numpy(dtype=np.float64),
            )
            self._static_station_fields = {
                "air": self._interpolate_station_values(
                    df[self.var_air].to_numpy(dtype=np.float64)
                ),
                "rh": self._interpolate_station_values(df[self.var_rh].to_numpy(dtype=np.float64)),
                "wind": self._interpolate_station_values(
                    df[self.var_wind].to_numpy(dtype=np.float64)
                ),
                "sw": self._interpolate_station_values(df[self.var_sw].to_numpy(dtype=np.float64)),
            }

    def _load_netcdf(
        self, current_time: datetime
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        path = str(self.config.get("thermal_pond.meteorology.path"))
        path = re.sub("{(?:Y|y)[^}]*}", current_time.strftime("%Y"), path)
        path = re.sub("{(?:M|m)[^}]*}", current_time.strftime("%m"), path)
        path = re.sub("{(?:D|d)[^}]*}", current_time.strftime("%d"), path)
        lat_name = str(self.config.get("thermal_pond.meteorology.latitude", "lat"))
        lon_name = str(self.config.get("thermal_pond.meteorology.longitude", "lon"))
        time_name = str(self.config.get("thermal_pond.meteorology.time", "time"))

        with xr.open_dataset(path) as ds:
            ds = ds.sortby([lat_name, lon_name])
            if not isinstance(ds.indexes[time_name], pd.DatetimeIndex):
                ds[time_name] = ds.indexes[time_name].to_datetimeindex(time_unit="ns", unsafe=True)
            sel = {time_name: current_time}
            air = np.nan_to_num(
                np.asarray(ds[self.var_air].sel(sel, method="pad")).flatten()[self.mask],
                nan=20.0,
            )
            rh = np.nan_to_num(
                np.asarray(ds[self.var_rh].sel(sel, method="pad")).flatten()[self.mask],
                nan=65.0,
            )
            wind = np.nan_to_num(
                np.asarray(ds[self.var_wind].sel(sel, method="pad")).flatten()[self.mask],
                nan=3.0,
            )
            sw = np.nan_to_num(
                np.asarray(ds[self.var_sw].sel(sel, method="pad")).flatten()[self.mask],
                nan=200.0,
            )
        return (
            air.astype(np.float64),
            rh.astype(np.float64),
            wind.astype(np.float64),
            sw.astype(np.float64),
        )

    def load(self, state: State, current_time: datetime) -> None:
        """Load meteorology for ``current_time`` into ``state`` and apply scenario perturbations."""
        if self.read_from_file:
            if self.fmt == "constant":
                c_air = float(
                    self.config.get(
                        "thermal_pond.meteorology.constant_values.air_temperature_c", 28.0
                    )
                )
                c_rh = float(
                    self.config.get(
                        "thermal_pond.meteorology.constant_values.relative_humidity_pct", 65.0
                    )
                )
                c_w = float(
                    self.config.get("thermal_pond.meteorology.constant_values.wind_speed_ms", 3.0)
                )
                c_sw = float(
                    self.config.get(
                        "thermal_pond.meteorology.constant_values.shortwave_radiation_wm2", 240.0
                    )
                )
                state.air_temperature_c[:] = c_air
                state.relative_humidity_pct[:] = c_rh
                state.wind_speed_ms[:] = c_w
                state.shortwave_radiation_wm2[:] = c_sw
            elif self.fmt == "complex_table":
                if self._static_station_fields is not None:
                    state.air_temperature_c[:] = self._static_station_fields["air"]
                    state.relative_humidity_pct[:] = self._static_station_fields["rh"]
                    state.wind_speed_ms[:] = self._static_station_fields["wind"]
                    state.shortwave_radiation_wm2[:] = self._static_station_fields["sw"]
                else:
                    assert self._station_ids is not None and self._time_station_frames is not None
                    ts = pd.Timestamp(current_time)
                    n_st = len(self._station_ids)
                    st_air = np.empty(n_st, dtype=np.float64)
                    st_rh = np.empty(n_st, dtype=np.float64)
                    st_w = np.empty(n_st, dtype=np.float64)
                    st_sw = np.empty(n_st, dtype=np.float64)
                    for i, sid in enumerate(self._station_ids):
                        df = self._time_station_frames[sid]
                        pos = int(df.index.searchsorted(ts, side="right")) - 1
                        pos = max(0, min(pos, len(df) - 1))
                        row = df.iloc[pos]
                        st_air[i] = float(row[self.var_air])
                        st_rh[i] = float(row[self.var_rh])
                        st_w[i] = float(row[self.var_wind])
                        st_sw[i] = float(row[self.var_sw])
                    state.air_temperature_c[:] = self._interpolate_station_values(st_air)
                    state.relative_humidity_pct[:] = self._interpolate_station_values(st_rh)
                    state.wind_speed_ms[:] = self._interpolate_station_values(st_w)
                    state.shortwave_radiation_wm2[:] = self._interpolate_station_values(st_sw)
            elif self.fmt == "netcdf":
                air, rh, wind, sw = self._load_netcdf(current_time)
                state.air_temperature_c[:] = air
                state.relative_humidity_pct[:] = rh
                state.wind_speed_ms[:] = wind
                state.shortwave_radiation_wm2[:] = sw
            else:
                raise ValueError(
                    f"Unsupported `thermal_pond.meteorology.format: {self.fmt}`; expected "
                    f"'constant', 'complex_table', or 'netcdf'."
                )

        # Apply optional climate scenario perturbations cleanly
        if self.delta_air_temp_c != 0.0:
            state.air_temperature_c[:] = state.air_temperature_c + self.delta_air_temp_c
        if self.wind_multiplier != 1.0:
            state.wind_speed_ms[:] = np.maximum(0.5, state.wind_speed_ms * self.wind_multiplier)
        state.relative_humidity_pct[:] = np.clip(state.relative_humidity_pct, 1.0, 100.0)
        state.shortwave_radiation_wm2[:] = np.maximum(0.0, state.shortwave_radiation_wm2)
