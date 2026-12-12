# `mosartwmpy` × `thermal` Integration Plan & Progress Monitor

> **Branch:** `feat/thermal-integration` (branched from `main` / `v1.0.0` at `92187c6`)  
> **Extension Package:** `mosartwmpy.thermal_pond` (pond-only scope — river water temperature routing intentionally excluded)  
> **Source Thermal Stack:** [`IMMM-SFA/thermal`](https://github.com/IMMM-SFA/thermal) (`feat/thermal-redesign-feasibility`, commit `d4d3d4d`, PR #1 — 99 CONUS plants / 94 cooling-pond complexes / 104.6 GW, `ThermalPondOperator` v2 diurnal 28,064 params trained on fused Landsat 8/9 + NASA/JPL ECOSTRESS Collection 2)  
> **Objective:** Couple the U.S. thermoelectric cooling-pond physics, `ThermalPondOperator` v2 diurnal 2D neural operator, Rankine condenser dispatch, and two-way forced evaporative water feedback into `mosartwmpy` with zero baseline regression (`thermal_pond.enabled: false`), layered packaging (NumPy/Numba core + optional `[thermal]` extra), comprehensive documentation, and paired with-vs-without automated tests.

---

## Executive Milestone Checklist

- [x] **M0 — Branch, Environment, Packaging & Living Plan Tracker**
- [x] **M1 — Numba Thermodynamics Core, Config Schema, Conditional State & Dynamic BMI**
- [x] **M2 — Audited CONUS Fleet Registry, Many-to-One Grid Snapping & Forcing Loaders**
- [x] **M3 — Transient Nonlinear Ryan–Harleman Cooling-Pond & Rankine Condenser Kernel**
- [x] **M4 — Two-Way Hydrologic Feedback & Full `Model` Integration**
- [x] **M5 — Optional `[thermal]` `ThermalPondOperator` Backend**
- [x] **M6 — Paired "With vs. Without" A/B/C/D Test Suite & Wall-Time Parity Gate**
- [x] **M7 — Reproducible Storyline Visualization Suite & Narrative Report**
- [x] **M8 — Initial `NUMBA_BOUNDSCHECK=1`, Lint (`ruff`/`black`) & Verification**
- [x] **M9 — `mosartwmpy.thermal_pond` Refactor, River Removal, `ThermalPondOperator` v2 Diurnal Upgrade & Comprehensive Documentation**
  - [x] Rename extension `mosartwmpy.heat` → `mosartwmpy.thermal_pond` (`config_defaults.yaml`, `Model.thermal_pond`, `ThermalPondModel`, `ThermalPondAdapter`, `ThermalForcingLoader`, `State.initialize_thermal_pond_state`, `IO.thermal_pond_inputs/outputs`, `MANIFEST.in`)
  - [x] Remove 1D river temperature routing (`river.py`, `RiverGNOResidualAdapter`, `river_gno_illinois.pt`, `illinois_usgs_validation_2024.csv`, `channel_water_temperature_c`, `reservoir_water_temperature_c`, `river_heat_injection_mwth`, `min/max_river_temp_c`)
  - [x] Export byte-identical `thermal_pond_conus_diurnal_v2.pt` (`28,064` params, 40-dim diurnal forcing) and fused Landsat + ECOSTRESS `conus_pond_geometries_8x8.npz` (`93` CONUS complexes + 4 `64×64` showcases)
  - [x] Upgrade `ThermalPondAdapter` to 40-dim diurnal forcing with per-complex 24h/72h/168h EMA history, `local_solar_hour`, `sensor_calibration: landsat|ecostress`, `pond_model: auto` default, and cell-level `pond_hotspot_temperature_c` BMI output
  - [x] Publish comprehensive documentation: `docs/THERMAL_POND.md`, `docs/thermal_pond.rst`, Sphinx `docs/index.rst` & `docs/mosartwmpy.rst`, updated `README.md`, `docs/THERMAL_STORYLINE.md`, and `mosartwmpy/thermal_pond/data/PROVENANCE.md`
  - [x] Regenerate 4-figure cooling-pond storyline suite & verify full `pytest`, `NUMBA_BOUNDSCHECK=1`, `./test.sh`, `ruff`, and `black --check`

---

## Invariants & Verification Matrix

| Gate | Target | Status |
|---|---|---|
| Baseline `pytest` (untouched `main`) | `120 passed` | **PASS** (`120 passed`) |
| `thermal_pond.enabled: false` bit-parity vs. `regulated_flow_reference.npz` | `rtol=1e-9, atol=0.0` | **PASS** (`M9`) |
| `Grid.CACHE_VERSION` & `test_grid_cache.py` compatibility | Unchanged (`v1`) | **PASS** (`M9`) |
| Numba thermodynamics parity vs. `thermal.thermodynamics` | `atol < 1e-5` | **PASS** (`M9`, 6-decimal parity) |
| Two-way water mass conservation (`ΔV == ∑ E_forced * dt`) | Exact (`rtol < 1e-6`) | **PASS** (`M9`, `rtol=1e-12`) |
| `ThermalPondOperator` v2 diurnal 40-dim & 24h BMI push test | 100% pass | **PASS** (`M9`, `28,064` params, `78` CONUS ponds) |
| `NUMBA_BOUNDSCHECK=1 pytest` (full suite) | 100% pass | **PASS** (`138 passed`, `106.6s`) |
| Native `./test.sh` (`unittest`) | 100% pass | **PASS** (`138 tests OK`, `101.8s`) |
| `ruff` & `black --line-length=100` clean | 0 issues | **PASS** (`20` files, 0 issues) |
| Visual QA (`docs/figures/storyline_01..04_*.png`) | 4 crisp figures | **PASS** (`M9`) |
