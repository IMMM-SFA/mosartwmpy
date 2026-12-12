# `mosartwmpy` × `thermal` Integration Plan & Progress Monitor

> **Branch:** `feat/thermal-integration` (branched from `main` / `v1.0.0` at `92187c6`)  
> **Extension Package:** `mosartwmpy.thermal_pond` (pond-only default + opt-in pure-Numba 1D river & GRanD reservoir heat transport via `thermal_pond.river_heat.enabled`)  
> **Source Thermal Stack:** [`IMMM-SFA/thermal`](https://github.com/IMMM-SFA/thermal) (`feat/thermal-redesign-feasibility`, commit `b40a332`, PR #1 — 99 CONUS plants / 94 cooling-pond complexes / 104.6 GW, `ThermalPondOperator` v2 CEMS diurnal 28,064 params trained on fused Landsat 8/9 + NASA/JPL ECOSTRESS Collection 2 + NRC daily + EPA CAMD hourly CEMS `hybrid_tau`)  
> **Objective:** Couple the U.S. thermoelectric cooling-pond physics, `ThermalPondOperator` v2 diurnal 2D neural operator, Rankine condenser dispatch, two-way forced evaporative water feedback, and opt-in 1D river/reservoir heat transport into `mosartwmpy` with zero baseline regression (`thermal_pond.enabled: false`), layered packaging (NumPy/Numba core + optional `[thermal]` extra), comprehensive documentation across all operating settings, and paired with-vs-without automated tests.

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
- [x] **M10 — Opt-In 1D River & GRanD Reservoir Heat Transport (`thermal_pond.river_heat`)**
  - [x] Implement pure-Numba `mosartwmpy/thermal_pond/river.py` (`RiverDAGTopology`, `build_river_dag_topology`, `route_river_temperature_numba`) gated behind `thermal_pond.river_heat.enabled: false` (default pond-only)
  - [x] Add conditional river-heat `State` allocation (`channel_water_temperature_c`, `reservoir_water_temperature_c`, `river_heat_injection_mwth`) and dynamic BMI outputs (`IO.river_heat_outputs`: `7/14` pond-only → `7/17` coupled river+pond)
  - [x] Wire two-way river–pond thermal coupling in `pond.py` & `model.py` (routed `T_river` flushing/Edinger reference, `q_river_mwth` injection, GRanD reservoir thermal buffering, cross-mode restart continuity)
  - [x] Add unit & integration tests (`test_thermal_pond_river_heat.py`, expanded `test_thermal_pond_physics.py` & `test_thermal_pond_disabled_parity.py`) and comprehensive 4-mode documentation in `docs/THERMAL_POND.md`, `docs/thermal_pond.rst`, `README.md`, and `thermal/docs/THERMAL_POND_OPERATOR.md`
- [x] **M11 — EPA CAMD Hourly CEMS `ThermalPondOperator` v2 Upgrade, Storyline Refresh & Cross-Repo Docs Parity**
  - [x] Export byte-identical `thermal_pond_conus_diurnal_v2_cems.pt` (`215,373` bytes, `28,064` params, exact 40-dim diurnal forcing, SHA-256 `4af7f68e...`) and CEMS `hybrid_tau` `conus_pond_geometries_8x8.npz` (`168,975` bytes, SHA-256 `ace1faa5...`) via `scripts/export_thermal_artifacts.py --variant diurnal_v2_cems`
  - [x] Upgrade `ThermalPondAdapter` default checkpoint lookup (`thermal_pond_conus_diurnal_v2_cems.pt` with clean fallback to `thermal_pond_conus_diurnal_v2.pt`) and expose `operational_forcing` metadata verified in `test_thermal_pond_operator.py`
  - [x] Regenerate all 4 CONUS storyline figures (`docs/figures/storyline_01..04_*.png`) and `docs/THERMAL_STORYLINE.md` with Exp G+H CEMS validation curves and warm-JIT CONUS wall-time parity (`+1.1%`)
  - [x] Synchronize `PROVENANCE.md`, `docs/THERMAL_POND.md`, `docs/thermal_pond.rst`, `README.md`, `config_defaults.yaml`, and `THERMAL_INTEGRATION_PLAN.md` and re-verify full `NUMBA_BOUNDSCHECK=1 pytest`, `ruff`, and `black --check`

---

## Invariants & Verification Matrix

| Gate | Target | Status |
|---|---|---|
| Baseline `pytest` (untouched `main`) | `120 passed` | **PASS** (`120 passed`) |
| `thermal_pond.enabled: false` bit-parity vs. `regulated_flow_reference.npz` | `rtol=1e-9, atol=0.0` | **PASS** (`M10`) |
| `Grid.CACHE_VERSION` & `test_grid_cache.py` compatibility | Unchanged (`v1`) | **PASS** (`M10`) |
| Numba thermodynamics parity vs. `thermal.thermodynamics` | `atol < 1e-5` | **PASS** (`M10`, 6-decimal parity) |
| Two-way water mass conservation (`ΔV == ∑ E_forced * dt`) | Exact (`rtol < 1e-6`) | **PASS** (`M10`, `rtol=1e-12`) |
| `ThermalPondOperator` v2 CEMS diurnal 40-dim & 24h BMI push test | 100% pass | **PASS** (`M11`, `28,064` params, `78` CONUS ponds, `epacamd-cems-hourly-hybrid_tau`) |
| Opt-in `river_heat` DAG mixing, GRanD buffering, Illinois cascade & cross-mode restart | 100% pass | **PASS** (`M10`–`M11`) |
| `NUMBA_BOUNDSCHECK=1 pytest` (full suite) | 100% pass | **PASS** (`143 passed`) |
| Native `./test.sh` (`unittest`) | 100% pass | **PASS** (`143 tests OK`) |
| `ruff` & `black --line-length=100` clean | 0 issues | **PASS** (`M11`, 0 issues) |
| Visual QA (`docs/figures/storyline_01..04_*.png`) | 4 crisp figures | **PASS** (`M11`, warm-JIT `+1.1%` overhead) |
