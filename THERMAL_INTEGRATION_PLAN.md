# `mosartwmpy` × `thermal` Integration Plan & Progress Monitor

> **Branch:** `feat/thermal-integration` (branched from `main` / `v1.0.0` at `92187c6`)  
> **Source Thermal Stack:** `~/repos/github/thermal` (`feat/thermal-redesign-feasibility`, 99 CONUS plants / 94 cooling-pond complexes / 104.6 GW, `GeoThermalOperator` 27.7k params, `RiverThermalGNO` 83 km Illinois cascade)  
> **Objective:** Couple the U.S. thermoelectric cooling-pond, Rankine condenser, and river-network thermal models into `mosartwmpy` with configurable two-way hydrology–thermal feedback, zero baseline regression (`heat.enabled: false`), layered packaging (NumPy/Numba core + optional `[thermal]` neural-operator backend), paired with-vs-without automated tests, and a reproducible 4-act storyline visualization suite.

---

## Executive Milestone Checklist

- [x] **M0 — Branch, Environment, Packaging & Living Plan Tracker**
  - [x] Create `feat/thermal-integration` off `main` (`v1.0.0`)
  - [x] Build Python `3.11.7` `.venv` with `mosartwmpy`, `thermal`, `torch`, `pytest`, `ruff`, `black`
  - [x] Verify baseline test suite passes (`120 passed`)
  - [x] Add optional `extras_require["thermal"]` in `setup.py` & heat constants in `mosartwmpy/config/parameters.py`
  - [x] Initialize living `THERMAL_INTEGRATION_PLAN.md`
- [x] **M1 — Numba Thermodynamics Core, Config Schema, Conditional State & Dynamic BMI**
  - [x] Implement `mosartwmpy/heat/thermodynamics.py` (Stull wet-bulb, Magnus–Tetens, Brady wind, Edinger $K_s$/$T_e$, Rankine condenser + clean `40 °C` trip, forced latent evaporation)
  - [x] Expand `heat:` configuration defaults in `mosartwmpy/config_defaults.yaml` (`enabled: false`)
  - [x] Add conditional heat arrays in `mosartwmpy/state/state.py` & dynamic BMI variables in `input_output_variables.py` / `model.py`
  - [x] Add `test_heat_disabled_parity.py` & `test_heat_thermodynamics.py` (cross-checked against `thermal.thermodynamics` to `< 1e-5`)
- [x] **M2 — Audited CONUS Fleet Registry, Many-to-One Grid Snapping & Forcing Loaders**
  - [x] Bundle audited CONUS 94-complex / 99-plant catalog with SHA-256 provenance under `mosartwmpy/heat/data/`
  - [x] Implement `mosartwmpy/heat/fleet.py` (many-to-one MOSART cell snapping, mainstem river coupling, subdomain filtering)
  - [x] Implement `mosartwmpy/heat/forcing.py` (`netcdf`, `complex_table`, `constant`, and BMI push modes + climate perturbation knobs)
  - [x] Add `test_heat_fleet_and_forcing.py`
- [x] **M3 — Transient Cooling-Pond Physics & Topological 1D River-Network Heat Router**
  - [x] Implement `mosartwmpy/heat/pond.py` (transient nonlinear Ryan–Harleman + Rankine coupling with drought flushing & scarcity response)
  - [x] Implement `mosartwmpy/heat/river.py` (Kahn DAG topological sort + Numba advection, Edinger surface cooling, GRanD reservoir thermal buffering, plant heat injection)
  - [x] Add `test_heat_pond_and_river.py`
- [x] **M4 — Two-Way Hydrologic Feedback & Full `Model` Integration**
  - [x] Implement `mosartwmpy/heat/feedback.py` (forced evaporative storage deduction from reservoir/channel + `_update_channel_geometry` sync)
  - [x] Implement `mosartwmpy/heat/model.py` (`HeatModel` orchestrator) & wire clean hooks into `mosartwmpy/model.py`
  - [x] Add `test_heat_two_way_coupling.py` (restart round-trip, NetCDF output, exact mass conservation)
- [x] **M5 — Optional `[thermal]` Neural-Operator Backend (`GeoThermalOperator` & `RiverThermalGNO`)**
  - [x] Export compact pretrained `geothermal_conus_27k.pt`, `river_gno_illinois.pt`, and `conus_pond_geometries_8x8.npz` from `thermal`
  - [x] Implement `mosartwmpy/heat/ml_operators.py` (lazy optional import, `8×8` sub-grid plume inference & Illinois GNO edge residuals)
  - [x] Add `test_heat_ml_operators.py`
- [x] **M6 — Comprehensive "With vs. Without Thermal" A/B/C/D Test Suite & Wall-Time Parity Gate**
  - [x] Add `mosartwmpy/tests/test_heat_with_without.py` (Baseline vs. One-Way vs. Two-Way vs. `GeoThermalOperator` across Illinois & CONUS)
  - [x] Verify baseline `heat.enabled: false` wall-time parity within `±5%` and log thermal overhead
- [x] **M7 — Reproducible 4-Act Storyline Visualization Suite & Narrative Report**
  - [x] Implement `mosartwmpy/heat/storyline.py` & `scripts/generate_thermal_storyline.py`
  - [x] Generate `docs/figures/storyline_01..05_*.png` and publish `docs/THERMAL_STORYLINE.md`
  - [x] Add headless smoke test `mosartwmpy/tests/test_heat_storyline.py`
- [x] **M8 — Documentation, `NUMBA_BOUNDSCHECK=1`, Lint (`ruff`/`black`) & Final Verification**
  - [x] Update `README.md` with heat module documentation & storyline links
  - [x] Run full verification: `pytest`, `NUMBA_BOUNDSCHECK=1 pytest`, `./test.sh`, `ruff`, `black --check`
  - [x] Visual QA on all 5 storyline figures & final progress log stamp

---

## Invariants & Verification Matrix

| Gate | Target | Status |
|---|---|---|
| Baseline `pytest` (untouched `main`) | `120 passed` | **PASS** (`120 passed`, 83.3s) |
| `heat.enabled: false` bit-parity vs. `regulated_flow_reference.npz` | `rtol=1e-9, atol=0.0` | **PASS** (`M1`) |
| `Grid.CACHE_VERSION` & `test_grid_cache.py` compatibility | Unchanged (`v1`) | **PASS** (`M1`) |
| Numba thermodynamics parity vs. `thermal.thermodynamics` | `atol < 1e-5` | **PASS** (`M1`, 6-decimal parity) |
| Two-way water mass conservation (`ΔV == ∑ E_forced * dt`) | Exact (`rtol < 1e-6`) | **PASS** (`M4`, `rtol=1e-12`) |
| `NUMBA_BOUNDSCHECK=1 pytest` | 100% pass | **PASS** (`139 passed`, 119.2s) |
| Full `pytest` & native `./test.sh` (`unittest`) | 100% pass | **PASS** (`139 passed`, 123.4s / 114.1s) |
| `ruff` & `black --line-length=100` clean | 0 issues | **PASS** (`21` files, 0 issues) |
| Visual QA (`docs/figures/storyline_01..05_*.png`) | 5 crisp figures | **PASS** (`M7`/`M8`) |

---

## Live Progress & Commit Log

- **2026-12-03 (`M0`, `53cc435`):** Created `feat/thermal-integration` off `main` (`92187c6`), built Python `3.11.7` `.venv` (`mosartwmpy==1.0.0`, `thermal==0.1.0`, `torch==2.15.0`, `numba==0.68.1`), verified baseline `pytest` passes (`120 passed`), added optional `[thermal]` extra in `setup.py` and physical heat constants in `mosartwmpy/config/parameters.py`.
- **2026-12-03 (`M1`, `66ef59a`):** Implemented `mosartwmpy/heat/thermodynamics.py` (Numba Edinger, Rankine, Ryan–Harleman, forced evaporation), expanded `heat:` defaults in `config_defaults.yaml`, added conditional heat `State` allocation and dynamic BMI I/O hooks in `model.py`/`input_output_variables.py`. Verified `23/23` tests pass under `NUMBA_BOUNDSCHECK=1` with 6-decimal parity against `thermal.thermodynamics` and exact `v1.0.0` baseline parity.
- **2026-12-03 (`M2`, `9f904f7`):** Bundled audited CONUS cooling-pond catalog (`94` complexes / `99` plants) & 2018–2025 JJA p95 heatwave meteorology with SHA-256 provenance under `mosartwmpy/heat/data/`, implemented `fleet.py` (many-to-one cell aggregation & mainstem snapping) and `forcing.py` (`constant`, `complex_table`, `netcdf`, BMI push + climate perturbations). Verified `test_heat_fleet_and_forcing.py` (`2/2` passed).
- **2026-12-03 (`M3`, `e90a333`):** Implemented `mosartwmpy/heat/pond.py` (transient nonlinear Ryan–Harleman + Rankine cooling-pond kernel) and `mosartwmpy/heat/river.py` (Kahn topological DAG + Numba advection/Edinger cooling/GRanD reservoir buffering). Verified `test_heat_pond_and_river.py` (`3/3` passed under `NUMBA_BOUNDSCHECK=1`).
- **2026-12-03 (`M4`, `93c375b`):** Implemented `mosartwmpy/heat/feedback.py` (exact two-way reservoir/channel forced evaporation deduction + `_update_channel_geometry` sync) and `mosartwmpy/heat/model.py` (`HeatModel` wired into `Model.initialize/update/finalize`). Verified `test_heat_two_way_coupling.py` and `test_heat_disabled_parity.py` (`4/4` passed under `NUMBA_BOUNDSCHECK=1`, including NetCDF thermal outputs, per-complex CSV export, and restart continuity).
- **2026-12-03 (`M5`, `fb625d0`):** Exported compact (~406 KB total) SHA-256-verified neural-operator checkpoints from `thermal`: `geothermal_conus_27k.pt` (`27,704` params, `1.79 °C` @ 64×64 → `1.81 °C` @ 8×8 holdout), `conus_pond_geometries_8x8.npz`, `river_gno_illinois.pt` (`0.56 / 0.56 / 0.70 °C` RMSE, $R^2=0.995\text{–}0.997$), and `illinois_usgs_validation_2024.csv`. Implemented lazy-imported `mosartwmpy/heat/ml_operators.py` and verified `test_heat_ml_operators.py` (`1/1` passed in 11.95s).
- **2026-12-03 (`M6`, `3884915`):** Added `mosartwmpy/tests/test_heat_with_without.py` (paired A/B/C/D integration suite across CONUS and Illinois cascade) and refined `pond.py` OC lake-circulation vs. net river-makeup scarcity physics. Verified `8/8` tests pass under `NUMBA_BOUNDSCHECK=1`. Full 80,053-cell CONUS wall-time benchmark: `without_thermal = 313.9 ms/step`, `with_thermal_numba_2way = 306.2 ms/step` (~0% overhead), `with_thermal_geothermal_gno = 323.4 ms/step` (`+3.0%` overhead for 77 CONUS `8×8` `GeoThermalOperator` ponds + 16 Illinois `RiverThermalGNO` cells).
- **2026-12-03 (`M7`, `121b5f5`):** Implemented `mosartwmpy/heat/storyline.py`, CLI runner `scripts/generate_thermal_storyline.py`, and headless smoke test `mosartwmpy/tests/test_heat_storyline.py` (passed in `27.96s` under `NUMBA_BOUNDSCHECK=1`). Generated and visually verified all 5 240-DPI storyline figures (`docs/figures/storyline_01..05_*.png`), `docs/figures/storyline_metrics.json`, and narrative report `docs/THERMAL_STORYLINE.md` (Severe `+4 °C, −25% Q`: `10.86 GW` / `11.1%` lost, `5` trips, `27.0 m³/s` forced evaporation, `−0.9%` ML wall-time delta vs. baseline).
- **2026-12-03 (`M8`):** Documented `mosartwmpy.heat` in `README.md` and finalized all verification gates: `ruff` & `black --check --line-length=100` clean (`21` files, 0 issues), `pytest -q` (`139 passed` in `123.4s`), `NUMBA_BOUNDSCHECK=1 pytest -q` (`139 passed` in `119.2s`), and native `./test.sh` (`139 tests OK` in `114.1s`). All 9 milestones (`M0`–`M8`) complete on `feat/thermal-integration`.
