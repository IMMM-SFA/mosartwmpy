# `mosartwmpy.thermal_pond` — Cooling-Pond Thermal, `ThermalPondOperator` v2 & Optional River-Heat Guide

> **Package:** `mosartwmpy.thermal_pond`  
> **Default Mode (`thermal_pond.enabled: true`, `river_heat.enabled: false`):** Sub-grid cooling-pond thermodynamics, `ThermalPondOperator` v2 (Landsat 8/9 + ECOSTRESS + EPA CAMD hourly CEMS diurnal 2D neural operator), Rankine condenser backpressure & `40 °C` safety-trip dispatch, and two-way forced evaporative water feedback into MOSART-WM.  
> **Opt-In River Heat Mode (`thermal_pond.river_heat.enabled: true`):** Adds pure-Numba topological 1D river-network & GRanD reservoir heat transport (`river.py`) with two-way river–pond thermal interaction (upstream advection, GRanD reservoir thermal buffering, and downstream power-plant plume cascading — no `RiverThermalGNO` required).

---

## Table of Contents

1. [Overview & Operating Modes Matrix](#1-overview--operating-modes-matrix)
2. [How the Models Work Under Each Setting](#2-how-the-models-work-under-each-setting)
3. [Installation & Layered Dependencies](#3-installation--layered-dependencies)
4. [System Architecture & Timestep Execution](#4-system-architecture--timestep-execution)
5. [`ThermalPondOperator` v2 (Landsat 8/9 + ECOSTRESS Diurnal Model)](#5-thermalpondoperator-v2-landsat-89--ecostress-diurnal-model)
6. [Cooling-Pond Physics, Optional River Heat & Two-Way Feedback](#6-cooling-pond-physics-optional-river-heat--two-way-feedback)
7. [Configuration Reference (`thermal_pond:` YAML Schema)](#7-configuration-reference-thermal_pond-yaml-schema)
8. [BMI Variables, State Arrays & Output Schemas](#8-bmi-variables-state-arrays--output-schemas)
9. [Code Tutorials (6 End-to-End Recipes)](#9-code-tutorials-6-end-to-end-recipes)
10. [Bundled CONUS Data, Provenance & Artifact Re-Export](#10-bundled-conus-data-provenance--artifact-re-export)
11. [Validation Results, Test Suite & Troubleshooting](#11-validation-results-test-suite--troubleshooting)

---

## 1. Overview & Operating Modes Matrix

A single `1/8°` (~12 km) MOSART-WM grid cell encloses an entire thermoelectric cooling lake — where warm condenser outfalls (`p95`) and baffled cool-end intakes (`p15`) routinely differ by `5–11 °C`, and where summer heatwaves push closed recirculating ponds (`RC`) into steep Rankine condenser efficiency losses and `40 °C` Ultimate Heat Sink (UHS) safety trips.

`mosartwmpy.thermal_pond` supports **four clean configuration settings** so users can match model complexity to their scientific question without sacrificing baseline parity:

| Setting | Key YAML Flags | Active Subsystems | Ambient Pond Water Ref | BMI (In / Out) | When to Use |
|---|---|---|---|---:|---|
| **0. Disabled** *(default)* | `thermal_pond.enabled: false` | Hydrology & GRanD reservoirs only (`v1.0.0`) | N/A | `3 / 6` | Standard MOSART-WM runs requiring bit-identical `v1.0.0` hydrology |
| **1. Pond-Only** *(default when enabled)* | `thermal_pond.enabled: true`<br>`river_heat.enabled: false` | Edinger $T_e/K_s$, `ThermalPondOperator` v2 (or Numba First-Law), Rankine + `40 °C` trip, two-way evap feedback | Local Edinger $T_e$ (`equilibrium_temperature_c`) | `7 / 14` | Closed cooling lakes, sub-grid diurnal intake/hotspot plumes, grid reliability, consumptive evap feedback |
| **2. Coupled River Heat + Ponds** *(opt-in)* | `thermal_pond.enabled: true`<br>`river_heat.enabled: true` | Everything in Setting 1 **plus** 1D topological DAG river & GRanD reservoir thermal routing (`river.py`) | Routed `channel_water_temperature_c` | `7 / 17` | Multi-plant river cascades, downstream `32 °C` NPDES compliance, upstream reservoir thermal lag on `OC` intakes |
| **3. Ambient River Heat Only** | `thermal_pond.enabled: true`<br>`river_heat.enabled: true`<br>`fleet.enabled: false` | Edinger $T_e/K_s$ + 1D river & GRanD reservoir heat routing with zero plant heat injection | N/A (no fleet) | `7 / 17` | Natural river temperature baseline or paired ambient-vs-plants plume attribution |

### Core Engineering Invariants

1. **Zero Baseline Regression:** `thermal_pond.enabled: false` leaves `Model.thermal_pond = None`, allocates zero thermal `State` arrays, keeps `Grid.CACHE_VERSION == 1`, and matches `regulated_flow_reference.npz` to `rtol = 1e-9, atol = 0.0`.
2. **Zero Overhead When `river_heat` Is Off:** With `river_heat.enabled: false` (default), `RiverDAGTopology` is never built, `route_river_temperature_numba()` is never called, and `channel_water_temperature_c` / `reservoir_water_temperature_c` / `river_heat_injection_mwth` are not allocated on `State` or exposed via BMI.
3. **Pure-Numba Physics + Optional `[thermal]` ML Extra:** Both the First-Law cooling-pond solver (`pond.py`) and the optional 1D river heat router (`river.py`) run in pure NumPy/Numba with **no PyTorch dependency**. Installing `pip install -e ".[thermal]"` adds the pretrained 28,064-parameter **`ThermalPondOperator` v2** (selected automatically under `pond_model: auto`) — no separate river ML/GNO model is needed in any setting.
4. **Exact Water Mass Conservation:** Two-way forced evaporation (`two_way_coupling: true`) conserves water cell-by-cell to machine precision (`rtol = 1e-12`) across GRanD reservoir and main-channel storage.

---

## 2. How the Models Work Under Each Setting

### Setting 0 — Disabled (`thermal_pond.enabled: false`)

`Model.initialize()` skips `ThermalPondModel` completely. `State` contains only core MOSART-WM routing and water-management arrays. All outputs, restarts, and BMI variables are bit-identical to `mosartwmpy v1.0.0`.

### Setting 1 — Pond-Only Mode (`thermal_pond.enabled: true`, `river_heat.enabled: false`)

In this default enabled setting, cooling ponds couple **hydrologically** with MOSART-WM (streamflow $Q$, GRanD reservoir storage, forced evaporation, and drought scarcity) without routing water temperature along the river network:

- **Edinger Surface Exchange:** `edinger_surface_exchange_grid()` linearizes atmospheric heat exchange using `air_temperature_c` as `water_temp_ref_c` (matching `thermal.thermodynamics.EdingerSurfaceHeatExchange.compute`'s default).
- **Ambient Flushing / Makeup Water:** Once-through (`OC`) ponds and closed-pond blowdown exchange use the local natural equilibrium temperature `equilibrium_temperature_c[ri]` ($T_e$) at the snapped river cell `ri`.
- **Exported Blowdown / Throughflow Heat:** `OC` ponds still internally partition out their throughflow/blowdown heat fraction (`river_blowdown_heat_fraction`) so they do not artificially overheat by forcing 100% of rejected heat through surface evaporation — that exported heat (`q_river_mwth`) is recorded diagnostically per complex but is **not** advected downstream.
- **Pond Plumes & Dispatch:** `ThermalPondOperator` v2 (or `first_law_transient` Numba fallback) computes intake (`p15`) and outfall hotspot (`p95`) temperatures; Rankine condenser dispatch computes backpressure derating, `40 °C` safety trips, and forced evaporative water loss.
- **Two-Way Water Feedback:** When `two_way_coupling: true`, forced evaporation is deducted from GRanD reservoir and main-channel storage at `ri`, and low MOSART streamflow reduces `OC` flushing efficiency and triggers drought water-scarcity curtailment.

### Setting 2 — Coupled River Heat + Cooling Pond Mode (`thermal_pond.enabled: true`, `river_heat.enabled: true`)

Enabling `river_heat` adds a **two-way thermal loop** between the 1D river/reservoir network and the cooling-pond fleet on top of the hydrologic coupling in Setting 1:

1. **Initialization:** `build_river_dag_topology()` builds a Kahn topological ordering over all active MOSART cells once at startup. `channel_water_temperature_c` and `reservoir_water_temperature_c` warm-start at `initial_water_temp_c` (if set) or clamped $T_e$.
2. **Edinger Surface Exchange:** Uses live `channel_water_temperature_c` as `water_temp_ref_c` (falling back to `air_temperature_c` on Step 1 when NaN).
3. **River → Pond Thermal Coupling:** `step_cooling_ponds_numba()` reads routed `channel_water_temperature_c[ri]` instead of local $T_e$ as the ambient flushing/makeup water temperature:
   - **Once-Through Ponds (`OC`, 28.5 GW):** Directly feel upstream thermal advection (cooler upland inflows, multi-day thermal lag of deep upstream GRanD reservoirs, and warm plumes discharged by upstream power plants).
   - **Closed Recirculating Ponds (`RC`, 65.1 GW):** Affected only weakly because blowdown/makeup flow is small relative to surface heat dissipation ($K_{s,\text{eff}} A$).
   - **Primary Cooling Towers (`Tower_aux_pond`, 4.3 GW):** Unaffected (governed by wet-bulb temperature $T_{\text{wb}} + 7\,^\circ\text{C}$).
   - **`ThermalPondOperator` v2 Interaction:** Receives the updated transient First-Law bulk temperature `t_pond_bulk_c` (which reflects the routed river water temperature for `OC` ponds) in its physics anchor $A_{\text{phys}}$ and `fl_excess_c` feature!
4. **Pond → River Thermal Coupling:** Each complex's exported blowdown/throughflow waste heat `q_river_mwth` accumulates into `state.river_heat_injection_mwth[ri]`.
5. **Topological River & GRanD Reservoir Routing:** `route_river_temperature_numba()` sweeps upstream-to-downstream across all active cells, mixing tributaries by discharge, blending damped lateral hillslope inflow, injecting `river_heat_injection_mwth`, relaxing toward $T_e$, and buffering heat through mixed GRanD reservoir storage pools. The resulting `channel_water_temperature_c` feeds downstream complexes on the next step and is exposed via BMI (`river_water_temperature`, `reservoir_water_temperature`, `river_thermal_heat_injection`) and NetCDF output.

### Setting 3 — Ambient River Heat Only (`thermal_pond.enabled: true`, `river_heat.enabled: true`, `fleet.enabled: false`)

Runs Edinger surface exchange and `route_river_temperature_numba()` across the entire river/reservoir DAG with `river_heat_injection_mwth[:] = 0.0` and zero evaporative deduction. Comparing Setting 2 minus Setting 3 directly isolates the anthropogenic thermal plume ($\Delta T_{\text{river}}$) produced by power plants along any river corridor.

### Live Quantitative Comparison Across Modes (80,053-Cell CONUS, Severe `+4 °C, −25% Q`, 8 × 3h Steps)

| Configuration Mode | `pond_model` | `river_heat` | Wall Time (ms/step) | Mean Intake / p90 (°C) | Mean Hotspot (°C) | Fleet Lost (GW / Trips) | Forced Evap (m³/s) | Peak River Temp (°C) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Setting 1: Pond-Only (Numba)** | `first_law_transient` | `false` | `327.3` | `36.90 / 39.98` | `39.97` | `15.59 GW (8)` | `25.5` | N/A |
| **Setting 2: Coupled River + Pond (Numba)** | `first_law_transient` | `true` | `312.1` | `36.89 / 39.93` | `39.90` | `10.86 GW (5)` | `27.0` | `41.82` |
| **Setting 1: Pond-Only (`ThermalPondOp` v2 CEMS)** | `thermal_pond_operator` | `false` | `333.2` | `35.64 / 39.84` | `38.29` | `13.33 GW (7)` | `26.2` | N/A |
| **Setting 2: Coupled River + Pond (`ThermalPondOp` v2 CEMS)** | `thermal_pond_operator` | `true` | `334.3` | `35.61 / 39.78` | `38.26` | `13.31 GW (7)` | `25.6` | `41.82` |

> **Takeaway:** Fleet-wide temperatures agree within `0.01–0.06 °C` between Pond-Only and Coupled River Heat modes (and `ThermalPondOperator` v2 CEMS yields virtually identical `13.33` vs. `13.31 GW` losses and the exact same `7` trips; forced evap includes both deducted storage and water-deficit demand). Notice how in pure-Numba mode, where `p90` sits directly on the `40.00 °C` step-function trip cliff (`39.93` vs. `39.98 °C`), a `+0.05 °C` shift flips 3 borderline plants; turning `river_heat.enabled: true` is most consequential for **river-corridor compliance, upstream GRanD reservoir thermal buffering, and plant-to-plant cascading** along rivers like the Upper Illinois (where Dresden warms downstream reaches by `+0.4–3.4 °C` depending on drought dilution).

---

## 3. Installation & Layered Dependencies

### Core Installation (Pure NumPy/Numba Ponds + Optional River Heat)

```bash
pip install -e .
```

Provides `first_law_transient` cooling ponds, Rankine dispatch, two-way evaporation feedback, and the optional 1D river & GRanD reservoir heat router (`river_heat.enabled: true`) with **zero extra dependencies**.

### Full Installation with `ThermalPondOperator` v2 (`[thermal]` Extra)

```bash
# Install companion `thermal` package (if installing from local checkout)
pip install -e /path/to/thermal

# Install mosartwmpy with optional [thermal] neural-operator dependencies
pip install -e ".[thermal]"
```

Verify installation:

```bash
python -c "import mosartwmpy.thermal_pond, thermal, torch; print(thermal.ThermalPondOperator, torch.__version__)"
```

---

## 4. System Architecture & Timestep Execution

### Module Layout (`mosartwmpy/thermal_pond/`)

| Module | Responsibility | Core Deps |
|---|---|---|
| `model.py` | `ThermalPondModel` orchestrator wired into `mosartwmpy.Model` (`self.thermal_pond`) | NumPy/Numba |
| `ml_operators.py` | Lazy-imported `ThermalPondAdapter` wrapping `thermal.ThermalPondOperator` v2 (`8×8` batch + `64×64` showcase, 40-dim diurnal forcing + rolling 24h/72h/168h EMA) | Optional `[thermal]` |
| `pond.py` | Numba transient nonlinear Ryan–Harleman First-Law pond physics, Rankine dispatch, drought scarcity, blowdown/throughflow heat export, many-to-one cell aggregation | NumPy/Numba |
| `river.py` | **Opt-in** (`river_heat.enabled: true`) Kahn DAG topological sort (`RiverDAGTopology`) & Numba 1D river + GRanD reservoir heat router (`route_river_temperature_numba`) | NumPy/Numba |
| `thermodynamics.py` | Numba Edinger surface heat exchange ($K_s$, $T_e$, $T_{\text{wb}}$, $T_d$), Rankine condenser dispatch, Ryan–Harleman $K_{s,\text{eff}}$, forced evaporation (`< 1e-5` parity with `thermal.thermodynamics`) | NumPy/Numba |
| `fleet.py` | `ThermalFleet` & `load_thermal_fleet`: snaps 94 CONUS cooling-pond complexes (84 active = 97.8 GW) onto active MOSART cells (many-to-one CSR + mainstem river snapping) | NumPy/Pandas |
| `forcing.py` | `ThermalForcingLoader`: `constant`, `complex_table` (IDW `cKDTree`), `netcdf`, and BMI push (`read_from_file: false`) + climate scenario perturbations | NumPy/xarray/SciPy |
| `feedback.py` | `apply_thermal_evaporation_feedback_numba`: exact mass-conserving reservoir/channel storage deduction | NumPy/Numba |
| `storyline.py` | Reproducible With-vs-Without CONUS storyline runner and 4-figure publication generator | Matplotlib |
| `data/` | Bundled audited CONUS fleet catalogs, JJA p95 heatwave meteorology, `thermal_pond_conus_diurnal_v2_cems.pt`, and `conus_pond_geometries_8x8.npz` | Package data |

### Coupled Timestep Flow

Inside every `Model.update()` call when `thermal_pond.enabled: true`:

```mermaid
flowchart TD
    A["1. Runoff Loading + Optional runoff_multiplier"] --> B["2. MOSART-WM Hydrologic Routing & GRanD Reservoirs<br/>(update.py)"]
    B --> C["3. ThermalForcingLoader.load()<br/>(constant / complex_table / netcdf / BMI push + ΔT_air, wind_mult)"]
    C --> D["4. edinger_surface_exchange_grid()<br/>(ref = T_river if river_heat else T_air → T_wb, T_d, K_s, T_eq)"]
    D --> E{"ThermalPondOperator<br/>Active?"}
    E -- "Yes (auto / thermal_pond_operator)" --> F["5a. ThermalPondAdapter.predict_intake_and_plumes()<br/>Update 24h/72h/168h EMA → 40-dim diurnal forcing → 8×8 batched inference → p15 & p95"]
    E -- "No (first_law_transient)" --> G["5b. Numba First-Law Bulk − 1.27 °C Intake Offset"]
    F --> H["6. step_cooling_ponds_numba()<br/>Ambient water = T_river (if river_heat) else T_eq<br/>Rankine + 40 °C Trip + Exp-Euler Bulk + Forced Evap + q_river_mwth"]
    G --> H
    H --> R{"river_heat.enabled?"}
    R -- "true (Setting 2 / 3)" --> R1["7. route_river_temperature_numba()<br/>Kahn DAG advection + lateral mixing + plant q_river_mwth + Edinger cooling + GRanD reservoir buffering<br/>(feeds T_river into next step)"]
    R -- "false (Setting 1)" --> I{"two_way_coupling?"}
    R1 --> I
    I -- "true" --> J["8a. apply_thermal_evaporation_feedback_numba()<br/>Deduct from GRanD Reservoir → Channel Storage + _update_channel_geometry()"]
    I -- "false" --> K["8b. Record Diagnostic Evaporation (Hydrology Bit-Identical)"]
    J --> L["9. Record Per-Complex Snapshot, BMI State & Daily NetCDF Output"]
    K --> L
```

---

## 5. `ThermalPondOperator` v2 (Landsat 8/9 + ECOSTRESS Diurnal Model)

### Model Specification

`mosartwmpy.thermal_pond` bundles the SHA-256-verified v2 diurnal checkpoint from [`IMMM-SFA/thermal`](https://github.com/IMMM-SFA/thermal):

- **Artifact:** `mosartwmpy/thermal_pond/data/thermal_pond_conus_diurnal_v2_cems.pt` (`215,373` bytes, `28,064` parameters; exact 40-dim `mosartwmpy` diurnal forcing trained on Landsat 8/9 + ECOSTRESS C2 + NRC daily + EPA CAMD hourly CEMS `hybrid_tau`)
- **Architecture:** `thermal.operators_2d.ThermalPondOperator(in_channels=7, forcing_dim=40, modes=8, width=20, n_layers=3)`
  - 3 `ThermalPondBlock` layers combining **water-masked local 3×3 depthwise-separable convolutions**, **water-masked spectral Fourier mixing** (`modes=8`), and **40-dim FiLM** conditioning.
  - Predicts a **residual correction** on top of the physics anchor:
    $$\hat{T}(x, y, t) = A_{\text{phys}}(x, y, t) + \mathcal{G}_\theta\!\big(S(x, y),\, \mathbf{f}(t)\big)$$
    where $A_{\text{phys}}(x, y, t) = T_{\text{bulk,FL}}(t) + \Delta T_{\text{PDE}}(x, y) + 0.5\, b_{\text{cal}}$ at `8×8` MOSART sub-grid scale (or `64×64` showcase scale).
- **Zero-Shot Resolution Invariance:** Trained with multi-resolution water-masked downsampling (`64×64`, `32×32`, `16×16`), preserving flat accuracy all the way down to **`8×8` MOSART sub-grid scale** (running all `78` matched active CONUS cooling lakes in a single batched CPU forward pass in ~10–15 ms/step).

### 7 Static Spatial Input Channels (`spatial8` / `spatial64`)

Precomputed strictly on `<= 2023` training scenes in `conus_pond_geometries_8x8.npz` (`93` CONUS complexes + `4` high-res `64×64` showcases):

| Channel | Name | Source / Physical Meaning |
|---:|---|---|
| `0` | `water_mask` | Consensus optical Landsat open-water mask (`0` land, `1` water) |
| `1` | `bfs_shore_distance` | Normalized BFS geodesic distance from shoreline (shallow shore vs. deep pelagic interior) |
| `2` | `powerhouse_proximity` | Gaussian proximity to EIA-860 powerhouse coordinates |
| `3` | `log2_dx_ratio` | $\log_2(\Delta x / 60\,\text{m})$ explicit physical pixel-scale encoding |
| `4` | `tpl_norm` | Standardized train-only (`<= 2023`) spatial plume anomaly template |
| `5` | `pde_anom_norm` | Standardized 2D advection–diffusion PDE plume anomaly prior |
| `6` | `flow_potential_phi` | Solved Darcy/Laplace circulation flow potential $\phi$ from outfall to intake |

### Complete 40-Feature Diurnal Forcing Vector

Constructed live at every timestep by `ThermalPondAdapter._build_forcing_vector()` in exact parity with `thermal.conus_dataset._extract_forcing_matrix(..., include_diurnal=True)`:

| Indices | Features | Source Inside `mosartwmpy.thermal_pond` |
|---|---|---|
| `0..5` | `AirTemp_inst_C`, `WetBulb_inst_C`, `T_eq_inst_C`, `K_s_inst`, `Shortwave_inst_Wm2`, `Wind_inst_ms` | Instantaneous MOSART cell forcing & Edinger diagnostics |
| `6..11` | `AirTemp_24h_C`, `WetBulb_24h_C`, `T_eq_24h_C`, `K_s_24h`, `Shortwave_24h_Wm2`, `Wind_24h_ms` | Per-complex 24-hour exponential moving average (EMA) updated each step |
| `12..16` | `AirTemp_72h_C`, `WetBulb_72h_C`, `T_eq_72h_C`, `K_s_72h`, `Shortwave_72h_Wm2` | Per-complex 72-hour EMA capturing multi-day synoptic heatwave buildup |
| `17..18` | `AirTemp_168h_C`, `T_eq_168h_C` | Per-complex 168-hour (7-day) synoptic thermal inertia EMA |
| `19..20` | `doy_sin`, `doy_cos` | Day-of-year seasonal phase from `current_time` |
| `21..23` | `log1p_q_reject`, `log1p_actual_flux`, `log1p_eff_flux` | Live rejected waste heat ($Q_{\text{rej}}$) & areal pond heat flux ($\text{W/m}^2$) |
| `24..30` | `log1p_pond_area`, `pond_depth_m`, `is_once_through`, `has_helper_tower`, `river_flush_frac`, `log1p_cap_mw`, `is_nuclear` | Audited EIA-860/923 & Landsat-reconciled static complex metadata |
| `31..33` | `fl_excess_c`, `fl_k_s_eff`, `log2_dx_ratio` | Live First-Law excess temperature ($T_{\text{bulk}} - T_{\text{eq},72\text{h}}$), nonlinear $K_{s,\text{eff}}$, and spatial scale |
| `34..35` | `solar_hour_sin`, `solar_hour_cos` | Local solar hour $\text{LST} = (\text{UTC} + \text{lon}/15) \bmod 24$ encoded on the unit circle |
| `36` | `is_daytime` | `1.0` if `Shortwave_inst_Wm2 > 10.0` else `0.0` |
| `37` | `skin_warm_proxy` | $\ln(1 + \max(R_{\text{sw}}, 0) / \max(w, 0.5))$ diurnal surface skin-warming stratification proxy |
| `38` | `diurnal_air_anom_c` | `AirTemp_inst_C - AirTemp_24h_C` diurnal air-temperature swing |
| `39` | `is_ecostress` | Sensor calibration indicator controlled by `thermal_pond.ml_operators.sensor_calibration`: **`0.0` (`landsat`, default)** for unbiased bulk/intake temperatures with full diurnal phase, or `1.0` (`ecostress`) for ECOSTRESS 70 m skin-retrieval calibration |

> **Why `sensor_calibration: landsat` (`0.0`) is the default:** In `thermal`'s Exp G validation against in-situ EIA-923 intake thermometers, Landsat thermal retrievals exhibit near-zero bulk bias whereas 70 m ECOSTRESS scenes exhibit a `-1.3 to -2.8 °C` nighttime cold skin bias on narrow cooling ponds due to shoreline land adjacency. Setting `is_ecostress = 0.0` preserves unbiased intake temperatures for Rankine condenser dispatch while still driving the shared network with all five physical diurnal features (`34..38`) learned from the fused Landsat + ECOSTRESS archive.

### Held-Out 2024–2025 Validation Summary (Exp G + Exp H CEMS, `thermal` PR #1)

Trained strictly on `2018–2023` (`2,882` scenes = `1,927` Landsat + `955` ECOSTRESS, forced by NRC daily nuclear + EPA CAMD hourly CEMS `hybrid_tau` fossil heat rejection across `90.7%` of fossil overpasses) and evaluated chronologically on held-out `2024–2025` (`1,090` scenes = `676` Landsat + `414` ECOSTRESS across 91 CONUS lakes):

| Evaluation Split | `ThermalPondOperator` v2 CEMS (`64×64`) | `ThermalPondOperator` v2 CEMS (`8×8` MOSART) | `UNet2d` CEMS (`8×8`) | `FNO2d` CEMS (`8×8`) |
|---|---:|---:|---:|---:|
| **Landsat Daytime (676 scenes)** | **1.74 °C** RMSE (`1.15 °C` p15 MAE) | **1.79 °C** RMSE (`1.26 °C` p15 MAE) | — | — |
| **ECOSTRESS 24h Diurnal (414 scenes)** | **3.19 °C** RMSE (`2.23 °C` p15 MAE) | **3.26 °C** RMSE (`2.48 °C` p15 MAE) | — | — |
| **Combined Multi-Sensor (1,090 scenes)** | **2.41 °C** RMSE (`1.56 °C` p15 MAE) | **2.46 °C** RMSE (`1.72 °C` p15 MAE) | 3.05 °C | 3.49 °C |
| **Fossil Breakdown (`8×8`): Coal / NGCC** | — | **`2.58 °C` (`−0.07`) / `2.17 °C` (`−0.15`)** | — | — |
| **3-Seed Mixed Pond+Tower (`8×8`, `n=105`)** | — | **`2.80 °C` (`−0.20 °C` vs. EIA, `>3.5σ`)** | — | — |
| **In-Situ EIA-923 Intake Thermometers** | `3.57 °C` MAE (`r = 0.814`, bias `-0.41 °C`) | **`3.36 °C` MAE (`r = 0.819`, bias `-0.27 °C`)** | — | — |
| **5-Fold Zero-Shot Unseen Lakes (4-ch, 40f)** | **3.28 °C** Combined / **2.97 °C** Fossil LS (`1.83 °C` p15) | — | — | — |

Across the four ECOSTRESS local-solar-time windows at MOSART `8×8` scale, `ThermalPondOperator` v2 CEMS cuts error by **18–51%** vs. the Landsat-only v1 model: Night (`00–06`): `3.44 °C`, Morning (`06–12`): `3.19 °C`, Afternoon (`12–18`): `3.58 °C`, Evening (`18–24`): `2.53 °C`. Keeping the exact **40-dim** forcing interface outperforms a 43-dim CEMS ramp-feature ablation (`2.34 → 2.67 °C` on outages), preserving 100% schema parity with `mosartwmpy`.

---

## 6. Cooling-Pond Physics, Optional River Heat & Two-Way Feedback

### Surface Heat Exchange (Edinger, Duttweiler & Geyer 1968)

Every timestep, `edinger_surface_exchange_grid()` computes per-cell Stull (2011) wet-bulb temperature $T_{\text{wb}}$, Magnus–Tetens dew point $T_d$, Brady–Graves–Geyer (1969) wind function $f(w) = 9.2 + 0.46 w^2$, linearized exchange coefficient $K_s$ [$\text{W}/(\text{m}^2\cdot\text{K})$], and equilibrium surface temperature $T_e$ [°C]. All formulas are verified to `< 1e-5` parity against `thermal.thermodynamics.EdingerSurfaceHeatExchange`.

### Transient Nonlinear Ryan–Harleman Cooling-Pond Balance (`pond.py`)

Each complex $k$ advances its bulk pond temperature $T_{\text{bulk},k}$ with an unconditionally stable exact exponential Euler update:

$$T_{\text{bulk},k}^{n+1} = T_{\infty,k} + \big(T_{\text{bulk},k}^{n} - T_{\infty,k}\big)\, \exp\!\left(-\frac{\Delta t}{\tau_k}\right), \qquad \tau_k = \frac{\rho c_p D_k A_k}{K_{s,\text{eff},k} A_k + C_{\text{flush},k}}$$

- **Buoyancy-Enhanced Transfer ($K_{s,\text{eff}}$):** Ryan–Harleman (1974) free-convection enhancement scales with $(T_{\text{bulk}} - T_{\text{air}})^{1/3}$ and adds a `+20%` factor for helper cooling towers.
- **Cooling Modes:**
  - `RC_recirculating` (closed recirculating lakes, 65.1 GW): retain almost all condenser waste heat for surface dissipation; experience much higher heatwave thermal loading.
  - `OC_once_through` (river-flushed cooling ponds, 28.5 GW): blend surface cooling with plug-flow throughflow flushing modulated by live MOSART-WM streamflow $Q_{\text{riv}}$ at ambient water temperature $T_{\text{amb}}$ ($T_e$ in Setting 1; routed `channel_water_temperature_c` in Setting 2).
  - `Tower_aux_pond` (primary cooling towers with auxiliary ponds, 4.3 GW): track wet-bulb approach $T_{\text{wb}} + 7\,^\circ\text{C}$.

### Rankine Steam-Condenser Dispatch & `40 °C` Safety Trip

Given condenser intake temperature $T_{\text{in}}$ (from `ThermalPondOperator` `p15` or First-Law `T_bulk - 1.27 °C`), `rankine_condenser_dispatch_scalar()` computes saturation condenser backpressure $P_{\text{cond}}$ [inHgA] via Magnus–Tetens ($T_{\text{cond}} = T_{\text{in}} + 10 + 3\,^\circ\text{C}$) and quadratic efficiency penalty above the `20 °C` design point:

$$\text{penalty} = \mathrm{clip}\!\big(0.014\,\Delta P + 0.004\,\Delta P^2,\; 0,\; 0.50\big)$$

- **Combined-Cycle (`NGCC`):** Only the steam bottoming cycle (`steam_fraction = 0.35`) suffers backpressure derating during normal operation.
- **Ultimate Heat Sink Safety Trip:** When $T_{\text{in}} \ge T_{\text{trip}}$ (default `40.0 °C`), the unit trips cleanly to `delivered_mw = 0.0`, `derate_mw = rated_mw`, `rejected_heat_mwth = 0.0`, and `q_river_mwth = 0.0`.
- **Drought Water-Scarcity Curtailment:** When `two_way_coupling` and `water_scarcity_curtailment` are enabled on inland reaches without active GRanD reservoir headroom, low MOSART streamflow curtails cooling availability cleanly.

### Optional 1D River & GRanD Reservoir Heat Transport (`river.py`, Setting 2 / 3)

When `thermal_pond.river_heat.enabled: true`, `route_river_temperature_numba()` traverses all active cells in cycle-free Kahn DAG order (headwaters → outlets) each timestep:

1. **Tributary Confluence & Lateral Inflow Mixing:** Computes exact discharge-weighted upstream inflow temperature $T_{\text{up}}$ and blends damped lateral hillslope/subsurface runoff ($0.65\, T_e + 0.35\, T_{\text{ground}}$).
2. **Power-Plant Heat Injection:** Converts `river_heat_injection_mwth[i]` (exported blowdown/throughflow heat from attached complexes) into an equivalent reach warming $\Delta T_{\text{plant}} = \mathrm{clip}\big(Q_{\text{plant}} / (\rho c_p \max(Q_{\text{eff}}, 5.0)),\; 0,\; 15\,^\circ\text{C}\big)$.
3. **Exact Exponential-Euler Channel Integration:** Solves $\frac{dT}{dt} = k_{\text{adv}}(T_{\text{in}} + \Delta T_{\text{plant}} - T) - k_{\text{cool}}(T - T_e)$ with $k_{\text{adv}} = Q_{\text{eff}}/V_{\text{chan}}$ and $k_{\text{cool}} = K_s / (\rho c_p h_{\text{eff}})$ — unconditionally stable and timestep-invariant across 1h, 3h, 6h, and 24h timesteps.
4. **GRanD Reservoir Thermal Buffering:** On cells containing an active GRanD reservoir (`reservoir_storage > 10^4 m^3`), passes the channel temperature through a mixed reservoir storage pool ($h_{\text{res}} = V_{\text{res}}/A_{\text{res}} \in [1.5, 60]\,\text{m}$), damping rapid single-day heatwave spikes and setting `channel_water_temperature_c[i] = reservoir_water_temperature_c[i]`.

### Two-Way Forced Evaporation Feedback (`feedback.py`)

Forced consumptive evaporation [$\text{m}^3/\text{s}$] is computed from rejected atmospheric waste heat via latent heat partitioning ($f_{\text{evap}} \in [0.45, 0.85]$ for ponds, `0.80` for cooling towers). When `two_way_coupling: true`, `apply_thermal_evaporation_feedback_numba()` deducts the requested volume each step from active GRanD `reservoir_storage` (above dead storage) and then `channel_storage` (capped at `max_evap_storage_fraction`), re-syncing hydraulic geometry via `_update_channel_geometry()` and recording any shortfall in `thermal_water_deficit_m3s`:

$$\frac{\Delta V_{\text{res}} + \Delta V_{\text{chan}}}{\Delta t} + Q_{\text{deficit}} = Q_{\text{evap,req}} \qquad (\text{verified to } \text{rtol} = 10^{-12})$$

---

## 7. Configuration Reference (`thermal_pond:` YAML Schema)

All defaults live under `thermal_pond:` in [`mosartwmpy/config_defaults.yaml`](../mosartwmpy/config_defaults.yaml):

| Key | Type | Default | Description |
|---|---|---:|---|
| `thermal_pond.enabled` | `bool` | `false` | Master toggle. `false` preserves bit-identical `v1.0.0` baseline (Setting 0). |
| `thermal_pond.two_way_coupling` | `bool` | `true` | Deduct forced evaporation from reservoir/channel storage and apply drought low-flow curtailment. `false` runs one-way diagnostic mode (hydrology remains bit-identical). |
| `thermal_pond.pond_model` | `str` | `auto` | `'auto'` (uses `ThermalPondOperator` v2 if `[thermal]` is installed, else `'first_law_transient'`), `'thermal_pond_operator'` (strictly requires `[thermal]`), or `'first_law_transient'` (pure Numba core). |
| `thermal_pond.initial_pond_temp_c` | `float \| null` | `null` | Optional uniform cold-start pond bulk temperature [°C]. `null` warm-starts each complex at First-Law equilibrium. |
| `thermal_pond.pond_intake_offset_c` | `float` | `1.27` | Cool-end intake offset below bulk pond median [°C] used by `first_law_transient` fallback. |
| `thermal_pond.max_evap_storage_fraction` | `float` | `0.25` | Max fraction of local reservoir headroom or channel storage extractable per timestep. |
| `thermal_pond.water_scarcity_curtailment` | `bool` | `true` | Enable low-streamflow cooling curtailment when `two_way_coupling: true`. |
| `thermal_pond.river_heat.enabled` | `bool` | `false` | **Opt-in 1D river & GRanD reservoir heat transport.** `false` = Setting 1 (pond-only); `true` = Setting 2 (coupled river + ponds) or Setting 3 (ambient river only if `fleet.enabled: false`). |
| `thermal_pond.river_heat.initial_water_temp_c` | `float \| null` | `null` | Optional uniform cold-start river/reservoir temperature [°C] when `river_heat.enabled: true` (`null` initializes at $T_e$). |
| `thermal_pond.river_heat.min_temp_c` | `float` | `0.0` | Lower physical clamp [°C] for routed river/reservoir water temperature. |
| `thermal_pond.river_heat.max_temp_c` | `float` | `45.0` | Upper physical clamp [°C] for routed river/reservoir water temperature. |
| `thermal_pond.meteorology.read_from_file` | `bool` | `true` | If `false`, meteorology is pushed externally via BMI `model.set_value(...)`. |
| `thermal_pond.meteorology.format` | `str` | `constant` | `'constant'`, `'complex_table'` (bundled JJA p95 CSV, time-varying CSV/Parquet, or ERA5 parquet dir), or `'netcdf'` (2D gridded `{Y}/{M}/{D}` NetCDF). |
| `thermal_pond.meteorology.path` | `str \| null` | `null` | Path for `'complex_table'` or `'netcdf'` (`null` with `'complex_table'` loads bundled CONUS JJA p95 heatwave climatology). |
| `thermal_pond.meteorology.constant_values.*` | `float` | `28.0 / 65.0 / 3.0 / 240.0` | Uniform `air_temperature_c`, `relative_humidity_pct`, `wind_speed_ms`, `shortwave_radiation_wm2` for `'constant'` mode. |
| `thermal_pond.meteorology.delta_air_temp_c` | `float` | `0.0` | Additive air-temperature scenario perturbation [°C]. |
| `thermal_pond.meteorology.wind_multiplier` | `float` | `1.0` | Multiplicative wind-speed scenario factor (clamped `>= 0.5 m/s`). |
| `thermal_pond.meteorology.runoff_multiplier` | `float` | `1.0` | Multiplicative drought/flood perturbation applied to hillslope runoff before routing. |
| `thermal_pond.fleet.enabled` | `bool` | `true` | Load cooling-pond fleet (set `false` with `river_heat.enabled: true` for Setting 3 ambient river heat only). |
| `thermal_pond.fleet.complexes_path` / `plants_path` / `operations_path` | `str \| null` | `null` | Custom fleet catalogs or monthly EIA capacity-factor table (`null` uses bundled audited CONUS archive). |
| `thermal_pond.fleet.include_retired` | `bool` | `false` | Include 11 retired CONUS complexes (94 total / 104.6 GW vs. 84 active / 97.8 GW). |
| `thermal_pond.fleet.snap_to_mainstem` / `snap_radius_km` / `max_snap_km` / `min_mainstem_upstream_cells` | mixed | `true / 20.0 / 25.0 / 5` | Mainstem river-cell snapping parameters for off-stem cooling lakes. |
| `thermal_pond.fleet.trip_temp_c` / `fixed_thermal_input` | mixed | `40.0 / true` | Safety trip intake threshold [°C] and baseload vs. load-following thermal input mode. |
| `thermal_pond.ml_operators.checkpoint_path` / `pond_geometries_path` | `str \| null` | `null` | Custom `.pt` checkpoint / `.npz` geometry pack (`null` loads bundled v2 diurnal assets). |
| `thermal_pond.ml_operators.sensor_calibration` | `str` | `landsat` | `'landsat'` (`0.0`, unbiased bulk/intake default) or `'ecostress'` (`1.0`, ECOSTRESS 70 m skin). |
| `thermal_pond.ml_operators.device` | `str` | `cpu` | PyTorch inference device (`'cpu'`, `'mps'`, or `'cuda'`). |
| `thermal_pond.output.write_complex_timeseries` / `complex_output_format` | mixed | `true / csv` | Export per-complex time series (`csv` or `parquet`) on `Model.finalize()`. |

---

## 8. BMI Variables, State Arrays & Output Schemas

### Dynamic BMI Inputs (`IO.thermal_pond_inputs`, active whenever `thermal_pond.enabled: true`)

| BMI Standard Name | `State` Attribute | Units | Description |
|---|---|---:|---|
| `air_temperature` | `air_temperature_c` | `degC` | Near-surface 2 m air temperature |
| `relative_humidity` | `relative_humidity_pct` | `%` | Relative humidity (`1–100`) |
| `wind_speed` | `wind_speed_ms` | `m s-1` | 10 m wind speed |
| `shortwave_radiation` | `shortwave_radiation_wm2` | `W m-2` | Downwelling shortwave solar irradiance |

### Dynamic Cooling-Pond BMI Outputs (`IO.thermal_pond_outputs`, active whenever `thermal_pond.enabled: true`)

| BMI Standard Name | `State` Attribute | Units | Description |
|---|---|---:|---|
| `surface_equilibrium_temperature` | `equilibrium_temperature_c` | `degC` | Edinger natural equilibrium water temperature $T_e$ |
| `cooling_pond_bulk_temperature` | `pond_bulk_temperature_c` | `degC` | Capacity-weighted cell bulk pond temperature (`NaN` where no pond) |
| `cooling_pond_intake_temperature` | `pond_intake_temperature_c` | `degC` | Capacity-weighted condenser intake temperature (`p15` in ML mode) |
| `cooling_pond_hotspot_temperature` | `pond_hotspot_temperature_c` | `degC` | Capacity-weighted outfall hotspot temperature (`p95` in ML mode) |
| `thermoelectric_rejected_heat_flux` | `thermal_heat_rejected_mwth` | `MWth` | Total condenser waste heat rejected in cell |
| `thermoelectric_power_derate` | `thermal_power_derate_mw` | `MWe` | Total capacity lost (Rankine backpressure + scarcity + trips) |
| `thermoelectric_evaporative_water_loss` | `thermal_evaporative_loss_m3s` | `m3 s-1` | Forced evaporative water loss at connected makeup cell |
| `thermoelectric_tripped_capacity` | `thermal_tripped_capacity_mw` | `MWe` | Capacity offline due to `>= trip_temp_c` thermal safety trips |

### Optional River-Heat BMI Outputs (`IO.river_heat_outputs`, active ONLY when `thermal_pond.river_heat.enabled: true`)

| BMI Standard Name | `State` Attribute | Units | Description |
|---|---|---:|---|
| `river_water_temperature` | `channel_water_temperature_c` | `degC` | Routed main-channel water temperature across all active cells |
| `reservoir_water_temperature` | `reservoir_water_temperature_c` | `degC` | Routed mixed GRanD reservoir pool temperature (`NaN` where no reservoir) |
| `river_thermal_heat_injection` | `river_heat_injection_mwth` | `MWth` | Power-plant blowdown/throughflow waste heat injected into river cell |

### Per-Complex Time-Series Export (`thermal_pond_complex_timeseries.csv`)

Written automatically on `model.finalize()` (or returned via `model.thermal_pond.get_complex_dataframe()`):

`timestamp`, `date`, `local_solar_hour`, `pond_complex_id`, `rep_plant_name`, `state`, `climate_region`, `primary_fuel_group`, `cooling_mode`, `rated_mw`, `delivered_mw`, `derate_mw`, `scarcity_derate_mw`, `q_reject_mwth`, `q_river_mwth`, `evap_loss_m3s`, `tripped`, `t_air_c`, `t_eq_c`, `t_river_c` (`NaN` when `river_heat.enabled: false`, finite routed river temp when `true`), `q_river_m3s`, `t_pond_bulk_c`, `t_pond_intake_c`, `t_pond_hotspot_c`.

---

## 9. Code Tutorials (6 End-to-End Recipes)

### Tutorial 1 — Setting 1 Quickstart: Pond-Only Mode with `ThermalPondOperator` v2

Save as `config_pond_only.yaml`:

```yaml
simulation:
  name: conus_heatwave_pond_only
  start_date: 1981-01-01
  end_date: 1981-01-02
  output_path: ./output

thermal_pond:
  enabled: true
  two_way_coupling: true
  pond_model: auto       # activates ThermalPondOperator v2 when [thermal] is installed
  river_heat:
    enabled: false       # Setting 1 (default): pond-only, no river temperature routing
  meteorology:
    format: complex_table
    path: ~              # bundled CONUS JJA p95 heatwave climatology
    delta_air_temp_c: 4.0
    wind_multiplier: 0.85
    runoff_multiplier: 0.75
```

```python
from mosartwmpy import Model

model = Model()
model.initialize("config_pond_only.yaml")
for _ in range(8):  # 1 full day (8 x 3-hour timesteps)
    model.update()

summary = model.thermal_pond.get_fleet_summary()
print(f"Active pond backend : {summary['pond_model_active']}")
print(f"River heat active   : {summary['river_heat_enabled']}")
print(f"Fleet capacity lost : {summary['total_derate_gw']:.2f} GW / {summary['total_rated_gw']:.2f} GW")
print(f"Safety trips (>=40C): {summary['n_tripped']} complexes ({summary['tripped_gw']:.2f} GW)")
print(f"Mean intake / p95   : {summary['mean_intake_temp_c']:.1f} C / {summary['mean_hotspot_temp_c']:.1f} C")
print(f"Forced evaporation  : {summary['total_evap_m3s']:.1f} m3/s")
model.finalize()
```

### Tutorial 2 — Inspecting `8×8` Sub-Grid Plumes & `64×64` High-Res Showcases

```python
import numpy as np

plumes_8x8 = model.thermal_pond.last_subgrid_plumes
braidwood_8x8 = plumes_8x8["CPLX_IL_06022"]  # shape (8, 8), NaN on land
print(
    f"Braidwood 8x8: p15={np.nanpercentile(braidwood_8x8, 15):.2f} C, "
    f"p95={np.nanpercentile(braidwood_8x8, 95):.2f} C"
)

# Zero-shot 64x64 showcase prediction for bundled lakes
# (CPLX_IL_06022 Braidwood, CPLX_TX_06145 Comanche Peak, CPLX_TX_03470 W A Parish, CPLX_NC_02712 Roxboro)
showcase = model.thermal_pond.pond_adapter.predict_highres_showcase(
    complex_id="CPLX_TX_06145",
    current_time=model.current_time,
    state=model.state,
    t_pond_bulk_c=model.thermal_pond.t_pond_bulk_c,
    cx_q_reject_mwth=model.thermal_pond.cx_q_reject_mwth,
    cx_k_s_eff=model.thermal_pond.cx_k_s_eff,
)
print(
    f"Comanche Peak @ LST {showcase['local_solar_hour']:.1f}h: "
    f"64x64 p15={showcase['p15_64']:.2f} C vs 8x8 p15={showcase['p15_8']:.2f} C"
)
```

### Tutorial 3 — Driving a 24-Hour Diurnal Cycle Externally via BMI Push

```python
import datetime
import importlib.resources
import tempfile
from pathlib import Path
import numpy as np
import yaml
from mosartwmpy import Model
from mosartwmpy.grid.grid import Grid

tests = importlib.resources.files("mosartwmpy").joinpath("tests")
with tempfile.TemporaryDirectory() as tmpdir:
    cfg = {
        "simulation": {
            "name": "diurnal_bmi_push",
            "start_date": datetime.date(1981, 1, 1),
            "end_date": datetime.date(1981, 1, 2),
            "output_path": tmpdir,
            "log_to_std_out": False,
            "log_to_file": False,
        },
        "runoff": {"path": str(tests.joinpath("runoff_1981_01_01.nc"))},
        "water_management": {
            "demand": {"path": str(tests.joinpath("demand_1981_01_01.nc")), "farmer_abm": {"enabled": False}},
            "reservoirs": {
                "parameters": {"path": str(tests.joinpath("reservoirs.nc"))},
                "dependencies": {"path": str(tests.joinpath("dependency_database.parquet"))},
                "streamflow": {"path": str(tests.joinpath("mean_flow.parquet"))},
                "demand": {"path": str(tests.joinpath("mean_demand.parquet"))},
            },
        },
        "thermal_pond": {
            "enabled": True,
            "two_way_coupling": True,
            "pond_model": "thermal_pond_operator",
            "meteorology": {"read_from_file": False},
            "output": {"write_complex_timeseries": False},
        },
    }
    cfg_path = Path(tmpdir) / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))

    m = Model()
    m.initialize(str(cfg_path), grid=Grid.from_files(str(tests.joinpath("grid.zip"))))
    n_grid = m.get_grid_size()
    k_bw = m.thermal_pond.fleet.complex_ids.index("CPLX_IL_06022")

    for step in range(8):  # 8 x 3h = 24 hours
        utc_hr = (step * 3) % 24
        solar_hr = (utc_hr - 6) % 24
        sw = max(0.0, 820.0 * np.sin(np.pi * (solar_hr - 6.0) / 12.0)) if 6 <= solar_hr <= 18 else 0.0
        air = 28.0 + 6.0 * np.sin(2.0 * np.pi * (solar_hr - 9.0) / 24.0)

        m.set_value("air_temperature", np.full(n_grid, air, dtype=np.float64))
        m.set_value("relative_humidity", np.full(n_grid, 58.0, dtype=np.float64))
        m.set_value("wind_speed", np.full(n_grid, 2.8, dtype=np.float64))
        m.set_value("shortwave_radiation", np.full(n_grid, sw, dtype=np.float64))
        m.update()
        print(
            f"UTC {utc_hr:02d}:00 | air={air:4.1f} C sw={sw:5.1f} W/m2 | "
            f"Braidwood p15={m.thermal_pond.t_pond_intake_c[k_bw]:.2f} C, "
            f"p95={m.thermal_pond.t_pond_hotspot_c[k_bw]:.2f} C"
        )
    m.finalize()
```

### Tutorial 4 — Setting 2 & 3: Enabling Optional 1D River Heat & Attributing Downstream Plumes

Enable `thermal_pond.river_heat.enabled: true` to couple 1D river advection, GRanD reservoir thermal buffering, and plant-to-plant plume cascading with `ThermalPondOperator` v2 (or compare `fleet.enabled: true` vs. `false` for ambient attribution):

```yaml
simulation:
  name: conus_coupled_river_and_ponds
  start_date: 1981-01-01
  end_date: 1981-01-02
  output_path: ./output
  output:
    - variable: channel_water_temperature_c
      name: RIVER_TEMP_C
      long_name: Routed main-channel river water temperature
      units: degC
      aggregation: mean
    - variable: reservoir_water_temperature_c
      name: RESERVOIR_TEMP_C
      long_name: Routed GRanD reservoir water temperature
      units: degC
      aggregation: mean
    - variable: pond_intake_temperature_c
      name: POND_INTAKE_C
      long_name: Cooling pond intake temperature
      units: degC
      aggregation: mean

thermal_pond:
  enabled: true
  two_way_coupling: true
  pond_model: auto
  river_heat:
    enabled: true        # Setting 2: two-way river-pond thermal coupling (7 in / 17 out BMI)
    min_temp_c: 0.0
    max_temp_c: 45.0
  fleet:
    enabled: true        # Set false for Setting 3 (ambient river heat baseline)
  meteorology:
    format: complex_table
    delta_air_temp_c: 4.0
    wind_multiplier: 0.85
    runoff_multiplier: 0.75
```

Inspect river temperatures via BMI or fleet summary:

```python
river_t_grid = model.get_value_ptr("river_water_temperature")
res_t_grid = model.get_value_ptr("reservoir_water_temperature")
q_inj_grid = model.get_value_ptr("river_thermal_heat_injection")

summary = model.thermal_pond.get_fleet_summary()
print(f"Peak CONUS river temp : {summary['max_river_temp_c']:.2f} C")
print(f"Total river heat load : {summary['total_q_river_gwth']:.2f} GWth")
```

### Tutorial 5 — Paired With-vs-Without Counterfactual & Regional Subdomains

```yaml
grid:
  subdomain:
    - 32.30,-97.78   # Brazos River basin (Comanche Peak Nuclear, TX)
thermal_pond:
  enabled: true
  pond_model: auto
  river_heat:
    enabled: false   # Switch to true to route temperatures along the Brazos River DAG
  meteorology:
    format: complex_table
    delta_air_temp_c: 4.0
```

### Tutorial 6 — Gridded NetCDF Meteorology, Monthly Capacity Factors & Cross-Mode Restarts

```yaml
simulation:
  restart_file_frequency: daily
  # You can even resume a Setting 2 (river_heat: true) run from a Setting 1 (pond-only) restart file:
  # restart_file: ./output/pond_only_day1/restart_files/pond_only_day1_1981_01_02.nc

thermal_pond:
  enabled: true
  pond_model: thermal_pond_operator
  river_heat:
    enabled: true
  meteorology:
    format: netcdf
    path: ./input/meteorology/era5_{Y}_{M}.nc
  fleet:
    operations_path: ./input/eia923_monthly_capacity_factors.parquet
```

When resuming a `river_heat.enabled: true` run from a pond-only restart file, `ThermalPondModel` automatically preserves the saved `pond_bulk_temperature_c`, `pond_intake_temperature_c`, and `pond_hotspot_temperature_c` while cleanly initializing `channel_water_temperature_c` and `reservoir_water_temperature_c` at local equilibrium $T_e$.

---

## 10. Bundled CONUS Data, Provenance & Artifact Re-Export

All packaged data under `mosartwmpy/thermal_pond/data/` (total footprint ~480 KB; zero river-GNO binary bloat) are derived from the cryptographically verified FAIR archive in [`IMMM-SFA/thermal`](https://github.com/IMMM-SFA/thermal) (see [`mosartwmpy/thermal_pond/data/PROVENANCE.md`](../mosartwmpy/thermal_pond/data/PROVENANCE.md) for SHA-256 digests):

- **Fleet & Operations:** Catalyst Cooperative PUDL `v2026.11.0` (U.S. EIA-860 & EIA-923, 2018–2025) + U.S. NRC daily reactor power reports + **U.S. EPA CAMD hourly CEMS** (`19.67M` hourly unit records across `84` complexes / `90` plants / `320` units, linked via EIA-860 `assn_boiler_cooling`, `90.7%` fossil overpass coverage; `94` complexes / `99` plants, `84` active = `97.82 GW`).
- **Meteorology:** Open-Meteo ERA5 hourly reanalysis (`2018–2025`, bundled 72-hr JJA p95 heatwave climatology).
- **Satellite Thermal Imagery:** Microsoft Planetary Computer Landsat 8/9 Collection 2 L2 (`2,616` scenes) + NASA/JPL ECOSTRESS Collection 2 (`ECO_L2T_LSTE` v002, `1,369` QA-verified diurnal scenes across `89` CONUS complexes).

Re-export v2 artifacts from a local `thermal` checkout:

```bash
python scripts/export_thermal_artifacts.py --thermal-root /path/to/thermal
```

Regenerate the 4-figure With-vs-Without CONUS storyline suite and report:

```bash
MPLBACKEND=Agg python scripts/generate_thermal_storyline.py \
  --output-dir docs/figures --report-path docs/THERMAL_STORYLINE.md
```

---

## 11. Validation Results, Test Suite & Troubleshooting

### Automated Test Suite (`mosartwmpy/tests/test_thermal_pond_*.py`, 23 Tests)

| Test Module | Coverage |
|---|---|
| `test_thermal_pond_disabled_parity.py` | Bit-identical `v1.0.0` baseline (Setting 0, `rtol=1e-9`), `Grid.CACHE_VERSION == 1`, dynamic BMI counts across Setting 0 (`3/6`), Setting 1 (`7/14`), and Setting 2 (`7/17`) |
| `test_thermal_pond_thermodynamics.py` | Monotonic condenser backpressure, `40 °C` trip, NGCC bottoming cycle, Edinger grid, forced evap, `< 1e-5` parity vs. `thermal.thermodynamics` |
| `test_thermal_pond_fleet_and_forcing.py` | 84 active / 94 total CONUS fleet snapping, many-to-one CSR cells (Polk + Midulla), mainstem snapping (Braidwood/LaSalle), `constant` / `complex_table` / `netcdf` forcing + perturbations |
| `test_thermal_pond_physics.py` | RC vs. OC pond heating divide, many-to-one aggregation, ML `p15`/`p95` override + `40 °C` trip, Kahn DAG river confluence mixing, plume decay, drought amplification, timestep invariance (1h/6h/24h), and GRanD reservoir thermal buffering |
| `test_thermal_pond_river_heat.py` | End-to-end Setting 3 (ambient river) vs. Setting 2 (coupled plants + drought) Illinois plume cascading, `ThermalPondOperator` v2 + `river_heat` NetCDF output, and Setting 1 → Setting 2 cross-mode restart |
| `test_thermal_pond_two_way_coupling.py` | Exact cell-by-cell evaporation mass conservation (`rtol = 1e-12`), one-way vs. two-way storage depletion, NetCDF output metadata, per-complex CSV export, restart round-trip |
| `test_thermal_pond_operator.py` | `ThermalPondOperator` v2 (`28,064` params, `40`-dim forcing, `ecostress-c2`), `auto` mode, `8×8` & `64×64` consistency, 24-hour diurnal BMI push sensitivity |
| `test_thermal_pond_with_without.py` | Paired CONUS A/B/C/D integration suite (Without vs. One-Way vs. Two-Way Drought vs. `ThermalPondOperator` v2) & wall-time overhead gate |
| `test_thermal_pond_storyline.py` | Headless end-to-end smoke test of the 4-figure storyline pipeline |

Run with Numba bounds checking enabled:

```bash
NUMBA_BOUNDSCHECK=1 pytest -v mosartwmpy/tests/test_thermal_pond_*.py
```

### Troubleshooting

- **Missing `river_water_temperature` BMI variable or `channel_water_temperature_c` attribute:** Set `thermal_pond.river_heat.enabled: true` (Setting 2). In default pond-only mode (Setting 1), river temperature arrays are intentionally not allocated.
- **`ImportError` on `pond_model: thermal_pond_operator`:** Install `[thermal]` (`pip install -e ".[thermal]"`), or use `pond_model: first_law_transient` / `pond_model: auto`.
- **Unmatched complex in `last_subgrid_plumes`:** Primary cooling-tower complexes (`Tower_aux_pond`) and complexes with `< 8` clear satellite scenes automatically fall back to `first_law_transient` physics within the same timestep.
- **Custom zero-shot 4-channel checkpoint:** `ThermalPondAdapter` inspects `ckpt["config"]["in_channels"]` and automatically slices `spatial8` to 4 channels if you supply `thermal_pond_conus_zeroshot_diurnal_v2_cems.pt` (or `thermal_pond_conus_zeroshot_diurnal_v2.pt`) via `thermal_pond.ml_operators.checkpoint_path`.
- **Migrating from earlier `mosartwmpy.heat` prototypes:** Rename `heat:` → `thermal_pond:`, `model.heat` → `model.thermal_pond`, `pond_model: geothermal_operator` → `pond_model: thermal_pond_operator`, and replace `river_model: physics_ode` with `river_heat: {enabled: true}` (or leave `false` for pond-only mode).
