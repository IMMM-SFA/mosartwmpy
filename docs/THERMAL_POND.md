# `mosartwmpy.thermal_pond` — Cooling-Pond Thermal & Thermoelectric Coupling Guide

> **Package:** `mosartwmpy.thermal_pond`  
> **Scope:** Sub-grid cooling-pond thermodynamics, `ThermalPondOperator` v2 (Landsat 8/9 + ECOSTRESS diurnal 2D neural operator), Rankine condenser backpressure & `40 °C` safety-trip dispatch, and two-way forced evaporative water feedback into MOSART-WM.  
> **Non-Goal (Intentional Scope Boundary):** 1D river-network water temperature routing (and `RiverThermalGNO`) is **not** implemented in `mosartwmpy.thermal_pond`; MOSART-WM continues to handle hydrologic streamflow routing and GRanD reservoir operations while `thermal_pond` focuses exclusively on cooling-pond thermodynamics and water–energy coupling.

---

## Table of Contents

1. [Overview & Design Principles](#1-overview--design-principles)
2. [Installation & Layered Dependencies](#2-installation--layered-dependencies)
3. [System Architecture & Timestep Execution](#3-system-architecture--timestep-execution)
4. [`ThermalPondOperator` v2 (Landsat 8/9 + ECOSTRESS Diurnal Model)](#4-thermalpondoperator-v2-landsat-89--ecostress-diurnal-model)
5. [First-Law Cooling-Pond Physics, Rankine Dispatch & Two-Way Feedback](#5-first-law-cooling-pond-physics-rankine-dispatch--two-way-feedback)
6. [Configuration Reference (`thermal_pond:` YAML Schema)](#6-configuration-reference-thermal_pond-yaml-schema)
7. [BMI Variables, State Arrays & Output Schemas](#7-bmi-variables-state-arrays--output-schemas)
8. [Code Tutorials (5 End-to-End Recipes)](#8-code-tutorials-5-end-to-end-recipes)
9. [Bundled CONUS Data, Provenance & Artifact Re-Export](#9-bundled-conus-data-provenance--artifact-re-export)
10. [Validation Results, Test Suite & Troubleshooting](#10-validation-results-test-suite--troubleshooting)

---

## 1. Overview & Design Principles

A single `1/8°` (~12 km) MOSART-WM grid cell encloses an entire thermoelectric cooling lake — where warm condenser outfalls (`p95`) and baffled cool-end intakes (`p15`) routinely differ by `5–11 °C`, and where summer heatwaves push closed recirculating ponds (`RC`) into steep Rankine condenser efficiency losses and `40 °C` Ultimate Heat Sink (UHS) safety trips.

`mosartwmpy.thermal_pond` resolves this sub-grid water–energy coupling while preserving four strict engineering invariants:

1. **Zero Baseline Regression:** `thermal_pond.enabled` defaults to `false`. When disabled, `Model.thermal_pond` is `None`, zero thermal arrays are allocated on `State`, `Grid.CACHE_VERSION` remains `1`, BMI inputs/outputs stay identical (`3` inputs / `6` outputs), and hydrology matches `regulated_flow_reference.npz` to `rtol = 1e-9, atol = 0.0`.
2. **Pond-Only Separation of Concerns:** `mosartwmpy.thermal_pond` implements the cooling-pond thermal model (`ThermalPondOperator` v2 + Numba transient Ryan–Harleman First-Law physics), Rankine condenser dispatch, and consumptive forced evaporation feedback — **without** adding 1D river-temperature advection or `RiverThermalGNO`. Ambient makeup/flushing water temperature is parameterized directly from the local Edinger equilibrium temperature $T_e$.
3. **Layered Packaging (`[thermal]` Extra):** All thermodynamics, fleet snapping, forcing loaders, transient Ryan–Harleman ponds, Rankine dispatch, and two-way evaporative feedback run in pure NumPy/Numba with **zero extra base dependencies**. Installing the optional `[thermal]` extra (`torch` + `thermal`) activates the pretrained 28,064-parameter `ThermalPondOperator` v2 neural operator at `8×8` sub-grid scale (`pond_model: auto` selects it automatically when available).
4. **Exact Water Mass Conservation:** In two-way coupled mode (`two_way_coupling: true`), forced evaporative water losses are deducted directly from connected GRanD reservoir storage (above minimum dead storage) and main-channel storage, synchronizing hydraulic channel geometry (`_update_channel_geometry`) while conserving water cell-by-cell to machine precision (`rtol = 1e-12`).

---

## 2. Installation & Layered Dependencies

### Core Installation (Pure NumPy/Numba First-Law Cooling Ponds)

```bash
pip install -e .
```

Provides the full `mosartwmpy.thermal_pond` workflow using `pond_model: first_law_transient` (and `pond_model: auto` automatically falls back to `first_law_transient` when PyTorch/`thermal` are absent).

### Full Installation with `ThermalPondOperator` v2 (`[thermal]` Extra)

```bash
# Install companion `thermal` package (if installing from local checkout)
pip install -e /path/to/thermal

# Install mosartwmpy with optional [thermal] neural-operator dependencies
pip install -e ".[thermal]"
```

Verify that `ThermalPondOperator` v2 is available:

```bash
python -c "import mosartwmpy.thermal_pond, thermal, torch; print(thermal.ThermalPondOperator, torch.__version__)"
```

---

## 3. System Architecture & Timestep Execution

### Module Layout (`mosartwmpy/thermal_pond/`)

| Module | Responsibility | Core Deps |
|---|---|---|
| `model.py` | `ThermalPondModel` orchestrator wired into `mosartwmpy.Model` (`self.thermal_pond`) | NumPy/Numba |
| `ml_operators.py` | Lazy-imported `ThermalPondAdapter` wrapping `thermal.ThermalPondOperator` v2 (`8×8` batch + `64×64` showcase, 40-dim diurnal forcing + rolling 24h/72h/168h EMA) | Optional `[thermal]` |
| `pond.py` | Numba transient nonlinear Ryan–Harleman First-Law pond physics, Rankine dispatch, drought scarcity, many-to-one cell aggregation | NumPy/Numba |
| `thermodynamics.py` | Numba Edinger surface heat exchange ($K_s$, $T_e$, $T_{\text{wb}}$, $T_d$), Rankine condenser dispatch, Ryan–Harleman $K_{s,\text{eff}}$, forced evaporation (`< 1e-5` parity with `thermal.thermodynamics`) | NumPy/Numba |
| `fleet.py` | `ThermalFleet` & `load_thermal_fleet`: snaps 94 CONUS cooling-pond complexes (84 active = 97.8 GW) onto active MOSART cells (many-to-one CSR + optional mainstem river snapping) | NumPy/Pandas |
| `forcing.py` | `ThermalForcingLoader`: `constant`, `complex_table` (IDW `cKDTree`), `netcdf`, and BMI push (`read_from_file: false`) + climate scenario perturbations | NumPy/xarray/SciPy |
| `feedback.py` | `apply_thermal_evaporation_feedback_numba`: exact mass-conserving reservoir/channel storage deduction | NumPy/Numba |
| `storyline.py` | Reproducible With-vs-Without CONUS storyline runner and 4-figure publication generator | Matplotlib |
| `data/` | Bundled audited CONUS fleet catalogs, JJA p95 heatwave meteorology, `thermal_pond_conus_diurnal_v2.pt`, and `conus_pond_geometries_8x8.npz` | Package data |

### Coupled Timestep Flow

Inside every `Model.update()` call when `thermal_pond.enabled: true`:

```mermaid
flowchart TD
    A["1. Runoff Loading + Optional runoff_multiplier"] --> B["2. MOSART-WM Hydrologic Routing & GRanD Reservoirs<br/>(update.py)"]
    B --> C["3. ThermalForcingLoader.load()<br/>(constant / complex_table / netcdf / BMI push + ΔT_air, wind_mult)"]
    C --> D["4. edinger_surface_exchange_grid()<br/>(T_wb, T_d, K_s, T_eq across all active cells)"]
    D --> E{"ThermalPondOperator<br/>Active?"}
    E -- "Yes (auto / thermal_pond_operator)" --> F["5a. ThermalPondAdapter.predict_intake_and_plumes()<br/>Update 24h/72h/168h EMA → 40-dim diurnal forcing → 8×8 batched inference → p15 & p95"]
    E -- "No (first_law_transient)" --> G["5b. Numba First-Law Bulk − 1.27 °C Intake Offset"]
    F --> H["6. step_cooling_ponds_numba()<br/>Rankine Condenser + 40 °C Trip + Transient Exp-Euler Bulk + Forced Evap + Many-to-One Aggregation"]
    G --> H
    H --> I{"two_way_coupling?"}
    I -- "true" --> J["7a. apply_thermal_evaporation_feedback_numba()<br/>Deduct from GRanD Reservoir → Channel Storage + _update_channel_geometry()"]
    I -- "false" --> K["7b. Record Diagnostic Evaporation (Hydrology Bit-Identical)"]
    J --> L["8. Record Per-Complex Snapshot, BMI State & Daily NetCDF Output"]
    K --> L
```

> **Note on Hybrid Coupling:** Even when `ThermalPondOperator` v2 is active, `step_cooling_ponds_numba` still runs every timestep! `ThermalPondOperator` provides the spatially resolved `8×8` 2D temperature field — specifically the cool-end intake (`p15` → `ml_intake_override_c`) and outfall hotspot (`p95` → `ml_hotspot_override_c`) — anchored on the transient Ryan–Harleman bulk temperature `t_pond_bulk_c`. `step_cooling_ponds_numba` then evaluates Rankine condenser efficiency, the `40 °C` safety trip, next-step transient thermal inertia, forced evaporative loss, and seamlessly handles the small subset of complexes without satellite geometry packs (e.g., primary cooling-tower auxiliary ponds).

---

## 4. `ThermalPondOperator` v2 (Landsat 8/9 + ECOSTRESS Diurnal Model)

### Model Specification

`mosartwmpy.thermal_pond` bundles the SHA-256-verified v2 diurnal checkpoint from [`IMMM-SFA/thermal`](https://github.com/IMMM-SFA/thermal):

- **Artifact:** `mosartwmpy/thermal_pond/data/thermal_pond_conus_diurnal_v2.pt` (`211,952` bytes, `28,064` parameters)
- **Architecture:** `thermal.operators_2d.ThermalPondOperator(in_channels=7, forcing_dim=40, modes=8, width=20, n_layers=3)`
  - 3 `ThermalPondBlock` layers combining **water-masked local 3×3 depthwise-separable convolutions**, **water-masked spectral Fourier mixing** (`modes=8`), and **40-dim FiLM (Feature-wise Linear Modulation)** conditioning.
  - Predicts a **residual correction** on top of the physics anchor:
    $$\hat{T}(x, y, t) = A_{\text{phys}}(x, y, t) + \mathcal{G}_\theta\!\big(S(x, y),\, \mathbf{f}(t)\big)$$
    where $A_{\text{phys}}(x, y, t) = T_{\text{bulk,FL}}(t) + \Delta T_{\text{PDE}}(x, y) + 0.5\, b_{\text{cal}}$ at `8×8` MOSART sub-grid scale (or `64×64` showcase scale).
- **Zero-Shot Resolution Invariance:** Trained with multi-resolution water-masked downsampling (`64×64`, `32×32`, `16×16`), preserving flat accuracy all the way down to **`8×8` MOSART sub-grid scale** (running all ~77 matched CONUS cooling lakes in a single batched CPU forward pass in ~10 ms/step).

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

> **Why `sensor_calibration: landsat` (`0.0`) is the default:** In `thermal`'s Exp G validation against in-situ EIA-923 intake thermometers, Landsat thermal retrievals exhibit near-zero bulk bias whereas 70 m ECOSTRESS scenes exhibit a `-1.3 to -2.8 °C` nighttime cold skin bias on narrow cooling ponds due to shoreline land adjacency. Setting `is_ecostress = 0.0` preserves unbiased intake temperatures for Rankine condenser dispatch while still driving the shared network with all five physical diurnal features (`34..38`) learned from the fused Landsat + ECOSTRESS archive!

### Held-Out 2024–2025 Validation Summary (Exp G, `thermal` PR #1)

Trained strictly on `2018–2023` (`2,882` scenes = `1,927` Landsat + `955` ECOSTRESS) and evaluated chronologically on held-out `2024–2025` (`1,090` scenes = `676` Landsat + `414` ECOSTRESS across 91 CONUS lakes):

| Evaluation Split | `ThermalPondOperator` v2 (`64×64`) | `ThermalPondOperator` v2 (`8×8` MOSART) | `UNet2d` (`8×8`) | `FNO2d` (`8×8`) |
|---|---:|---:|---:|---:|
| **Landsat Daytime (676 scenes)** | **1.74 °C** RMSE (`1.16 °C` p15 MAE) | **1.83 °C** RMSE (`1.32 °C` p15 MAE) | 3.19 °C | 2.74 °C |
| **ECOSTRESS 24h Diurnal (414 scenes)** | **3.18 °C** RMSE (`2.21 °C` p15 MAE) | **3.30 °C** RMSE (`2.46 °C` p15 MAE) | 3.91 °C | 4.35 °C |
| **Combined Multi-Sensor (1,090 scenes)** | **2.40 °C** RMSE (`1.56 °C` p15 MAE) | **2.50 °C** RMSE (`1.75 °C` p15 MAE) | 3.47 °C | 3.45 °C |
| **In-Situ EIA-923 Intake Thermometers** | `3.58 °C` MAE (`r = 0.812`, bias `-0.34 °C`) | **`3.30 °C` MAE (`r = 0.821`, bias `-0.26 °C`)** | — | — |
| **5-Fold Zero-Shot Unseen Lakes (4-ch)** | **2.70 °C** RMSE (`1.85 °C` p15 MAE) | — | — | — |

Across the four ECOSTRESS local-solar-time windows at MOSART `8×8` scale, `ThermalPondOperator` v2 cuts error by **18–50%** vs. the Landsat-only v1 model: Night (`00–06`): `3.41 °C`, Morning (`06–12`): `3.22 °C`, Afternoon (`12–18`): `3.69 °C`, Evening (`18–24`): `2.57 °C`.

---

## 5. First-Law Cooling-Pond Physics, Rankine Dispatch & Two-Way Feedback

### Surface Heat Exchange (Edinger, Duttweiler & Geyer 1968)

Every timestep, `edinger_surface_exchange_grid()` computes per-cell Stull (2011) wet-bulb temperature $T_{\text{wb}}$, Magnus–Tetens dew point $T_d$, Brady–Graves–Geyer (1969) wind function $f(w) = 9.2 + 0.46 w^2$, linearized exchange coefficient $K_s$ [$\text{W}/(\text{m}^2\cdot\text{K})$], and equilibrium surface temperature $T_e$ [°C] using `air_temperature_c` as the reference temperature. All formulas are verified to `< 1e-5` parity against `thermal.thermodynamics.EdingerSurfaceHeatExchange`.

### Transient Nonlinear Ryan–Harleman Cooling-Pond Balance

Each complex $k$ advances its bulk pond temperature $T_{\text{bulk},k}$ with an unconditionally stable exact exponential Euler update:

$$T_{\text{bulk},k}^{n+1} = T_{\infty,k} + \big(T_{\text{bulk},k}^{n} - T_{\infty,k}\big)\, \exp\!\left(-\frac{\Delta t}{\tau_k}\right), \qquad \tau_k = \frac{\rho c_p D_k A_k}{K_{s,\text{eff},k} A_k + C_{\text{flush},k}}$$

- **Buoyancy-Enhanced Transfer ($K_{s,\text{eff}}$):** Ryan–Harleman (1974) free-convection enhancement scales with $(T_{\text{bulk}} - T_{\text{air}})^{1/3}$ and adds a `+20%` factor for helper cooling towers.
- **Cooling Modes:**
  - `RC_recirculating` (closed recirculating lakes, 65.1 GW): retain almost all condenser waste heat for surface dissipation; experience much higher heatwave thermal loading.
  - `OC_once_through` (river-flushed cooling ponds, 28.5 GW): blend surface cooling with plug-flow throughflow flushing modulated by live MOSART-WM streamflow $Q_{\text{riv}}$ at ambient equilibrium temperature $T_e$.
  - `Tower_aux_pond` (primary cooling towers with auxiliary ponds, 4.3 GW): track wet-bulb approach $T_{\text{wb}} + 7\,^\circ\text{C}$.

### Rankine Steam-Condenser Dispatch & `40 °C` Safety Trip

Given condenser intake temperature $T_{\text{in}}$ (from `ThermalPondOperator` `p15` or First-Law `T_bulk - 1.27 °C`), `rankine_condenser_dispatch_scalar()` computes saturation condenser backpressure $P_{\text{cond}}$ [inHgA] via Magnus–Tetens ($T_{\text{cond}} = T_{\text{in}} + 10 + 3\,^\circ\text{C}$) and quadratic efficiency penalty above the `20 °C` design point:

$$\text{penalty} = \mathrm{clip}\!\big(0.014\,\Delta P + 0.004\,\Delta P^2,\; 0,\; 0.50\big)$$

- **Combined-Cycle (`NGCC`):** Only the steam bottoming cycle (`steam_fraction = 0.35`) suffers backpressure derating during normal operation.
- **Ultimate Heat Sink Safety Trip:** When $T_{\text{in}} \ge T_{\text{trip}}$ (default `40.0 °C`), the unit trips cleanly to `delivered_mw = 0.0`, `derate_mw = rated_mw`, and `rejected_heat_mwth = 0.0`.
- **Drought Water-Scarcity Curtailment:** When `two_way_coupling` and `water_scarcity_curtailment` are enabled on inland reaches without active GRanD reservoir headroom, low MOSART streamflow curtails cooling availability cleanly.

### Two-Way Forced Evaporation Feedback

Forced consumptive evaporation [$\text{m}^3/\text{s}$] is computed from rejected atmospheric waste heat via latent heat partitioning ($f_{\text{evap}} \in [0.45, 0.85]$ for ponds, `0.80` for cooling towers). When `two_way_coupling: true`, `apply_thermal_evaporation_feedback_numba()` deducts the requested volume each step from:

1. Active GRanD `reservoir_storage` above `reservoir_minimum_storage` (capped at `max_evap_storage_fraction` per step), then
2. Local/mainstem `channel_storage` (similarly capped to prevent dry-cell numerical instability), updating total `storage` and re-syncing `channel_depth`, `channel_cross_section_area`, `channel_wetness_perimeter`, and `channel_hydraulic_radii` via `_update_channel_geometry()`.

Any unmet evaporative demand is recorded in `state.thermal_water_deficit_m3s`, guaranteeing exact cell-by-cell water conservation:

$$\frac{\Delta V_{\text{res}} + \Delta V_{\text{chan}}}{\Delta t} + Q_{\text{deficit}} = Q_{\text{evap,req}} \qquad (\text{verified to } \text{rtol} = 10^{-12})$$

---

## 6. Configuration Reference (`thermal_pond:` YAML Schema)

All defaults live under `thermal_pond:` in [`mosartwmpy/config_defaults.yaml`](../mosartwmpy/config_defaults.yaml). Override any key in your simulation `config.yaml`:

| Key | Type | Default | Description |
|---|---|---:|---|
| `thermal_pond.enabled` | `bool` | `false` | Master toggle. `false` preserves bit-identical `v1.0.0` baseline. |
| `thermal_pond.two_way_coupling` | `bool` | `true` | Deduct forced evaporation from reservoir/channel storage and apply drought low-flow curtailment. `false` runs one-way diagnostic mode (baseline hydrology remains bit-identical). |
| `thermal_pond.pond_model` | `str` | `auto` | `'auto'` (uses `ThermalPondOperator` v2 if `[thermal]` is installed, else falls back to `'first_law_transient'`), `'thermal_pond_operator'` (strictly requires `[thermal]`), or `'first_law_transient'` (pure Numba core). |
| `thermal_pond.initial_pond_temp_c` | `float \| null` | `null` | Optional uniform cold-start pond temperature [°C]. `null` warm-starts each complex at First-Law equilibrium. |
| `thermal_pond.pond_intake_offset_c` | `float` | `1.27` | Cool-end intake offset below bulk pond median [°C] used by `first_law_transient` fallback. |
| `thermal_pond.max_evap_storage_fraction` | `float` | `0.25` | Max fraction of available local reservoir headroom or channel storage extractable per timestep. |
| `thermal_pond.water_scarcity_curtailment` | `bool` | `true` | Enable low-streamflow cooling curtailment when `two_way_coupling: true`. |
| `thermal_pond.meteorology.read_from_file` | `bool` | `true` | If `false`, meteorology is supplied externally via BMI `model.set_value(...)`. |
| `thermal_pond.meteorology.format` | `str` | `constant` | `'constant'`, `'complex_table'` (bundled JJA p95 CSV, time-varying CSV/Parquet, or directory of ERA5 parquets), or `'netcdf'` (2D gridded `{Y}/{M}/{D}` NetCDF). |
| `thermal_pond.meteorology.path` | `str \| null` | `null` | File/directory path for `'complex_table'` or `'netcdf'`. `null` with `'complex_table'` loads bundled CONUS JJA p95 heatwave meteorology. |
| `thermal_pond.meteorology.constant_values.*` | `float` | `28.0 / 65.0 / 3.0 / 240.0` | Uniform `air_temperature_c`, `relative_humidity_pct`, `wind_speed_ms`, `shortwave_radiation_wm2` for `'constant'` mode. |
| `thermal_pond.meteorology.delta_air_temp_c` | `float` | `0.0` | Additive air-temperature scenario perturbation [°C] applied on top of any forcing mode. |
| `thermal_pond.meteorology.wind_multiplier` | `float` | `1.0` | Multiplicative wind-speed scenario factor (clamped `>= 0.5 m/s`). |
| `thermal_pond.meteorology.runoff_multiplier` | `float` | `1.0` | Multiplicative drought/flood perturbation applied to hillslope runoff before routing. |
| `thermal_pond.fleet.enabled` | `bool` | `true` | Load cooling-pond fleet (set `false` to compute Edinger surface diagnostics only). |
| `thermal_pond.fleet.complexes_path` | `str \| null` | `null` | Custom complexes CSV/Parquet (`null` uses bundled 94-complex CONUS catalog). |
| `thermal_pond.fleet.plants_path` | `str \| null` | `null` | Custom plant catalog CSV/Parquet (`null` uses bundled 99-plant CONUS catalog). |
| `thermal_pond.fleet.operations_path` | `str \| null` | `null` | Optional monthly capacity-factor table (`pond_complex_id`, `report_date`, `capacity_factor`). |
| `thermal_pond.fleet.include_retired` | `bool` | `false` | Include 11 retired CONUS complexes (94 total / 104.6 GW vs. 84 active / 97.8 GW). |
| `thermal_pond.fleet.snap_to_mainstem` | `bool` | `true` | Snap off-stem lakes (e.g., Braidwood, LaSalle) to nearby mainstem cell for makeup/evaporation coupling. |
| `thermal_pond.fleet.snap_radius_km` | `float` | `20.0` | Search radius [km] for mainstem snapping. |
| `thermal_pond.fleet.max_snap_km` | `float` | `25.0` | Maximum distance [km] to include a complex within the active grid/subdomain. |
| `thermal_pond.fleet.min_mainstem_upstream_cells` | `int` | `5` | Minimum upstream cell count qualifying a cell as a mainstem reach. |
| `thermal_pond.fleet.trip_temp_c` | `float` | `40.0` | Thermal safety trip intake threshold [°C]. |
| `thermal_pond.fleet.fixed_thermal_input` | `bool` | `true` | `true` for fixed reactor/boiler thermal input (baseload); `false` for load-following (up to 110% thermal input). |
| `thermal_pond.ml_operators.checkpoint_path` | `str \| null` | `null` | Custom `.pt` checkpoint path (`null` loads bundled `thermal_pond_conus_diurnal_v2.pt`). |
| `thermal_pond.ml_operators.pond_geometries_path` | `str \| null` | `null` | Custom `.npz` geometry pack (`null` loads bundled `conus_pond_geometries_8x8.npz`). |
| `thermal_pond.ml_operators.sensor_calibration` | `str` | `landsat` | `'landsat'` (`is_ecostress = 0.0`, recommended unbiased intake/bulk calibration) or `'ecostress'` (`1.0`, ECOSTRESS 70 m skin calibration). |
| `thermal_pond.ml_operators.device` | `str` | `cpu` | PyTorch inference device (`'cpu'`, `'mps'`, or `'cuda'`). |
| `thermal_pond.output.write_complex_timeseries` | `bool` | `true` | Write per-complex time series on `Model.finalize()`. |
| `thermal_pond.output.complex_output_format` | `str` | `csv` | `'csv'` (`thermal_pond_complex_timeseries.csv`) or `'parquet'`. |

---

## 7. BMI Variables, State Arrays & Output Schemas

When `thermal_pond.enabled: true`, `Model` dynamically appends **4 BMI inputs** (`3 → 7`) and **8 BMI outputs** (`6 → 14`).

### Dynamic BMI Inputs (`IO.thermal_pond_inputs`)

| BMI Standard Name | `State` Attribute | Units | Description |
|---|---|---:|---|
| `air_temperature` | `air_temperature_c` | `degC` | Near-surface 2 m air temperature |
| `relative_humidity` | `relative_humidity_pct` | `%` | Relative humidity (`1–100`) |
| `wind_speed` | `wind_speed_ms` | `m s-1` | 10 m wind speed |
| `shortwave_radiation` | `shortwave_radiation_wm2` | `W m-2` | Downwelling shortwave solar irradiance |

### Dynamic BMI Outputs (`IO.thermal_pond_outputs`)

| BMI Standard Name | `State` Attribute | Units | Description |
|---|---|---:|---|
| `surface_equilibrium_temperature` | `equilibrium_temperature_c` | `degC` | Edinger natural equilibrium water temperature $T_e$ |
| `cooling_pond_bulk_temperature` | `pond_bulk_temperature_c` | `degC` | Capacity-weighted cell bulk pond temperature (NaN where no pond) |
| `cooling_pond_intake_temperature` | `pond_intake_temperature_c` | `degC` | Capacity-weighted condenser intake temperature (`p15` in ML mode) |
| `cooling_pond_hotspot_temperature` | `pond_hotspot_temperature_c` | `degC` | Capacity-weighted outfall hotspot temperature (`p95` in ML mode) |
| `thermoelectric_rejected_heat_flux` | `thermal_heat_rejected_mwth` | `MWth` | Total condenser waste heat rejected in cell |
| `thermoelectric_power_derate` | `thermal_power_derate_mw` | `MWe` | Total capacity lost (Rankine backpressure + scarcity + trips) |
| `thermoelectric_evaporative_water_loss` | `thermal_evaporative_loss_m3s` | `m3 s-1` | Forced evaporative water loss deducted from/recorded at makeup cell |
| `thermoelectric_tripped_capacity` | `thermal_tripped_capacity_mw` | `MWe` | Capacity offline due to `>= trip_temp_c` thermal safety trips |

### Additional `State` Arrays Available for Daily NetCDF Output

Any `State` attribute can be added under `simulation.output` in `config.yaml`, including:
- `wet_bulb_temperature_c`, `dew_point_temperature_c`, `surface_heat_exchange_coeff`
- `thermal_power_rated_mw`, `thermal_power_delivered_mw`, `thermal_water_deficit_m3s`

### Per-Complex Time-Series Export (`thermal_pond_complex_timeseries.csv`)

Written automatically on `model.finalize()` (or returned in memory via `model.thermal_pond.get_complex_dataframe()`), with one row per complex per timestep:

`timestamp`, `date`, `local_solar_hour`, `pond_complex_id`, `rep_plant_name`, `state`, `climate_region`, `primary_fuel_group`, `cooling_mode`, `rated_mw`, `delivered_mw`, `derate_mw`, `scarcity_derate_mw`, `q_reject_mwth`, `evap_loss_m3s`, `tripped`, `t_air_c`, `t_eq_c`, `q_river_m3s`, `t_pond_bulk_c`, `t_pond_intake_c`, `t_pond_hotspot_c`.

---

## 8. Code Tutorials (5 End-to-End Recipes)

### Tutorial 1 — Minimal Quickstart (`ThermalPondOperator` v2 via `pond_model: auto`)

Save as `config_thermal_pond.yaml`:

```yaml
simulation:
  name: conus_heatwave_pond
  start_date: 1981-01-01
  end_date: 1981-01-02
  output_path: ./output

thermal_pond:
  enabled: true
  two_way_coupling: true
  pond_model: auto  # automatically activates ThermalPondOperator v2 when [thermal] is installed
  meteorology:
    format: complex_table
    path: ~         # loads bundled CONUS JJA p95 heatwave climatology
    delta_air_temp_c: 4.0
    wind_multiplier: 0.85
    runoff_multiplier: 0.75
```

Run in Python:

```python
from mosartwmpy import Model

model = Model()
model.initialize("config_thermal_pond.yaml")
for _ in range(8):  # 1 full day (8 x 3-hour timesteps)
    model.update()

summary = model.thermal_pond.get_fleet_summary()
print(f"Active pond backend : {summary['pond_model_active']}")
print(f"Fleet capacity lost : {summary['total_derate_gw']:.2f} GW / {summary['total_rated_gw']:.2f} GW")
print(f"Safety trips (>=40C): {summary['n_tripped']} complexes ({summary['tripped_gw']:.2f} GW)")
print(f"Mean intake / p95   : {summary['mean_intake_temp_c']:.1f} C / {summary['mean_hotspot_temp_c']:.1f} C")
print(f"Forced evaporation  : {summary['total_evap_m3s']:.1f} m3/s")

# Access per-complex DataFrame and BMI outputs
cx_df = model.thermal_pond.get_complex_dataframe()
intake_grid = model.get_value_ptr("cooling_pond_intake_temperature")
model.finalize()
```

### Tutorial 2 — Inspecting `8×8` Sub-Grid Plumes & `64×64` High-Res Showcases

```python
import numpy as np

# Live 8x8 sub-grid temperature fields predicted at the latest timestep (NaN on land pixels)
plumes_8x8 = model.thermal_pond.last_subgrid_plumes
braidwood_8x8 = plumes_8x8["CPLX_IL_06022"]  # shape (8, 8)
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

When coupled to an atmospheric/land-surface model (e.g., WRF, E3SM, or synthetic diurnal profiles), disable file reading (`read_from_file: false`) and push forcing arrays through standard CSDMS BMI calls:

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
        solar_hr = (utc_hr - 6) % 24  # Central US approx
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

### Tutorial 4 — Paired With-vs-Without Counterfactual & Regional Subdomains

- Set `thermal_pond.enabled: false` vs `thermal_pond.enabled: true` (`two_way_coupling: false` for pure diagnostic parity, `true` for coupled evaporative water depletion).
- Restrict to a single river basin using standard `mosartwmpy` subdomain filtering — `load_thermal_fleet()` automatically filters to complexes within `max_snap_km` (`25 km`) of the active subdomain cells:

```yaml
grid:
  subdomain:
    - 32.30,-97.78   # Brazos River basin (Comanche Peak Nuclear, TX)
thermal_pond:
  enabled: true
  pond_model: auto
  meteorology:
    format: complex_table
    delta_air_temp_c: 4.0
```

### Tutorial 5 — Custom Fleet Catalogs, Monthly Capacity Factors, Gridded NetCDF & Restart

```yaml
simulation:
  restart_file_frequency: daily
  output:
    - variable: pond_bulk_temperature_c
      name: POND_BULK_C
      long_name: Cooling pond bulk temperature
      units: degC
      aggregation: mean
    - variable: pond_intake_temperature_c
      name: POND_INTAKE_C
      long_name: Cooling pond intake temperature
      units: degC
      aggregation: mean
    - variable: pond_hotspot_temperature_c
      name: POND_HOTSPOT_C
      long_name: Cooling pond outfall hotspot temperature
      units: degC
      aggregation: mean
    - variable: thermal_power_derate_mw
      name: THERMAL_DERATE_MW
      long_name: Thermoelectric capacity loss
      units: MWe
      aggregation: mean
    - variable: thermal_evaporative_loss_m3s
      name: THERMAL_EVAP_M3S
      long_name: Thermoelectric forced evaporation
      units: m3/s
      aggregation: mean

thermal_pond:
  enabled: true
  pond_model: thermal_pond_operator
  meteorology:
    format: netcdf
    path: ./input/meteorology/era5_{Y}_{M}.nc
    variables:
      air_temperature: AirTemp_C
      relative_humidity: RH_pct
      wind_speed: Wind_ms
      shortwave_radiation: Shortwave_Wm2
  fleet:
    operations_path: ./input/eia923_monthly_capacity_factors.parquet
    include_retired: false
```

Restart files automatically persist `pond_bulk_temperature_c`, `pond_intake_temperature_c`, and `pond_hotspot_temperature_c` on `State`, so resuming with `simulation.restart_file` warm-starts every cooling-pond complex without thermal shock.

---

## 9. Bundled CONUS Data, Provenance & Artifact Re-Export

All packaged data under `mosartwmpy/thermal_pond/data/` (total footprint ~480 KB) are derived from the cryptographically verified FAIR archive in [`IMMM-SFA/thermal`](https://github.com/IMMM-SFA/thermal) (see [`mosartwmpy/thermal_pond/data/PROVENANCE.md`](../mosartwmpy/thermal_pond/data/PROVENANCE.md) for SHA-256 digests):

- **Fleet & Operations:** Catalyst Cooperative PUDL `v2026.11.0` (U.S. EIA-860 & EIA-923, 2018–2025) + U.S. NRC daily reactor power reports (`94` complexes / `99` plants, `84` active = `97.82 GW`).
- **Meteorology:** Open-Meteo ERA5 hourly reanalysis (`2018–2025`, bundled 72-hr JJA p95 heatwave climatology).
- **Satellite Thermal Imagery:** Microsoft Planetary Computer Landsat 8/9 Collection 2 L2 (`2,616` scenes) + NASA/JPL ECOSTRESS Collection 2 (`ECO_L2T_LSTE` v002, `1,369` QA-verified diurnal scenes across `89` CONUS complexes).

To re-export `thermal_pond_conus_diurnal_v2.pt` and `conus_pond_geometries_8x8.npz` from a local `thermal` checkout:

```bash
python scripts/export_thermal_artifacts.py --thermal-root /path/to/thermal
```

To regenerate the 4-figure With-vs-Without CONUS storyline suite and narrative report:

```bash
MPLBACKEND=Agg python scripts/generate_thermal_storyline.py \
  --output-dir docs/figures --report-path docs/THERMAL_STORYLINE.md
```

---

## 10. Validation Results, Test Suite & Troubleshooting

### Automated Test Suite (`mosartwmpy/tests/test_thermal_pond_*.py`)

| Test Module | Coverage |
|---|---|
| `test_thermal_pond_disabled_parity.py` | Bit-identical `v1.0.0` baseline (`regulated_flow_reference.npz`, `rtol=1e-9`), `Grid.CACHE_VERSION == 1`, dynamic BMI counts (`3/6` → `7/14`), absence of river temperature state |
| `test_thermal_pond_thermodynamics.py` | Monotonic condenser backpressure, `40 °C` trip, NGCC bottoming cycle, Edinger grid, forced evap, `< 1e-5` parity vs. `thermal.thermodynamics` |
| `test_thermal_pond_fleet_and_forcing.py` | 84 active / 94 total CONUS fleet snapping, many-to-one CSR cells (Polk + Midulla), mainstem snapping (Braidwood/LaSalle), `constant` / `complex_table` / `netcdf` forcing + perturbations |
| `test_thermal_pond_physics.py` | RC vs. OC pond heating divide, many-to-one aggregation, ML `p15`/`p95` override + `40 °C` trip |
| `test_thermal_pond_two_way_coupling.py` | Exact cell-by-cell evaporation mass conservation (`rtol = 1e-12`), one-way vs. two-way storage depletion, NetCDF output metadata, per-complex CSV export, restart round-trip |
| `test_thermal_pond_operator.py` | `ThermalPondOperator` v2 (`28,064` params, `40`-dim forcing, `ecostress-c2`), `auto` mode, `8×8` & `64×64` consistency, 24-hour diurnal BMI push sensitivity |
| `test_thermal_pond_with_without.py` | Paired CONUS A/B/C/D integration suite (Without vs. One-Way vs. Two-Way Drought vs. `ThermalPondOperator` v2) & wall-time overhead gate |
| `test_thermal_pond_storyline.py` | Headless end-to-end smoke test of the 4-figure storyline pipeline |

Run with Numba bounds checking enabled:

```bash
NUMBA_BOUNDSCHECK=1 pytest -v mosartwmpy/tests/test_thermal_pond_*.py
```

### Troubleshooting

- **`ImportError` on `pond_model: thermal_pond_operator`:** Install `[thermal]` (`pip install -e ".[thermal]"`), or use `pond_model: first_law_transient` / `pond_model: auto` for environments without PyTorch.
- **Unmatched complex in `last_subgrid_plumes`:** Primary cooling-tower complexes (`Tower_aux_pond`, e.g., `RI`/`RN`/`RF` codes) and complexes with `< 8` clear satellite scenes do not run `ThermalPondOperator` and automatically fall back to `first_law_transient` physics within the same timestep.
- **Custom zero-shot 4-channel checkpoint:** `ThermalPondAdapter` automatically inspects `ckpt["config"]["in_channels"]` and slices `spatial8` to 4 channels if you supply `thermal_pond_conus_zeroshot_diurnal_v2.pt` via `thermal_pond.ml_operators.checkpoint_path`.
- **Migrating from earlier `mosartwmpy.heat` prototypes:** Rename `heat:` → `thermal_pond:` in YAML configs, `model.heat` → `model.thermal_pond`, `pond_model: geothermal_operator` → `pond_model: thermal_pond_operator`, and remove any `river_model` or `channel_water_temperature_c` references.
