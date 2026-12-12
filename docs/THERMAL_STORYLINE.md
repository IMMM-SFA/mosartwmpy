# Storyline Report: Integrating `ThermalPondOperator` with `mosartwmpy`

> **Extension:** `mosartwmpy.thermal_pond` (branch `feat/thermal-integration`)  
> **Scope:** Cooling-pond thermodynamics, Rankine condenser dispatch, two-way forced evaporation feedback, and the pretrained `ThermalPondOperator` v2 diurnal neural operator in default pond-only mode (`thermal_pond.river_heat.enabled: false`; see `docs/THERMAL_POND.md` for opt-in 1D river & GRanD reservoir heat routing).  
> **Domain:** Full CONUS `1/8°` NLDAS river network (`80,053` active cells, `1,859` GRanD reservoirs) coupled with **84 active U.S. cooling-pond complexes (88 plants, 97.8 GW)**.  
> **Reproduce:** `MPLBACKEND=Agg python scripts/generate_thermal_storyline.py --output-dir docs/figures --report-path docs/THERMAL_STORYLINE.md`

---

## Act 1 — The Invisible Stress: What Hydrology-Only `mosartwmpy` Misses

When `thermal_pond.enabled: false` (`mosartwmpy v1.0.0` baseline), the model routes river discharge and regulates GRanD reservoirs with high fidelity — but remains completely blind to cooling-pond thermal loading, sub-grid condenser intake temperatures, Rankine backpressure derating, `40 °C` thermal safety trips, and forced thermoelectric evaporation.

Enabling `mosartwmpy.thermal_pond` under a Severe Compound Heatwave + Drought (`+4 °C` air, `−15%` wind, `−25%` runoff) immediately exposes **`15.59 GW`** (`15.9%` of the 97.8 GW fleet) of hidden capacity loss, **`8` complexes (`10.96 GW`)** crossing the `40 °C` thermal safety trip limit, **`67` complexes** exceeding `35 °C` intake temperatures, and **`25.5 m³/s`** of consumptive evaporative water loss.

![Act 1: What Hydrology-Only MOSART-WM Misses](figures/storyline_01_blind_spot.png)

---

## Act 2 — Inside One MOSART Cell: Sub-Grid 2D Plumes (`ThermalPondOperator` v2) & The Rankine Cliff

A single `1/8°` (~12 km) MOSART-WM grid cell encloses an entire cooling lake — where warm condenser outfalls (`p95`) and baffled cool-end intakes (`p15`) can differ by `5–11 °C`. Embedding `thermal`'s **28,064-parameter `ThermalPondOperator` v2 CEMS** (trained on **2,882 fused Landsat 8/9 + NASA/JPL ECOSTRESS Collection 2 diurnal scenes** with **NRC daily nuclear + EPA CAMD hourly CEMS** fossil heat rejection, 40-dim forcing) at **`8×8` sub-grid scale** retains:

- **Landsat daytime (676 held-out 2024–25 scenes):** `1.74 °C` (`64×64`) → **`1.79 °C` (`8×8`)** RMSE
- **ECOSTRESS 24h diurnal (414 held-out 2024–25 scenes):** `3.19 °C` (`64×64`) → **`3.26 °C` (`8×8`)** RMSE (cutting non-10:30 AM `8×8` error by `18–51%` over Landsat-only models)
- **Combined 24h multi-sensor (1,090 scenes):** `2.41 °C` (`64×64`) → **`2.46 °C` (`8×8`)** RMSE (vs. `UNet2d` `3.05 °C` and `FNO2d` `3.49 °C` at `8×8`; cutting cycling NGCC `8×8` RMSE by `−0.15 °C` to `2.17 °C`, Coal by `−0.07 °C` to `2.58 °C`, and 3-seed mixed pond+tower error by `−0.20 °C`)
- **In-situ EIA-923 intake thermometers (620 scene-months at `8×8`):** `3.36 °C` MAE, $r = 0.819$, bias `−0.27 °C`

Resolving sub-grid pond intake temperatures is essential because the Rankine condenser efficiency curve steepens sharply above `30 °C` and hits a hard **`40 °C` Ultimate Heat Sink safety trip cliff** — using ambient water temperatures (`24–29 °C`) misses over 60% of true closed-pond summer derating. Under Severe `+4 °C / −25% Q`, the coupled `ThermalPondOperator` v2 run predicts **`13.33 GW`** lost (`7` trips, mean hotspot `38.3 °C`).

![Act 2: Sub-Grid 2D Pond Plumes and the Rankine Cliff](figures/storyline_02_subgrid_thermal_pond_operator.png)

---

## Act 3 — Two-Way Water–Energy Feedback: Compound Heatwave + Drought Across CONUS

Running four escalating full-CONUS two-way coupled scenarios reveals both **electric-grid vulnerability** and **hydrologic water-balance depletion**:

| Compound Scenario | Fleet Capacity Lost (GW) | Tripped Complexes (≥40 °C) | Without `thermal_pond` (`v1.0.0`) |
|---|---:|---:|---:|
| **Baseline (JJA p95)** | **4.95 GW** | 0 | 0.00 GW (unmodeled) |
| **Moderate (+2°C, −10% Q)** | **10.53 GW** | 4 | 0.00 GW (unmodeled) |
| **Severe (+4°C, −25% Q)** | **15.59 GW** | 8 | 0.00 GW (unmodeled) |
| **Extreme (+6°C, −40% Q)** | **39.50 GW** | 21 | 0.00 GW (unmodeled) |

- **Structural Cooling Divide (`+4 °C / −25% Q`):** Closed recirculating ponds (`RC`, 65.1 GW) suffer **`20.9%`** capacity loss vs. **`6.6%`** for once-through flushed ponds (`OC`, 28.5 GW) — a **`3.2×`** higher fractional vulnerability.
- **Two-Way Hydrologic Feedback:** Deducting forced thermoelectric evaporation (**`25.5 m³/s`** fleet-wide) directly from MOSART-WM channel and GRanD reservoir storage preserves exact cell-by-cell water mass conservation (`rtol = 1e-12`) while quantifying regional consumptive water stress across the South/Gulf, Southeast, and Midwest/Ohio Valley.

![Act 3: CONUS Heatwave+Drought Escalation & Two-Way Feedback](figures/storyline_03_conus_feedback_story.png)

---

## Executive Synthesis — With vs. Without Scorecard & Wall-Time Parity

On the full **80,053-cell CONUS grid**, enabling `mosartwmpy.thermal_pond` adds virtually zero wall-time penalty:

- **Without `thermal_pond` (`thermal_pond.enabled: false`, bit-identical `v1.0.0`):** **`329.6 ms/step`**
- **With `thermal_pond` — Numba Two-Way Core (`first_law_transient`):** **`315.4 ms/step`** (`-4.3%` vs. baseline)
- **With `thermal_pond` — `ThermalPondOperator` v2 Diurnal (`8×8` batched inference):** **`333.2 ms/step`** (`+1.1%` vs. baseline)

![Executive With-vs-Without Scorecard & Wall-Time Parity](figures/storyline_04_with_vs_without_scorecard.png)
