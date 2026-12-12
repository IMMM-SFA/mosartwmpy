# Provenance Manifest — `mosartwmpy/thermal_pond/data/`

All files in this directory are derived from the cryptographically verified FAIR archive in
[`IMMM-SFA/thermal`](https://github.com/IMMM-SFA/thermal) (branch `feat/thermal-redesign-feasibility`,
commit `b40a332`, PR #1), built from:

- Catalyst Cooperative PUDL `v2026.11.0` (U.S. EIA-860 & EIA-923, 2018–2025)
- U.S. Nuclear Regulatory Commission (NRC) daily reactor power reports (2018–2025)
- U.S. EPA CAMD hourly CEMS unit-level heat input & gross load via Catalyst Cooperative PUDL `v2026.11.0` (`19,667,251` unit-hours across 84 complexes / 90 plants / 320 units, 2018–2025)
- Open-Meteo ERA5 hourly reanalysis meteorology (2018–2025)
- Microsoft Planetary Computer Landsat 8/9 Collection 2 Level-2 thermal infrared (`ST_B10`, 2,616 scenes)
- NASA/JPL ECOSTRESS Collection 2 (`ECO_L2T_LSTE` v002, 70 m UTM tiled LST, 1,369 QA-verified diurnal scenes across 89 CONUS complexes)

Re-export command:

```bash
python scripts/export_thermal_artifacts.py --thermal-root /path/to/thermal
```

| File | Description | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `conus_pond_complexes.csv` | 94 physical CONUS cooling-pond complexes (27 states, Landsat-reconciled areas) | 38,882 | `d4fdbcb64a578a119017b22d45bc1fa1cf11fd7fc4a78db5294b3d897859f87f` |
| `conus_plant_catalog.csv` | 99 CONUS cooling-pond power plants (88 active = 97.82 GW, 11 retired = 6.82 GW) | 42,067 | `83b593780c7b39004a095d4450b6ec81e25b5baffbe8ad6b21d94e9bcf9bb651` |
| `conus_jja_p95_heatwave_met.csv` | 2018–2025 JJA 72-hr p95 heatwave & JJA mean ERA5 meteorology for all 94 complexes | 18,593 | `90c85354419637bcf53f27d55e5b6f9c2970cb82f65138e7583300ead43cd275` |
| `thermal_pond_conus_diurnal_v2_cems.pt` | Pretrained 28,064-param CONUS `ThermalPondOperator` v2 CEMS (exact 40-dim diurnal forcing; trained on 2018–2023 Landsat + ECOSTRESS + NRC daily + EPA CAMD hourly CEMS `hybrid_tau` = 2,882 scenes; 2024–2025 holdout = 1,090 scenes: Landsat `1.74 / 1.79 °C`, ECOSTRESS `3.19 / 3.26 °C`, Combined `2.41 / 2.46 °C` at `64×64 / 8×8`) | 215,373 | `4af7f68e00b239b48b0ef4412bceb2cb1b50c4892b372899cb3ab46dae4baa9f` |
| `conus_pond_geometries_8x8.npz` | Consensus `8×8` sub-grid pond masks, train-only (`<= 2023`, CEMS `hybrid_tau`) PDE plume anomalies, flow potentials & bias calibrations (93 CONUS complexes + 4 `64×64` showcase lakes) | 168,975 | `ace1faa59b0154029acf44d4cc9d24c8e1c5fa4e40faa9fda21fbc8ab0972072` |
