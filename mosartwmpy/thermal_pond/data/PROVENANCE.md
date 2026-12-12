# Provenance Manifest — `mosartwmpy/thermal_pond/data/`

All files in this directory are derived from the cryptographically verified FAIR archive in
[`IMMM-SFA/thermal`](https://github.com/IMMM-SFA/thermal) (branch `feat/thermal-redesign-feasibility`,
commit `d4d3d4d`, PR #1), built from:

- Catalyst Cooperative PUDL `v2026.11.0` (U.S. EIA-860 & EIA-923, 2018–2025)
- U.S. Nuclear Regulatory Commission (NRC) daily reactor power reports (2018–2025)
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
| `thermal_pond_conus_diurnal_v2.pt` | Pretrained 28,064-param CONUS `ThermalPondOperator` v2 (40-dim diurnal forcing; 2018–2023 train = 2,882 scenes; 2024–2025 holdout = 1,090 scenes: Landsat `1.74 / 1.83 °C`, ECOSTRESS `3.18 / 3.30 °C`, Combined `2.40 / 2.50 °C` at `64×64 / 8×8`) | 211,952 | `acc207089f4d17ea631f2a51033b077c80399018f4e0c5b38c7bee50e7d48061` |
| `conus_pond_geometries_8x8.npz` | Consensus `8×8` sub-grid pond masks, train-only (`<= 2023`) PDE plume anomalies, flow potentials & bias calibrations (93 CONUS complexes + 4 `64×64` showcase lakes) | 168,961 | `c87792f8ef8a76e4f8f065bbe85eb903d3c61ba20f07191e84d56fea3f354eb4` |
