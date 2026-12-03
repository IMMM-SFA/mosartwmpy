# Provenance Manifest — `mosartwmpy/heat/data/`

All files in this directory are derived from the cryptographically verified FAIR archive in
`thermal` (branch `feat/thermal-redesign-feasibility`, commit `45f7ef2`), built from Catalyst
Cooperative PUDL `v2026.11.0` (U.S. EIA-860/923, 2018–2025), U.S. NRC daily reactor power reports,
Open-Meteo ERA5 hourly meteorology (2018–2025), and Planetary Computer Landsat 8/9 Collection 2 L2.

| File | Description | Size (bytes) | SHA-256 |
|---|---|---:|---|
| `conus_pond_complexes.csv` | 94 physical CONUS cooling-pond complexes (27 states, Landsat-reconciled areas) | 38,882 | `d4fdbcb64a578a119017b22d45bc1fa1cf11fd7fc4a78db5294b3d897859f87f` |
| `conus_plant_catalog.csv` | 99 CONUS cooling-pond power plants (88 active = 97.82 GW, 11 retired = 6.82 GW) | 42,067 | `83b593780c7b39004a095d4450b6ec81e25b5baffbe8ad6b21d94e9bcf9bb651` |
| `conus_jja_p95_heatwave_met.csv` | 2018–2025 JJA 72-hr p95 heatwave & JJA mean ERA5 meteorology for all 94 complexes | 18,593 | `90c85354419637bcf53f27d55e5b6f9c2970cb82f65138e7583300ead43cd275` |
| `geothermal_conus_27k.pt` | Pretrained 27,704-param CONUS `GeoThermalOperator` (2018–2023 train; 2024–2025 holdout `1.79 °C` @ 64×64, `1.81 °C` @ 8×8) | 207,471 | `546412afa6beefea1292e17b04e86b3d2f24d13c861fec25296e6b16a088a601` |
| `conus_pond_geometries_8x8.npz` | Consensus 8×8 sub-grid pond masks, PDE plume anomalies & flow potentials (91 CONUS complexes + 4 64×64 showcases) | 166,659 | `b849eaf40b1eca4e41eaf636fb41dcd96b3a1e9354850b9be97acd793769b9ea` |
| `river_gno_illinois.pt` | Pretrained Upper Illinois `RiverThermalGNO` (2021–2023 train; 2024–2025 holdout `0.56 / 0.56 / 0.70 °C` RMSE, $R^2=0.995\text{–}0.997$) | 10,261 | `53ee48968dc353e3b1511b39948691af6598c9d5509e1fccfc3c0d10acdd8217` |
| `illinois_usgs_validation_2024.csv` | Summer 2024 daily observed USGS Illinois River cascade, ERA5, & GNO predictions | 21,597 | `0a8aa362491d23f0b3ac71d387587629001402a415e1a6ec3810fa64a18b2b87` |
