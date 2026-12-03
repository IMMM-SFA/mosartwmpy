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
