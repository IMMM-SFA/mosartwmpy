[![test](https://github.com/IMMM-SFA/mosartwmpy/actions/workflows/test.yml/badge.svg)](https://github.com/IMMM-SFA/mosartwmpy/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/IMMM-SFA/mosartwmpy/branch/main/graph/badge.svg?token=IPOY8984MB)](https://codecov.io/gh/IMMM-SFA/mosartwmpy)
[![DOI](https://joss.theoj.org/papers/10.21105/joss.03221/status.svg)](https://doi.org/10.21105/joss.03221)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.4653488.svg)](https://doi.org/10.5281/zenodo.4653488)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/mosartwmpy)](https://pypi.org/project/mosartwmpy/)


## mosartwmpy

`mosartwmpy` is a python translation of MOSART-WM, a model for water routing and reservoir management written in Fortran. The original code can be found at [IWMM](https://github.com/IMMM-SFA/iwmm) and [E3SM](https://github.com/E3SM-Project/E3SM), in which MOSART is the river routing component of a larger suite of earth-science models. The motivation for rewriting is largely for developer convenience -- running, debugging, and adding new capabilities were becoming increasingly difficult due to the complexity of the codebase and lack of familiarity with Fortran. This version aims to be intuitive, lightweight, and well documented, while still being highly interoperable.
For a quick start, check out the [Jupyter notebook tutorial](https://github.com/IMMM-SFA/mosartwmpy/blob/main/notebooks/tutorial.ipynb)!

## getting started

Ensure you have Python v3.10 - v3.12 (consider using a [virtual environment](https://github.com/pyenv/pyenv), see the docs [here](https://mosartwmpy.readthedocs.io/en/latest/virtualenv.html) for a brief tutorial), then install `mosartwmpy` with:
```shell
pip install mosartwmpy
```

Alternatively, install via conda with:
```shell
conda install -c conda-forge mosartwmpy
```

#### installing from source

To work from the latest code, or to make changes of your own, clone the repository and install it:

```shell
git clone https://github.com/IMMM-SFA/mosartwmpy.git
cd mosartwmpy
pip install .
```

For development, install in editable mode along with the `dev` extras, which add the build, docs, and [pre-commit](https://pre-commit.com) tooling:

```shell
pip install -e ".[dev]"
pre-commit install
```

`pre-commit install` registers the git hooks defined in `.pre-commit-config.yaml`, which run the `ruff` and `black` code formatters before you commit.

An editable install lets you run the tests and validation described under "testing and validation" from the repository root against your working copy.

Download a sample input dataset spanning May 1981 by running the following and selecting option `1` for "tutorial". This will download and unpack the inputs to your current directory. Optionally specify a path to download and extract to instead of the current directory.

```shell
python -m mosartwmpy.download
```

The datasets are hosted publicly on Zenodo and MSD-LIVE; no account or credentials are required.

Settings are defined by the merger of the `mosartwmpy/config_defaults.yaml` and a user specified file which can override any of the default settings. Create a `config.yaml` file that defines your simulation (if you chose an alternate download directory in the step above, you will need to update the paths to point at your data):

> `config.yaml`
> ```yaml
> simulation:
>   name: tutorial
>   start_date: 1981-05-24
>   end_date: 1981-05-26
>
> grid:
>   path: ./input/domains/mosart_conus_nldas_grid.nc
>
> runoff:
>   read_from_file: true
>   path: ./input/runoff/runoff_1981_05.nc
>
> water_management:
>   enabled: true
>   demand:
>     read_from_file: true
>     path: ./input/demand/demand_1981_05.nc
>     # optional return-flow mode (off by default); see "return flow" below
>     # return_flow_enabled: true
>     # irrigation_first_mask_path: ./input/shared/wmpy_irrigation_first_mask.nc
>   reservoirs:
>     enable_istarf: true
>     parameters:
>       # netCDF, parquet, or csv; see "reservoir parameter file formats" below
>       path: ./input/reservoirs/reservoirs.nc
>     # optional starting storage; see "initial reservoir storage" below
>     # initial_storage:
>     #   path: ./input/reservoirs/initial_storage.csv
>     dependencies:
>       path: ./input/reservoirs/dependency_database.parquet
>     streamflow:
>       path: ./input/reservoirs/mean_monthly_reservoir_flow.parquet
>     demand:
>       path: ./input/reservoirs/mean_monthly_reservoir_demand.parquet
> ```

`mosartwmpy` implements the [Basic Model Interface](https://csdms.colorado.edu/wiki/BMI) defined by the CSDMS, so driving it should be familiar to those accustomed to the BMI. To launch the simulation, open a python shell and run the following:

```python
from mosartwmpy import Model

# path to the configuration yaml file
config_file = 'config.yaml'

# initialize the model
mosart_wm = Model()
mosart_wm.initialize(config_file)

# advance the model one timestep
mosart_wm.update()

# advance until the `simulation.end_date` specified in config.yaml
mosart_wm.update_until(mosart_wm.get_end_time())
```

## model input

Input for `mosartwmpy` consists of many files defining the characteristics of the discrete grid, the river network, surface and subsurface runoff, water demand, and dams/reservoirs.
Currently, the gridded data is expected to be provided at the same spatial resolution.
`simulation.start_date` and `simulation.end_date` are inclusive calendar dates (`YYYY-MM-DD`, interpreted as naive UTC): the simulation begins at `start_date 00:00:00` and `update_until()` advances through the end of `end_date` (`23:59:59`, i.e. up to `00:00:00` of the following day).
Runoff input can be provided at any time resolution; each timestep (`[t, t + timestep)`) selects the runoff record at the closest timestamp at or before `t`.
Currently, demand input is read monthly at the start of the simulation and on the first of each month, and also pads to the closest timestamp at or before `t`.
Daily output files aggregate across all timesteps of each calendar day `D` and record the daily value under timestamp `D 00:00:00`.

Dams/reservoirs require four different input files: the physical characteristics, the average monthly flow expected during the simulation period, the average monthly demand expected during the simulation period, and a database mapping each GRanD ID to grid cell IDs allowed to extract water from it.
These dam/reservoir input files can be generated from raw GRanD data, raw elevation data, and raw ISTARF data using the [provided utility](https://github.com/IMMM-SFA/mosartwmpy/blob/main/mosartwmpy/utilities/CREATE_GRAND_PARAMETERS.md).
The best way to understand the expected format of the input files is to examine the sample inputs provided by the download utility: `python -m mosartwmpy.download`.

#### reservoir parameter file formats

The reservoir parameter file holds static values with only a reservoir dimension, so it can be provided as netCDF (`.nc`), Parquet (`.parquet`), or CSV (`.csv`).
The format is chosen from the file extension. Parquet and CSV are easier to inspect and edit by hand:

> ```yaml
> water_management:
>   reservoirs:
>     parameters:
>       path: ./input/reservoirs/reservoirs.parquet
> ```

#### minimum reservoir storage

Reservoirs will not release water below a minimum (dead) storage. Provide a per-reservoir value in a `CAP_MIN` column, in million m<sup>3</sup> like `CAP_MCM`:

> ```yaml
> water_management:
>   reservoirs:
>     parameters:
>       # column holding the minimum storage; defaults to CAP_MIN
>       minimum_storage_variable: CAP_MIN
> ```

Reservoirs with no value, and files with no such column, fall back to 10% of storage capacity, which was the behavior before this field existed. A `CAP_MIN` of zero or below is treated as no value rather than as a real zero floor, so such a reservoir also gets the 10% default instead of being allowed to draw down to empty.
ISTARF release rules keep their fitted normal operating range relative to storage capacity and cap each day's release at the active storage above `CAP_MIN` plus daily inflow, so an ISTARF reservoir whose rule or `release_min` overshoots drains to `CAP_MIN` over the day (and releases nothing while below `CAP_MIN` until daily inflow covers the shortfall) rather than freezing above the floor during subdaily regulation.

#### initial reservoir storage

Starting reservoir storage defaults to 90% of capacity. To set it explicitly, point at a Parquet or CSV file with a `CAP_INIT` column in million m<sup>3</sup>, joined on either `GRAND_ID` or `GRID_CELL_INDEX`:

> ```yaml
> water_management:
>   reservoirs:
>     initial_storage:
>       path: ./input/reservoirs/initial_storage.csv
> ```

Values are optional per reservoir; any reservoir absent from the file, or with a blank `CAP_INIT`, falls back to 90% of capacity.

#### multi-file input

To use multi-file demand or runoff input, use year/month/day placeholders in the file path options like so:
* If your files look like `runoff-1999.nc`, use `runoff-{Y}.nc` as the path
* If your files look like `runoff-1999-02.nc`, use `runoff-{Y}-{M}.nc` as the path
* If your files look like `runoff-1999-02-03`, use `runoff-{Y}-{M}-{D}.nc` as the path, but be sure to provide files for leap days as well!

#### return flow

By default demand is provided as a single total-withdrawal field and all supplied water is treated as consumed. Enabling return flow instead routes the unconsumed portion of each withdrawal back into the water system: the met, unconsumed portion of irrigation withdrawal returns to the soil column (hillslope subsurface runoff) and the met, unconsumed portion of nonirrigation withdrawal returns to the channel. Unmet consumptive demand accumulates in per-sector deficit output variables.

To enable it, set `water_management.demand.return_flow_enabled: true` and provide a demand file with four disaggregated fields instead of the single total field: `irrigation_withdrawal`, `irrigation_consumption`, `nonirrigation_withdrawal`, and `nonirrigation_consumption` (the field names are configurable under `water_management.demand`).

`water_management.demand.irrigation_first_mask_path` optionally points at a mask file (e.g. `wmpy_irrigation_first_mask.nc`) whose grid cells marked `1` meet irrigation demand before nonirrigation, and cells marked `0` meet nonirrigation demand first. If no mask is supplied, every cell defaults to nonirrigation-first.


## model output

By default, key model variables are output on a monthly basis at a daily averaged resolution to `./output/<simulation name>/<simulation name>_<year>_<month>.nc`. See the configuration file for examples of how to modify the outputs, and the `./mosartwmpy/state/state.py` file for state variable names.

Alternatively, certain model outputs deemed most important can be accessed using the BMI interface methods. For example:
```python
from mosartwmpy import Model

mosart_wm = Model()
mosart_wm.initialize()

# get a list of model output variables
mosart_wm.get_output_var_names()

# get the flattened numpy.ndarray of values for an output variable
supply = mosart_wm.get_value_ptr('supply_water_amount')
```


## subdomains

To simulate only a subset of basins (defined here as a collection of grid cells that share the same outlet cell),
use the configuration option `grid -> subdomain` (see example below) and provide a list of latitude/longitude
coordinate pairs representing each basin of interest (any single coordinate pair within the basin). For example, to
simulate only the Columbia River basin and the Lake Washington regions, one could enter the coordinates for Portland and
Seattle:

> `config.yaml`
> ```yaml
> grid:
>   subdomain:
>     - 47.6062,-122.3321
>     - 45.5152,-122.6784
>   unmask_output: true
> ```

By default, the output files will still store empty NaN-like values for grid cells outside the subdomain, but
for even faster simulations and smaller output files set the `grid -> unmask_output` option to `false`. Disabling
this option causes the output files to only store values for grid cells within the subdomain. These smaller files
will likely take extra processing to effectively interoperate with other models.


## visualization

`Model` instances can plot the current value of certain input and output variables (those available from `Model.get_output_var_name` and `Model.get_input_var_names`):

```python
from mosartwmpy import Model
config_file = 'config.yaml'
mosart_wm = Model()
mosart_wm.initialize(config_file)
for _ in range(8):
    mosart_wm.update()

mosart_wm.plot_variable('outgoing_water_volume_transport_along_river_channel', log_scale=True)
```
![River transport](https://github.com/IMMM-SFA/mosartwmpy/raw/main/docs/_static/river_transport.png)

Using provided utility functions, the output of a simulation can be plotted as well.

Plot the storage, inflow, and outflow of a particular GRanD dam:
```python
from mosartwmpy import Model
from mosartwmpy.plotting.plot import plot_reservoir
config_file = 'config.yaml'
mosart_wm = Model()
mosart_wm.initialize(config_file)
mosart_wm.update_until()

plot_reservoir(
    model=mosart_wm,
    grand_id=310,
    start='1981-05-01',
    end='1981-05-31',
)
```
![Grand Coulee](https://github.com/IMMM-SFA/mosartwmpy/raw/main/docs/_static/grand_coulee_1981_05.png)

Plot a particular output variable (as defined in `config.yaml`) over time:
```python
from mosartwmpy import Model
from mosartwmpy.plotting.plot import plot_variable
config_file = 'config.yaml'
mosart_wm = Model()
mosart_wm.initialize(config_file)
mosart_wm.update_until()

plot_variable(
    model=mosart_wm,
    variable='RIVER_DISCHARGE_OVER_LAND_LIQ',
    start='1981-05-01',
    end='1981-05-31',
    log_scale=True,
    cmap='winter_r',
)
```
![River network no tiles](https://github.com/IMMM-SFA/mosartwmpy/raw/main/docs/_static/river_without_tiles_1981_05.png)

If `cartopy`, `scipy`, and `geoviews` are installed, tiles can be displayed along with the plot:
```python
plot_variable(
    model=mosart_wm,
    variable='RIVER_DISCHARGE_OVER_LAND_LIQ',
    start='1981-05-01',
    end='1981-05-31',
    log_scale=True,
    cmap='winter_r',
    tiles='StamenWatercolor'
)
```
![River network with tiles](https://github.com/IMMM-SFA/mosartwmpy/raw/main/docs/_static/river_with_tiles_1981_05.png)

## thermal pond & thermoelectric cooling (`mosartwmpy.thermal_pond`)

`mosartwmpy.thermal_pond` optionally couples U.S. thermoelectric cooling-pond thermodynamics, `ThermalPondOperator` v2 sub-grid 2D plumes, Rankine condenser backpressure & `40 °C` safety-trip modeling, two-way forced evaporative water feedback, and an **opt-in** 1D river & GRanD reservoir heat transport model into `mosartwmpy`:

- **Zero baseline regression:** `thermal_pond.enabled` defaults to `false`, preserving bit-identical hydrology and runtime parity with `mosartwmpy v1.0.0`.
- **Flexible operating modes:**
  - **Pond-Only (`river_heat.enabled: false`, default):** Models cooling ponds, Rankine dispatch, and two-way forced evaporation using local Edinger equilibrium temperature $T_e$ for ambient makeup/flushing water (`7` BMI inputs / `14` outputs; zero river-temperature overhead).
  - **Coupled River Heat + Ponds (`river_heat.enabled: true`, opt-in):** Activates pure-Numba topological 1D river advection, GRanD reservoir thermal buffering, and upstream-to-downstream power-plant plume cascading interacting two-way with cooling ponds (`7` BMI inputs / `17` outputs; add `fleet.enabled: false` for ambient river heat only).
- **Layered architecture:** The Numba thermodynamics, transient Ryan–Harleman cooling-pond, Rankine condenser, two-way evaporation feedback, and optional 1D river-heat kernels require **no additional core dependencies**. Installing the optional `[thermal]` extra (`pip install -e ".[thermal]"`) activates the pretrained 28,064-parameter **`ThermalPondOperator` v2 CEMS** (trained on fused Landsat 8/9 + NASA/JPL ECOSTRESS Collection 2 diurnal imagery with NRC daily nuclear + EPA CAMD hourly CEMS fossil heat input and 40-dim diurnal forcing at `8×8` MOSART sub-grid scale), selected automatically under `pond_model: auto`.
- **Bundled CONUS fleet:** Includes the audited 94-complex / 99-plant CONUS cooling-pond catalog (`84` active complexes, `97.8 GW`), JJA p95 heatwave forcing climatology, `thermal_pond_conus_diurnal_v2_cems.pt`, and `conus_pond_geometries_8x8.npz` under `mosartwmpy/thermal_pond/data/`.

Minimal configuration to enable two-way coupled cooling-pond modeling (with optional river heat):

> `config.yaml`
> ```yaml
> thermal_pond:
>   enabled: true
>   two_way_coupling: true
>   pond_model: auto       # uses ThermalPondOperator v2 when [thermal] is installed, else first_law_transient
>   river_heat:
>     enabled: false       # set true to couple 1D river & GRanD reservoir heat routing with cooling ponds
>   meteorology:
>     format: complex_table
>     path: ~              # loads bundled CONUS JJA p95 heatwave climatology
>     delta_air_temp_c: 4.0
>     wind_multiplier: 0.85
>     runoff_multiplier: 0.75
> ```

To reproduce the **With vs. Without `mosartwmpy.thermal_pond`** storyline figures and narrative report:

```shell
MPLBACKEND=Agg python scripts/generate_thermal_storyline.py \
  --output-dir docs/figures --report-path docs/THERMAL_STORYLINE.md
```

See [docs/THERMAL_POND.md](docs/THERMAL_POND.md) for the complete guide to all operating modes, configuration schema, BMI reference, and 6 end-to-end tutorials, [docs/THERMAL_STORYLINE.md](docs/THERMAL_STORYLINE.md) for the visual storyline report, and [THERMAL_INTEGRATION_PLAN.md](THERMAL_INTEGRATION_PLAN.md) for the milestone tracker & verification matrix.

## model coupling

A common use case for `mosartwmpy` is to run coupled with output from the Community Land Model (CLM). To see an example of how to drive `mosartwmpy` with runoff from a coupled model, check out the [Jupyter notebook tutorial](https://github.com/IMMM-SFA/mosartwmpy/blob/main/notebooks/tutorial.ipynb)!

## testing and validation

Before running the tests or validation, make sure to download the "sample_input" and "validation" datasets using the download utility `python -m mosartwmpy.download`.

To execute the tests, run `./test.sh` or `python -m unittest discover mosartwmpy/tests` from the repository root.

To execute the validation, run a model simulation that includes the years 1981 - 1982, note your output directory, and then run `python -m mosartwmpy.validate` from the repository root. This will ask you for the simulation output directory, think for a moment, and then open a figure with several plots representing the NMAE (Normalized Mean Absolute Error) as a percentage and the spatial sums of several key variables compared between your simulation and the validation scenario. Use these plots to assist you in determining if the changes you have made to the code have caused unintended deviation from the validation scenario. The NMAE should be 0% across time if you have caused no deviations. A non-zero NMAE indicates numerical difference between your simulation and the validation scenario. This might be caused by changes you have made to the code, or alternatively by running a simulation with different configuration or parameters (i.e. larger timestep, fewer iterations, etc). The plots of the spatial sums can assist you in determining what changed and the overall magnitude of the changes.

If you wish to merge code changes that intentionally cause significant deviation from the validation scenario, please work with the maintainers to create a new validation dataset.

#### benchmarking

Changes to the reservoir supply kernel are gated on performance parity, described in [issue #146](https://github.com/IMMM-SFA/mosartwmpy/issues/146). The per-timestep wall time of the changed code must stay within 5% of the baseline at 1 thread and at the machine's full core count on the bundled "sample_input" dataset. To measure this, run `python mosartwmpy/tests/benchmark_parity.py --python python3.12 --uv --interleave` from the repository root. By default it compares `HEAD` against its merge base with `origin/main`, and `--baseline-ref` and `--candidate-ref` select other refs. The `--uv` flag needs [uv](https://docs.astral.sh/uv/) on your PATH and is much faster than pip; drop it to use pip instead. The `--interleave` flag alternates baseline and candidate repeats so that machine drift affects both equally. The script checks out each ref into its own git worktree, builds a virtual environment for each (the two refs may require different dependency pins), downloads the sample input once, and runs warm-up and repeated timed simulations at each thread count. It writes `parity_report.md` with the PASS/FAIL table, thread scaling, and a repeat-to-repeat output comparison to the work directory (`.benchmark` by default). Use `--note "..."` to record what the candidate changes, since output differences between the two refs can only be judged against that. Expect the full run to take on the order of an hour. The model simulations are the bulk of it, so keep the machine otherwise idle while it runs.
