"""Sub-grid cooling-pond physics, ``ThermalPondOperator``, and optional river-heat coupling."""

from mosartwmpy.thermal_pond.feedback import apply_thermal_evaporation_feedback_numba
from mosartwmpy.thermal_pond.fleet import ThermalFleet, load_thermal_fleet
from mosartwmpy.thermal_pond.forcing import ThermalForcingLoader
from mosartwmpy.thermal_pond.model import ThermalPondModel
from mosartwmpy.thermal_pond.pond import (
    initialize_pond_temperatures_numba,
    solve_pond_steady_equilibrium_scalar,
    step_cooling_ponds_numba,
)
from mosartwmpy.thermal_pond.river import (
    RiverDAGTopology,
    build_river_dag_topology,
    route_river_temperature_numba,
)
from mosartwmpy.thermal_pond.thermodynamics import (
    BOWEN_MMHG_PER_C,
    CP_WATER_J_KG_K,
    HPA_TO_MMHG,
    KPA_TO_INHG,
    LATENT_HEAT_VAP_J_KG,
    RHO_WATER_KG_M3,
    STEFAN_BOLTZMANN_W_M2_K4,
    WATER_ALBEDO,
    WATER_EMISSIVITY,
    brady_wind_function_w_m2_mmhg,
    condenser_pressure_inhg_scalar,
    dew_point_c,
    edinger_surface_exchange_grid,
    edinger_surface_exchange_scalar,
    evaporative_heat_fraction_scalar,
    forced_evaporation_m3s_scalar,
    rankine_condenser_dispatch_scalar,
    ryan_harleman_k_s_eff_scalar,
    sat_vapor_pressure_hpa,
    sat_vapor_pressure_slope_hpa_per_c,
    wet_bulb_stull_c,
)

__all__ = [
    "BOWEN_MMHG_PER_C",
    "CP_WATER_J_KG_K",
    "HPA_TO_MMHG",
    "KPA_TO_INHG",
    "LATENT_HEAT_VAP_J_KG",
    "RHO_WATER_KG_M3",
    "STEFAN_BOLTZMANN_W_M2_K4",
    "WATER_ALBEDO",
    "WATER_EMISSIVITY",
    "RiverDAGTopology",
    "ThermalFleet",
    "ThermalForcingLoader",
    "ThermalPondModel",
    "apply_thermal_evaporation_feedback_numba",
    "brady_wind_function_w_m2_mmhg",
    "build_river_dag_topology",
    "condenser_pressure_inhg_scalar",
    "dew_point_c",
    "edinger_surface_exchange_grid",
    "edinger_surface_exchange_scalar",
    "evaporative_heat_fraction_scalar",
    "forced_evaporation_m3s_scalar",
    "initialize_pond_temperatures_numba",
    "load_thermal_fleet",
    "rankine_condenser_dispatch_scalar",
    "route_river_temperature_numba",
    "ryan_harleman_k_s_eff_scalar",
    "sat_vapor_pressure_hpa",
    "sat_vapor_pressure_slope_hpa_per_c",
    "solve_pond_steady_equilibrium_scalar",
    "step_cooling_ponds_numba",
    "wet_bulb_stull_c",
]
