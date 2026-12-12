from typing import List


class IO:
    """Tracks supported model input and output variables."""

    FLOAT = 'float'
    FLOAT64 = 8
    STATE = 'state'
    GRID = 'grid'

    class Variable:
        """Represents a model input/output variable and associated metadata."""

        def __init__(
            self,
            standard_name: str,
            variable: str,
            variable_type: str,
            variable_item_size: int,
            variable_class: str,
            units: str
        ):
            self.standard_name: str = standard_name
            self.variable: str = variable
            self.variable_type: str = variable_type
            self.variable_item_size: int = variable_item_size
            self.variable_class: str = variable_class
            self.units: str = units

    inputs: List[Variable] = [
        Variable(
            standard_name='surface_runoff_flux',
            variable='hillslope_surface_runoff',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='mm s-1',
        ),
        Variable(
            standard_name='subsurface_runoff_flux',
            variable='hillslope_subsurface_runoff',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='mm s-1',
        ),
        Variable(
            standard_name='demand_flux',
            variable='grid_cell_demand_rate',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='m3 s-1',
        ),
    ]

    outputs: List[Variable] = [
        Variable(
            standard_name='outgoing_water_volume_transport_along_river_channel',
            variable='runoff_land',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='m3 s-1'
        ),
        Variable(
            standard_name='incoming_water_volume_transport_along_river_channel',
            variable='channel_inflow_upstream',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='m3 s-1'
        ),
        Variable(
            standard_name='surface_water_amount',
            variable='storage',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='m3'
        ),
        Variable(
            standard_name='reservoir_water_amount',
            variable='reservoir_storage',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='m3'
        ),
        Variable(
            standard_name='supply_water_amount',
            variable='grid_cell_supply',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='m3/s'
        ),
        Variable(
            standard_name='deficit_water_amount',
            variable='grid_cell_deficit',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='m3'
        ),
    ]

    thermal_pond_inputs: List[Variable] = [
        Variable(
            standard_name='air_temperature',
            variable='air_temperature_c',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='degC',
        ),
        Variable(
            standard_name='relative_humidity',
            variable='relative_humidity_pct',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='%',
        ),
        Variable(
            standard_name='wind_speed',
            variable='wind_speed_ms',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='m s-1',
        ),
        Variable(
            standard_name='shortwave_radiation',
            variable='shortwave_radiation_wm2',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='W m-2',
        ),
    ]

    thermal_pond_outputs: List[Variable] = [
        Variable(
            standard_name='surface_equilibrium_temperature',
            variable='equilibrium_temperature_c',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='degC',
        ),
        Variable(
            standard_name='cooling_pond_bulk_temperature',
            variable='pond_bulk_temperature_c',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='degC',
        ),
        Variable(
            standard_name='cooling_pond_intake_temperature',
            variable='pond_intake_temperature_c',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='degC',
        ),
        Variable(
            standard_name='cooling_pond_hotspot_temperature',
            variable='pond_hotspot_temperature_c',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='degC',
        ),
        Variable(
            standard_name='thermoelectric_rejected_heat_flux',
            variable='thermal_heat_rejected_mwth',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='MWth',
        ),
        Variable(
            standard_name='thermoelectric_power_derate',
            variable='thermal_power_derate_mw',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='MWe',
        ),
        Variable(
            standard_name='thermoelectric_evaporative_water_loss',
            variable='thermal_evaporative_loss_m3s',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='m3 s-1',
        ),
        Variable(
            standard_name='thermoelectric_tripped_capacity',
            variable='thermal_tripped_capacity_mw',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='MWe',
        ),
    ]

    river_heat_outputs: List[Variable] = [
        Variable(
            standard_name='river_water_temperature',
            variable='channel_water_temperature_c',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='degC',
        ),
        Variable(
            standard_name='reservoir_water_temperature',
            variable='reservoir_water_temperature_c',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='degC',
        ),
        Variable(
            standard_name='river_thermal_heat_injection',
            variable='river_heat_injection_mwth',
            variable_type=FLOAT,
            variable_item_size=FLOAT64,
            variable_class=STATE,
            units='MWth',
        ),
    ]
