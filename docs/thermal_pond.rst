mosartwmpy.thermal_pond API
===========================

The ``mosartwmpy.thermal_pond`` extension couples sub-grid thermoelectric cooling-pond physics,
``ThermalPondOperator`` v2 (Landsat 8/9 + ECOSTRESS + EPA CAMD hourly CEMS diurnal neural
operator), Rankine condenser backpressure and safety trips, exact mass-conserving two-way forced
evaporation feedback, and an **opt-in** 1D river-network & GRanD reservoir heat transport model
(``thermal_pond.river_heat.enabled``) into ``mosartwmpy``.

For operating modes, architecture, configuration reference, BMI variables, and end-to-end tutorials,
see :doc:`THERMAL_POND` and :doc:`THERMAL_STORYLINE`.

ThermalPondModel
----------------

.. automodule:: mosartwmpy.thermal_pond.model
   :members:
   :undoc-members:
   :show-inheritance:

ThermalPondAdapter (Optional ``[thermal]`` Extra)
-------------------------------------------------

.. automodule:: mosartwmpy.thermal_pond.ml_operators
   :members:
   :undoc-members:
   :show-inheritance:

Cooling-Pond Physics & Rankine Dispatch
---------------------------------------

.. automodule:: mosartwmpy.thermal_pond.pond
   :members:
   :undoc-members:

Optional 1D River & GRanD Reservoir Heat Transport
--------------------------------------------------

.. automodule:: mosartwmpy.thermal_pond.river
   :members:
   :undoc-members:
   :show-inheritance:

Thermodynamics Core
-------------------

.. automodule:: mosartwmpy.thermal_pond.thermodynamics
   :members:
   :undoc-members:

Fleet Registry & Grid Snapping
------------------------------

.. automodule:: mosartwmpy.thermal_pond.fleet
   :members:
   :undoc-members:

Meteorological Forcing Loaders
------------------------------

.. automodule:: mosartwmpy.thermal_pond.forcing
   :members:
   :undoc-members:

Two-Way Hydrologic Feedback
---------------------------

.. automodule:: mosartwmpy.thermal_pond.feedback
   :members:
   :undoc-members:
