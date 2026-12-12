mosartwmpy.thermal_pond API
===========================

The ``mosartwmpy.thermal_pond`` extension couples sub-grid thermoelectric cooling-pond physics,
``ThermalPondOperator`` v2 (Landsat 8/9 + ECOSTRESS diurnal neural operator), Rankine condenser
backpressure and safety trips, and exact mass-conserving two-way forced evaporation feedback into
``mosartwmpy`` (without implementing 1D river-network water temperature routing).

For architecture, configuration reference, BMI variables, and end-to-end tutorials, see
:doc:`THERMAL_POND` and :doc:`THERMAL_STORYLINE`.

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
