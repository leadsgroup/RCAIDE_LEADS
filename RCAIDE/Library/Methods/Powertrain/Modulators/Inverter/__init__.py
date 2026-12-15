# RCAIDE/Library/Methods/Powertrain/Modulators/Inverter/__init__.py
"""
Collection of methods for analyzing the inverters that drive electric motors. An inverter sets the voltage at
the motor from the throttle and draws from its electrical bus the power it delivers divided by its efficiency.
A motor with several winding sets has one inverter on each, and the methods here divide the motor's power
among them.

See Also
--------
RCAIDE.Library.Components.Powertrain.Modulators.Inverter
RCAIDE.Library.Components.Powertrain.Converters.DC_Motor
"""
from .append_inverter_conditions    import append_inverter_conditions
from .compute_inverter_power_shares import compute_inverter_power_shares
from .find_inverter_bus             import find_inverter_bus
from .compute_inverter_performance  import compute_inverter_performance
from .compute_inverter_performance  import compute_voltage_out_from_throttle
from .compute_inverter_performance  import compute_power_in_from_power_out
from .compute_motor_voltage_from_inverters import compute_motor_voltage_from_inverters
from .compute_power_drawn_by_inverters     import compute_power_drawn_by_inverters
