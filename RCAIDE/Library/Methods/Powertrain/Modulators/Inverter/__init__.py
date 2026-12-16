# RCAIDE/Library/Methods/Powertrain/Modulators/Inverter/__init__.py
"""
Collection of methods for analyzing the inverters that drive electric motors. An inverter sets the voltage at
the motor from the throttle and draws from its electrical bus the power it delivers divided by its efficiency.
A motor fed by several buses draws from each the fraction set by its propulsor's distributor_power_fractions.

See Also
--------
RCAIDE.Library.Components.Powertrain.Modulators.Inverter
RCAIDE.Library.Components.Powertrain.Converters.DC_Motor
"""
from .append_inverter_conditions          import append_inverter_conditions
from .compute_inverter_performance        import compute_inverter_performance
from .compute_inverter_performance        import compute_voltage_out_from_throttle
from .compute_inverter_performance        import compute_power_in_from_power_out
from .compute_motor_voltage_from_inverter import compute_motor_voltage_from_inverter
from .compute_power_drawn_by_inverter     import compute_power_drawn_by_inverter
