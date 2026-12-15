# RCAIDE/Library/Methods/Powertrain/Modulators/Inverter/compute_power_drawn_by_inverters.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from .compute_inverter_performance  import compute_power_in_from_power_out

# ----------------------------------------------------------------------------------------------------------------------
#  compute_power_drawn_by_inverters
# ----------------------------------------------------------------------------------------------------------------------
def compute_power_drawn_by_inverters(propulsor,conditions):
    """
    Electrical power that the inverters of a propulsor draw from their buses to drive its motor.

    Parameters
    ----------
    propulsor : RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor
        Propulsor with a motor and the inverters that drive it, in propulsor.inverters
    conditions : RCAIDE.Framework.Mission.Common.Conditions
        Flight conditions, with the voltage and current of the motor and the power_share of each inverter

    Returns
    -------
    electrical_power : array
        Power drawn from the buses by all the inverters of the propulsor [W]

    Notes
    -----
    The motor's electrical power, its voltage times its current, is divided among the inverters by their shares.
    Each inverter draws its part over its efficiency (see compute_power_in_from_power_out).
    """
    motor_conditions = conditions.energy.converters[propulsor.motor.tag]
    motor_power      = motor_conditions.inputs.voltage * motor_conditions.inputs.current
    electrical_power = 0.0
    for inverter in propulsor.inverters:
        inverter_conditions                          = conditions.energy.modulators[inverter.tag]
        inverter_conditions.outputs.power.electrical = inverter_conditions.power_share * motor_power
        inverter_conditions.outputs.current          = inverter_conditions.power_share * motor_conditions.inputs.current
        compute_power_in_from_power_out(inverter,conditions)
        electrical_power                             = electrical_power + inverter_conditions.inputs.power.electrical
    return electrical_power
