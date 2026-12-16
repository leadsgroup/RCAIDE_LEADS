# RCAIDE/Library/Methods/Powertrain/Modulators/Inverter/compute_power_drawn_by_inverter.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from .compute_inverter_performance  import compute_power_in_from_power_out

# ----------------------------------------------------------------------------------------------------------------------
#  compute_power_drawn_by_inverter
# ----------------------------------------------------------------------------------------------------------------------
def compute_power_drawn_by_inverter(propulsor,conditions):
    """
    Electrical power that the inverter of a propulsor draws to drive the motor.

    Parameters
    ----------
    propulsor : RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor
        Propulsor with a motor and the inverter that drives it, in propulsor.inverter
    conditions : RCAIDE.Framework.Mission.Common.Conditions
        Flight conditions, with the voltage and current of the motor

    Returns
    -------
    electrical_power : array
        Power drawn by the inverter from the bus or buses of the propulsor [W]

    Notes
    -----
    The inverter delivers the motor's electrical power, its voltage times its current, and draws that power over
    its efficiency (see compute_power_in_from_power_out).
    """
    motor_conditions    = conditions.energy.converters[propulsor.motor.tag]
    inverter_conditions = conditions.energy.modulators[propulsor.inverter.tag]

    inverter_conditions.outputs.current          = motor_conditions.inputs.current
    inverter_conditions.outputs.power.electrical = motor_conditions.inputs.voltage * motor_conditions.inputs.current
    compute_power_in_from_power_out(propulsor.inverter,conditions)
    return inverter_conditions.inputs.power.electrical
