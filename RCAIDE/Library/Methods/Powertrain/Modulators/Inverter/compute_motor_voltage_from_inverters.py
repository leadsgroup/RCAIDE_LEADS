# RCAIDE/Library/Methods/Powertrain/Modulators/Inverter/compute_motor_voltage_from_inverters.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from .compute_inverter_power_shares import compute_inverter_power_shares
from .compute_inverter_performance  import compute_voltage_out_from_throttle
from .find_inverter_bus             import find_inverter_bus

# ----------------------------------------------------------------------------------------------------------------------
#  compute_motor_voltage_from_inverters
# ----------------------------------------------------------------------------------------------------------------------
def compute_motor_voltage_from_inverters(propulsor,state,network):
    """
    Voltage that the inverters of a propulsor apply to its motor.

    Parameters
    ----------
    propulsor : RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor
        Propulsor with the inverters that drive its motor, in propulsor.inverters
    state : RCAIDE.Framework.Mission.Common.State
        Mission segment state, with the throttle of the propulsor and the voltage of each bus
    network : RCAIDE.Framework.Networks.Network
        The network the propulsor belongs to

    Returns
    -------
    motor_voltage : array
        Voltage at the motor [V]
    throttle : array
        Throttle held between zero and one [-]

    Notes
    -----
    Each inverter applies the throttled voltage of its bus to its winding set. The motor is taken as one machine at
    the mean of those voltages, weighted by the share of its power that each inverter delivers. Sets the throttle,
    power_share, inputs.voltage and outputs.voltage of each inverter.

    **Major Assumptions**
        * The winding sets of the motor are identical, and the voltages of their buses are close
    """
    conditions                 = state.conditions
    shares, total_availability = compute_inverter_power_shares(propulsor.inverters)
    motor_voltage              = 0.0
    for inverter, share in zip(propulsor.inverters, shares):
        inverter_conditions                = conditions.energy.modulators[inverter.tag]
        bus_tag                            = find_inverter_bus(inverter, propulsor, network)
        inverter_conditions.inputs.voltage = conditions.energy.distributors[bus_tag].voltage
        inverter_conditions.throttle       = conditions.energy.propulsors[propulsor.tag].throttle
        inverter_conditions.power_share    = share * state.ones_row(1)
        compute_voltage_out_from_throttle(inverter,conditions)
        motor_voltage                      = motor_voltage + share * inverter_conditions.outputs.voltage
        throttle                           = inverter_conditions.throttle
    return motor_voltage, throttle
