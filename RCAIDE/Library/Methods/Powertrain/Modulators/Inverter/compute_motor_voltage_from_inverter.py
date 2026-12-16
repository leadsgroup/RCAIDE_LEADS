# RCAIDE/Library/Methods/Powertrain/Modulators/Inverter/compute_motor_voltage_from_inverter.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from .compute_inverter_performance  import compute_voltage_out_from_throttle

# ----------------------------------------------------------------------------------------------------------------------
#  compute_motor_voltage_from_inverter
# ----------------------------------------------------------------------------------------------------------------------
def compute_motor_voltage_from_inverter(propulsor,state,network):
    """
    Voltage that the inverter of a propulsor applies to its motor.

    Parameters
    ----------
    propulsor : RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor
        Propulsor with the inverter that drives its motor, in propulsor.inverter
    state : RCAIDE.Framework.Mission.Common.State
        Mission segment state, with the throttle of the propulsor, the voltage of each bus and the fraction of the
        propulsor's power that each bus carries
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
    The inverter sees the voltage of the electrical bus of its propulsor. A propulsor fed by several buses sees the
    mean of their voltages, weighted by the fraction of its power that each bus carries.

    **Major Assumptions**
        * The winding sets of a motor fed by several buses are identical, and the voltages of the buses are close
    """
    conditions           = state.conditions
    propulsor_conditions = conditions.energy.propulsors[propulsor.tag]
    inverter_conditions  = conditions.energy.modulators[propulsor.inverter.tag]

    bus_voltage          = 0.0
    for distributor_tag in propulsor.assigned_distributors[0]:
        if network.distributors[distributor_tag].domain == 'electrical':
            fraction     = propulsor_conditions.distributor_power_fractions[distributor_tag]
            bus_voltage  = bus_voltage + fraction * conditions.energy.distributors[distributor_tag].voltage

    inverter_conditions.inputs.voltage = bus_voltage
    inverter_conditions.throttle       = propulsor_conditions.throttle
    compute_voltage_out_from_throttle(propulsor.inverter,conditions)
    return inverter_conditions.outputs.voltage, inverter_conditions.throttle
