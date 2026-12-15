# RCAIDE/Library/Methods/Powertrain/Modulators/Inverter/compute_inverter_performance.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  compute_voltage_out_from_throttle
# ----------------------------------------------------------------------------------------------------------------------
def compute_voltage_out_from_throttle(inverter,conditions):
    """
    Voltage that an inverter applies to the motor, from the throttle and the voltage of its bus.

    Parameters
    ----------
    inverter : RCAIDE.Library.Components.Powertrain.Modulators.Inverter
        The inverter
    conditions : RCAIDE.Framework.Mission.Common.Conditions
        Flight conditions, with in conditions.energy.modulators[inverter.tag]:
            - throttle : throttle setting [-]
            - inputs.voltage : voltage of the bus that feeds the inverter [V]

    Returns
    -------
    None

    Notes
    -----
    Sets outputs.voltage = throttle * inputs.voltage, with the throttle held between zero and one: an inverter
    cannot apply more than the voltage of its bus.

    **Major Assumptions**
        * The fundamental of the motor voltage is proportional to the throttle (linear modulation)
    """
    inverter_conditions = conditions.energy.modulators[inverter.tag]
    eta                 = inverter_conditions.throttle * 1.0
    eta[eta<=0.0]       = 0.0
    eta[eta>=1.0]       = 1.0

    inverter_conditions.outputs.voltage = eta * inverter_conditions.inputs.voltage
    inverter_conditions.throttle        = eta
    return

# ----------------------------------------------------------------------------------------------------------------------
#  compute_power_in_from_power_out
# ----------------------------------------------------------------------------------------------------------------------
def compute_power_in_from_power_out(inverter,conditions):
    """
    Power and current that an inverter draws from its bus, from the power it delivers to the motor.

    Parameters
    ----------
    inverter : RCAIDE.Library.Components.Powertrain.Modulators.Inverter
        The inverter, with the attributes:
            - efficiency : float
                Power delivered over power drawn [-]
            - maximum_current : float or None
                Continuous current rating on the bus side [A]
            - availability : float
                Fraction of the inverter in service [-]
    conditions : RCAIDE.Framework.Mission.Common.Conditions
        Flight conditions, with in conditions.energy.modulators[inverter.tag]:
            - inputs.voltage : voltage of the bus that feeds the inverter [V]
            - outputs.power.electrical : power delivered to the motor [W]

    Returns
    -------
    None

    Notes
    -----
    Sets, in conditions.energy.modulators[inverter.tag]:
        - inputs.power.electrical = outputs.power.electrical / efficiency
        - inputs.current = inputs.power.electrical / inputs.voltage
        - outputs.power.thermal = inputs.power.electrical - outputs.power.electrical, the heat rejected
        - current_margin = 1 - inputs.current / (availability * maximum_current), when the inverter has a rating

    The current is not limited: a flight condition that asks for more than the rating gives a negative margin.
    """
    inverter_conditions = conditions.energy.modulators[inverter.tag]
    power_out           = inverter_conditions.outputs.power.electrical
    power_in            = power_out / inverter.efficiency

    inverter_conditions.inputs.power.electrical = power_in
    inverter_conditions.inputs.current          = power_in / inverter_conditions.inputs.voltage
    inverter_conditions.outputs.power.thermal   = power_in - power_out
    if inverter.maximum_current is not None:
        inverter_conditions.current_margin      = 1.0 - inverter_conditions.inputs.current / (inverter.availability * inverter.maximum_current)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  compute_inverter_performance
# ----------------------------------------------------------------------------------------------------------------------
def compute_inverter_performance(inverter,state):
    """
    Performance of an inverter from its throttle, the voltage of its bus and the power it delivers.

    Parameters
    ----------
    inverter : RCAIDE.Library.Components.Powertrain.Modulators.Inverter
        The inverter
    state : RCAIDE.Framework.Mission.Common.State
        Mission segment state, with in state.conditions.energy.modulators[inverter.tag]:
            - throttle : throttle setting [-]
            - inputs.voltage : voltage of the bus that feeds the inverter [V]
            - outputs.power.electrical : power delivered to the motor [W]

    Returns
    -------
    inputs : Conditions
        Voltage, current and power on the bus side
    outputs : Conditions
        Voltage, current and power on the motor side
    stored_results_flag : bool
        True, the results of this inverter can be reused by an identical one
    stored_modulator_tag : str
        Tag of this inverter

    See Also
    --------
    compute_voltage_out_from_throttle
    compute_power_in_from_power_out
    """
    inverter_conditions = state.conditions.energy.modulators[inverter.tag]
    compute_voltage_out_from_throttle(inverter,state.conditions)
    compute_power_in_from_power_out(inverter,state.conditions)
    inverter_conditions.outputs.current = inverter_conditions.outputs.power.electrical / inverter_conditions.outputs.voltage

    stored_results_flag  = True
    stored_modulator_tag = inverter.tag
    return inverter_conditions.inputs, inverter_conditions.outputs, stored_results_flag, stored_modulator_tag
