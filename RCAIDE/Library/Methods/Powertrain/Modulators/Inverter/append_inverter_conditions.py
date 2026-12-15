# RCAIDE/Library/Methods/Powertrain/Modulators/Inverter/append_inverter_conditions.py
#
# Created:  Dec 2026, M. Clarke

from RCAIDE.Framework.Mission.Common     import   Conditions

# ----------------------------------------------------------------------------------------------------------------------
#  append_inverter_conditions
# ----------------------------------------------------------------------------------------------------------------------
def append_inverter_conditions(inverter,segment):
    """
    Adds the conditions of an inverter to a mission segment.

    Parameters
    ----------
    inverter : RCAIDE.Library.Components.Powertrain.Modulators.Inverter
        The inverter
    segment : RCAIDE.Framework.Mission.Segments.Segment
        The mission segment

    Returns
    -------
    None

    Notes
    -----
    Creates, in segment.state.conditions.energy.modulators[inverter.tag]:
        - throttle : throttle setting [-]
        - power_share : share of the motor's electrical power delivered by this inverter [-]
        - current_margin : one minus the bus-side current over the inverter's rating [-]
        - inputs : voltage [V], current [A] and power [W] on the bus side
        - outputs : voltage [V], current [A] and power [W] on the motor side; power.thermal is the heat rejected
    """

    ones_row    = segment.state.ones_row
    segment.state.conditions.energy.modulators[inverter.tag]                           = Conditions()
    segment.state.conditions.energy.modulators[inverter.tag].throttle                  = 0. * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].power_share               = 0. * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].current_margin            = 0. * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].inputs                    = Conditions()
    segment.state.conditions.energy.modulators[inverter.tag].inputs.power              = Conditions()
    segment.state.conditions.energy.modulators[inverter.tag].inputs.voltage            = 0. * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].inputs.current            = 0. * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].inputs.power.propulsive   = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].inputs.power.mechanical   = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].inputs.power.electrical   = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].inputs.power.chemical     = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].inputs.power.pneumatic    = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].inputs.power.hydraulic    = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].inputs.power.thermal      = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].outputs                   = Conditions()
    segment.state.conditions.energy.modulators[inverter.tag].outputs.voltage           = 0. * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].outputs.current           = 0. * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].outputs.power             = Conditions()
    segment.state.conditions.energy.modulators[inverter.tag].outputs.power.propulsive  = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].outputs.power.mechanical  = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].outputs.power.electrical  = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].outputs.power.chemical    = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].outputs.power.pneumatic   = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].outputs.power.hydraulic   = 0 * ones_row(1)
    segment.state.conditions.energy.modulators[inverter.tag].outputs.power.thermal     = 0 * ones_row(1)

    return
