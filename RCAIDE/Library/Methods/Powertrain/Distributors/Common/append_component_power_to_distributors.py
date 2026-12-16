# RCAIDE/Library/Methods/Powertrain/Distributors/Common/append_component_power_to_distributors.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE

# ----------------------------------------------------------------------------------------------------------------------
#  append_component_power_to_distributors
# ----------------------------------------------------------------------------------------------------------------------
def append_component_power_to_distributors(component, component_conditions, inputs, outputs, state, network):
    """
    Adds the power of a propulsor, system or converter to each distributor it is assigned to.

    Parameters
    ----------
    component : Propulsor, Converter or Systems
        Component whose power is being distributed
    component_conditions : Conditions
        Conditions of that component in the segment state, with:
            - distributor_power_fractions : fraction of its power that each assigned distributor carries [-]
    inputs : Conditions
        Power drawn by the component, by domain [W]
    outputs : Conditions
        Power delivered by the component, by domain [W]
    state : RCAIDE.Framework.Mission.Common.State
        Mission segment state
    network : RCAIDE.Framework.Networks.Network
        The network the component belongs to

    Returns
    -------
    None

    Notes
    -----
    Each distributor receives the component's power in its own domain, multiplied by its fraction (see
    append_distributor_power_fraction_conditions). The distribution losses are computed on that same fraction.
    A pump has no distribution losses of its own on the line it sits in.
    """
    if component.assigned_distributors is None:
        return

    is_pump = isinstance(component, RCAIDE.Library.Components.Powertrain.Converters.Pump)
    for distributor_tag in component.assigned_distributors[0]:
        distributor            = network.distributors[distributor_tag]
        distributor_conditions = state.conditions.energy.distributors[distributor_tag]
        fraction               = component_conditions.distributor_power_fractions[distributor_tag]

        if not is_pump:
            distributor.compute_distribution_losses(component_conditions, state, network)

        distributor_conditions.outputs.power[distributor.domain] += fraction * inputs.power[distributor.domain]
        distributor_conditions.inputs.power[distributor.domain]  += fraction * outputs.power[distributor.domain]

    return
