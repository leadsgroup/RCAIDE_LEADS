# RCAIDE/Library/Methods/Powertrain/Distributors/Common/append_component_power_to_distributors.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from .compute_distributor_power_fraction import compute_distributor_power_fraction

# ----------------------------------------------------------------------------------------------------------------------
#  append_component_power_to_distributors
# ----------------------------------------------------------------------------------------------------------------------
def append_component_power_to_distributors(component, component_conditions, inputs, outputs, state, network, compute_losses=True):
    """
    Adds the power of a propulsor, system or converter to each distributor it is assigned to.

    Parameters
    ----------
    component : Propulsor, Converter or Systems
        Component whose power is being distributed
    component_conditions : Conditions
        Conditions of that component in the segment state
    inputs : Conditions
        Power drawn by the component, by domain [W]
    outputs : Conditions
        Power delivered by the component, by domain [W]
    state : RCAIDE.Framework.Mission.Common.State
        Mission segment state
    network : RCAIDE.Framework.Networks.Network
        The network the component belongs to
    compute_losses : bool
        False skips the distribution losses of this component, as for a pump placed along a fuel line

    Returns
    -------
    None

    Notes
    -----
    Each distributor receives the component's power in its own domain, multiplied by the fraction from
    compute_distributor_power_fraction. The distribution losses are computed on that same fraction.
    """
    if component.assigned_distributors is None:
        return

    for distributor_tag in component.assigned_distributors[0]:
        distributor            = network.distributors[distributor_tag]
        distributor_conditions = state.conditions.energy.distributors[distributor_tag]
        fraction               = compute_distributor_power_fraction(component, distributor_tag, network)

        if compute_losses:
            distributor.compute_distribution_losses(component_conditions, state, network, fraction)

        distributor_conditions.outputs.power[distributor.domain] += fraction * inputs.power[distributor.domain]
        distributor_conditions.inputs.power[distributor.domain]  += fraction * outputs.power[distributor.domain]

    return
