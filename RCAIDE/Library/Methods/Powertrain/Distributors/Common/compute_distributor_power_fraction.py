# RCAIDE/Library/Methods/Powertrain/Distributors/Common/compute_distributor_power_fraction.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter import compute_inverter_power_shares, find_inverter_bus

# ----------------------------------------------------------------------------------------------------------------------
#  compute_distributor_power_fraction
# ----------------------------------------------------------------------------------------------------------------------
def compute_distributor_power_fraction(component, distributor_tag, network):
    """
    Fraction of a component's power that one of its assigned distributors carries.

    Parameters
    ----------
    component : Propulsor, Converter or Systems
        Component with the attributes:
            - assigned_distributors : list
                Tags of the distributors the component is connected to, [[tag_1, tag_2, ...]]
            - distributor_power_fractions : list or None
                Fraction carried by each distributor, in the same order, [[f_1, f_2, ...]]
    distributor_tag : str
        Tag of one of the assigned distributors
    network : RCAIDE.Framework.Networks.Network
        The network the component belongs to

    Returns
    -------
    fraction : float
        Fraction of the component's power, in the domain of that distributor, that the distributor carries [-]

    Notes
    -----
    With distributor_power_fractions left as None every assigned distributor carries all of the component's power
    in its own domain. That is the case of one distributor per domain, for example a fuel line and an electrical bus.
    Fractions are needed when two distributors of the same domain feed one component, for example a motor with two
    windings on two buses, where the fractions of that domain sum to one.

    A propulsor whose motor is driven by inverters draws its electrical power through them. The fraction on a bus is
    then the power its inverters draw over the power all the inverters draw, each inverter drawing its share of the
    motor's power divided by its efficiency.

    See Also
    --------
    RCAIDE.Library.Methods.Powertrain.Distributors.Common.append_component_power_to_distributors
    RCAIDE.Library.Methods.Powertrain.Distributors.Common.check_distributor_power_fractions
    """
    if 'inverters' in component and len(component.inverters) > 0 and network.distributors[distributor_tag].domain == 'electrical':
        shares, total_availability = compute_inverter_power_shares(component.inverters)
        drawn_from_bus             = 0.0
        drawn_from_all             = 0.0
        for inverter, share in zip(component.inverters, shares):
            drawn_from_all         = drawn_from_all + share / inverter.efficiency
            if find_inverter_bus(inverter, component, network) == distributor_tag:
                drawn_from_bus     = drawn_from_bus + share / inverter.efficiency
        return drawn_from_bus / drawn_from_all

    if component.distributor_power_fractions is None:
        return 1.0

    index    = component.assigned_distributors[0].index(distributor_tag)
    fraction = component.distributor_power_fractions[0][index]
    return fraction
