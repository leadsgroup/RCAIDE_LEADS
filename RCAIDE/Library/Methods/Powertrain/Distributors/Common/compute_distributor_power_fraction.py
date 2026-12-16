# RCAIDE/Library/Methods/Powertrain/Distributors/Common/compute_distributor_power_fraction.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# ----------------------------------------------------------------------------------------------------------------------
#  compute_distributor_power_fraction
# ----------------------------------------------------------------------------------------------------------------------
def compute_distributor_power_fraction(component, distributor_tag):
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

    See Also
    --------
    RCAIDE.Library.Methods.Powertrain.Distributors.Common.append_component_power_to_distributors
    RCAIDE.Library.Methods.Powertrain.Distributors.Common.check_distributor_power_fractions
    """
    if component.distributor_power_fractions is None:
        return 1.0

    index    = component.assigned_distributors[0].index(distributor_tag)
    fraction = component.distributor_power_fractions[0][index]
    return fraction
