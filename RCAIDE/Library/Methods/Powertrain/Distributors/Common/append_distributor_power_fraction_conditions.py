# RCAIDE/Library/Methods/Powertrain/Distributors/Common/append_distributor_power_fraction_conditions.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Mission.Common          import Conditions
from .compute_distributor_power_fraction      import compute_distributor_power_fraction

# ----------------------------------------------------------------------------------------------------------------------
#  append_distributor_power_fraction_conditions
# ----------------------------------------------------------------------------------------------------------------------
def append_distributor_power_fraction_conditions(component, component_conditions, segment):
    """
    Adds to the conditions of a propulsor, system or converter the fraction of its power that each of its assigned
    distributors carries.

    Parameters
    ----------
    component : Propulsor, Converter or Systems
        Component assigned to one or more distributors
    component_conditions : Conditions
        Conditions of that component in the segment state
    segment : RCAIDE.Framework.Mission.Segments.Segment
        The mission segment

    Returns
    -------
    None

    Notes
    -----
    Creates component_conditions.distributor_power_fractions[distributor_tag] for each assigned distributor, with
    the fraction from compute_distributor_power_fraction at every control point [-].
    """
    component_conditions.distributor_power_fractions = Conditions()
    if component.assigned_distributors is None:
        return

    for distributor_tag in component.assigned_distributors[0]:
        fraction = compute_distributor_power_fraction(component, distributor_tag)
        component_conditions.distributor_power_fractions[distributor_tag] = fraction * segment.state.ones_row(1)
    return
