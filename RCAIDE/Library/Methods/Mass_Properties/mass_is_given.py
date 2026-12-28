# RCAIDE/Library/Methods/Mass_Properties/mass_is_given.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import array_namespace

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  mass_is_given
# ----------------------------------------------------------------------------------------------------------------------
def mass_is_given(component):
    """
    Whether the mass of a component was given to it, which the weight buildups keep, or is theirs to estimate.

    Parameters
    ----------
    component : Component
        With mass_properties.mass [kg] and mass_properties.calculated_flag, True once a weight buildup has estimated
        the mass.

    Returns
    -------
    given : bool
        True for a mass above zero that no weight buildup estimated.

    Notes
    -----
    A JAX mass cannot be compared with zero while it is traced; one that no buildup estimated was computed for the
    component (a wing from its wing box) and is a given mass.
    """
    mass = component.mass_properties.mass
    if component.mass_properties.calculated_flag:
        return False
    return array_namespace(mass) is not np or bool(mass > 0)
