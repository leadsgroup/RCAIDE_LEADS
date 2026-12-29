# RCAIDE/Library/Methods/Mass_Properties/Center_of_Gravity/compute_propulsor_center_of_gravity.py
#
# Created:  Oct 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  Compute Propulsor Center of Gravity
# ----------------------------------------------------------------------------------------------------------------------
def compute_propulsor_center_of_gravity(propulsor):
    """
    Places the engine CG at 52.5 percent of the engine length and the nacelle CG at 52.5 percent of the nacelle length.

    Parameters
    ----------
    propulsor : RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor
        Propulsor whose origin is the engine front, with its nacelle if it has one

    Notes
    -----
    52.5 percent is the midpoint of the 45-60 percent engine-length range given for the engine/nacelle group.
    ASSUMED: the same fraction holds for the nacelle on its own length. Each CG is measured from the origin of its
    own component, so a nacelle that starts ahead of its engine is placed from the nacelle front. An engine without
    a length is placed at the CG of its nacelle. Both are placed at every setup, so they follow the lengths.

    References
    ----------
    Chai, S., Crisafulli, P., and Mason, W. H., "Aircraft Center of Gravity Estimation in Conceptual/Preliminary
    Design," AIAA Paper 95-3882, 1995, Table 4.
    """
    nacelle        = propulsor.nacelle
    nacelle_length = nacelle.length if nacelle is not None else 0.0
    engine_length  = propulsor.get('length', 0.0)

    if nacelle_length > 0:
        nacelle.mass_properties.center_of_gravity = [[0.525 * nacelle_length, 0.0, 0.0]]

    if engine_length > 0:
        propulsor.mass_properties.center_of_gravity = [[0.525 * engine_length, 0.0, 0.0]]
    elif nacelle_length > 0:
        x_nacelle = nacelle.origin[0][0] + 0.525 * nacelle_length
        propulsor.mass_properties.center_of_gravity = [[x_nacelle - propulsor.origin[0][0], 0.0, 0.0]]
    return
