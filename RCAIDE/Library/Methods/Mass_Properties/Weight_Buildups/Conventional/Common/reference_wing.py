# RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Conventional/Common/reference_wing.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE

# ----------------------------------------------------------------------------------------------------------------------
#  reference_wing
# ----------------------------------------------------------------------------------------------------------------------
def reference_wing(vehicle, blended_wing_body=False):
    """
    The wing a weight method takes its span, sweep and area from.

    Parameters
    ----------
    vehicle : Vehicle
    blended_wing_body : bool
        True also takes a Blended_Wing_Body as the main wing, for the weight methods of that configuration.

    Returns
    -------
    wing : Wing
        The main wing of the vehicle. A vehicle with several main wings gives the last one. A vehicle without a
        main wing gives its wing with the largest reference area. None for a vehicle without wings.
    """
    main_wing_types = (RCAIDE.Library.Components.Wings.Main_Wing,)
    if blended_wing_body:
        main_wing_types = (RCAIDE.Library.Components.Wings.Main_Wing, RCAIDE.Library.Components.Wings.Blended_Wing_Body)

    # the main wing, the last one when there are several
    wing_found = None
    for wing in vehicle.wings:
        if isinstance(wing, main_wing_types):
            wing_found = wing
    if wing_found is not None:
        return wing_found

    # no main wing: the wing with the largest reference area
    largest_area = 0
    for wing in vehicle.wings:
        if wing.areas.reference > largest_area:
            wing_found   = wing
            largest_area = wing.areas.reference
    return wing_found
