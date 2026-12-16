# RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Conventional/Common/check_cabin_layout.py
#
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE

# ----------------------------------------------------------------------------------------------------------------------
#  Cabin Layout Check
# ----------------------------------------------------------------------------------------------------------------------
def check_cabin_layout(vehicle):
    """ Raises when a cabin has not been laid out by the geometry pre-processing. The furnishings, operating items and
        payload weights use the cabin length and the seat counts of the layout of passenger accommodations, and
        without them are computed for an aircraft with no seats.

        Inputs:
            vehicle.fuselages and blended wing bodies - their cabins and cabin classes

        Outputs:
            None

        Properties Used:
            N/A
    """
    hosts = list(vehicle.fuselages) + [wing for wing in vehicle.wings if isinstance(wing, RCAIDE.Library.Components.Wings.Blended_Wing_Body)]
    for host in hosts:
        for cabin in host.cabins:
            if len(cabin.classes) > 0 and cabin.length == 0:
                raise ValueError(f"cabin {cabin.tag} of {host.tag} has no layout: run the geometry pre-processing "
                                 "(geometry_preprocess_routine) before the weights")
    return
