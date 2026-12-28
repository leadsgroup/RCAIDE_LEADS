# RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Conventional/Common/compute_control_surface_area.py
#
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

from RCAIDE.Framework.Core import array_namespace

# ----------------------------------------------------------------------------------------------------------------------
#  Control Surface Area
# ----------------------------------------------------------------------------------------------------------------------
def compute_control_surface_area(vehicle, wing, default_area_ratio=0.333, supersonic_transport_area_ratio=0.22):
    """ Total area of the movable control surfaces of a wing, the FLOPS flap area SFLAP = FLAPR * SW

        Assumptions:
            1) A wing with no control surfaces modeled takes the default area ratio times its reference area
            2) The supersonic transport ratio (vehicle.systems.accessories "sst") is the earlier RCAIDE value and has
               no published source

        Source:
            The Flight Optimization System Weight Estimation Method (FLAPR, ratio of total movable wing surface
            area to wing area, default 0.333)

        Inputs:
            vehicle.systems.accessories       - aircraft type                                  [string]
            wing.control_surfaces             - each with its area from wing_planform          [m^2]
            wing.areas.reference                                                               [m^2]
            default_area_ratio                - FLAPR of a wing with no control surfaces       [dimensionless]
            supersonic_transport_area_ratio   - the same for a supersonic transport            [dimensionless]

        Outputs:
            area - total control surface area of the wing                                      [m^2]

        Properties Used:
            N/A
    """
    control_surfaces = list(wing.control_surfaces)
    if len(control_surfaces) == 0:
        if vehicle.systems.accessories == "sst":
            return supersonic_transport_area_ratio * wing.areas.reference
        return default_area_ratio * wing.areas.reference

    # an area of zero on a surface with a chord and a span has not been through the geometry pre-processing
    # (checked on NumPy values; a pass on JAX values follows one on NumPy values at the same design)
    for cs in control_surfaces:
        plain = array_namespace(cs.area, cs.chord_fraction, cs.span_fraction_start, cs.span_fraction_end) is np
        if plain and cs.area == 0 and cs.chord_fraction > 0 and cs.span_fraction_end > cs.span_fraction_start:
            raise ValueError(f"control surface {cs.tag} of {wing.tag} has no area: run the geometry pre-processing (wing_planform) before the weights")
    return sum(cs.area for cs in control_surfaces)
