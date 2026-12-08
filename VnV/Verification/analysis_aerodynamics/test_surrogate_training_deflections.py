# VnV/Verification/analysis_aerodynamics/test_surrogate_training_deflections.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Mission.Common.Pre_Process.geometry import geometry_preprocess_routine
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import train_model

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The surrogate training sets every control surface to zero, deflects each in turn, and must leave each surface
    # with the deflections it had before, also when two surfaces are of the same type and when a surface has a
    # secondary deflection. A mission flies one vehicle, so a deflection lost here is lost in every segment.
    check_deflections_restored()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_deflections_restored():
    vehicle  = wing_with_two_flaps()
    wing     = vehicle.wings.main_wing
    expected = {surface.tag: (surface.deflection, surface.secondary_deflection) for surface in wing.control_surfaces}

    aerodynamics         = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.vehicle = vehicle
    aerodynamics.settings.number_of_spanwise_vortices  = 10
    aerodynamics.settings.number_of_chordwise_vortices = 4
    aerodynamics.training.angle_of_attack              = np.array([0., 4.]) * Units.deg
    train_model(aerodynamics, np.array([0.3]), vehicle)

    for surface in wing.control_surfaces:
        deflection, secondary = expected[surface.tag]
        print(f"  {surface.tag}: deflection {surface.deflection / Units.deg:.2f} deg (before {deflection / Units.deg:.2f}), "
              f"secondary {surface.secondary_deflection / Units.deg:.2f} deg (before {secondary / Units.deg:.2f})")
        assert surface.deflection == deflection, f"{surface.tag}: deflection {surface.deflection} after training, {deflection} before"
        assert surface.secondary_deflection == secondary, f"{surface.tag}: secondary deflection {surface.secondary_deflection} after training, {secondary} before"
        assert isinstance(surface.deflection, float) and isinstance(surface.secondary_deflection, float), f"{surface.tag}: deflection is not a float"
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def wing_with_two_flaps():
    """A rectangular wing with an inboard and an outboard flap at different deflections, the outboard one double slotted."""
    vehicle = RCAIDE.Vehicle()
    vehicle.reference_area                    = 20.
    vehicle.mass_properties.center_of_gravity = [[0., 0., 0.]]

    wing                      = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag                  = 'main_wing'
    wing.areas.reference      = 20.
    wing.aspect_ratio         = 8.
    wing.taper                = 1.
    wing.sweeps.quarter_chord = 0.
    wing.spans.projected      = np.sqrt(8. * 20.)
    wing.chords.root          = 20. / wing.spans.projected
    wing.chords.tip           = wing.chords.root
    wing.thickness_to_chord   = 0.12
    wing.origin               = [[0., 0., 0.]]
    wing.xz_plane_symmetric   = True

    inboard                      = RCAIDE.Library.Components.Wings.Control_Surfaces.Flap()
    inboard.tag                  = 'inboard_flap'
    inboard.span_fraction_start  = 0.1
    inboard.span_fraction_end    = 0.4
    inboard.chord_fraction       = 0.25
    inboard.deflection           = 10. * Units.deg
    wing.append_control_surface(inboard)

    outboard                      = RCAIDE.Library.Components.Wings.Control_Surfaces.Flap()
    outboard.tag                  = 'outboard_flap'
    outboard.span_fraction_start  = 0.45
    outboard.span_fraction_end    = 0.7
    outboard.chord_fraction       = 0.25
    outboard.configuration_type   = 'double_slotted'
    outboard.deflection           = 20. * Units.deg
    outboard.secondary_deflection = 5. * Units.deg
    wing.append_control_surface(outboard)
    vehicle.append_component(wing)

    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = vehicle
    analyses.append(RCAIDE.Framework.Analyses.Geometry.Geometry())
    geometry_preprocess_routine(analyses)
    return vehicle


if __name__ == '__main__':
    main()
