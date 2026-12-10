# VnV/Verification/analysis_aerodynamics/test_control_surface_span.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Geometry.Planform import wing_planform
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method import VLM, generate_vortex_distribution, wing_lattice_layout
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import control_surface_conditions

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A control surface that ends between two stations of the lattice deflects the strip it ends in by the part of
    # that strip it covers. A flat rectangular wing (span 8 m, chord 1 m) carries one 25%-chord trailing-edge
    # surface at 5 deg, at zero angle of attack. Its lift (flap) and rolling moment (aileron), as fractions of those
    # of the full-span surface, are held to AVL 3.35, which has sections exactly at the ends of the surface; and the
    # lift must change steadily as the end of the surface moves across the stations.
    check_partial_span_against_avl()
    check_steady_change_with_span()
    print('test_control_surface_span passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_partial_span_against_avl():
    # AVL 3.35, 15 chordwise vortices, cosine spacing, alpha 0, surface at 5 deg: [span fraction start, end, value].
    # A full-span surface has no ends, so the ratio to it takes out the chordwise modelling of the hinge, in which
    # the two codes differ by 2 to 3% at this chordwise count.
    avl_flap_lift      = [[0.20, 0.62, 0.11020], [0.20, 0.66, 0.11999], [0.20, 0.70, 0.12956], [0.20, 0.74, 0.13888], [0.20, 0.78, 0.14786]]
    avl_aileron_roll   = [[0.62, 0.95, 0.02259], [0.66, 0.95, 0.01994], [0.70, 0.95, 0.01720], [0.74, 0.95, 0.01438], [0.78, 0.95, 0.01152]]
    avl_full_span_lift = 0.23936
    avl_full_span_roll = 0.04599

    full_span_lift = surface_coefficients('flap', 0.0, 1.0)[0]
    full_span_roll = surface_coefficients('aileron', 0.0, 1.0)[1]
    for start, end, avl in avl_flap_lift:
        ratio = surface_coefficients('flap', start, end)[0] / full_span_lift
        error = ratio / (avl / avl_full_span_lift) - 1.
        print(f"  flap {start:.2f} to {end:.2f}: lift over full-span lift {ratio:.5f}, AVL {avl / avl_full_span_lift:.5f}, difference {100 * error:+.2f}%")
        assert abs(error) < 0.005, f"flap {start} to {end}: lift ratio {ratio} against AVL {avl / avl_full_span_lift}"
    for start, end, avl in avl_aileron_roll:
        ratio = surface_coefficients('aileron', start, end)[1] / full_span_roll
        error = ratio / (avl / avl_full_span_roll) - 1.
        print(f"  aileron {start:.2f} to {end:.2f}: roll over full-span roll {ratio:.5f}, AVL {avl / avl_full_span_roll:.5f}, difference {100 * error:+.2f}%")
        assert abs(error) < 0.005, f"aileron {start} to {end}: roll ratio {ratio} against AVL {avl / avl_full_span_roll}"

    # stored values, so a change in the lattice shows here
    truth_lift, truth_roll = 0.13197277491102166, 0.017657919306966762
    lift = surface_coefficients('flap', 0.20, 0.70)[0]
    roll = surface_coefficients('aileron', 0.70, 0.95)[1]
    print(f"  flap 0.20 to 0.70 lift {lift!r}, aileron 0.70 to 0.95 roll {roll!r}")
    assert abs(lift - truth_lift) / truth_lift < 1e-6, f"lift {lift} against the stored {truth_lift}"
    assert abs(roll - truth_roll) / truth_roll < 1e-6, f"roll {roll} against the stored {truth_roll}"
    return


def check_steady_change_with_span():
    # the outboard end of the flap moved from 60% to 80% span in steps of 1%, across five stations: every step adds
    # lift, and no step adds more than twice or less than half the mean step (no plateaus and no jumps)
    ends  = np.linspace(0.60, 0.80, 21)
    lift  = np.array([surface_coefficients('flap', 0.20, end)[0] for end in ends])
    steps = np.diff(lift)
    print(f"  flap end 0.60 to 0.80: lift steps between {steps.min():.5f} and {steps.max():.5f}, mean {steps.mean():.5f}")
    assert np.all(steps > 0.5 * steps.mean()) and np.all(steps < 2.0 * steps.mean()), f"lift steps {steps}"
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Wing
# ----------------------------------------------------------------------------------------------------------------------
def surface_coefficients(kind, span_fraction_start, span_fraction_end):
    """Lift and rolling moment coefficients of the flat rectangular wing with one surface at 5 deg, at zero angle of attack."""
    vehicle                    = RCAIDE.Vehicle()
    wing                       = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag                   = 'main_wing'
    wing.spans.projected       = 8.0
    wing.chords.root           = 1.0
    wing.sweeps.quarter_chord  = 0.0
    wing.symmetric             = True
    wing.origin                = [[0.0, 0.0, 0.0]]
    for tag, location in (('root', 0.0), ('tip', 1.0)):
        segment                       = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag                   = tag
        segment.percent_span_location = location
        segment.root_chord_percent    = 1.0
        segment.sweeps.quarter_chord  = 0.0
        wing.append_segment(segment)

    # a flap deflects the same way on both sides, an aileron the opposite way
    if kind == 'flap':
        surface = RCAIDE.Library.Components.Wings.Control_Surfaces.Flap()
    else:
        surface = RCAIDE.Library.Components.Wings.Control_Surfaces.Aileron()
    surface.tag                 = 'surface'
    surface.span_fraction_start = span_fraction_start
    surface.span_fraction_end   = span_fraction_end
    surface.chord_fraction      = 0.25
    surface.deflection          = 5.0 * Units.degrees
    wing.append_control_surface(surface)
    vehicle.append_component(wing)
    vehicle.reference_area  = 8.0
    vehicle.reference_chord = 1.0
    vehicle.reference_span  = 8.0
    vehicle.mass_properties.center_of_gravity = [[0.25, 0.0, 0.0]]
    wing_planform(wing)

    settings   = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method().settings
    conditions = control_surface_conditions(np.array([0.01]))
    conditions.aerodynamics.angles.alpha[:] = 0.0
    conditions.aerodynamics.angles.beta[:]  = 0.0
    conditions.freestream.velocity[:]       = 3.4
    layouts = {wing.tag: wing_lattice_layout(wing, settings.number_of_chordwise_vortices, settings.number_of_spanwise_vortices,
                                             settings.spanwise_cosine_spacing)}
    lattice = generate_vortex_distribution(conditions, settings, vehicle, layouts)
    results = VLM(conditions, settings, vehicle, VD=lattice)
    return float(np.ravel(results.CLift)[0]), abs(float(np.ravel(results.CL)[0]))


if __name__ == '__main__':
    main()
