# VnV/Verification/geometry/test_control_surface_area.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Geometry.Planform import wing_planform

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # wing_planform gives each control surface its span, end chords and area over the wing's chord distribution.
    # Span fractions are of the projected span, so the surfaces of a symmetric wing count both sides. Every area below
    # is worked out by hand.
    check_rectangular_wing()
    check_tapered_wing()
    check_cranked_wing()
    check_slotted_flaps()
    print('test_control_surface_area passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_rectangular_wing():
    # chord 2 m, span 10 m, surface from 20 to 60 percent span with a quarter of the chord: 0.25 * 2 * 0.4 * 10 = 2 m^2
    wing = wing_with_segments(root_chord=2.0, span=10.0, stations=[(0.0, 1.0), (1.0, 1.0)])
    cs   = add_control_surface(wing, RCAIDE.Library.Components.Wings.Control_Surfaces.Flap(), 0.2, 0.6, 0.25)
    wing_planform(wing)
    assert np.isclose(cs.area, 2.0, rtol=1e-12), cs.area
    assert np.isclose(cs.span, 4.0, rtol=1e-12) and np.isclose(cs.root_chord, 0.5) and np.isclose(cs.tip_chord, 0.5)
    return


def check_tapered_wing():
    # chord 4 - 3 eta (4 m root, 1 m tip), span 20 m, aileron from 50 to 100 percent span at 0.3 chord:
    # integral of (4 - 3 eta) from 0.5 to 1 = 0.875, area = 0.3 * 20 * 0.875 = 5.25 m^2
    wing = wing_with_segments(root_chord=4.0, span=20.0, stations=[(0.0, 1.0), (1.0, 0.25)])
    cs   = add_control_surface(wing, RCAIDE.Library.Components.Wings.Control_Surfaces.Aileron(), 0.5, 1.0, 0.3)
    wing_planform(wing)
    assert np.isclose(cs.area, 5.25, rtol=1e-12), cs.area
    assert np.isclose(cs.root_chord, 0.3 * 2.5) and np.isclose(cs.tip_chord, 0.3 * 1.0)
    return


def check_cranked_wing():
    # root chord 5 m, crank at 40 percent span (3 m), tip 1 m, span 30 m; spoiler from 20 to 80 percent span at 0.2 chord
    # across the crank: chords 4, 3 (crank) and 5/3 m; integral = (4 + 3)/2 * 0.2 + (3 + 5/3)/2 * 0.4 = 49/30,
    # area = 0.2 * 30 * 49/30 = 9.8 m^2. A single trapezoid of the wing's overall taper would not follow the crank.
    wing = wing_with_segments(root_chord=5.0, span=30.0, stations=[(0.0, 1.0), (0.4, 0.6), (1.0, 0.2)])
    cs   = add_control_surface(wing, RCAIDE.Library.Components.Wings.Control_Surfaces.Spoiler(), 0.2, 0.8, 0.2)
    wing_planform(wing)
    assert np.isclose(cs.area, 9.8, rtol=1e-12), cs.area
    assert np.isclose(cs.root_chord, 0.2 * 4.0) and np.isclose(cs.tip_chord, 0.2 * 5.0 / 3.0)
    return


def check_slotted_flaps():
    # the rectangular wing's 2 m^2 flap: single slotted keeps 2 m^2; double and triple slotted add the nested
    # elements, total over stowed chord (0.15 + 0.295)/0.325 = 1.37 and (0.15 + 0.235 + 0.12)/0.325 = 1.55
    # (Omar et al., NASA CR-2214, 1973), so 2.74 m^2 and 3.10 m^2. An aileron is never scaled.
    for configuration_type, area in [('single_slotted', 2.0), ('double_slotted', 2.74), ('triple_slotted', 3.10)]:
        wing = wing_with_segments(root_chord=2.0, span=10.0, stations=[(0.0, 1.0), (1.0, 1.0)])
        flap = RCAIDE.Library.Components.Wings.Control_Surfaces.Flap()
        flap.configuration_type = configuration_type
        add_control_surface(wing, flap, 0.2, 0.6, 0.25)
        aileron = add_control_surface(wing, RCAIDE.Library.Components.Wings.Control_Surfaces.Aileron(), 0.6, 1.0, 0.25)
        wing_planform(wing)
        assert np.isclose(flap.area, area, rtol=1e-12), (configuration_type, flap.area)
        assert np.isclose(aileron.area, 2.0, rtol=1e-12), aileron.area
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Wings
# ----------------------------------------------------------------------------------------------------------------------
def wing_with_segments(root_chord, span, stations):
    """Symmetric unswept main wing with segments at (span fraction, chord over root chord)."""
    wing                     = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag                 = 'main_wing'
    wing.chords.root         = root_chord
    wing.spans.projected     = span
    wing.thickness_to_chord  = 0.12
    wing.sweeps.quarter_chord = 0.0 * Units.degrees
    wing.dihedral            = 0.0
    for i, (eta, chord_fraction) in enumerate(stations):
        segment                       = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag                   = f'section_{i}'
        segment.percent_span_location = eta
        segment.root_chord_percent    = chord_fraction
        segment.thickness_to_chord    = 0.12
        segment.sweeps.quarter_chord  = 0.0 * Units.degrees
        segment.dihedral_outboard     = 0.0
        wing.append_segment(segment)
    return wing


def add_control_surface(wing, cs, span_fraction_start, span_fraction_end, chord_fraction):
    cs.tag                 = type(cs).__name__.lower()
    cs.span_fraction_start = span_fraction_start
    cs.span_fraction_end   = span_fraction_end
    cs.chord_fraction      = chord_fraction
    wing.append_control_surface(cs)
    return cs


if __name__ == '__main__':
    main()
