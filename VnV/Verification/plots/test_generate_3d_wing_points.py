# VnV/Verification/plots/test_generate_3d_wing_points.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                        import Units
from RCAIDE.Library.Methods.Geometry.Planform                     import wing_planform
from RCAIDE.Library.Plots.Geometry.generate_3d_wing_points        import generate_3d_wing_points
import numpy as np

# Deflected control surfaces in the points of a drawn wing, against hand calculations on a rectangular wing of
# chord 2 m and semispan 10 m with one control surface of 0.3 chord between 20% and 60% of the semispan. The hinge
# is at x = 1.4 m on the chord line, and the surface is 0.6 m long. The sections are drawn with 101 points.

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    check_undeflected_surface_changes_nothing()
    check_flap_rotates_about_its_hinge()
    check_aileron_reverses_on_the_mirrored_side()
    check_flap_is_the_same_on_both_sides()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def rectangular_wing(surface_class=None, deflection=0.0):
    wing                     = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.spans.projected     = 20.0
    wing.chords.root         = 2.0
    wing.chords.tip          = 2.0
    wing.taper               = 1.0
    wing.areas.reference     = 40.0
    wing.aspect_ratio        = 10.0
    wing.thickness_to_chord  = 0.12
    wing.xz_plane_symmetric  = True
    for tag, span_location in (('root', 0.0), ('tip', 1.0)):
        segment                       = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag                   = tag
        segment.percent_span_location = span_location
        segment.root_chord_percent    = 1.0
        segment.thickness_to_chord    = 0.12
        segment.sweeps.leading_edge   = 0.0
        segment.dihedral_outboard     = 0.0
        segment.twist                 = 0.0
        wing.append_segment(segment)
    if surface_class is not None:
        surface                     = surface_class()
        surface.tag                 = 'surface'
        surface.span_fraction_start = 0.2
        surface.span_fraction_end   = 0.6
        surface.chord_fraction      = 0.3
        surface.deflection          = deflection
        wing.append_control_surface(surface)
    wing_planform(wing)
    return wing


def rotated_trailing_edge(angle):
    """Where the lower trailing-edge point of the clean section goes when the surface turns by angle, trailing
    edge down: the point is (length, z) from the hinge, z being half the trailing-edge thickness."""
    hinge  = 1.4                                       # hinge at 70% of the 2 m chord [m]
    length = 0.6                                       # surface length, 0.3 of the chord [m]
    z      = generate_3d_wing_points(rectangular_wing(), 101).PTS[0, 0, 2]
    return np.array([hinge + length * np.cos(angle) + z * np.sin(angle), -length * np.sin(angle) + z * np.cos(angle)])

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_undeflected_surface_changes_nothing():
    # a surface at zero deflection leaves the wing exactly as it is drawn without one
    clean = generate_3d_wing_points(rectangular_wing(), 101).PTS
    flap  = generate_3d_wing_points(rectangular_wing(RCAIDE.Library.Components.Wings.Control_Surfaces.Flap, 0.0), 101).PTS
    assert clean.shape == flap.shape and np.array_equal(clean, flap)
    return


def check_flap_rotates_about_its_hinge():
    angle  = 30 * Units.degrees
    clean  = generate_3d_wing_points(rectangular_wing(), 101).PTS
    points = generate_3d_wing_points(rectangular_wing(RCAIDE.Library.Components.Wings.Control_Surfaces.Flap, angle), 101).PTS

    # sections: root, clean and deflected at 2 m, deflected and clean at 6 m, tip and tip cap
    assert np.allclose(points[:, 0, 1], [0.0, 2.0, 2.0, 6.0, 6.0, 10.0, 10.0])
    expected = rotated_trailing_edge(angle)
    for row in (2, 3):
        assert np.allclose(points[row, 0, [0, 2]], expected, atol=1e-9)
    for row in (0, 1, 4, 5):
        assert np.allclose(points[row, 0, [0, 2]], clean[0, 0, [0, 2]], atol=1e-12)

    # ahead of the hinge the section is untouched, and aft of it every point keeps its distance from the hinge
    hinge = np.array([1.4, 0.0])                       # hinge at 70% of the 2 m chord, on the chord line [m]
    ahead = clean[0][:, 0] < hinge[0]
    assert np.allclose(points[2][ahead][:, [0, 2]], clean[0][ahead][:, [0, 2]], atol=1e-12)
    assert np.allclose(np.linalg.norm(points[2][~ahead][:, [0, 2]] - hinge, axis=1), np.linalg.norm(clean[0][~ahead][:, [0, 2]] - hinge, axis=1), atol=1e-9)
    return


def check_aileron_reverses_on_the_mirrored_side():
    angle = 20 * Units.degrees
    wing  = rectangular_wing(RCAIDE.Library.Components.Wings.Control_Surfaces.Aileron, angle)
    right = generate_3d_wing_points(wing, 101).PTS
    left  = generate_3d_wing_points(wing, 101, mirrored=True).PTS
    assert np.allclose(right[2, 0, [0, 2]], rotated_trailing_edge(angle),  atol=1e-9)       # trailing edge down
    assert np.allclose(left[2, 0, [0, 2]],  rotated_trailing_edge(-angle), atol=1e-9)       # trailing edge up
    return


def check_flap_is_the_same_on_both_sides():
    wing = rectangular_wing(RCAIDE.Library.Components.Wings.Control_Surfaces.Flap, 30 * Units.degrees)
    assert np.array_equal(generate_3d_wing_points(wing, 101).PTS, generate_3d_wing_points(wing, 101, mirrored=True).PTS)
    return


if __name__ == '__main__':
    main()
    print('test_generate_3d_wing_points passed')
