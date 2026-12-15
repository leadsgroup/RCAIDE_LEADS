# VnV/Verification/geometry/test_wing_planform_one_sided.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Geometry.Planform import wing_planform

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Vehicles'))
from Boeing_737 import vehicle_setup

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A segmented wing that is not mirrored about the symmetry plane, here the vertical stabilizer of the Boeing 737.
    # Its thickness ratio is an area-weighted mean of the thickness ratios of its sections, so it must lie between
    # the thinnest and the thickest of them, and its aerodynamic center lies up the span, along z, not along y.
    vehicle = vehicle_setup()
    check_one_sided_wing(vehicle.wings.vertical_stabilizer)
    check_mirrored_wing(vehicle.wings.main_wing)

    # A one-sided wing given by its area, aspect ratio and taper, without segments, against the closed form of its
    # trapezoid, with the sweep given at the quarter chord and at the leading edge
    check_planform_defined_one_sided_wing(quarter_chord_sweep=35. * Units.deg)
    check_planform_defined_one_sided_wing(leading_edge_sweep=40. * Units.deg)

    # the conversion of a given leading-edge sweep, differentiated through JAX
    check_leading_edge_sweep_derivatives()
    print('test_wing_planform_one_sided passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_one_sided_wing(wing):
    assert wing.vertical and not wing.xz_plane_symmetric and len(wing.segments) > 1, "the test needs a segmented vertical wing without a mirror image"
    wing_planform(wing)
    thinnest, thickest = section_thickness_range(wing)
    assert thinnest - 1e-12 <= wing.thickness_to_chord <= thickest + 1e-12, \
           f"{wing.tag}: thickness ratio {wing.thickness_to_chord} outside that of its sections, {thinnest} to {thickest}"
    center = np.ravel(wing.aerodynamic_center)
    assert abs(center[1]) <= 1e-12 and center[2] > 0., f"{wing.tag}: aerodynamic center {center} is not up the span of a vertical surface"
    print(f"  {wing.tag}: thickness ratio {wing.thickness_to_chord:.4f} within its sections' {thinnest:.4f} to {thickest:.4f}; aerodynamic center at z = {center[2]:.3f} m")
    return


def check_mirrored_wing(wing):
    wing_planform(wing)
    thinnest, thickest = section_thickness_range(wing)
    assert thinnest - 1e-12 <= wing.thickness_to_chord <= thickest + 1e-12, \
           f"{wing.tag}: thickness ratio {wing.thickness_to_chord} outside that of its sections, {thinnest} to {thickest}"
    print(f"  {wing.tag}: thickness ratio {wing.thickness_to_chord:.4f} within its sections' {thinnest:.4f} to {thickest:.4f}")
    return

def check_planform_defined_one_sided_wing(quarter_chord_sweep=None, leading_edge_sweep=None, area=16., aspect_ratio=1.7, taper=0.31):
    # trapezoid of height h, root chord c_r and tip chord c_t: the leading edge is ahead of the quarter-chord line by
    # (c_r - c_t)/(4 h) in slope, and the mean aerodynamic chord is h (1 + 2 taper) / (3 (1 + taper)) from the root,
    # the mirrored-wing result of Raymer, Aircraft Design: A Conceptual Approach, 6th ed., Fig. 7.5, with the
    # semispan b/2 replaced by the height h of the one-sided wing
    wing                     = RCAIDE.Library.Components.Wings.Vertical_Tail()
    wing.tag                 = 'planform_defined_vertical_tail'
    wing.areas.reference     = area
    wing.aspect_ratio        = aspect_ratio
    wing.taper               = taper
    wing.thickness_to_chord  = 0.1
    wing.origin              = [[30., 0., 1.]]
    wing.sweeps.quarter_chord = quarter_chord_sweep
    wing.sweeps.leading_edge  = leading_edge_sweep
    wing_planform(wing)

    height     = np.sqrt(aspect_ratio * area)
    root_chord = 2. * area / (height * (1. + taper))
    tip_chord  = taper * root_chord
    offset     = (root_chord - tip_chord) / (4. * height)
    if leading_edge_sweep is None:
        leading_edge_sweep  = np.arctan(np.tan(quarter_chord_sweep) + offset)
    else:
        quarter_chord_sweep = np.arctan(np.tan(leading_edge_sweep) - offset)
    mac_height = height * (1. + 2. * taper) / (3. * (1. + taper))
    mac        = 2. / 3. * root_chord * (1. + taper + taper**2) / (1. + taper)

    expected = {'leading-edge sweep':  (wing.sweeps.leading_edge, leading_edge_sweep),
                'quarter-chord sweep': (wing.sweeps.quarter_chord, quarter_chord_sweep),
                'tip leading edge':    (wing.segments.tip.origin[0][0], np.tan(leading_edge_sweep) * height),
                'total length':        (wing.total_length, np.tan(leading_edge_sweep) * height + tip_chord),
                'LEMAC':               (wing.LEMAC, wing.origin[0][0] + np.tan(leading_edge_sweep) * mac_height),
                'aerodynamic center height': (np.ravel(wing.aerodynamic_center)[2], mac_height),
                'aerodynamic center x':      (np.ravel(wing.aerodynamic_center)[0], np.tan(leading_edge_sweep) * mac_height + mac / 4.)}
    for name, (value, closed_form) in expected.items():
        assert abs(float(value) - closed_form) <= 1e-10 * max(1., abs(closed_form)), f"{wing.tag}: {name} {float(value)} against {closed_form} from the trapezoid"
    print(f"  one-sided wing without segments: leading-edge sweep {wing.sweeps.leading_edge / Units.deg:.3f} deg, "
          f"quarter-chord sweep {wing.sweeps.quarter_chord / Units.deg:.3f} deg, LEMAC {wing.LEMAC:.4f} m match the trapezoid")
    return

def check_leading_edge_sweep_derivatives():
    try:
        import jax
    except ImportError:
        print("  JAX is not installed (pip install RCAIDE[ad]); derivative check skipped")
        return
    jax.config.update("jax_enable_x64", True)
    from RCAIDE.Framework.Core import array_namespace
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives

    def planform(area, aspect_ratio, taper, leading_edge_sweep):
        xp                       = array_namespace(area, aspect_ratio, taper, leading_edge_sweep)
        wing                     = RCAIDE.Library.Components.Wings.Vertical_Tail()
        wing.tag                 = 'planform_defined_vertical_tail'
        wing.areas.reference     = area[0]
        wing.aspect_ratio        = aspect_ratio[0]
        wing.taper               = taper[0]
        wing.thickness_to_chord  = 0.1
        wing.origin              = [[30., 0., 1.]]
        wing.sweeps.leading_edge = leading_edge_sweep[0]
        wing_planform(wing)
        return xp.concatenate([xp.reshape(wing.sweeps.quarter_chord, (1,)), xp.reshape(wing.LEMAC, (1,)),
                               xp.reshape(wing.total_length, (1,)), xp.ravel(xp.asarray(wing.aerodynamic_center))])

    inputs = (np.array([16.]), np.array([1.7]), np.array([0.31]), np.array([40. * Units.deg]))
    report = check_derivatives(planform, inputs, value_tolerance=1e-12, derivative_tolerance=1e-7)
    print(f"  leading-edge sweep given: values {report.value_error:.1e}, derivatives against finite differences {report.jvp_error:.1e}, "
          f"reverse {report.vjp_consistency_error:.1e}")
    assert report.passed, report
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Sections
# ----------------------------------------------------------------------------------------------------------------------
def section_thickness_range(wing):
    values = [float(segment.thickness_to_chord) for segment in wing.segments]
    return min(values), max(values)


if __name__ == '__main__':
    main()
