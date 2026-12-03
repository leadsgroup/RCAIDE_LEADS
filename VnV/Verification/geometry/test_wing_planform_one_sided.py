# VnV/Verification/geometry/test_wing_planform_one_sided.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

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

# ----------------------------------------------------------------------------------------------------------------------
#  Sections
# ----------------------------------------------------------------------------------------------------------------------
def section_thickness_range(wing):
    values = [float(segment.thickness_to_chord) for segment in wing.segments]
    return min(values), max(values)


if __name__ == '__main__':
    main()
