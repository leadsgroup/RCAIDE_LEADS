# VnV/Verification/analysis_aerodynamics/test_lattice_continuity.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.compute_wing_induced_velocity import subsonic
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import control_surface_conditions, call_VLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_high_lift_induced_drag import build_wing_vehicle

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The axial and side velocities a subsonic horseshoe vortex induces are the height z of the receiving point above
    # the plane of the horseshoe times a finite term, so they vanish in that plane and are continuous through it:
    # Miranda, Elliott and Baker, A Generalized Vortex Lattice Method for Subsonic and Supersonic Flow Applications,
    # NASA CR-2865, 1977, Eq. (27). The lift of a wing is then a continuous function of its geometry.
    check_velocities_are_proportional_to_height()
    check_lift_is_continuous_in_twist()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_velocities_are_proportional_to_height():
    # one horseshoe of half width s = 1 swept 30 degrees, and a receiving point off its lines, at Mach 0.3
    heights     = np.array([0., 1e-6, 1e-4, 1e-3, 1.9e-3, 2.1e-3, 4e-3])
    u, v, w     = horseshoe_velocities(heights)
    assert u[0] == 0. and v[0] == 0., f"in the plane of the horseshoe: u {u[0]}, v {v[0]}"
    for name, velocity in (('u', u), ('v', v)):
        ratios = velocity[1:] / heights[1:]
        spread = np.max(np.abs(ratios - ratios[0])) / abs(ratios[0])
        # the term that multiplies z changes with the square of z: by 1e-4 at the largest height here
        assert spread < 1e-3, f"{name} over the height is not one number near the plane: {ratios}"
        print(f"  {name} / z from z = 1e-6 to 4e-3 of the half width: {ratios[0]:+.6f}, the same to {spread:.1e}")
    return


def check_lift_is_continuous_in_twist():
    # equal steps of the tip twist give equal steps of the lift, with no jump among them
    vehicle, wing = build_wing_vehicle()
    settings      = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method().settings
    conditions    = control_surface_conditions(np.array([0.3]))
    conditions.aerodynamics.angles.alpha[:] = 2. * Units.deg
    twists        = (-1. + 1e-5 * np.arange(121)) * Units.deg
    lift          = []
    for twist in twists:
        wing.segments.tip.twist = twist
        lift.append(call_VLM(conditions, settings, vehicle).CLift[0, 0])
    steps     = np.diff(lift)
    typical   = np.median(steps)
    departure = np.max(np.abs(steps - typical)) / abs(typical)
    assert abs(typical) > 1e-9, f"the tip twist does not move the lift: {typical}"
    assert departure < 1e-4, f"the lift jumps as the tip twist changes: a step departs from the typical step by {departure:.1e} of it"
    print(f"  lift over 120 steps of 1e-5 deg of tip twist: every step within {departure:.1e} of the typical step")
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def horseshoe_velocities(heights):
    """u, v, w of the subsonic kernel at a point x = 0.7, y = 0.4 from the middle of a horseshoe, at each height."""
    s, t, B2 = 1., np.tan(30. * Units.deg), 0.3**2 - 1.
    x, y     = 0.7, 0.4
    Z        = np.array(heights, dtype=float)
    X1, Y1   = x + t * s, y + s
    X2, Y2   = x - t * s, y - s
    XTY      = x - t * y
    ZSQ      = Z * Z
    RTV1     = Y1 * Y1 + ZSQ
    RTV2     = Y2 * Y2 + ZSQ
    TOLSQ    = (s / 500.)**2 * np.ones_like(Z)
    ones     = np.ones_like(Z)
    return subsonic(Z, X1 * X1 * ones, B2 * RTV1, X2 * X2 * ones, B2 * RTV2, XTY * ones, t * ones, B2, ZSQ, TOLSQ,
                    X1 * ones, Y1 * ones, X2 * ones, Y2 * ones, RTV1, RTV2)


if __name__ == '__main__':
    main()
