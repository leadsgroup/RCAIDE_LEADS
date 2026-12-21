# VnV/Verification/analysis_aerodynamics/test_surrogate_body_axis_forces.py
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
from RCAIDE.Library.Methods.Performance import compute_aircraft_aerodynamic_polars

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_high_lift_induced_drag import build_wing_vehicle

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The body-axis force coefficients X and Z of the surrogate evaluation are its lift and induced drag turned by the
    # angle of attack, Etkin & Reid, Dynamics of Flight, 3rd ed., Eq. (5.1,1). Checked against the direct vortex
    # lattice solve on a swept wing, clean and with the flap and slat deflected.
    angles = np.atleast_2d([2., 5., 8.]).T * Units.deg
    clean  = None
    for flap, slat in ((0., 0.), (20., 0.), (20., 25.)):
        surrogate = body_axis_forces(flap, slat, angles, use_surrogate=True)
        direct    = body_axis_forces(flap, slat, angles, use_surrogate=False)
        check_surrogate_matches_direct(flap, slat, surrogate, direct)
        if clean is None:
            clean = surrogate
        else:
            check_flap_pushes_along_negative_z(flap, slat, surrogate, clean)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_surrogate_matches_direct(flap, slat, surrogate, direct):
    # the surrogate interpolates the lift and models the drag of the surfaces, so the two agree to a few percent
    assert np.allclose(surrogate.Z, direct.Z, rtol=0.05), f"flap {flap}, slat {slat}: Z {surrogate.Z} against {direct.Z}"
    assert np.allclose(surrogate.X, direct.X, atol=0.005), f"flap {flap}, slat {slat}: X {surrogate.X} against {direct.X}"
    print(f"  flap {flap:.0f} deg, slat {slat:.0f} deg: Z {surrogate.Z} against {direct.Z} of the direct solve")
    return


def check_flap_pushes_along_negative_z(flap, slat, surrogate, clean):
    # z points down, so the lift a flap adds lowers Z
    assert np.all(surrogate.Z < clean.Z - 0.3), f"flap {flap}, slat {slat}: Z {surrogate.Z} against {clean.Z} clean"
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def body_axis_forces(flap, slat, angles, use_surrogate):
    """X and Z of the wing at Mach 0.2 and sea level, with the flap and slat deflected [deg]."""
    vehicle, wing                         = build_wing_vehicle()
    wing.control_surfaces.flap.deflection = flap * Units.deg
    wing.control_surfaces.slat.deflection = slat * Units.deg

    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = vehicle
    analyses.append(RCAIDE.Framework.Analyses.Geometry.Geometry())
    aerodynamics     = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings.use_surrogate = use_surrogate
    analyses.append(aerodynamics)
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())

    results = compute_aircraft_aerodynamic_polars(analyses=analyses, angle_of_attacks=angles, mach_numbers=0.2 * np.ones_like(angles), altitude=0.)
    forces  = RCAIDE.Framework.Core.Data()
    forces.X = results.static_stability.coefficients.X[:, 0]
    forces.Z = results.static_stability.coefficients.Z[:, 0]
    return forces


if __name__ == '__main__':
    main()
