# VnV/Verification/powertrain/test_rotor_2d_analysis.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Performance import rotor_aerodynamic_analysis

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Vehicles', 'Rotors'))
from Test_Propeller import Test_Propeller

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The azimuthal (2D) analysis is set on the rotor, or needed by a nonuniform inflow or by the wing's induced
    # velocities. However it is reached, the rotor must see the same flow: a rotor in inclined flight that reaches the
    # 2D analysis through a nonuniform inflow of zero added velocity must match the same rotor with the 2D analysis set.
    check_nonuniform_inflow_matches_2d_setting()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_nonuniform_inflow_matches_2d_setting():
    inclination = 20. * Units.degrees
    set_2d      = thrust_and_torque(inclination, use_2d_analysis=True,  nonuniform_freestream=False)
    by_inflow   = thrust_and_torque(inclination, use_2d_analysis=False, nonuniform_freestream=True)
    axial       = thrust_and_torque(0.,          use_2d_analysis=True,  nonuniform_freestream=False)
    error       = np.max(np.abs(by_inflow - set_2d) / np.abs(set_2d))
    print(f"  inclined flight, 2D reached through a zero nonuniform inflow against 2D set: relative difference {error:.1e}")
    assert np.max(np.abs(set_2d - axial) / np.abs(axial)) > 1e-3, "the inclination does not change the 2D results"
    assert error < 1e-12, f"a rotor reaching the 2D analysis through its inflow differs from one set to it by {error}"
    return


def thrust_and_torque(inclination, use_2d_analysis, nonuniform_freestream):
    """Thrust magnitude and torque of the test propeller at 49.17 m/s and 207.16 rad/s, its axis tilted by the
    inclination; a nonuniform inflow adds zero velocity at every station."""
    propeller                          = Test_Propeller()
    propeller.use_2d_analysis          = use_2d_analysis
    propeller.nonuniform_freestream    = nonuniform_freestream
    propeller.orientation_euler_angles = [0., inclination, 0.]
    if nonuniform_freestream:
        stations                           = (1, len(propeller.radius_distribution), propeller.number_azimuthal_stations)
        propeller.axial_velocities_2d      = np.zeros(stations)
        propeller.tangential_velocities_2d = np.zeros(stations)
        propeller.radial_velocities_2d     = np.zeros(stations)
    results = rotor_aerodynamic_analysis(propeller, np.array([[49.1744]]), angular_velocity=207.16, blade_pitch_command=0,
                                         angle_of_attack=0, altitude=0)
    return np.concatenate([np.linalg.norm(results.thrust, axis=1), np.ravel(results.torque)])


if __name__ == '__main__':
    main()
