# VnV/Verification/powertrain/test_rotor_sweep.py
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
    # A swept blade has the quarter chord of each section offset from the root quarter chord toward the trailing edge
    # (mid_chord_alignment, from the mid chord), so the section trails the blade by the angle arctan(offset / r). Here the
    # offset grows with the radius, offset = r tan(angle), which trails every station by the same angle:
    #   - an angle of exactly one azimuthal step must move every disc distribution by exactly one station, later
    #   - in axial flight the inflow is the same at every azimuth, so the performance must not change
    #   - in inclined flight it does, and on JAX its derivatives must match central differences
    #   - the 1D analysis has no azimuth, so it must ignore the offset
    check_one_station_shift()
    check_axial_flight_unchanged()
    check_inclined_flight_changed()
    check_1d_analysis_unchanged()
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)
    check_jax_sweep_derivatives()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_one_station_shift():
    inclination = 20. * Units.degrees
    step        = 2 * np.pi / Test_Propeller().number_azimuthal_stations
    unswept     = rotor_results(np.array([0.0]), inclination)
    swept       = rotor_results(np.array([np.tan(step)]), inclination)
    errors = {}
    for key in ('disc_thrust_distribution', 'disc_torque_distribution', 'disc_axial_velocity', 'disc_tangential_velocity'):
        expected    = np.roll(unswept[key], 1, axis=2)
        errors[key] = np.max(np.abs(swept[key] - expected)) / np.max(np.abs(expected))
    print(f"  a trailing angle of one azimuthal step moves the disc distributions one station later: largest error {max(errors.values()):.1e}")
    assert max(errors.values()) < 1e-10, f"one-station shift: {errors}"
    return


def check_axial_flight_unchanged():
    unswept = thrust_and_torque(np.array([0.0]), inclination=0.0)
    swept   = thrust_and_torque(np.array([0.05]), inclination=0.0)
    error   = np.max(np.abs(swept - unswept) / np.abs(unswept))
    assert error < 1e-12, f"axial flight: the sweep changed thrust and torque by {error}"
    print(f"  axial flight: a constant trailing angle leaves thrust and torque unchanged ({error:.1e})")
    return


def check_inclined_flight_changed():
    unswept = thrust_and_torque(np.array([0.0]), inclination=20. * Units.degrees)
    swept   = thrust_and_torque(np.array([0.05]), inclination=20. * Units.degrees)
    change  = np.max(np.abs(swept - unswept) / np.abs(unswept))
    assert change > 1e-7, f"inclined flight: the sweep does not reach thrust and torque ({change})"
    print(f"  inclined flight: the sweep changes thrust and torque ({change:.1e})")
    return


def check_1d_analysis_unchanged():
    unswept = thrust_and_torque(np.array([0.0]), inclination=0.0, two_dimensional=False)
    swept   = thrust_and_torque(np.array([0.05]), inclination=0.0, two_dimensional=False)
    error   = np.max(np.abs(swept - unswept) / np.abs(unswept))
    assert error == 0, f"1D analysis: the sweep changed thrust and torque by {error}"
    print(f"  1D analysis: the sweep is ignored ({error:.1e})")
    return


def check_jax_sweep_derivatives():
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    report = check_derivatives(lambda k: thrust_and_torque(k, inclination=20. * Units.degrees), (np.array([0.05]),),
                               steps=(1e-3, 1e-4, 1e-5), n_directions=1)
    reached = float(np.max(np.abs(report.input_sensitivity[0])))
    print(f"  JAX sweep: values {report.value_error:.1e}, compiled {report.compiled_error:.1e}, derivatives {report.jvp_error:.1e}, "
          f"reverse {report.vjp_consistency_error:.1e}, sensitivity {reached:.1e}")
    assert report.passed, f"JAX sweep: {report}"
    assert reached > 0, "JAX sweep: the sweep does not reach thrust and torque"
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Setup
# ----------------------------------------------------------------------------------------------------------------------
def rotor_results(trailing_slope, inclination, two_dimensional=True):
    """Results of the test propeller at 49.17 m/s and 207.16 rad/s, its axis tilted by the inclination, each section's
    quarter chord offset from the root's by trailing_slope times its radius."""
    propeller                          = Test_Propeller()
    propeller.use_2d_analysis          = two_dimensional
    propeller.orientation_euler_angles = [0., inclination, 0.]
    c                                  = np.asarray(propeller.chord_distribution)
    propeller.mid_chord_alignment      = trailing_slope[0] * np.asarray(propeller.radius_distribution) + c/4 - c[0]/4
    return rotor_aerodynamic_analysis(propeller, np.array([[49.1744]]), angular_velocity=207.16, blade_pitch_command=0,
                                      angle_of_attack=0, altitude=0)


def thrust_and_torque(trailing_slope, inclination, two_dimensional=True):
    """Thrust magnitude and torque of rotor_results; the thrust magnitude, as the thrust vector has zero components in
    axial flight."""
    results = rotor_results(trailing_slope, inclination, two_dimensional)
    if isinstance(trailing_slope, np.ndarray):
        xp = np
    else:
        import jax.numpy as xp
    return xp.concatenate([xp.linalg.norm(results.thrust, axis=1), xp.ravel(results.torque)])


if __name__ == '__main__':
    main()
