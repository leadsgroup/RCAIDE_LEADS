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
    # A swept blade has its sections moved around the disc, an azimuth offset at each radius, so a nonzero sweep needs
    # the azimuthal (2D) analysis. The sweep here grows with the radius, 0.05 r, which offsets every station by the same
    # angle: in axial flight the inflow is the same at every azimuth, so the performance must not change, while in
    # inclined flight it does. On JAX the sweep can be a design input, so it must reach the performance and its
    # derivatives must match central differences.
    check_axial_flight_unchanged()
    check_inclined_flight_changed()
    check_sweep_needs_2d_analysis()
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
def check_axial_flight_unchanged():
    unswept = thrust_and_torque(np.array([0.0]), inclination=0.0)
    swept   = thrust_and_torque(np.array([0.05]), inclination=0.0)
    error   = np.max(np.abs(swept - unswept) / np.abs(unswept))
    assert error < 1e-12, f"axial flight: the sweep changed thrust and torque by {error}"
    print(f"  axial flight: a sweep proportional to the radius leaves thrust and torque unchanged ({error:.1e})")
    return


def check_inclined_flight_changed():
    unswept = thrust_and_torque(np.array([0.0]), inclination=20. * Units.degrees)
    swept   = thrust_and_torque(np.array([0.05]), inclination=20. * Units.degrees)
    change  = np.max(np.abs(swept - unswept) / np.abs(unswept))
    assert change > 1e-7, f"inclined flight: the sweep does not reach thrust and torque ({change})"
    print(f"  inclined flight: the sweep changes thrust and torque ({change:.1e})")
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


def check_sweep_needs_2d_analysis():
    try:
        thrust_and_torque(np.array([0.05]), inclination=20. * Units.degrees, two_dimensional=False)
    except ValueError as error:
        print(f"  a sweep without the 2D analysis: {error}")
        return
    raise AssertionError("a nonzero sweep without the 2D analysis did not raise")


def thrust_and_torque(sweep_slope, inclination, two_dimensional=True):
    """Thrust magnitude and torque of the test propeller at 49.17 m/s and 207.16 rad/s, its blade swept by sweep_slope times the
    radius, its axis tilted by the inclination."""
    propeller                          = Test_Propeller()
    propeller.use_2d_analysis          = two_dimensional
    propeller.orientation_euler_angles = [0., inclination, 0.]
    propeller.sweep_distribution       = sweep_slope[0] * np.asarray(propeller.radius_distribution)
    results = rotor_aerodynamic_analysis(propeller, np.array([[49.1744]]), angular_velocity=207.16, blade_pitch_command=0,
                                         angle_of_attack=0, altitude=0)
    if isinstance(sweep_slope, np.ndarray):
        xp = np
    else:
        import jax.numpy as xp
    # the thrust magnitude, as the thrust vector has zero components in axial flight
    return xp.concatenate([xp.linalg.norm(results.thrust, axis=1), xp.ravel(results.torque)])


if __name__ == '__main__':
    main()
