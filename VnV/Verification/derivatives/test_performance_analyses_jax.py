# VnV/Verification/derivatives/test_performance_analyses_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

from RCAIDE.Library.Methods.Performance.compute_stall_speed            import compute_stall_speed
from RCAIDE.Library.Methods.Performance.compute_landing_field_length   import compute_landing_field_length
from RCAIDE.Library.Methods.Performance.compute_take_off_field_length  import compute_take_off_field_length

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Vehicles'))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'aircraft_performance'))
from Embraer_190 import vehicle_setup, configs_setup
from take_off_field_length_test import analyses_setup

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The stall speed, the landing field length and the takeoff field length of the Embraer 190 as functions of the
    # aircraft mass, the airport altitude and the temperature offset, run on NumPy, on JAX and compiled with jax.jit.
    # The forward and reverse derivatives are compared with central differences of the NumPy path and with each
    # other, and the values and the derivatives with stored ones.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    vehicle  = vehicle_setup()
    configs  = configs_setup(vehicle)
    analyses = analyses_setup(configs)

    check_stall_speed(analyses.takeoff)
    check_landing_field_length(analyses.landing)
    check_take_off_field_length(analyses.takeoff)
    print('test_performance_analyses_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_stall_speed(analyses):
    def stall_speed(mass, altitude, delta_ISA):
        results = compute_stall_speed(analyses, altitude[0], delta_ISA[0], mass[0])
        return results.stall_speed, results.maximum_lift_coefficient

    inputs             = (np.array([51800.]), np.array([300.]), np.array([5.]))
    stored_values      = [61.166949652815795, 2.3915436759174926]
    stored_derivatives = [0.0005904145719383765, 0.0031165633767287638, 0.11640010121117585]
    check_analysis('stall speed and maximum lift coefficient', stall_speed, inputs, stored_values, stored_derivatives, 1e-12)
    return

def check_landing_field_length(analyses):
    def landing_field_length(mass, altitude, delta_ISA):
        analyses.vehicle.mass_properties.landing = mass[0]
        results = compute_landing_field_length(analyses, altitude[0], delta_ISA[0])
        return results.field_length, results.freestream.velocity

    inputs             = (np.array([43000.]), np.array([300.]), np.array([5.]))
    stored_values      = [1364.5678992949754, 66.32089931510438]
    stored_derivatives = [0.025920183704534305, 0.11323178790680687, 4.215531697135488]
    check_analysis('landing field length and reference speed', landing_field_length, inputs, stored_values, stored_derivatives, 1e-12)
    analyses.vehicle.mass_properties.landing = None
    return

def check_take_off_field_length(analyses):
    takeoff_mass = analyses.vehicle.mass_properties.takeoff

    def take_off_field_length(mass, altitude, delta_ISA):
        analyses.vehicle.mass_properties.takeoff = mass[0]
        results = compute_take_off_field_length(analyses, altitude[0], delta_ISA[0])
        return results.field_length, results.second_segment_climb_gradient

    # the engines are matched by one solver on NumPy and another on JAX, which agree to about 1e-8
    inputs             = (np.array([51800.]), np.array([300.]), np.array([5.]))
    stored_values      = [1733.3158881442052, 0.016508296362940725]
    stored_derivatives = [0.06392112709619815, 0.2752180187672142, 20.371852284171915]
    check_analysis('takeoff field length and second segment climb gradient', take_off_field_length, inputs, stored_values, stored_derivatives, 1e-7)
    analyses.vehicle.mass_properties.takeoff = takeoff_mass
    return

def check_analysis(name, function, inputs, stored_values, stored_derivatives, value_tolerance):
    import jax
    import jax.numpy as jnp
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives

    report = check_derivatives(function, inputs, steps=(1e-4, 1e-5, 1e-6), n_directions=3, value_tolerance=value_tolerance,
                               derivative_tolerance=1e-6)
    print(f"  {name}: values {report.value_error:.1e}, compiled {report.compiled_error:.1e}, "
          f"derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
    assert report.passed, f"{name}: JAX check failed: {report}"
    reached = [float(np.max(np.abs(s))) for s in report.input_sensitivity]
    assert min(reached) > 0, f"{name}: inputs that do not reach the answers: {reached}"

    # the answers, and the derivatives of the first answer with the mass, the altitude and the temperature offset
    jax_inputs  = [jnp.asarray(x) for x in inputs]
    values      = np.array([np.ravel(np.asarray(value))[0] for value in function(*jax_inputs)])
    first       = jax.jacfwd(function, argnums=(0, 1, 2))(*jax_inputs)[0]
    derivatives = np.array([np.ravel(np.asarray(derivative))[0] for derivative in first])
    print('    values     ', list(values))
    print('    derivatives', list(derivatives))
    assert np.max(np.abs(values / np.array(stored_values) - 1)) < 1e-7, f"{name}: values moved"
    assert np.max(np.abs(derivatives / np.array(stored_derivatives) - 1)) < 1e-6, f"{name}: derivatives moved"
    return


if __name__ == '__main__':
    main()
