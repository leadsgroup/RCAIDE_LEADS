# VnV/Verification/derivatives/test_aeroelastic_coupling_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import numpy as np

from RCAIDE.Framework.Core import Data, Units
from RCAIDE.Library.Mission.Common.Pre_Process                                                import geometry_preprocess_routine
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution   import generate_vortex_distribution
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates           import full_fuel_masses
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.converge_aeroelastic       import converge_aeroelastic, converge_aeroelastic_jax
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model   import aerodynamic_conditions

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The exact flexible wing: the vortex lattice and the wing beams iterated until the deflection stops changing.
    # On JAX the converged state is differentiated by the implicit function theorem, not through the iterations.
    # The flexible Cessna 172 of test_flexible_wing_cruise is solved at one flight condition on NumPy and on JAX:
    # the two must agree and equal stored values, one compilation must serve a second angle of attack, and the
    # derivatives of the tip deflection and the lift coefficient with respect to the angle of attack and to the
    # skin thickness are compared between forward and reverse mode and with central differences of the NumPy solve.
    # Given the lift the wing carries in place of the angle of attack, the solve must find the angle of attack of the
    # NumPy solve that gave that lift.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    vnv_folder   = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    start_folder = os.getcwd()
    sys.path.insert(0, os.path.join(vnv_folder, "Vehicles"))
    os.chdir(os.path.join(vnv_folder, "Verification", "analysis_aerostructures"))
    sys.path.insert(0, os.getcwd())

    analyses, jig_lattice = build_case()
    check_values_on_jax(analyses, jig_lattice, tolerance=1e-9)
    check_compiled_once(analyses, jig_lattice)
    check_angle_of_attack_derivatives(analyses, jig_lattice, tolerance=1e-7)
    check_skin_thickness_derivatives(analyses, jig_lattice, tolerance=1e-6)
    check_trimmed_to_wing_lift(analyses, jig_lattice, tolerance=1e-7)

    os.chdir(start_folder)
    print('test_aeroelastic_coupling_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_values_on_jax(analyses, jig_lattice, tolerance):
    # tip deflection and lift coefficient of the converged flexible wing: JAX against NumPy, and stored values
    import jax.numpy as jnp

    alpha         = 3.0 * Units.degrees
    numpy_values  = numpy_solution(analyses, jig_lattice, alpha, tolerance=1e-10)
    jax_values    = jax_solution(analyses, jig_lattice, jnp.asarray(alpha))
    assert np.max(np.abs(np.asarray(jax_values[:2]) - numpy_values) / np.abs(numpy_values)) <= tolerance
    assert float(jax_values[2]) <= 1e-10, f"the JAX iteration is not converged: {float(jax_values[2])}"

    stored_values = np.array([0.22288483142578855, 0.48909254885922865])
    assert np.max(np.abs(numpy_values - stored_values) / np.abs(stored_values)) <= 1e-8, list(numpy_values)
    return


def check_compiled_once(analyses, jig_lattice):
    # one compiled solve serves a second angle of attack, and it equals the NumPy solve there
    import jax
    import jax.numpy as jnp

    traces = {'count': 0}
    def solution(alpha):
        traces['count'] += 1
        return jax_solution(analyses, jig_lattice, alpha)

    compiled = jax.jit(solution)
    compiled(jnp.asarray(3.0 * Units.degrees))
    second   = compiled(jnp.asarray(4.0 * Units.degrees))
    assert traces['count'] == 1, f"the coupled solve was traced {traces['count']} times for two angles of attack"
    expected = numpy_solution(analyses, jig_lattice, 4.0 * Units.degrees, tolerance=1e-10)
    assert np.max(np.abs(np.asarray(second[:2]) - expected) / np.abs(expected)) <= 1e-9
    return


def check_angle_of_attack_derivatives(analyses, jig_lattice, tolerance):
    # d(tip deflection, lift coefficient) / d(angle of attack): forward against reverse, and against central
    # differences of the NumPy iteration converged to 1e-12
    import jax
    import jax.numpy as jnp

    alpha   = 3.0 * Units.degrees
    forward = np.asarray(jax.jacfwd(lambda a: jax_solution(analyses, jig_lattice, a)[:2])(jnp.asarray(alpha)))
    reverse = np.asarray(jax.jacrev(lambda a: jax_solution(analyses, jig_lattice, a)[:2])(jnp.asarray(alpha)))
    step    = 1e-4
    central = (numpy_solution(analyses, jig_lattice, alpha + step, 1e-12) - numpy_solution(analyses, jig_lattice, alpha - step, 1e-12)) / (2 * step)
    print(f'  angle of attack: forward against reverse {np.max(np.abs(forward - reverse) / np.abs(forward)):.1e}, '
          f'forward against central differences {np.max(np.abs(forward - central) / np.abs(central)):.1e}')
    assert np.max(np.abs(forward - reverse) / np.abs(forward)) <= 1e-10
    assert np.max(np.abs(forward - central) / np.abs(central)) <= tolerance

    stored_derivatives = np.array([2.544195661491359, 5.511179647998073])
    assert np.max(np.abs(forward - stored_derivatives) / np.abs(stored_derivatives)) <= 1e-7, list(forward)
    return


def check_skin_thickness_derivatives(analyses, jig_lattice, tolerance):
    # d(tip deflection, lift coefficient) / d(upper skin thickness, in tenths of a millimeter): the stiffness of the
    # wing changes, and with it the converged shape and its lift
    import jax
    import jax.numpy as jnp

    alpha     = 3.0 * Units.degrees
    structure = analyses.vehicle.wings.main_wing.structural
    stored    = structure.top_skin.thickness

    def numpy_at(skin):
        structure.top_skin.thickness = skin * 1e-4
        values = numpy_solution(analyses, jig_lattice, alpha, 1e-12)
        structure.top_skin.thickness = stored
        return values

    def jax_at(skin):
        structure.top_skin.thickness = skin * 1e-4
        values = jax_solution(analyses, jig_lattice, jnp.asarray(alpha))[:2]
        structure.top_skin.thickness = stored
        return values

    skin    = stored / 1e-4
    forward = np.asarray(jax.jacfwd(jax_at)(jnp.asarray(skin)))
    reverse = np.asarray(jax.jacrev(jax_at)(jnp.asarray(skin)))
    step    = 1e-3
    central = (numpy_at(skin + step) - numpy_at(skin - step)) / (2 * step)
    print(f'  skin thickness: forward against reverse {np.max(np.abs(forward - reverse) / np.abs(forward)):.1e}, '
          f'forward against central differences {np.max(np.abs(forward - central) / np.abs(central)):.1e}')
    assert np.max(np.abs(forward - reverse) / np.abs(forward)) <= 1e-10
    assert np.max(np.abs(forward - central) / np.abs(central)) <= tolerance

    stored_derivatives = np.array([-0.022629492735421558, -0.0011705507105920672])
    assert np.max(np.abs(forward - stored_derivatives) / np.abs(stored_derivatives)) <= 1e-7, list(forward)
    return

def check_trimmed_to_wing_lift(analyses, jig_lattice, tolerance):
    # the wing lift of the NumPy solve at 4 degrees is given to the JAX solve started at 3 degrees: it must return
    # 4 degrees and the same tip deflection. d(angle of attack)/d(wing lift) is compared between forward and reverse
    # mode and with the inverse of the central difference of the NumPy wing lift with angle of attack.
    import jax
    import jax.numpy as jnp

    alpha      = 4.0 * Units.degrees
    vehicle    = analyses.vehicle
    area_ratio = vehicle.wings.main_wing.areas.reference / vehicle.reference_area

    def numpy_wing_lift(angle):
        lattice, structure, history = converge_aeroelastic(flight_conditions(vehicle, angle), analyses.aerodynamics.settings, vehicle, analyses.aerostructures, jig_lattice, 1e-12, 200)
        return lattice.CLift_wings['main_wing'][0, 0] * area_ratio, structure.main_wing.deflection[0, -1, 2]

    def trimmed(lift):
        conditions = flight_conditions(vehicle, jnp.asarray(3.0 * Units.degrees))
        lattice, structure, angle, delta = converge_aeroelastic_jax(conditions, analyses.aerodynamics.settings, vehicle, analyses.aerostructures, jig_lattice, 1e-12, 200,
                                                                    lift_coefficient=lift, lifting_wing_tag='main_wing')
        return jnp.stack((angle, structure.main_wing.deflection[0, -1, 2], delta))

    lift, tip = numpy_wing_lift(alpha)
    values    = np.asarray(jax.jit(trimmed)(jnp.asarray(lift)))
    assert abs(values[0] - alpha) / alpha <= tolerance, (values[0], alpha)
    assert abs(values[1] - tip) / abs(tip) <= tolerance, (values[1], tip)
    assert values[2] <= 1e-10, f"the trimmed JAX iteration is not converged: {values[2]}"

    forward = float(jax.jacfwd(lambda value: trimmed(value)[0])(jnp.asarray(lift)))
    reverse = float(jax.grad(lambda value: trimmed(value)[0])(jnp.asarray(lift)))
    step    = 1e-4
    central = 2 * step / (numpy_wing_lift(alpha + step)[0] - numpy_wing_lift(alpha - step)[0])
    print(f'  wing lift: angle of attack against NumPy {abs(values[0] - alpha) / alpha:.1e}, forward against reverse {abs(forward - reverse) / abs(forward):.1e}, '
          f'forward against central differences {abs(forward - central) / abs(central):.1e}')
    assert abs(forward - reverse) / abs(forward) <= 1e-10
    assert abs(forward - central) / abs(central) <= tolerance

    stored_derivative = 0.2016791813123125
    assert abs(forward - stored_derivative) / abs(stored_derivative) <= 1e-7, forward
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def build_case():
    """Analyses of the flexible Cessna 172 of test_flexible_wing_cruise, and its undeformed lattice."""
    from test_flexible_wing_cruise import build_analyses

    analyses = build_analyses('coupled')
    geometry_preprocess_routine(analyses)
    jig_lattice = generate_vortex_distribution(flight_conditions(analyses.vehicle, 0.0), analyses.aerodynamics.settings, analyses.vehicle)
    return analyses, jig_lattice


def flight_conditions(vehicle, alpha):
    """One flight condition at Mach 0.185, with the density and speed of sound of 8,000 ft and full tanks."""
    mach, speed_of_sound, density         = 0.185, 330.8, 0.9629
    conditions                             = aerodynamic_conditions(mach, 0.0)
    conditions.aerodynamics.angles.alpha   = alpha * np.ones((1, 1))
    conditions.freestream.velocity         = np.array([[mach * speed_of_sound]])
    conditions.freestream.density          = np.array([[density]])
    conditions.freestream.dynamic_pressure = np.array([[0.5 * density * (mach * speed_of_sound)**2]])
    conditions.freestream.gravity          = np.array([[9.81]])
    conditions.aerostructures              = Data()
    conditions.weights                     = Data(components=Data(mass=full_fuel_masses(vehicle, 1)))
    return conditions


def numpy_solution(analyses, jig_lattice, alpha, tolerance):
    """Tip deflection [m] and lift coefficient of the converged flexible wing, by the NumPy iteration."""
    conditions = flight_conditions(analyses.vehicle, alpha)
    lattice, structure, history = converge_aeroelastic(conditions, analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, jig_lattice, tolerance, 200)
    assert history[-1] < tolerance
    return np.array([structure.main_wing.deflection[0, -1, 2], lattice.CLift[0, 0]])


def jax_solution(analyses, jig_lattice, alpha):
    """Tip deflection [m], lift coefficient and the change of deflection over span in one more pass, on JAX."""
    import jax.numpy as jnp

    conditions = flight_conditions(analyses.vehicle, alpha)
    lattice, structure, angle, delta = converge_aeroelastic_jax(conditions, analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, jig_lattice, 1e-12, 200)
    return jnp.stack((structure.main_wing.deflection[0, -1, 2], lattice.CLift[0, 0], delta))


if __name__ == '__main__':
    main()
