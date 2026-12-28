# VnV/Verification/derivatives/test_limit_load_response_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import numpy as np

from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Mission.Common.Pre_Process                                                  import geometry_preprocess_routine
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution     import generate_vortex_distribution
from RCAIDE.Library.Methods.Aerostructures.Common.compute_maneuver_load_cases                   import compute_maneuver_load_cases
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.converge_aeroelastic         import converge_aeroelastic
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_limit_load_response  import limit_load_inputs, limit_load_case_arrays, compute_limit_load_response, compute_limit_load_gradients
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model     import aerodynamic_conditions

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The wing structure at limit loads as one compiled function of every float of the vehicle. The straight wing of
    # test_size_wingbox is run at the three corners of a maneuvering envelope. The compiled cases are checked against
    # the NumPy iteration and stored values, and their gradients against the cases at two moved vehicles.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    vnv_folder = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    sys.path.insert(0, os.path.join(vnv_folder, "Verification", "analysis_aerostructures"))

    analyses, cases   = build_case(span=20.0, skin_change=0.0)
    values, structure, paths = limit_load_inputs(analyses.vehicle)

    # the geometry is set up once more, as a design problem does between reading the values and tracing the cases
    geometry_preprocess_routine(analyses)
    case_values, fuel_tags, fuel_values = limit_load_case_arrays(analyses, cases)
    compiled, gradients                 = compile_cases(analyses, case_values, fuel_tags, fuel_values)

    check_values_against_numpy(analyses, cases, compiled, values, case_values)
    check_span_derivative(compiled, gradients, values, case_values)
    check_skin_thickness_derivative(compiled, gradients, values, case_values)
    check_mass_derivative(compiled, gradients, values, case_values)

    print('test_limit_load_response_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_values_against_numpy(analyses, cases, compiled, values, case_values):
    # each case carries its lift and is converged
    utilization, tip_deflection, angle_of_attack, lift_error, change = compiled(values, case_values)
    utilization     = np.asarray(utilization)
    tip_deflection  = np.asarray(tip_deflection)
    angle_of_attack = np.asarray(angle_of_attack)
    for c in range(len(cases)):
        assert abs(lift_error[c] / cases[c].lift_coefficient) <= 1e-7, (cases[c].tag, lift_error[c])
        assert change[c] <= 1e-7, (cases[c].tag, change[c])

    # the NumPy iteration at the angle of attack found gives the same utilization and tip deflection
    for c in range(len(cases)):
        numpy_utilization, numpy_tip_deflection = numpy_case(analyses, cases[c], angle_of_attack[c])
        assert abs(utilization[c] - numpy_utilization) <= 1e-7 * abs(numpy_utilization), (cases[c].tag, utilization[c], numpy_utilization)
        assert abs(tip_deflection[c] - numpy_tip_deflection) <= 1e-7 * abs(numpy_tip_deflection), (cases[c].tag, tip_deflection[c], numpy_tip_deflection)

    utilization_truth    = np.array([0.49383887508024576, 0.494412311402396, 0.20673623261180554])
    tip_deflection_truth = np.array([0.33613066394368174, 0.33673378373354546, -0.13461060596056115])
    assert np.max(np.abs(utilization - utilization_truth) / np.abs(utilization_truth)) <= 1e-7, list(utilization)
    assert np.max(np.abs(tip_deflection - tip_deflection_truth) / np.abs(tip_deflection_truth)) <= 1e-7, list(tip_deflection)
    return


def check_span_derivative(compiled, gradients, values, case_values):
    # the span moved by 1 mm each way: the two vehicles are set up on NumPy and run by the cases compiled for the first
    step         = 1e-3
    plus_values  = moved_vehicle_values(span=20.0 + step, skin_change=0.0)
    minus_values = moved_vehicle_values(span=20.0 - step, skin_change=0.0)
    chained      = gradients_times_change(gradients(values), plus_values, minus_values, step)
    central      = central_difference(compiled, plus_values, case_values, minus_values, case_values, step)
    assert compiled._cache_size() == 1, 'the limit-load cases were compiled again for a moved vehicle'

    difference = np.max(np.abs(chained - central) / np.abs(central))
    print(f'  span: gradient against the cases at two moved vehicles {difference:.1e}')
    assert difference <= 1e-5, (chained, central)

    # d(utilization)/d(span) [1/m] and d(tip deflection)/d(span) at the three cases
    derivatives_truth = np.array([[0.0191244306488466, 0.0208148100093238, 0.0079464207871836],
                                  [0.0471521681937334, 0.0484694147446803, -0.0193231934806135]])
    assert np.max(np.abs(chained - derivatives_truth) / np.abs(derivatives_truth)) <= 1e-6, [list(row) for row in chained]
    return


def check_skin_thickness_derivative(compiled, gradients, values, case_values):
    # the upper skin moved by a micrometer each way
    step         = 1e-6
    plus_values  = moved_vehicle_values(span=20.0, skin_change=+step)
    minus_values = moved_vehicle_values(span=20.0, skin_change=-step)
    chained      = gradients_times_change(gradients(values), plus_values, minus_values, step)
    central      = central_difference(compiled, plus_values, case_values, minus_values, case_values, step)

    difference = np.max(np.abs(chained - central) / np.abs(central))
    print(f'  skin thickness: gradient against the cases at two moved vehicles {difference:.1e}')
    assert difference <= 1e-5, (chained, central)

    # d(utilization)/d(thickness) [1/m] and d(tip deflection)/d(thickness) at the three cases
    derivatives_truth = np.array([[-45.728352353330635, -45.91054187547116, -4.400486111262628],
                                  [-18.85725294143408, -19.012840820269975, 7.574379139679144]])
    assert np.max(np.abs(chained - derivatives_truth) / np.abs(derivatives_truth)) <= 1e-6, [list(row) for row in chained]
    return


def check_mass_derivative(compiled, gradients, values, case_values):
    # the mass of every case moved by 1 kg each way; it is the last of the six numbers of a case
    step        = 1.0
    mass        = 5
    plus_cases  = np.array(case_values)
    minus_cases = np.array(case_values)
    plus_cases[:, mass]  += step
    minus_cases[:, mass] -= step
    central     = central_difference(compiled, values, plus_cases, values, minus_cases, step)

    utilization_gradients, tip_deflection_gradients = gradients(values)
    gradient    = np.array([np.asarray(utilization_gradients[1])[:, mass], np.asarray(tip_deflection_gradients[1])[:, mass]])
    difference  = np.max(np.abs(gradient - central) / np.abs(central))
    print(f'  mass of the case: gradient against the cases at two moved masses {difference:.1e}')
    assert difference <= 1e-5, (gradient, central)

    # d(utilization)/d(mass) [1/kg] and d(tip deflection)/d(mass) [m/kg] at the three cases
    derivatives_truth = np.array([[6.6881777542951e-05, 6.505164614182612e-05, 2.502436356207156e-05],
                                  [4.6911221701889843e-05, 4.5660364746631105e-05, -1.827574291860997e-05]])
    assert np.max(np.abs(gradient - derivatives_truth) / np.abs(derivatives_truth)) <= 1e-6, [list(row) for row in gradient]
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def build_case(span, skin_change):
    """Analyses of the straight wing of test_size_wingbox with a coarse lattice, at a span and a change of the upper
    skin thickness, and the three maneuver cases of its heavy mass state."""
    from test_size_wingbox import build_analyses

    analyses = build_analyses(span=span)
    analyses.aerodynamics.settings.number_of_spanwise_vortices  = 10
    analyses.aerodynamics.settings.number_of_chordwise_vortices = 2
    skin           = analyses.vehicle.wings.main_wing.structural.top_skin
    skin.thickness = skin.thickness + skin_change
    states         = [Data(tag='heavy', mass=9000.0, fuel_masses={})]
    cases          = compute_maneuver_load_cases(analyses.vehicle, 70.0, 90.0, 112.5, states, positive_limit_load=2.5)
    return analyses, cases


def compile_cases(analyses, case_values, fuel_tags, fuel_values):
    """The limit-load cases and their gradients, compiled as functions of the floats of the vehicle."""
    import jax

    def response(vehicle_values, case_numbers):
        result = compute_limit_load_response(vehicle_values, case_numbers, fuel_values, analyses, fuel_tags)
        return result.utilization, result.tip_deflection, result.angle_of_attack, result.lift_error, result.change

    def gradients(vehicle_values):
        return compute_limit_load_gradients(vehicle_values, case_values, fuel_values, analyses, fuel_tags)

    return jax.jit(response), jax.jit(gradients)


def moved_vehicle_values(span, skin_change):
    """The floats of the wing set up at another span or skin thickness."""
    analyses, cases   = build_case(span, skin_change)
    values, structure, paths = limit_load_inputs(analyses.vehicle)
    return values


def gradients_times_change(gradients, plus_values, minus_values, step):
    """d(utilization, tip deflection)/d(a design variable) at each case, from the gradients with every float of the
    vehicle times the change of those floats between the two moved vehicles. (2, n_cases)"""
    utilization_gradients, tip_deflection_gradients = gradients
    n_cases = len(utilization_gradients[1])
    chained = np.zeros((2, n_cases))
    for i in range(len(plus_values)):
        change = (plus_values[i] - minus_values[i]) / (2 * step)
        for c in range(n_cases):
            chained[0, c] += np.sum(np.asarray(utilization_gradients[0][i])[c] * change)
            chained[1, c] += np.sum(np.asarray(tip_deflection_gradients[0][i])[c] * change)
    return chained


def central_difference(compiled, plus_values, plus_cases, minus_values, minus_cases, step):
    """d(utilization, tip deflection)/d(a design variable) at each case, by the central difference of the compiled
    cases at two vehicles and their case numbers, moved up and down by step. (2, n_cases)"""
    plus  = compiled(plus_values, plus_cases)
    minus = compiled(minus_values, minus_cases)
    utilization_derivative    = (np.asarray(plus[0]) - np.asarray(minus[0])) / (2 * step)
    tip_deflection_derivative = (np.asarray(plus[1]) - np.asarray(minus[1])) / (2 * step)
    return np.array([utilization_derivative, tip_deflection_derivative])


def numpy_case(analyses, case, alpha):
    """Utilization and tip deflection [m] of the wing in a load case at an angle of attack, by the NumPy iteration."""
    vehicle                                = analyses.vehicle
    settings                               = analyses.aerostructures.settings
    conditions                             = aerodynamic_conditions(case.mach_number, alpha)
    conditions.freestream.dynamic_pressure = np.array([[case.dynamic_pressure]])
    conditions.freestream.density          = np.array([[case.density]])
    conditions.freestream.gravity          = np.array([[case.gravity]])
    conditions.aerostructures              = Data()
    conditions.control_surfaces            = Data()
    conditions.weights                     = Data(components=Data(mass=Data()))
    jig_lattice                            = generate_vortex_distribution(conditions, analyses.aerodynamics.settings, vehicle)

    # the beams read the load factor of the case from the settings
    settings.load_factor = case.load_factor
    lattice, structure, history = converge_aeroelastic(conditions, analyses.aerodynamics.settings, vehicle, analyses.aerostructures, jig_lattice, 1e-11, 300)
    settings.load_factor = 1.0
    assert history[-1] < 1e-11
    return structure.main_wing.utilization[0, 0], structure.main_wing.deflection[0, -1, 2]


if __name__ == '__main__':
    main()
