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
    # The wing structure at limit loads as one compiled function of every float of the vehicle: each case is the exact
    # flexible wing at the angle of attack at which the wing carries the lift of the case. The straight wing of
    # test_size_wingbox is run at the three corners of a maneuvering envelope. The compiled cases must equal the NumPy
    # iteration at the angles of attack found and stored values, one compilation must serve a second vehicle, and the
    # gradients with every float of the vehicle, multiplied by the change of those floats between two vehicles set up
    # at a moved span or a moved skin thickness, must equal the difference of the compiled cases at the two vehicles.
    # The numbers of the cases are inputs too: the gradient with the mass of a case is checked the same way.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    vnv_folder = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    sys.path.insert(0, os.path.join(vnv_folder, "Verification", "analysis_aerostructures"))

    analyses, cases = build_case(span=20.0, skin_change=0.0)
    values, structure = limit_load_inputs(analyses.vehicle)

    # the setup of a vehicle replaces some of its containers (the origins of the wing segments): run again here, so
    # that the cases are traced on a vehicle whose containers are not those the values were read from
    geometry_preprocess_routine(analyses)
    case_values, fuel_tags, fuel_values = limit_load_case_arrays(analyses, cases)

    traces = {'count': 0}
    def response_of(vehicle_values, case_numbers):
        traces['count'] += 1
        response = compute_limit_load_response(vehicle_values, case_numbers, fuel_values, analyses, fuel_tags)
        return response.utilization, response.tip_deflection, response.angle_of_attack, response.lift_error, response.change
    compiled  = jax.jit(response_of)
    gradients = jax.jit(lambda vehicle_values: compute_limit_load_gradients(vehicle_values, case_values, fuel_values, analyses, fuel_tags))

    check_values_against_numpy(analyses, cases, compiled, values, case_values, tolerance=1e-7)
    check_span_derivative(compiled, gradients, values, case_values, structure, traces, tolerance=1e-5)
    check_skin_thickness_derivative(compiled, gradients, values, case_values, structure, tolerance=1e-5)
    check_mass_derivative(compiled, gradients, values, case_values, tolerance=1e-5)

    print('test_limit_load_response_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_values_against_numpy(analyses, cases, compiled, values, case_values, tolerance):
    # each case carries its lift and is converged, and the NumPy iteration at its angle of attack gives the same
    # utilization and tip deflection
    utilization, tip_deflection, angle_of_attack, lift_error, change = [np.asarray(value) for value in compiled(values, case_values)]
    lift = np.array([case.lift_coefficient for case in cases])
    assert np.max(np.abs(lift_error / lift)) <= tolerance, lift_error
    assert np.max(change) <= 1e-7, change

    for c, case in enumerate(cases):
        numpy_utilization, numpy_tip = numpy_case(analyses, case, angle_of_attack[c])
        assert abs(utilization[c] - numpy_utilization) / abs(numpy_utilization) <= tolerance, (case.tag, utilization[c], numpy_utilization)
        assert abs(tip_deflection[c] - numpy_tip) / abs(numpy_tip) <= tolerance, (case.tag, tip_deflection[c], numpy_tip)

    stored_utilization    = np.array([0.49383887508024576, 0.494412311402396, 0.20673623261180554])
    stored_tip_deflection = np.array([0.33613066394368174, 0.33673378373354546, -0.13461060596056115])
    assert np.max(np.abs(utilization - stored_utilization) / np.abs(stored_utilization)) <= 1e-7, list(utilization)
    assert np.max(np.abs(tip_deflection - stored_tip_deflection) / np.abs(stored_tip_deflection)) <= 1e-7, list(tip_deflection)
    return


def check_span_derivative(compiled, gradients, values, case_values, structure, traces, tolerance):
    # the span moved by 1 mm each way: the wing, its lattice and its beams are set up again on NumPy, and the two
    # vehicles are run by the function compiled for the first
    step              = 1e-3
    chained, central  = chained_and_central(compiled, gradients, values, case_values, structure, step, plus=dict(span=20.0 + step, skin_change=0.0), minus=dict(span=20.0 - step, skin_change=0.0))
    assert traces['count'] == 1, f"the limit-load cases were traced {traces['count']} times for three vehicles"
    difference = np.max(np.abs(chained - central) / np.abs(central))
    print(f'  span: gradient against the cases at two moved vehicles {difference:.1e}')
    assert difference <= tolerance, (chained, central)

    stored_derivatives = np.array([[0.0191244306488466, 0.0208148100093238, 0.0079464207871836], [0.0471521681937334, 0.0484694147446803, -0.0193231934806135]])
    assert np.max(np.abs(chained - stored_derivatives) / np.abs(stored_derivatives)) <= 1e-6, [list(row) for row in chained]
    return


def check_skin_thickness_derivative(compiled, gradients, values, case_values, structure, tolerance):
    # the upper skin moved by a micrometer each way
    step              = 1e-6
    chained, central  = chained_and_central(compiled, gradients, values, case_values, structure, step, plus=dict(span=20.0, skin_change=+step), minus=dict(span=20.0, skin_change=-step))
    difference = np.max(np.abs(chained - central) / np.abs(central))
    print(f'  skin thickness: gradient against the cases at two moved vehicles {difference:.1e}')
    assert difference <= tolerance, (chained, central)

    stored_derivatives = np.array([[-45.728352353330635, -45.91054187547116, -4.400486111262628], [-18.85725294143408, -19.012840820269975, 7.574379139679144]])
    assert np.max(np.abs(chained - stored_derivatives) / np.abs(stored_derivatives)) <= 1e-6, [list(row) for row in chained]
    return

def check_mass_derivative(compiled, gradients, values, case_values, tolerance):
    # the mass of every case moved by 1 kg each way
    step        = 1.0
    up, down    = np.array(case_values), np.array(case_values)
    up[:, 5]   += step
    down[:, 5] -= step
    plus, minus = compiled(values, up), compiled(values, down)
    central     = np.array([(np.asarray(plus[output]) - np.asarray(minus[output])) / (2 * step) for output in (0, 1)])
    gradient    = np.array([np.asarray(case_gradient)[:, 5] for vehicle_gradient, case_gradient, fuel_gradient in gradients(values)])
    difference  = np.max(np.abs(gradient - central) / np.abs(central))
    print(f'  mass of the case: gradient against the cases at two moved masses {difference:.1e}')
    assert difference <= tolerance, (gradient, central)

    stored_derivatives = np.array([[6.6881777542951e-05, 6.505164614182612e-05, 2.502436356207156e-05], [4.6911221701889843e-05, 4.5660364746631105e-05, -1.827574291860997e-05]])
    assert np.max(np.abs(gradient - stored_derivatives) / np.abs(stored_derivatives)) <= 1e-6, [list(row) for row in gradient]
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


def chained_and_central(compiled, gradients, values, case_values, structure, step, plus, minus):
    """d(utilization, tip deflection)/d(a design variable) at each case, two ways: the gradients with every float of
    the vehicle times the change of those floats between the vehicles set up at the two moved designs, and the central
    difference of the compiled cases at those two vehicles. Each (2, n_cases)."""
    moved_values = []
    for design in (plus, minus):
        moved_analyses, moved_cases = build_case(**design)
        moved, moved_structure = limit_load_inputs(moved_analyses.vehicle)
        assert moved_structure == structure, 'the moved vehicle has another structure'
        moved_values.append(moved)

    change  = [(up - down) / (2 * step) for up, down in zip(*moved_values)]
    chained = np.zeros((2, 3))
    for output, (vehicle_gradient, case_gradient, fuel_gradient) in enumerate(gradients(values)):
        for entry, entry_change in zip(vehicle_gradient, change):
            chained[output] += np.sum(np.asarray(entry) * entry_change, axis=tuple(range(1, np.ndim(entry))))

    up, down = compiled(moved_values[0], case_values), compiled(moved_values[1], case_values)
    central  = np.array([(np.asarray(up[output]) - np.asarray(down[output])) / (2 * step) for output in (0, 1)])
    return chained, central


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

    settings.load_factor = case.load_factor
    lattice, structure, history = converge_aeroelastic(conditions, analyses.aerodynamics.settings, vehicle, analyses.aerostructures, jig_lattice, 1e-11, 300)
    settings.load_factor = 1.0
    assert history[-1] < 1e-11
    return structure.main_wing.utilization[0, 0], structure.main_wing.deflection[0, -1, 2]


if __name__ == '__main__':
    main()
