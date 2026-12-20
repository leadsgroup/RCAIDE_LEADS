# VnV/Verification/derivatives/test_design_problem_limit_loads_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import numpy as np

from RCAIDE.Framework.Core import Data, Units
from RCAIDE.Framework.Optimization.Common import Design_Problem, Limit_Loads, evaluate_design
from RCAIDE.Library.Methods.Aerostructures.Common.compute_maneuver_load_cases import compute_maneuver_load_cases

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A design problem whose outputs include the wing structure at limit loads. The straight wing of test_size_wingbox
    # is the vehicle, without missions. The variables are the span, the upper skin thickness and the takeoff mass,
    # which is the mass of every load case, so the three ways a variable reaches the cases are covered: through the
    # geometry, through the gauges and through the numbers of the cases. The derivatives (the gradients of the cases
    # times the change of the setup) must equal those of the same problem with the cases solved at the moved designs,
    # and stored values. derivative_method 'reverse' must give the same, and so must a problem that is evaluated
    # without derivatives first.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    vnv_folder = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    sys.path.insert(0, os.path.join(vnv_folder, "Verification", "analysis_aerostructures"))

    problem = define_problem()
    first = check_outputs_and_derivatives(problem, tolerance=1e-5)
    check_reverse_method(problem, first)
    check_design_evaluated_first(first)
    check_configuration_of_the_cases()

    print('test_design_problem_limit_loads_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_outputs_and_derivatives(problem, tolerance):
    design = {variable[0]: variable[1] for variable in problem.variables}
    result = evaluate_design(problem, design)
    assert np.all(problem.limit_loads.design.converged)

    # the same problem with the cases solved at the two moved designs of each variable
    problem.derivative_method = 'finite_difference'
    solved_again              = evaluate_design(problem, design)
    problem.derivative_method = 'mission_derivative'

    names = [f'limit_load_{quantity}_{c}' for quantity in ('utilization', 'tip_deflection') for c in range(3)]
    for name in names:
        assert result.outputs[name] == solved_again.outputs[name]
        difference = np.max(np.abs(result.derivatives[name] - solved_again.derivatives[name]) / np.abs(solved_again.derivatives[name]))
        assert difference <= tolerance, (name, result.derivatives[name], solved_again.derivatives[name])
    largest = max(np.max(np.abs(result.derivatives[name] - solved_again.derivatives[name]) / np.abs(solved_again.derivatives[name])) for name in names)
    print(f'  limit-load derivatives against the cases solved at the moved designs {largest:.1e}')

    # the output of the problem's own function keeps its derivative
    assert np.allclose(result.derivatives['span'], [1.0, 0.0, 0.0], rtol=1e-9, atol=1e-12)

    stored_outputs     = np.array([0.4938388750801706, 0.494412311402396, 0.20673623261180554, 0.33613066394362334, 0.33673378373354546, -0.13461060596056115])
    stored_derivatives = np.array([[ 0.019124430645366796, -45.728352352204425,  6.688177754291989e-05],
                                   [ 0.02081481000928687,  -45.91054187543747,   6.505164614179983e-05],
                                   [ 0.007946420793295878,  -4.4004861131833115, 2.502436356206217e-05],
                                   [ 0.047152168191283476, -18.857252940698057,  4.691122170186911e-05],
                                   [ 0.048469414744598226, -19.012840820257285,  4.566036474661264e-05],
                                   [-0.01932319347425947,    7.574379137661245, -1.827574291860258e-05]])
    outputs            = np.array([result.outputs[name] for name in names])
    derivatives        = np.array([result.derivatives[name] for name in names])
    assert np.max(np.abs(outputs - stored_outputs) / np.abs(stored_outputs)) <= 1e-7, list(outputs)
    assert np.max(np.abs(derivatives - stored_derivatives) / np.abs(stored_derivatives)) <= 1e-6, [list(row) for row in derivatives]
    return result


def check_reverse_method(problem, first):
    # derivative_method 'reverse' gives the same derivatives: the cases take one adjoint solve each in both methods
    design                    = {variable[0]: variable[1] for variable in problem.variables}
    problem.derivative_method = 'reverse'
    result                    = evaluate_design(problem, design)
    problem.derivative_method = 'mission_derivative'
    for name, derivative in first.derivatives.items():
        assert np.allclose(result.derivatives[name], derivative, rtol=1e-10, atol=1e-14), (name, result.derivatives[name], derivative)
    return

def check_design_evaluated_first(first):
    # as an optimizer does: a new problem is evaluated without derivatives, then with them. The gradients of the cases
    # are then traced in the second evaluation, after the setup has replaced containers of the vehicle (the origins of
    # the wing segments), and must be those of the problem that asked for derivatives at once.
    problem = define_problem()
    design  = {variable[0]: variable[1] for variable in problem.variables}
    evaluate_design(problem, design, derivatives=False)
    result  = evaluate_design(problem, design)
    for name, derivative in first.derivatives.items():
        assert np.allclose(result.derivatives[name], derivative, rtol=1e-10, atol=1e-14), (name, result.derivatives[name], derivative)
    return

def check_configuration_of_the_cases():
    # a mission leaves the vehicle in the configuration of its last segment. The wing with a flap is evaluated with
    # the flap undeflected, then with the flap left at 20 degrees and the limit loads given the configuration with
    # the flap undeflected: the cases must be the same.
    clean  = define_problem(with_flap=True)
    design = {variable[0]: variable[1] for variable in clean.variables}
    first  = evaluate_design(clean, design, derivatives=False)

    left   = define_problem(with_flap=True)
    left.vehicle.wings.main_wing.control_surfaces.flap.deflection = 20.0 * Units.degrees
    left.limit_loads.configuration = Data(vehicle_values={('wings', 'main_wing', 'control_surfaces', 'flap', 'deflection'): 0.0})
    second = evaluate_design(left, design, derivatives=False)
    for name, value in first.outputs.items():
        assert second.outputs[name] == value, (name, second.outputs[name], value)

    # without the configuration the cases are those of the deflected flap
    left.vehicle.wings.main_wing.control_surfaces.flap.deflection = 20.0 * Units.degrees
    left.limit_loads.configuration = None
    third  = evaluate_design(left, design, derivatives=False)
    assert abs(third.outputs['limit_load_utilization_0'] - first.outputs['limit_load_utilization_0']) > 1e-3
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def define_problem(with_flap=False):
    """The straight wing of test_size_wingbox as a design problem without missions, with its limit loads."""
    from test_size_wingbox import build_analyses

    analyses = build_analyses(with_flap=with_flap)
    analyses.aerodynamics.settings.number_of_spanwise_vortices  = 10
    analyses.aerodynamics.settings.number_of_chordwise_vortices = 2
    vehicle  = analyses.vehicle
    vehicle.mass_properties.takeoff = 9000.0

    problem           = Design_Problem()
    problem.vehicle   = vehicle
    problem.outputs   = wing_outputs
    skin              = vehicle.wings.main_wing.structural.top_skin.thickness
    problem.variables = [['vehicle.wings.main_wing.spans.projected',                  20.0,   18.0,       22.0,     20.0  ],
                         ['vehicle.wings.main_wing.structural.top_skin.thickness',    skin,   0.5 * skin, 2 * skin, skin  ],
                         ['vehicle.mass_properties.takeoff',                          9000.0, 8000.0,     10000.0,  9000.0]]
    problem.objective = ['span', 20.0]

    problem.limit_loads            = Limit_Loads()
    problem.limit_loads.analyses   = analyses
    problem.limit_loads.load_cases = maneuver_cases
    return problem


def wing_outputs(vehicle, missions):
    return {'span': vehicle.wings.main_wing.spans.projected}


def maneuver_cases(vehicle):
    """The three corners of the maneuvering envelope at the takeoff mass of the vehicle."""
    states = [Data(tag='takeoff', mass=vehicle.mass_properties.takeoff, fuel_masses={})]
    return compute_maneuver_load_cases(vehicle, 70.0, 90.0, 112.5, states, positive_limit_load=2.5)


if __name__ == '__main__':
    main()
