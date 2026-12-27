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
from RCAIDE.Framework.Performance import Limit_Loads
from RCAIDE.Framework.Optimization.Common import Design_Problem, evaluate_design, solve_design_problem
from RCAIDE.Library.Methods.Aerostructures.Common.compute_maneuver_load_cases import compute_maneuver_load_cases

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A design problem whose outputs include the wing structure at limit loads. The straight wing of test_size_wingbox
    # is the vehicle, without missions. The variables are the span, the upper skin thickness and the takeoff mass,
    # which is the mass of every load case, so the three ways a variable reaches the cases are covered: through the
    # geometry, through the gauges and through the numbers of the cases. The derivatives must equal those of the same
    # problem with the cases solved at the moved designs. derivative_method 'reverse' must give the same, and so must
    # a problem that is evaluated without derivatives first. The utilization and the tip deflection are array outputs,
    # one entry for each load case, and a constraint on such an output must hold at every case.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    vnv_folder = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    sys.path.insert(0, os.path.join(vnv_folder, "Verification", "analysis_aerostructures"))

    problem = define_problem()
    first   = check_outputs_and_derivatives(problem)
    check_reverse_method(problem, first)
    check_design_evaluated_first(first)
    check_configuration_of_the_cases()
    check_constraint_on_each_entry()

    print('test_design_problem_limit_loads_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_outputs_and_derivatives(problem):
    design = {}
    for variable in problem.variables:
        design[variable[0]] = variable[1]
    result = evaluate_design(problem, design)
    assert np.all(problem.performance.limit_loads.results.aerostructures.convergence.converged)

    # the same problem with the cases solved at the two moved designs of each variable
    problem.derivative_method = 'finite_difference'
    solved_again              = evaluate_design(problem, design)
    problem.derivative_method = 'mission_derivative'

    # the values of these outputs and derivatives are stored in test_limit_load_response_jax, for the same wing and cases
    largest = 0.0
    for quantity in ('utilization', 'tip_deflection'):
        for c in range(3):
            name       = f'limit_load_{quantity}[{c}]'
            assert result.outputs[name] == solved_again.outputs[name]
            difference = np.max(np.abs(result.derivatives[name] - solved_again.derivatives[name]) / np.abs(solved_again.derivatives[name]))
            assert difference <= 1e-5, (name, result.derivatives[name], solved_again.derivatives[name])
            largest    = max(largest, difference)
    print(f'  limit-load derivatives against the cases solved at the moved designs {largest:.1e}')

    # the output of the problem's own function keeps its derivative
    assert np.allclose(result.derivatives['span'], [1.0, 0.0, 0.0], rtol=1e-9, atol=1e-12)
    return result


def check_reverse_method(problem, first):
    # derivative_method 'reverse' gives the same derivatives: the cases take one adjoint solve each in both methods
    design                    = {variable[0]: variable[1] for variable in problem.variables}
    problem.derivative_method = 'reverse'
    result                    = evaluate_design(problem, design)
    for name, derivative in first.derivatives.items():
        assert np.allclose(result.derivatives[name], derivative, rtol=1e-10, atol=1e-14), (name, result.derivatives[name], derivative)

    # the setup of this wing runs on JAX values, so the derivatives above took one pass of it; two plain setups per
    # variable must give the same
    assert problem.setup_on_jax is True
    problem.setup_on_jax      = False
    differenced               = evaluate_design(problem, design)
    problem.setup_on_jax      = True
    problem.derivative_method = 'mission_derivative'
    largest = 0.0
    for name, derivative in result.derivatives.items():
        assert np.allclose(differenced.derivatives[name], derivative, rtol=1e-8, atol=1e-12), (name, differenced.derivatives[name], derivative)
        largest = max(largest, np.max(np.abs(differenced.derivatives[name] - derivative)) / max(np.max(np.abs(derivative)), 1e-300))
    print(f'  reverse: setup on JAX values against two plain setups per variable {largest:.1e}')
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
    left.performance.limit_loads.configuration = Data(vehicle_values={('wings', 'main_wing', 'control_surfaces', 'flap', 'deflection'): 0.0})
    second = evaluate_design(left, design, derivatives=False)
    for name, value in first.outputs.items():
        assert second.outputs[name] == value, (name, second.outputs[name], value)

    # without the configuration the cases are those of the deflected flap
    left.vehicle.wings.main_wing.control_surfaces.flap.deflection = 20.0 * Units.degrees
    left.performance.limit_loads.configuration = None
    third  = evaluate_design(left, design, derivatives=False)
    assert abs(third.outputs['limit_load_utilization[0]'] - first.outputs['limit_load_utilization[0]']) > 1e-3
    return

def check_constraint_on_each_entry():
    # the longest span with the utilization of the wing no larger than 0.35 at every load case: one constraint on the
    # array output. The second case, not the first, must end on the limit, with the others below it.
    problem             = define_problem()
    problem.objective   = ['span', -20.0]
    problem.constraints = [['limit_load_utilization', '<', 0.35, 1.0]]
    solution            = solve_design_problem(problem, optimizer='SLSQP', iterations=20, tolerance=1e-8)

    utilization = np.array([solution.outputs[f'limit_load_utilization[{c}]'] for c in range(3)])
    assert np.all(utilization <= 0.35 + 1e-6), utilization
    assert abs(utilization[1] - 0.35) <= 1e-6, utilization
    stored = np.array([20.35084166980706, 0.3486931928101162, 0.35000000032679746, 0.167104736603645])
    values = np.append(solution.outputs['span'], utilization)
    assert np.max(np.abs(values - stored) / stored) <= 1e-6, list(values)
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

    limit_loads            = Limit_Loads()
    limit_loads.analyses   = analyses
    limit_loads.load_cases = maneuver_cases
    problem.performance.append(limit_loads)
    return problem


def wing_outputs(vehicle, missions, performance):
    # the span, and the utilization and tip deflection of the wing at the three load cases, as arrays
    wing    = performance.limit_loads.results.aerostructures.main_wing
    outputs = {'span'                     : vehicle.wings.main_wing.spans.projected,
               'limit_load_utilization'   : wing.utilization[:, 0],
               'limit_load_tip_deflection': wing.tip_deflection[:, 0]}
    return outputs


def maneuver_cases(vehicle):
    """The three corners of the maneuvering envelope at the takeoff mass of the vehicle."""
    states = [Data(tag='takeoff', mass=vehicle.mass_properties.takeoff, fuel_masses={})]
    return compute_maneuver_load_cases(vehicle, 70.0, 90.0, 112.5, states, positive_limit_load=2.5)


if __name__ == '__main__':
    main()
