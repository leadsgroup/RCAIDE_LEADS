# VnV/Verification/derivatives/test_design_problem_compile_once_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A design problem compiles its programs on the first design. Every design after it, whatever its values, must
    # compile nothing: a design that compiles pays seconds to minutes that an optimization repeats. The Cessna 172
    # problem of test_design_problem_jax is evaluated with its reverse derivatives at three different designs, and
    # the programs JAX compiles for the second and the third are counted. The derivatives of the third design are
    # compared with the mission derivative, which differences the setup and shares no compiled setup with the
    # reverse method, so a value of the first design kept inside a compiled program would show.
    #
    # The test runs in its own process on purpose: the programs and the modules that other checks leave in memory
    # would hide a program that is compiled twice.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    vnv_folder   = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    start_folder = os.getcwd()
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(vnv_folder, "Vehicles"))
    os.chdir(os.path.join(vnv_folder, "Verification", "network_internal_combustion_engine"))
    sys.path.insert(0, os.getcwd())

    problem = define_problem()
    designs = three_designs(problem)
    third   = check_nothing_compiled_after_first_design(problem, designs)
    check_third_design_derivatives(problem, designs[2], third, tolerance=1e-6)

    os.chdir(start_folder)
    print('test_design_problem_compile_once_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_nothing_compiled_after_first_design(problem, designs):
    from RCAIDE.Framework.Optimization.Common import evaluate_design

    problem.derivative_method = 'reverse'
    results = []
    for number, design in enumerate(designs):
        before   = 0 if problem.compilations is None else problem.compilations.compiled
        result   = evaluate_design(problem, design)
        compiled = problem.compilations.compiled - before
        results.append(result)
        print(f"  design {number + 1}: {compiled} programs compiled")
        if number > 0:
            assert compiled == 0, f"design {number + 1} compiled {compiled} programs; a design after the first must compile none"
    return results[2]


def check_third_design_derivatives(problem, design, reverse, tolerance):
    from RCAIDE.Framework.Optimization.Common import evaluate_design

    problem.derivative_method = 'mission_derivative'
    forward = evaluate_design(problem, design)

    largest = 0.0
    for name, derivative in reverse.derivatives.items():
        assert reverse.outputs[name] == forward.outputs[name], (name, reverse.outputs[name], forward.outputs[name])
        scale      = np.max(np.abs(forward.derivatives[name]))
        difference = np.max(np.abs(derivative - forward.derivatives[name])) / scale
        largest    = max(largest, difference)
        assert difference <= tolerance, (name, derivative, forward.derivatives[name])
    print(f"  third design: reverse against the mission derivative, largest relative difference {largest:.1e}")

    # stored values of the third design
    stored = stored_third_design()
    for name, value in stored.outputs.items():
        error = abs(reverse.outputs[name] - value) / abs(value)
        print(f"  {name}: {reverse.outputs[name]:.10e}, stored {value:.10e}, relative difference {error:.1e}")
        assert error <= 1e-6, (name, reverse.outputs[name], value)
    for name, values in stored.derivatives.items():
        error = np.max(np.abs(reverse.derivatives[name] - values)) / np.max(np.abs(values))
        print(f"  d({name})/d(variables): {reverse.derivatives[name]}, relative difference from the stored {error:.1e}")
        assert error <= 1e-5, (name, reverse.derivatives[name], values)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Problem
# ----------------------------------------------------------------------------------------------------------------------
def define_problem():
    # the problem of test_design_problem_jax; its range constraint is not used here, so its edge is not computed
    import test_design_problem_jax as design_problem_test
    return design_problem_test.define_problem(first_range=1.)


def three_designs(problem):
    # the starting design, and two others with every variable moved by a few percent of its scale, by different
    # amounts and signs so that no design is a multiple of another
    moves   = [[0., 0., 0.], [0.05, 0.04, -0.03], [-0.03, -0.05, 0.04]]
    designs = []
    for move in moves:
        design = {}
        for (path, initial, lower, upper, scale), fraction in zip(problem.variables, move):
            design[path] = initial + fraction * scale
        designs.append(design)
    return designs


def stored_third_design():
    # outputs and reverse derivatives of the third design, in the order of the variables (cruise distance, wing
    # aspect ratio, cruise altitude); regenerate with this test if the Cessna 172 or its mission changes
    from RCAIDE.Framework.Core import Data
    stored             = Data()
    stored.outputs     = {'fuel_burn': 4.386671598549583,
                          'range':     53121.85671092449}
    stored.derivatives = {'fuel_burn': np.array([8.486982163755367e-05, -0.12128343435503917, 0.0038499370678344892]),
                          'range':     np.array([0.9999999999999991, 0.0, 48.06082774349916])}
    return stored


if __name__ == '__main__':
    main()
