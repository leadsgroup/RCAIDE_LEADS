# VnV/Verification/derivatives/test_mission_solver_jacobian_jax.py
#
# Created: Nov 2026, M. Clarke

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
    # A segment's solver can take the segment's compiled derivatives in place of finite differences
    # (numerics.mission_solver.jacobian = "compiled"): the root finder takes the Jacobian of the residual, and the
    # default optimize solver (SLSQP) takes that Jacobian and the gradient of its objective. Here a tiltrotor mission
    # (a vertical climb and a transition solved by the root finder, a cruise solved by the optimizer) is solved both
    # ways. The path each solve took is counted, the two solves must converge to the same unknowns, and the
    # derivatives handed to the optimizer are checked against central differences of the NumPy problem. The solver
    # mirrors unknowns back into their bounds, so the slope of that mirroring is checked on its own.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    vnv_folder   = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    start_folder = os.getcwd()
    sys.path.insert(0, os.path.join(vnv_folder, "Vehicles"))
    os.chdir(os.path.join(vnv_folder, "Verification", "network_vtol"))
    sys.path.insert(0, os.getcwd())

    finite_difference, finite_difference_counts = solve_mission("finite_difference")
    compiled, compiled_counts                   = solve_mission("compiled")

    check_reflection_slope()
    check_path_taken(finite_difference, finite_difference_counts, compiled, compiled_counts)
    check_same_solution(finite_difference, compiled, tolerance=1e-6)
    check_cruise_energy(finite_difference, compiled, 'cruise', truth=3.24761328285e+07, tolerance=1e-6)
    for objective in ('energy', 'power', None):
        check_optimizer_derivatives(compiled, 'cruise', objective, tolerance=1e-6)

    os.chdir(start_folder)
    print('test_mission_solver_jacobian_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_reflection_slope():
    from RCAIDE.Library.Mission.Solver.solver import reflect_into_bounds, reflection_slope

    # the solver mirrors unknowns back into their bounds, and the Jacobian carries the slope of that mirroring:
    # two-sided, lower-only, upper-only and unbounded unknowns, inside and outside their bounds
    lower = np.array([0., 0., 0., 0., 0.,    1., 1.,    -np.inf, -np.inf, -np.inf])
    upper = np.array([1., 1., 1., 1., 1., np.inf, np.inf,     2.,      2.,  np.inf])
    x     = np.array([0.3, -0.2, 1.4, 2.6, -1.3, 1.5, 0.2,   1.5,     2.7,     5.])
    step  = 1e-6
    slope = (reflect_into_bounds(x + step, lower, upper) - reflect_into_bounds(x - step, lower, upper)) / (2 * step)
    error = np.max(np.abs(reflection_slope(x, lower, upper) - slope))
    print(f"  slope of the mirroring into bounds against central differences: {error:.1e}")
    assert error <= 1e-8, f"reflection_slope differs from central differences by {error}"
    return


def check_path_taken(finite_difference, finite_difference_counts, compiled, compiled_counts):
    # the path is counted, not assumed: every segment of the compiled solve holds the setting, called its compiled
    # Jacobian (and, in the optimizer, its compiled gradient), and took fewer residual evaluations than it has
    # unknowns, which finite differences cannot do: they take one evaluation per unknown for every Jacobian
    solvers = set()
    for other, segment in zip(finite_difference.segments.values(), compiled.segments.values()):
        numerics = segment.state.numerics.mission_solver
        unknowns = len(segment.state.unknowns.pack_array())
        counts   = compiled_counts[segment.tag]
        base     = finite_difference_counts[segment.tag]
        solvers.add(numerics.type)
        print(f"  {segment.tag} ({numerics.type}, {unknowns} unknowns): residual evaluations {base['residuals']} with finite differences, "
              f"{counts['residuals']} compiled; {counts['jacobians']} compiled Jacobians, {counts['gradients']} compiled gradients")
        assert numerics.jacobian == "compiled", f"{segment.tag} solved with {numerics.jacobian}"
        assert other.state.numerics.mission_solver.jacobian == "finite_difference", f"{other.tag} of the reference solved with {other.state.numerics.mission_solver.jacobian}"
        assert base['jacobians'] == 0 and base['gradients'] == 0, f"{segment.tag}: the finite-difference solve called a compiled derivative"
        assert counts['jacobians'] > 0, f"{segment.tag}: no compiled Jacobian was called"
        assert counts['gradients'] > 0 or numerics.type == "root_finder", f"{segment.tag}: no compiled objective gradient was called"
        assert counts['residuals'] < unknowns, f"{segment.tag}: {counts['residuals']} residual evaluations for {unknowns} unknowns, as finite differences take"
        assert base['residuals'] > unknowns, f"{segment.tag}: the finite-difference solve took {base['residuals']} residual evaluations for {unknowns} unknowns"
    assert solvers == {"root_finder", "optimize"}, f"the mission's segments are solved by {solvers}"
    return


def check_same_solution(finite_difference, compiled, tolerance):
    for a, b in zip(finite_difference.segments.values(), compiled.segments.values()):
        assert a.converged and b.converged, f"{a.tag}: converged {a.converged} with finite differences, {b.converged} with the compiled derivatives"
        xa    = a.state.unknowns.pack_array()
        xb    = b.state.unknowns.pack_array()
        error = np.max(np.abs(xa - xb) / np.maximum(1e-12, np.abs(xa)))
        print(f"  {a.tag}: {len(xa)} unknowns, largest relative difference {error:.1e}")
        assert error <= tolerance, f"{a.tag}: unknowns differ by {error}"
    return


def check_cruise_energy(finite_difference, compiled, tag, truth, tolerance):
    from RCAIDE.Library.Mission.Solver.solver import segment_energy_consumed

    # the objective the optimizer minimized: the finite-difference solve against its stored value, then the compiled
    # solve against the finite-difference solve
    reference = segment_energy_consumed(finite_difference.segments[tag])
    value     = segment_energy_consumed(compiled.segments[tag])
    print(f"  {tag}: energy consumed {reference:.11e} J with finite differences, truth {truth:.11e}, compiled {value:.11e}")
    assert abs(reference - truth) <= tolerance * abs(truth), f"{tag}: energy {reference} against the truth {truth}"
    assert abs(value - reference) <= tolerance * abs(reference), f"{tag}: energy {value} compiled against {reference}"
    return


def check_optimizer_derivatives(mission, tag, objective, tolerance, relative_step=1e-7):
    from RCAIDE.Framework.Mission.Common.Segment_Layout import Segment_Layout
    from RCAIDE.Library.Mission.Solver.solver import add_mission_variables, compiled_optimizer_derivatives

    # the gradient and Jacobian handed to SLSQP, in its scaled unknowns, against central differences of the NumPy
    # problem the optimizer evaluates. The unknowns are moved 1% from the solution: at the solution the cruise flies
    # one power at every control point, where the soft maximum of the power objective has a kink. The step is small
    # because the rotor model changes slope 3e-7 from this point in one blade pitch, which a wider difference straddles
    segment = mission.segments[tag]
    kept    = segment.state.numerics.mission_solver.objective
    segment.state.numerics.mission_solver.objective = objective
    problem = add_mission_variables(segment, Segment_Layout(segment.state))
    objective_gradient, constraint_jacobian, no_inequality_jacobian = compiled_optimizer_derivatives(segment, problem)
    inputs  = problem.optimization_problem.inputs
    solution = np.array(inputs[:, 1], dtype=float) / np.array(inputs[:, 4], dtype=float)
    x        = solution * (1. + 0.01 * np.random.default_rng(0).standard_normal(len(solution)))

    gradient = np.zeros(len(x))
    jacobian = np.zeros((len(problem.optimization_problem.constraints), len(x)))
    for i in range(len(x)):
        step           = relative_step * max(1., abs(x[i]))
        up, down       = x.copy(), x.copy()
        up[i]         += step
        down[i]       -= step
        gradient[i]    = (float(np.ravel(problem.objective(up))[0]) - float(np.ravel(problem.objective(down))[0])) / (2 * step)
        jacobian[:, i] = (np.array(problem.equality_constraint(up), dtype=float) - np.array(problem.equality_constraint(down), dtype=float)) / (2 * step)
    # the segment left as it was solved
    problem.evaluate(solution)
    segment.state.numerics.mission_solver.objective = kept

    gradient_error = np.max(np.abs(objective_gradient(x) - gradient))
    jacobian_error = np.max(np.abs(constraint_jacobian(x) - jacobian))
    gradient_size  = max(np.max(np.abs(gradient)), 1e-12)
    jacobian_size  = np.max(np.abs(jacobian))
    print(f"  {tag}, objective {objective}: gradient differs from central differences by {gradient_error:.1e} of {gradient_size:.1e}, "
          f"constraint Jacobian by {jacobian_error:.1e} of {jacobian_size:.1e}")
    assert objective is None or np.max(np.abs(gradient)) > 0, f"{tag}: the {objective} objective does not move with the unknowns"
    assert gradient_error <= tolerance * gradient_size, f"{tag}: objective gradient differs by {gradient_error} of {gradient_size}"
    assert jacobian_error <= tolerance * jacobian_size, f"{tag}: constraint Jacobian differs by {jacobian_error} of {jacobian_size}"
    assert no_inequality_jacobian(x).shape == (0, len(x))
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Mission
# ----------------------------------------------------------------------------------------------------------------------
def solve_mission(jacobian):
    """The tiltrotor mission solved with the given Jacobian setting on every segment, and per segment the residual
    evaluations and the calls of the compiled Jacobian and objective gradient."""
    import vtol_aircraft_test as vtol
    import RCAIDE.Library.Mission.Solver.solver
    solver = sys.modules['RCAIDE.Library.Mission.Solver.solver']

    vehicle  = vtol.TR_vehicle_setup(False)
    analyses = vtol.TR_analyses_setup(vtol.TR_configs_setup(vehicle))
    mission  = vtol.missions_setup(vtol.TR_mission_setup(analyses)).base_mission
    counts   = {}
    for segment in mission.segments.values():
        assert solver.compiled_jacobian_unavailable(segment) == "", f"{segment.tag} cannot take compiled derivatives"
        segment.state.numerics.mission_solver.jacobian = jacobian
        counts[segment.tag] = {'residuals': 0, 'jacobians': 0, 'gradients': 0}

    residual, optimizer_derivatives, root_finder_functions = solver.segment_residual, solver.compiled_optimizer_derivatives, solver.compiled_root_finder_functions
    def counted_residual(unknowns, segment, *arguments):
        counts[segment.tag]['residuals'] += 1
        return residual(unknowns, segment, *arguments)
    def counted_optimizer_derivatives(segment, problem):
        gradient, jacobian_function, none = optimizer_derivatives(segment, problem)
        def counted_gradient(x):
            counts[segment.tag]['gradients'] += 1
            return gradient(x)
        def counted_jacobian(x):
            counts[segment.tag]['jacobians'] += 1
            return jacobian_function(x)
        return counted_gradient, counted_jacobian, none
    def counted_root_finder_functions(unknowns, segment, *arguments):
        residual_function, jacobian_function = root_finder_functions(unknowns, segment, *arguments)
        def counted_jacobian(x):
            counts[segment.tag]['jacobians'] += 1
            return jacobian_function(x)
        return residual_function, counted_jacobian

    solver.segment_residual, solver.compiled_optimizer_derivatives, solver.compiled_root_finder_functions = counted_residual, counted_optimizer_derivatives, counted_root_finder_functions
    try:
        mission.evaluate()
    finally:
        solver.segment_residual, solver.compiled_optimizer_derivatives, solver.compiled_root_finder_functions = residual, optimizer_derivatives, root_finder_functions
    return mission, counts


if __name__ == '__main__':
    main()
