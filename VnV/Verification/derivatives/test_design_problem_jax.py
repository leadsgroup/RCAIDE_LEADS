# VnV/Verification/derivatives/test_design_problem_jax.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

from RCAIDE.Framework.Core import Data, base_vehicle

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A Design_Problem holds the Cessna 172, its mission (climb, cruise, descent), the variables as paths, and the
    # outputs, objective and constraints. Its derivatives are compared with central differences of missions built
    # and solved again, the same design evaluated after another must give the same outputs, and a few optimizer
    # iterations must lower the fuel burned without losing range.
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

    check_refused_paths()
    check_computed_value_refused()
    check_refused_mission_updates()
    check_decomposed_segment(first_range=1.)
    problem = define_problem()
    check_output_derivatives(problem, tolerance=1e-5)
    check_finite_difference_method(problem, tolerance=1e-5)
    check_reverse_method(problem, tolerance=1e-5)
    check_repeated_design(problem, tolerance=1e-9)
    check_moved_inputs_by_path()
    check_mission_jacobian(tolerance=1e-7)
    check_optimization(define_problem())
    check_compile_cache(tolerance=1e-12)

    os.chdir(start_folder)
    print('test_design_problem_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_refused_paths():
    # paths that are not declared floats of a component or a segment are refused before anything is solved
    from RCAIDE.Framework.Optimization.Common.check_design_problem import check_variable_path

    vehicle, missions = build_model()
    model   = Data(vehicle=vehicle, missions=missions)
    refused = ['vehicle.wings.main_wing.made_up_value',                  # does not resolve
               'vehicle.wings.main_wing.areas.made_up_area',              # does not resolve
               'missions.design.segments.cruise.analyses.aerodynamics',   # owner is an analysis
               'missions.design.segments.cruise.state.numerics.number_of_control_points',
               'vehicle.networks.fuel.propulsors.ice_propeller.engine.origin']
    vehicle.wings.main_wing.made_up_by_script = 1.0
    refused.append('vehicle.wings.main_wing.made_up_by_script')             # set by a script, declared by no class
    for path in refused:
        try:
            check_variable_path(model, path)
        except ValueError as error:
            print(f"  refused {path}: {error}")
            continue
        raise AssertionError(f"{path} was accepted as a variable")

    for path in ['vehicle.wings.main_wing.aspect_ratio', 'vehicle.mass_properties.takeoff',
                 'missions.design.segments.cruise.distance']:
        check_variable_path(model, path)
    return


def check_computed_value_refused():
    # the Cessna wing is defined by its area and aspect ratio, so the setup computes the span and a span variable is
    # refused before the mission is solved
    from RCAIDE.Framework.Optimization.Common.Design_Problem import Design_Problem, evaluate_design

    problem                           = Design_Problem()
    problem.vehicle, problem.missions = build_model()
    problem.outputs                   = mission_outputs
    span                              = float(problem.vehicle.wings.main_wing.spans.projected)
    problem.variables                 = [['vehicle.wings.main_wing.spans.projected', 1.05 * span, span, 1.1 * span, span]]
    try:
        evaluate_design(problem, {'vehicle.wings.main_wing.spans.projected': 1.05 * span})
    except ValueError as error:
        print(f"  refused: {error}")
        assert 'the setup computes this value' in str(error), str(error)
        return
    raise AssertionError('a span variable was accepted although the setup computes the span')


def check_refused_mission_updates():
    # update_missions may change declared floats of the segments, but not a variable and not a new key
    from RCAIDE.Framework.Optimization.Common.check_design_problem import check_design_problem

    def write_variable(missions):
        missions.design.segments.cruise.distance = 2. * missions.design.segments.cruise.distance

    def add_key(missions):
        missions.design.segments.climb.made_up_value = 1.0

    for update, expected in ((write_variable, 'a variable'), (add_key, 'added values to segments')):
        problem                 = define_problem(first_range=1.)
        problem.update_missions = update
        try:
            check_design_problem(problem)
        except ValueError as error:
            print(f"  refused: {error}")
            assert expected in str(error), str(error)
            continue
        raise AssertionError(f"update_missions {update.__name__} was accepted")
    return


def check_output_derivatives(problem, tolerance):
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design
    from RCAIDE.Framework.Optimization.Common.design_values import write_value

    design = {variable[0]: variable[1] for variable in problem.variables}
    result = evaluate_design(problem, design)

    # central differences of the mission built and solved again at the two moved designs
    for index, (path, initial, lower, upper, scale) in enumerate(problem.variables):
        step  = problem.relative_step * scale
        moved = []
        for move in (+step, -step):
            vehicle, missions = build_model()
            model = Data(vehicle=vehicle, missions=missions)
            for other, value in design.items():
                write_value(model, other, value)
            write_value(model, path, design[path] + move)
            problem.update_missions(missions)
            missions.design.evaluate()
            moved.append(mission_outputs(vehicle, missions, Data()))
        for output in result.outputs:
            computed = result.derivatives[output][index]
            expected = (moved[0][output] - moved[1][output]) / (2 * step)
            error    = abs(computed - expected) / max(abs(expected), 1e-300)
            print(f"  d({output})/d({path}): design problem {computed:.8e}, solved again {expected:.8e}, relative difference {error:.1e}")
            assert error <= tolerance, f"d({output})/d({path}): {computed} against {expected}"
    return


def check_finite_difference_method(problem, tolerance):
    # the baseline without gradients: the moved designs solved again give the same derivatives
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design

    design = {variable[0]: variable[1] for variable in problem.variables}
    exact  = evaluate_design(problem, design).derivatives
    problem.derivative_method = 'finite_difference'
    try:
        solved = evaluate_design(problem, design).derivatives
    finally:
        problem.derivative_method = 'mission_derivative'
    for name in exact:
        for index, variable in enumerate(problem.variables):
            error = abs(solved[name][index] - exact[name][index]) / max(abs(exact[name][index]), 1e-300)
            print(f"  d({name})/d({variable[0]}): finite differences {solved[name][index]:.8e}, mission derivative {exact[name][index]:.8e}, relative difference {error:.1e}")
            assert error <= tolerance, f"d({name})/d({variable[0]}): {solved[name][index]} against {exact[name][index]}"
    return


def check_reverse_method(problem, tolerance):
    # one backward sweep of the mission and one reverse pass of the surrogate training per output give the same
    # derivatives as the forward mission derivative, one pass per variable
    import time
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design

    design = {variable[0]: variable[1] for variable in problem.variables}
    exact  = evaluate_design(problem, design).derivatives
    problem.derivative_method = 'reverse'
    try:
        start  = time.time()
        result = evaluate_design(problem, design).derivatives
        print(f"  reverse evaluation {time.time() - start:.1f} s")
    finally:
        problem.derivative_method = 'mission_derivative'
    for name in exact:
        for index, variable in enumerate(problem.variables):
            error = abs(result[name][index] - exact[name][index]) / max(abs(exact[name][index]), 1e-300)
            print(f"  d({name})/d({variable[0]}): reverse {result[name][index]:.8e}, mission derivative {exact[name][index]:.8e}, relative difference {error:.1e}")
            assert error <= tolerance, f"d({name})/d({variable[0]}): reverse {result[name][index]} against {exact[name][index]}"
    return


def check_mission_jacobian(tolerance):
    # with the mission derivative and the reverse method the solver of every segment takes the derivatives of the
    # segment's compiled residual; with finite differences it differences the residual. Both solvers are run: the
    # default optimize solver, which takes the Jacobian of the residuals and the gradient of its objective, and the
    # root finder, which takes the Jacobian. The path taken is counted, not assumed: the setting on every segment, the
    # calls of the compiled derivatives and the residual evaluations of the solve. The outputs of the compiled solve
    # must be those of the finite-difference solve, the independent reference, which is held to stored values. The
    # two solvers converge the same square system, so one set of stored values holds for both.
    truths = {'fuel_burn': 3.92837231318, 'range': 47817.8805924}
    for solver_type in ('optimize', 'root_finder'):
        outputs, counted = {}, {}
        for method, setting in (('finite_difference', 'finite_difference'), ('mission_derivative', 'compiled'), ('reverse', 'compiled')):
            problem                   = define_problem()
            problem.derivative_method = method
            for segment in problem.missions.design.segments.values():
                segment.state.numerics.mission_solver.type = solver_type
            outputs[method], counted[method] = evaluate_counted(problem)
            for segment in problem.missions.design.segments.values():
                assert segment.state.numerics.mission_solver.jacobian == setting, f"{method}: {segment.tag} solved with {segment.state.numerics.mission_solver.jacobian}"
            print(f"  {solver_type}, {method}: every segment solved with the {setting} setting; {counted[method].jacobians} compiled Jacobians, "
                  f"{counted[method].gradients} compiled gradients, {counted[method].residuals} residual evaluations")

        # the finite-difference solve against its stored values
        for name, truth in truths.items():
            error = abs(outputs['finite_difference'][name] - truth) / abs(truth)
            print(f"  {solver_type}, {name}: finite-difference solve {outputs['finite_difference'][name]:.11e}, truth {truth:.11e}, relative difference {error:.1e}")
            assert error <= 1e-9, f"{solver_type}, {name}: {outputs['finite_difference'][name]} against the truth {truth}"

        assert counted['finite_difference'].jacobians == 0, f"{solver_type}: the finite-difference solve called a compiled Jacobian"
        assert counted['finite_difference'].gradients == 0, f"{solver_type}: the finite-difference solve called a compiled gradient"
        for method in ('mission_derivative', 'reverse'):
            assert counted[method].jacobians > 0, f"{solver_type}, {method}: no compiled Jacobian was called"
            assert counted[method].gradients > 0 or solver_type == 'root_finder', f"{solver_type}, {method}: no compiled objective gradient was called"
            assert counted[method].residuals < counted['finite_difference'].residuals, f"{solver_type}, {method}: the compiled solve took no fewer residual evaluations"
            for name, reference in outputs['finite_difference'].items():
                error = abs(outputs[method][name] - reference) / abs(reference)
                print(f"  {solver_type}, {name}: {method} {outputs[method][name]:.10e}, finite-difference solve {reference:.10e}, relative difference {error:.1e}")
                assert error <= tolerance, f"{solver_type}, {name}: {method} {outputs[method][name]} against the finite-difference solve {reference}"
    return


def evaluate_counted(problem):
    """The outputs of the problem at its initial design, and the calls its mission solves made: residual evaluations,
    compiled Jacobians and compiled objective gradients."""
    import sys
    import RCAIDE.Library.Mission.Solver.solver
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design
    solver = sys.modules['RCAIDE.Library.Mission.Solver.solver']
    counts = Data(residuals=0, jacobians=0, gradients=0)

    residual, optimizer_derivatives, root_finder_functions = solver.segment_residual, solver.compiled_optimizer_derivatives, solver.compiled_root_finder_functions
    def counted_residual(*arguments):
        counts.residuals += 1
        return residual(*arguments)
    def counted_optimizer_derivatives(*arguments):
        gradient, jacobian = optimizer_derivatives(*arguments)
        def counted_gradient(x_scaled):
            counts.gradients += 1
            return gradient(x_scaled)
        def counted_jacobian(x_scaled):
            counts.jacobians += 1
            return jacobian(x_scaled)
        return counted_gradient, counted_jacobian
    def counted_root_finder_functions(*arguments):
        residual_function, jacobian = root_finder_functions(*arguments)
        def counted_jacobian(x_scaled):
            counts.jacobians += 1
            return jacobian(x_scaled)
        return residual_function, counted_jacobian

    design = {variable[0]: variable[1] for variable in problem.variables}
    solver.segment_residual, solver.compiled_optimizer_derivatives, solver.compiled_root_finder_functions = counted_residual, counted_optimizer_derivatives, counted_root_finder_functions
    try:
        outputs = evaluate_design(problem, design, derivatives=False).outputs
    finally:
        solver.segment_residual, solver.compiled_optimizer_derivatives, solver.compiled_root_finder_functions = residual, optimizer_derivatives, root_finder_functions
    return outputs, counts


def check_compile_cache(tolerance):
    # With a cache folder, the compiled programs of a design evaluation are written to disk, and an evaluation that
    # starts without them in memory, as a new session does, reads them back. JAX's own events count both.
    import tempfile
    import jax
    import jax.monitoring
    from jax.experimental.compilation_cache import compilation_cache
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design

    counts = {'read': 0, 'compiled': 0}
    def count(event, **keywords):
        if event == '/jax/compilation_cache/cache_hits':
            counts['read'] += 1
        if event == '/jax/compilation_cache/cache_misses':
            counts['compiled'] += 1
    jax.monitoring.register_event_listener(count)

    # every program is kept, whatever its compile time, so the check does not depend on the speed of the machine
    stored_minimum = jax.config.jax_persistent_cache_min_compile_time_secs
    jax.config.update('jax_persistent_cache_min_compile_time_secs', 0.)
    folder = tempfile.mkdtemp()

    # the programs the earlier checks left in memory are dropped first
    jax.clear_caches()
    problem = define_problem()
    problem.compile_cache_folder = folder
    design = {variable[0]: variable[1] for variable in problem.variables}
    first  = evaluate_design(problem, design)
    written, compiled = len(os.listdir(folder)), counts['compiled']
    assert jax.config.jax_compilation_cache_dir == folder
    assert written > 0 and compiled > 0, f"no compiled program was written to the cache folder ({written} files, {compiled} compiled)"
    assert counts['read'] == 0, f"{counts['read']} programs were read from an empty cache folder"

    jax.clear_caches()
    problem = define_problem()
    problem.compile_cache_folder = folder
    second  = evaluate_design(problem, design)
    assert counts['read'] > 0, "no compiled program was read back from the cache folder"
    assert counts['compiled'] == compiled, f"{counts['compiled'] - compiled} programs were compiled again with the cache folder filled"

    # a program read from disk gives the same outputs and derivatives as the one compiled
    for name in first.outputs:
        assert abs(second.outputs[name] - first.outputs[name]) <= tolerance * abs(first.outputs[name]), name
        assert max(abs(second.derivatives[name] - first.derivatives[name])) <= tolerance * max(abs(first.derivatives[name])), name
    print(f"  compile cache: {written} programs written, {counts['read']} read back, none compiled again")

    jax.monitoring.unregister_event_listener(count)
    jax.config.update('jax_persistent_cache_min_compile_time_secs', stored_minimum)
    compilation_cache.reset_cache()
    compilation_cache.set_cache_dir(None)
    return


def check_repeated_design(problem, tolerance):
    # the vehicle persists between designs, so a design evaluated after another gives its own outputs again
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design

    design = {variable[0]: variable[1] for variable in problem.variables}
    other  = {variable[0]: variable[1] + 0.1 * variable[4] for variable in problem.variables}
    first  = evaluate_design(problem, design, derivatives=False).outputs
    evaluate_design(problem, other, derivatives=False)
    again  = evaluate_design(problem, design, derivatives=False).outputs
    for name in first:
        error = abs(again[name] - first[name]) / abs(first[name])
        print(f"  {name}: {first[name]:.12g}, after another design {again[name]:.12g}, relative difference {error:.1e}")
        assert error <= tolerance, f"{name} changed after another design: {first[name]} against {again[name]}"
    return


def check_moved_inputs_by_path():
    # after the first design the inputs of the moved segments are read by their paths and the segments are not walked;
    # the derivatives of a later design must be those with every moved segment walked, to the last digit. Two
    # problems are taken through the same two designs, since a mission solved again from its own solution differs in
    # its last digits.
    import numpy as np
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design

    for method in ('mission_derivative', 'reverse'):
        derivatives = []
        for every_design in (False, True):
            problem = define_problem()
            problem.derivative_method            = method
            problem.check_structure_every_design = every_design
            first  = {variable[0]: variable[1] for variable in problem.variables}
            second = {variable[0]: variable[1] + 0.05 * variable[4] for variable in problem.variables}
            evaluate_design(problem, first)
            derivatives.append(evaluate_design(problem, second).derivatives)
        by_path, walked = derivatives
        difference = max(float(np.max(np.abs(by_path[name] - walked[name]))) for name in walked)
        print(f"  {method}: derivatives with the moved inputs read by path against the moved segments walked, largest difference {difference:.1e}")
        assert difference == 0, f"{method}: reading the moved inputs by path changes a derivative by {difference}"
    return


def check_optimization(problem):
    from RCAIDE.Framework.Optimization.Common.Design_Problem import solve_design_problem

    solution = solve_design_problem(problem, optimizer='SLSQP', iterations=5, tolerance=1e-6)
    first    = solution.history[0].outputs
    final    = solution.outputs
    print(f"  fuel burned {first['fuel_burn']:.6f} kg to {final['fuel_burn']:.6f} kg, range {first['range']:.3f} m to {final['range']:.3f} m, "
          f"{len(solution.history)} designs evaluated")
    assert final['fuel_burn'] < first['fuel_burn'], "the optimizer did not lower the fuel burned"
    assert final['range'] >= first['range'] * (1 - 1e-6), "the optimized design lost range"
    for path, initial, lower, upper, scale in problem.variables:
        assert lower <= solution.design[path] <= upper, f"{path} left its bounds"
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Problem
# ----------------------------------------------------------------------------------------------------------------------
def build_model():
    """The Cessna 172 and its mission, built and not solved."""
    import test_mission_derivative_jax as cessna

    mission  = cessna.build_mission()
    vehicle  = base_vehicle(mission.segments.climb.analyses.vehicle)
    return vehicle, Data(design=mission)


def check_decomposed_segment(first_range):
    # a cruise that hp_decomposition would split is refused when the missions are solved with finite differences, and
    # accepted with the mission derivative, whose compiled segments are solved whole
    from RCAIDE.Framework.Optimization.Common.check_design_problem import check_design_problem
    from RCAIDE.Framework.Optimization.Common.compiled_programs import set_mission_jacobian

    for method, refused in (('finite_difference', True), ('mission_derivative', False)):
        problem                   = define_problem(first_range)
        problem.derivative_method = method
        problem.missions.design.segments.cruise.state.numerics.hp_decomposition.enabled = True
        set_mission_jacobian(problem)
        try:
            check_design_problem(problem)
        except ValueError as error:
            print(f"  {method}: refused: {error}")
            assert refused and 'hp_decomposition' in str(error), str(error)
            continue
        assert not refused, f"{method}: a cruise that hp_decomposition splits was accepted"
        print(f"  {method}: accepted, the compiled cruise is solved whole")
    return


def define_problem(first_range=None):
    from RCAIDE.Framework.Optimization.Common.Design_Problem import Design_Problem

    problem                           = Design_Problem()
    problem.vehicle, problem.missions = build_model()
    problem.outputs                   = mission_outputs
    problem.update_missions           = climb_to_cruise_altitude

    # [path, initial, lower bound, upper bound, scale]
    aspect_ratio      = float(problem.vehicle.wings.main_wing.aspect_ratio)
    distance          = float(problem.missions.design.segments.cruise.distance)
    altitude          = float(problem.missions.design.segments.cruise.altitude)
    problem.variables = [['missions.design.segments.cruise.distance', distance,     0.5 * distance,     2. * distance,      distance],
                         ['vehicle.wings.main_wing.aspect_ratio',     aspect_ratio, 0.9 * aspect_ratio, 1.1 * aspect_ratio, aspect_ratio],
                         ['missions.design.segments.cruise.altitude', altitude,     0.9 * altitude,     1.1 * altitude,     altitude]]

    # the range of the first design is held
    if first_range is None:
        first_range = range_of_first_design()
    problem.objective   = ['fuel_burn', 1.0]
    problem.constraints = [['range', '>', first_range, 1000.]]
    return problem


def climb_to_cruise_altitude(missions):
    # the climb ends where the cruise flies
    segments                     = missions.design.segments
    segments.climb.altitude_end  = segments.cruise.altitude
    return


def range_of_first_design():
    vehicle, missions = build_model()
    missions.design.evaluate()
    return mission_outputs(vehicle, missions, Data())['range']


def mission_outputs(vehicle, missions, performance):
    first = missions.design.segments.climb.conditions
    last  = missions.design.segments.descent.conditions
    # array operations, no float(): a reverse derivative traces this function
    return {'fuel_burn': first.weights.vehicle.mass[0, 0] - last.weights.vehicle.mass[-1, 0],
            'range':     last.frames.inertial.aircraft_range[-1, 0]}


if __name__ == '__main__':
    main()
