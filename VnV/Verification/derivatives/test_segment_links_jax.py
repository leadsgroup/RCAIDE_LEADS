# VnV/Verification/derivatives/test_segment_links_jax.py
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
    # A segment's inputs depend on the end state of the segment before it through its setup: a start altitude or speed
    # that is not set is taken from that end state. mission_adjoint passes weights back through this link with the
    # setup form of the compiled segment. Here the link of three segments of the Boeing 737 wing planform tutorial
    # (a climb, a descent and the landing roll, which fly in three configurations) is checked against the setup run
    # on NumPy, against central differences of that setup, and against a closed form. A setup must also not depend on
    # the configuration applied to the vehicle before it.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    vnv_folder   = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    start_folder = os.getcwd()
    os.chdir(os.path.join(vnv_folder, "..", "Tutorials", "Optimization_Wing_Planform_Fuel_Burn"))
    sys.path.insert(0, os.getcwd())

    mission, setup_mission, starts = build_missions()
    for tag in ('climb_1', 'descent_1', 'landing_roll'):
        check_link(mission, setup_mission, starts, tag, value_tolerance=1e-5, link_tolerance=1e-4)
    check_climb_time(mission, setup_mission, starts, 'climb_1', tolerance=1e-9)
    check_setup_configuration(mission, setup_mission, starts, 'landing_roll', 'cruise', tolerance=1e-12)

    os.chdir(start_folder)
    print('test_segment_links_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_link(mission, setup_mission, starts, tag, value_tolerance, link_tolerance, relative_step=1e-6):
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, unknowns_vector, copy_state, state_arrays
    from RCAIDE.Library.Mission.Solver.mission_adjoint import setup_link

    segment, previous, setup_segment, start = segments_of(mission, setup_mission, starts, tag)
    x                = unknowns_vector(segment.state.unknowns)
    compiled, inputs = compile_segment(segment)

    # the inputs the NumPy setup leaves, and the link as mission_adjoint builds it
    numpy_inputs = numpy_setup(setup_segment, start, copy_state(previous.state, np.array), x, compiled)
    as_set_up(setup_segment, start)
    link         = setup_link(previous, setup_segment, compiled, x)
    assert len(link.written) > 0, f"{tag}: the setup writes no input from the end state of the segment before"

    # values: the state arrays of the setup form against the inputs of the NumPy setup
    import jax.numpy as jnp
    arrays  = link.compiled.state_function(jnp.asarray(x), [jnp.asarray(value) for value in link.inputs])
    by_path = dict(zip(link.compiled.state_paths, arrays))
    places  = [(compiled.paths.index(path), path) for path in link.written]
    # each array against its own largest value: the propulsive power of the landing roll passes through zero
    error   = max(float(np.max(np.abs(np.asarray(by_path[path]) - numpy_inputs[i])) / (1. + np.max(np.abs(numpy_inputs[i])))) for i, path in places)
    print(f"  {tag}: {len(link.written)} inputs written by the setup, against the NumPy setup {error:.1e}")
    assert error <= value_tolerance, f"{tag}: the setup form differs from the NumPy setup by {error}"

    # derivatives: random weights on the written inputs, passed back to the end state, against central differences of
    # the NumPy setup over the last row of every array reached and of five arrays not reached
    random  = np.random.default_rng(0)
    weights = [random.standard_normal(np.shape(numpy_inputs[i])) for i, path in places]
    bars    = link.compiled.state_transpose(x, link.inputs, weights, paths=link.written, input_paths=link.initial_paths)[1]
    exact   = {'state' + path[len('initials'):]: np.asarray(bar) for path, bar in zip(link.initial_paths, bars)}
    reached = [path for path, bar in exact.items() if np.any(bar != 0.)]
    end     = {path: np.asarray(container[key], dtype=float) for container, key, path in state_arrays(previous.state)}
    others  = [path for path, array in end.items() if path not in reached and array.ndim == 2 and array.shape[0] > 0 and np.all(np.isfinite(array[-1]))][:5]
    assert len(reached) > 0, f"{tag}: no weight reaches the end state of the segment before"

    largest, difference = 0., 0.
    for path in reached + others:
        array = end[path]
        for column in range(array.shape[1]):
            step  = relative_step * max(1., abs(array[-1, column]))
            sides = []
            for move in (+step, -step):
                moved = copy_state(previous.state, np.array)
                for container, key, moved_path in state_arrays(moved):
                    if moved_path == path:
                        container[key] = np.array(container[key], dtype=float)
                        container[key][-1, column] += move
                sides.append(numpy_setup(setup_segment, start, moved, x, compiled))
            central    = sum(float(np.sum(weight * (sides[0][i] - sides[1][i]) / (2 * step))) for weight, (i, written) in zip(weights, places))
            value      = float(exact[path][-1, column]) if path in exact else 0.
            largest    = max(largest, abs(central))
            difference = max(difference, abs(central - value))
    print(f"  {tag}: weights reach {len(reached)} arrays of the end state; reverse product against central differences {difference / largest:.1e} of the largest")
    assert difference <= link_tolerance * largest, f"{tag}: the link differs from central differences by {difference} of {largest}"
    return


def check_climb_time(mission, setup_mission, starts, tag, tolerance):
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, unknowns_vector
    from RCAIDE.Library.Mission.Solver.mission_adjoint import setup_link

    # a climb at a constant rate from the altitude the segment before ended at lasts (end altitude - start altitude)
    # / rate, so its end time changes by 1 / rate with the end height of the segment before (z points down)
    segment, previous, setup_segment, start = segments_of(mission, setup_mission, starts, tag)
    assert segment.altitude_start is None, f"{tag} sets its start altitude"
    x                = unknowns_vector(segment.state.unknowns)
    compiled, inputs = compile_segment(segment)
    as_set_up(setup_segment, start)
    link     = setup_link(previous, setup_segment, compiled, x)
    time     = 'state.conditions.frames.inertial.time'
    weight   = np.zeros_like(np.asarray(segment.state.conditions.frames.inertial.time, dtype=float))
    weight[-1, 0] = 1.
    bars     = link.compiled.state_transpose(x, link.inputs, [weight], paths=(time,), input_paths=link.initial_paths)[1]
    position = np.asarray(dict(zip(link.initial_paths, bars))['initials.conditions.frames.inertial.position_vector'])
    computed = float(position[-1, 2])
    expected = 1. / segment.climb_rate
    error    = abs(computed - expected) / expected
    print(f"  {tag}: d(end time)/d(end height of the segment before) {computed:.12e} s/m, closed form {expected:.12e}, relative difference {error:.1e}")
    assert error <= tolerance, f"{tag}: {computed} against the closed form {expected}"
    return


def check_setup_configuration(mission, setup_mission, starts, tag, other_tag, tolerance):
    from RCAIDE.Library.Mission.Common.Pre_Process.configurations import apply_configuration
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, unknowns_vector, copy_state

    # the setup of a segment applies the segment's own configuration: run after another configuration was applied to
    # the vehicle, it must leave the inputs of a second setup, and those of the solved mission
    segment, previous, setup_segment, start = segments_of(mission, setup_mission, starts, tag)
    other            = setup_mission.segments[other_tag]
    x                = unknowns_vector(segment.state.unknowns)
    compiled, solved = compile_segment(segment)
    solved           = [np.array(value, dtype=float) for value in solved]
    apply_configuration(other.analyses.vehicle, other.configuration)
    first  = numpy_setup(setup_segment, start, copy_state(previous.state, np.array), x, compiled)
    second = numpy_setup(setup_segment, start, copy_state(previous.state, np.array), x, compiled)
    own    = [i for i, path in enumerate(compiled.paths) if not path.startswith('initials.')]
    after  = max(float(np.max(np.abs(first[i] - second[i]) / (1. + np.abs(second[i])))) for i in own)
    force  = compiled.paths.index('state.conditions.frames.inertial.ground_force_vector')
    normal = float(first[force][0, 2])
    print(f"  {tag} set up in the configuration of {other_tag}: first against second setup {after:.1e}; "
          f"ground normal force at the first point {normal:.6e} N, solved mission {float(solved[force][0, 2]):.6e} N")
    assert after <= tolerance, f"{tag}: the setup depends on the configuration applied before it ({after})"
    assert abs(normal - solved[force][0, 2]) <= 1e-6 * abs(solved[force][0, 2]), f"{tag}: ground force {normal} against the solved mission {solved[force][0, 2]}"
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Mission
# ----------------------------------------------------------------------------------------------------------------------
def build_missions():
    """The tutorial mission solved, the same mission built again and set up without solving, and the state of each
    segment of the second as the mission's initialize and its own expand_state left it."""
    import Optimize
    from RCAIDE.Library.Mission.Solver.compiled_residual import copy_state

    mission       = Optimize.define_optimization_problem().missions.base_mission
    setup_mission = Optimize.define_optimization_problem().missions.base_mission
    mission.evaluate()
    setup_mission.process.initialize(setup_mission)
    for segment in setup_mission.segments.values():
        segment.process.initialize.expand_state(segment)
    starts = [copy_state(segment.state, np.array) for segment in setup_mission.segments.values()]
    return mission, setup_mission, starts


def segments_of(mission, setup_mission, starts, tag):
    """The solved segment, the solved segment before it, the segment of the setup mission and its starting state."""
    tags = list(mission.segments.keys())
    k    = tags.index(tag)
    return mission.segments[tag], mission.segments[tags[k - 1]], setup_mission.segments[tag], starts[k]


def as_set_up(segment, start):
    """The float arrays of the segment's state set back to those of its starting state."""
    from RCAIDE.Library.Mission.Solver.compiled_residual import state_arrays
    arrays = {path: container[key] for container, key, path in state_arrays(start)}
    for container, key, path in state_arrays(segment.state):
        if path in arrays:
            container[key] = np.array(arrays[path])
    return


def numpy_setup(segment, start, initials, x, compiled):
    """The inputs of the compiled residual after the setup on NumPy: the initialize steps, then the iterate steps once."""
    from RCAIDE.Library.Mission.Solver.mission_adjoint import inputs_after_setup
    as_set_up(segment, start)
    values = inputs_after_setup(segment, initials, x, compiled)
    assert values is not None, f"{segment.tag}: the setup gave a segment of another structure"
    return [np.array(value, dtype=float) for value in values]


if __name__ == '__main__':
    main()
