# RCAIDE/Framework/Optimization/Common/reverse_derivatives.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import numpy as np

from RCAIDE.Framework.Optimization.Common.Design_Problem import set_design
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.surrogate_table_derivatives import (
    training_analysis, hold_training, is_table_path, table_cotangents, training_numbers, table_number_cotangents,
    check_table_numbers)


# ----------------------------------------------------------------------------------------------------------------------
#  reverse_derivatives
# ----------------------------------------------------------------------------------------------------------------------
def reverse_derivatives(problem, design, outputs):
    """
    Derivatives of every output of a solved design problem with respect to every variable, in reverse mode.

    Parameters
    ----------
    problem : Design_Problem
        Its missions solved at the design.
    design : dict
        {variable path: value}
    outputs : dict
        {output name: value} at the design.

    Returns
    -------
    derivatives : dict
        {output name: array, one entry per variable}

    Notes
    -----
    Per output, one backward sweep over each mission (mission_adjoint) gives its derivative with respect to the inputs
    of every segment, and one reverse pass of the surrogate training gives the part through the surrogate tables with
    respect to the numbers they are trained from (the defining numbers of every wing, the reference values and the
    center of gravity). Per variable, the two moved copies are set up without training and without solving; the
    change of their inputs, of the numbers the tables are trained from, and of the outputs read from the vehicle
    complete the derivative. A variable that reaches the tables through anything else raises a ValueError.
    """
    from RCAIDE.Library.Mission.Solver.mission_adjoint import mission_adjoint, inputs_after_setup
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, unknowns_vector, copy_state, signature_difference

    names        = list(outputs.keys())
    plus, minus  = problem.moved_models.plus, problem.moved_models.minus
    tags         = list(problem.missions.keys())

    # one backward sweep per output and mission; the setup copy is the plus copy at the design itself, which builds
    # its surrogates from the tables of the design without training
    seeds = output_seeds(problem, names)
    set_design(problem, plus, design)
    for tag in tags:
        hold_training(problem.missions[tag], plus.missions[tag])
    # all outputs of a mission share one backward sweep
    adjoints = {name: {} for name in names}
    for tag in tags:
        reached = [name for name in names if len(seeds[name][tag]) > 0]
        swept   = mission_adjoint(problem.missions[tag], [seeds[name][tag] for name in reached], plus.missions[tag]) if len(reached) > 0 else []
        for name in names:
            adjoints[name][tag] = swept[reached.index(name)] if name in reached else None

    # the part through the surrogate tables: dJ/d(tables), then one reverse pass to the numbers they are trained from
    table_weights = {name: {tag: table_cotangents(problem.missions[tag], adjoints[name][tag]) for tag in tags} for name in names}
    table_numbers = {}
    for tag in tags:
        owner = training_analysis(problem.missions[tag])
        if owner is None or all(len(table_weights[name][tag]) == 0 for name in names):
            continue
        if problem.compiled_lattice_cases is None:
            problem.compiled_lattice_cases = {}
        if tag not in problem.compiled_lattice_cases:
            from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.compiled_lattice_cases import Compiled_Lattice_Cases
            from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import train_model
            problem.compiled_lattice_cases[tag] = Compiled_Lattice_Cases(owner, owner.training_vehicle)
            # compiled once on plain values: a first trace inside the reverse pass would capture the vehicle's traced
            # values as constants. On a copy: the training resets control surface deflections, and the design's
            # vehicle must keep the types of its values (an integer is structure for the compiled residual)
            train_model(owner, owner.training.Mach[owner.training.Mach < 1], copy.deepcopy(owner.training_vehicle), compiled=problem.compiled_lattice_cases[tag])
        # all outputs share one linearization of the training
        reached            = [name for name in names if len(table_weights[name][tag]) > 0]
        cotangents         = table_number_cotangents(owner, problem.compiled_lattice_cases[tag], [table_weights[name][tag] for name in reached])
        table_numbers[tag] = dict(zip(reached, cotangents))

    derivatives = {name: np.zeros(len(problem.variables)) for name in names}
    for index, variable in enumerate(problem.variables):
        path, initial, lower, upper, scale = variable
        step = problem.relative_steps.get(path, problem.relative_step) * scale
        for moved, move in ((plus, +step), (minus, -step)):
            moved_design       = dict(design)
            moved_design[path] = design[path] + move
            set_design(problem, moved, moved_design)
            for tag in tags:
                hold_training(problem.missions[tag], moved.missions[tag])
                moved.missions[tag].process.initialize(moved.missions[tag])

        for tag in tags:
            mission  = problem.missions[tag]
            segments = list(mission.segments.values())

            # the change of each segment's inputs, set up at the moved designs from the solved segment before it
            sides = []
            for moved in (plus, minus):
                moved_segments = list(moved.missions[tag].segments.values())
                inputs         = []
                for k, segment in enumerate(segments):
                    compiled, _ = compile_segment(segment)
                    initials    = segments[k - 1].state if k > 0 else moved_segments[k].state.initials
                    values      = inputs_after_setup(moved_segments[k], initials, unknowns_vector(segment.state.unknowns), compiled)
                    if values is None:
                        raise ValueError(f"{path}: the moved setup of segment {segment.tag} has another structure "
                                         f"({signature_difference(segment, moved_segments[k])})")
                    inputs.append(values)
                sides.append(inputs)
            for name in names:
                adjoint = adjoints[name][tag]
                if adjoint is None:
                    continue
                for k in range(len(segments)):
                    for input_path, weight, upper, lower in zip(adjoint[k].paths, adjoint[k].inputs, sides[0][k], sides[1][k]):
                        if is_table_path(input_path):
                            continue
                        derivatives[name][index] += float(np.sum(np.asarray(weight) * (upper - lower) / (2 * step)))

            # the change of the numbers the tables are trained from, checked to explain the change of the surrogate inputs
            if tag in table_numbers:
                numbers = [training_numbers(training_analysis(moved.missions[tag])) for moved in (plus, minus)]
                for moved in (plus, minus):
                    check_table_numbers(training_analysis(problem.missions[tag]), training_analysis(moved.missions[tag]))
                for name, cotangents in table_numbers[tag].items():
                    for weight, upper, lower in zip(cotangents, numbers[0], numbers[1]):
                        derivatives[name][index] += float(np.sum(np.asarray(weight) * (upper - lower) / (2 * step)))

        # outputs that read the moved vehicle directly, at the solved state of the design
        direct = []
        for moved in (plus, minus):
            for tag in tags:
                for segment, moved_segment in zip(problem.missions[tag].segments.values(), moved.missions[tag].segments.values()):
                    moved_segment.state      = copy_state(segment.state, np.array)
                    moved_segment.conditions = moved_segment.state.conditions
            direct.append(problem.outputs(moved.missions))
        for name in names:
            derivatives[name][index] += (float(direct[0][name]) - float(direct[1][name])) / (2 * step)
    return derivatives

# ----------------------------------------------------------------------------------------------------------------------
#  Seeds of the outputs
# ----------------------------------------------------------------------------------------------------------------------
def output_seeds(problem, names):
    """{output name: {mission tag: {segment tag: {state path: array}}}}: the derivative of each output with respect to
    the state arrays it reads, by JAX through problem.outputs."""
    import jax
    import jax.numpy as jnp
    from RCAIDE.Library.Mission.Solver.compiled_residual import state_arrays

    located = []
    for tag, mission in problem.missions.items():
        for segment in mission.segments.values():
            for container, key, path in state_arrays(segment.state):
                located.append((tag, segment.tag, container, key, path))
    originals = [container[key] for (_, _, container, key, _) in located]

    def values_of(arrays):
        try:
            for (_, _, container, key, _), array in zip(located, arrays):
                container[key] = array
            values = problem.outputs(problem.missions)
            return tuple(jnp.asarray(values[name], dtype=float) for name in names)
        finally:
            for (_, _, container, key, _), array in zip(located, originals):
                container[key] = array

    try:
        _, pullback = jax.vjp(values_of, [jnp.asarray(array, dtype=float) for array in originals])
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError) as error:
        raise ValueError("reverse derivatives trace problem.outputs with JAX: write it with array operations, "
                         "without float() or numpy conversions of the mission values") from error

    seeds = {name: {tag: {} for tag in problem.missions.keys()} for name in names}
    for n, name in enumerate(names):
        weights = [jnp.zeros(()) for _ in names]
        weights[n] = jnp.ones(())
        cotangents, = pullback(tuple(weights))
        for (tag, segment_tag, _, _, path), cotangent in zip(located, cotangents):
            cotangent = np.asarray(cotangent)
            if np.any(cotangent != 0):
                seeds[name][tag].setdefault(segment_tag, {})[path] = cotangent
    return seeds
