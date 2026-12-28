# RCAIDE/Framework/Optimization/Common/reverse_derivatives.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import os
import traceback
import numpy as np

from RCAIDE.Framework.Optimization.Common.design_values import set_design, output_entries
from RCAIDE.Framework.Optimization.Common.setup_derivatives import setup_derivatives
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.surrogate_table_derivatives import (
    training_analysis, hold_training, is_table_path, table_cotangents, table_number_cotangents)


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
    One pass of the setup on JAX values (setup_derivatives) gives, with every variable, the change of what the
    mission setup leaves each segment, of the numbers the tables are trained from (the defining numbers of every wing,
    the reference values and the center of gravity) and of the outputs read from the vehicle and the performance
    evaluations. Per output, one backward sweep over each mission (mission_adjoint) gives its derivative with respect
    to the inputs of each segment's setup that the design moves and to the surrogate tables, and one reverse pass of
    the surrogate training gives the part through the tables with respect to the numbers they are trained from. The
    weights times the changes are the derivative. A variable that reaches the tables through anything else raises a
    ValueError, and so does a method of the setup that does not run on JAX values, which is named.

    Assumptions
    -----------
    The setup, update_vehicle, update_missions, the performance methods and problem.outputs run on JAX values.
    The initialize steps of a segment write to its state only.
    """
    import jax
    from RCAIDE.Library.Mission.Solver.mission_adjoint import mission_adjoint, setup_links
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment

    names = list(outputs.keys())
    tags  = list(problem.missions.keys())
    plus  = problem.moved_models.plus

    # ------------------------------------------------------------------------------------------------------------
    # Step 1: the derivative of each output with respect to the mission states it reads
    # ------------------------------------------------------------------------------------------------------------
    read  = states_read_by_outputs(problem, names)
    seeds = output_seeds(problem, names, read)

    # ------------------------------------------------------------------------------------------------------------
    # Step 2: the setup of each segment, as a compiled function of what the mission setup leaves it
    # ------------------------------------------------------------------------------------------------------------
    # The setups run on the plus copy at the design itself, which builds its surrogates from the tables of the design
    # without training
    set_design(problem, plus, design)
    links = {}
    for tag in tags:
        hold_training(problem.missions[tag], plus.missions[tag])
        links[tag] = setup_links(problem.missions[tag], plus.missions[tag], first=True)

    # ------------------------------------------------------------------------------------------------------------
    # Step 3: the change of what the setup leaves with every variable, from one pass on JAX values
    # ------------------------------------------------------------------------------------------------------------
    try:
        setup = setup_derivatives(problem, design, links, names, read)
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError, jax.errors.TracerBoolConversionError) as error:
        # the last RCAIDE function the pass was in is the method to convert
        frames  = traceback.extract_tb(error.__traceback__)
        stopped = None
        for frame in frames:
            if 'RCAIDE' in frame.filename:
                stopped = frame
        raise ValueError(f"reverse derivatives run the setup on JAX values, and {stopped.name} ({os.path.basename(stopped.filename)}, "
                         f"line {stopped.lineno}) converts a value to a float or a NumPy array, or branches on it. "
                         f"Use derivative_method 'mission_derivative' until it is written with array operations.") from error

    # ------------------------------------------------------------------------------------------------------------
    # Step 4: one backward sweep per mission, shared by all the outputs that read it
    # ------------------------------------------------------------------------------------------------------------
    # The sweep gives, for each output and segment, the weights on the inputs of the segment's setup that the design
    # moves (Step 3 found which) and on the surrogate tables
    adjoints = {}
    for name in names:
        adjoints[name] = {}

    for tag in tags:
        mission = problem.missions[tag]

        table_paths = {}
        for segment in mission.segments.values():
            compiled = compile_segment(segment)[0]
            table_paths[segment.tag] = set()
            for input_path in compiled.paths:
                if is_table_path(input_path):
                    table_paths[segment.tag].add(input_path)

        # the outputs that read this mission
        reached       = []
        reached_seeds = []
        for name in names:
            if len(seeds[name][tag]) > 0:
                reached.append(name)
                reached_seeds.append(seeds[name][tag])

        swept = []
        if len(reached) > 0:
            swept = mission_adjoint(mission, reached_seeds, plus.missions[tag], table_paths, links[tag], setup.moved_paths[tag])

        for name in names:
            adjoints[name][tag] = None
            if name in reached:
                adjoints[name][tag] = swept[reached.index(name)]

    # ------------------------------------------------------------------------------------------------------------
    # Step 5: the part through the surrogate tables
    # ------------------------------------------------------------------------------------------------------------
    # The sweep gave dJ/d(tables). One reverse pass of the surrogate training turns it into dJ/d(the numbers the
    # tables are trained from), for all outputs together
    table_numbers = {}
    for tag in tags:
        owner = training_analysis(problem.missions[tag])
        if owner is None:
            continue

        table_weights = {}
        for name in names:
            weights = table_cotangents(problem.missions[tag], adjoints[name][tag])
            if len(weights) > 0:
                table_weights[name] = weights
        if len(table_weights) == 0:
            continue

        # a variable that reaches the tables through anything but the training numbers is refused
        if tag in setup.table_errors:
            raise ValueError(setup.table_errors[tag])

        compiled_cases     = compiled_training_cases(problem, tag, owner)
        cotangents         = table_number_cotangents(owner, compiled_cases, list(table_weights.values()))
        table_numbers[tag] = dict(zip(table_weights.keys(), cotangents))

    # ------------------------------------------------------------------------------------------------------------
    # Step 6: each derivative is the sum of three parts
    # ------------------------------------------------------------------------------------------------------------
    derivatives = {}
    for name in names:
        # the output as read from the vehicle and the performance evaluations
        derivatives[name] = np.array(setup.outputs[name], dtype=float)

        for tag in tags:
            # the weights of the sweep times the change of the inputs of each segment's setup
            adjoint = adjoints[name][tag]
            if adjoint is not None:
                for segment_derivative in adjoint:
                    for path, weight in zip(segment_derivative.setup_paths, segment_derivative.setup_inputs):
                        change = setup.changes[tag][segment_derivative.tag][path]
                        derivatives[name] += weights_times_change(weight, change)

            # the weights of the training times the change of the numbers the tables are trained from
            if tag in table_numbers and name in table_numbers[tag]:
                for weight, change in zip(table_numbers[tag][name], setup.numbers[tag]):
                    derivatives[name] += weights_times_change(weight, change)
    return derivatives


def weights_times_change(weight, change):
    """The sum over the entries of a value of its weight times its derivative: change has the shape of the value
    with one more axis, the variables, and the result has one entry per variable."""
    value_shape = change.shape[:-1]
    weight      = np.broadcast_to(np.asarray(weight, dtype=float), value_shape)
    return np.tensordot(weight, change, axes=len(value_shape))


def compiled_training_cases(problem, tag, owner):
    """The compiled flow cases of the surrogate training of one mission, made on the first reverse derivative and kept
    on the problem."""
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.compiled_lattice_cases import Compiled_Lattice_Cases
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import train_model

    if problem.compiled_lattice_cases is None:
        problem.compiled_lattice_cases = {}
    if tag not in problem.compiled_lattice_cases:
        problem.compiled_lattice_cases[tag] = Compiled_Lattice_Cases(owner, owner.training_vehicle)
        # compiled once on plain values: a first trace inside the reverse pass would capture the vehicle's traced
        # values as constants. On a copy: the training resets control surface deflections, and the design's
        # vehicle must keep the types of its values (an integer is structure for the compiled residual)
        subsonic = owner.training.Mach[owner.training.Mach < 1]
        train_model(owner, subsonic, copy.deepcopy(owner.training_vehicle), compiled=problem.compiled_lattice_cases[tag])
    return problem.compiled_lattice_cases[tag]

# ----------------------------------------------------------------------------------------------------------------------
#  Seeds of the outputs
# ----------------------------------------------------------------------------------------------------------------------
def states_read_by_outputs(problem, names):
    """
    The state arrays of the solved missions that problem.outputs reads, found by tracing it once.

    Returns
    -------
    read : list
        One (mission tag, segment tag, container, key, path) per array: container[key] is the array in the segment's
        state and path its path from the segment, such as 'state.conditions.weights.vehicle.mass'.
    """
    import jax
    import jax.numpy as jnp
    from RCAIDE.Library.Mission.Solver.compiled_residual import state_arrays

    # every float array of every segment's state
    located = []
    for tag, mission in problem.missions.items():
        for segment in mission.segments.values():
            for container, key, path in state_arrays(segment.state):
                located.append((tag, segment.tag, container, key, path))

    arrays = []
    for tag, segment_tag, container, key, path in located:
        arrays.append(jnp.asarray(container[key], dtype=float))

    def values_of(arrays):
        return outputs_at_states(problem, names, located, arrays)

    # an array is read when an operation of the trace takes it or an output is it
    try:
        traced = jax.make_jaxpr(values_of)(arrays).jaxpr
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError) as error:
        raise ValueError("reverse derivatives trace problem.outputs with JAX: write it with array operations, "
                         "without float() or numpy conversions of the mission values") from error
    used = set()
    for equation in traced.eqns:
        for variable in equation.invars:
            used.add(id(variable))
    for variable in traced.outvars:
        used.add(id(variable))

    read = []
    for entry, variable in zip(located, traced.invars):
        if id(variable) in used:
            read.append(entry)
    return read


def outputs_at_states(problem, names, located, arrays):
    """The outputs of the problem, in the order of names, with the state arrays at located replaced by arrays while
    they are read."""
    import jax.numpy as jnp

    originals = []
    for tag, segment_tag, container, key, path in located:
        originals.append(container[key])
    try:
        for (tag, segment_tag, container, key, path), array in zip(located, arrays):
            container[key] = array
        values = output_entries(problem.outputs(problem.vehicle, problem.missions, problem.performance))
        return tuple(jnp.asarray(values[name], dtype=float) for name in names)
    finally:
        for (tag, segment_tag, container, key, path), array in zip(located, originals):
            container[key] = array


def output_seeds(problem, names, read):
    """
    The derivative of each output with respect to the state arrays it reads, by JAX through problem.outputs.

    Parameters
    ----------
    read : list
        Of states_read_by_outputs. The outputs read few of the state arrays, and a backward pass makes a zero array
        for every array it is given and does not reach, so only these are differentiated.

    Returns
    -------
    seeds : dict
        {output name: {mission tag: {segment tag: {state path: array}}}}
    """
    import jax
    import jax.numpy as jnp

    arrays = []
    for tag, segment_tag, container, key, path in read:
        arrays.append(jnp.asarray(container[key], dtype=float))

    def values_of(arrays):
        return outputs_at_states(problem, names, read, arrays)
    values, pullback = jax.vjp(values_of, arrays)

    seeds = {}
    for name in names:
        seeds[name] = {}
        for tag in problem.missions.keys():
            seeds[name][tag] = {}

    # one backward pass per output, with a weight of one on that output
    for n, name in enumerate(names):
        weights    = [jnp.zeros(()) for _ in names]
        weights[n] = jnp.ones(())
        cotangents, = pullback(tuple(weights))
        for (tag, segment_tag, container, key, path), cotangent in zip(read, cotangents):
            cotangent = np.asarray(cotangent)
            if np.any(cotangent != 0):
                seeds[name][tag].setdefault(segment_tag, {})[path] = cotangent
    return seeds
