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

from RCAIDE.Framework.Core import Data
from RCAIDE.Framework.Optimization.Common.Design_Problem import set_design, output_entries
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.surrogate_table_derivatives import (
    training_analysis, hold_training, is_table_path, table_cotangents, training_numbers, table_number_cotangents,
    table_number_differences)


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
    One pass of the setup on JAX values (traced_setup_derivatives) gives, with every variable, the change of what the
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

    names        = list(outputs.keys())
    plus         = problem.moved_models.plus
    tags         = list(problem.missions.keys())

    # the inputs of each segment the backward sweep is asked for: the surrogate tables
    input_paths = {}
    for tag in tags:
        input_paths[tag] = {}
        for segment in problem.missions[tag].segments.values():
            input_paths[tag][segment.tag] = {input_path for input_path in compile_segment(segment)[0].paths if is_table_path(input_path)}

    # the setup of each segment; the setup copy is the plus copy at the design itself, which builds its surrogates
    # from the tables of the design without training
    seeds = output_seeds(problem, names)
    set_design(problem, plus, design)
    links = {}
    for tag in tags:
        hold_training(problem.missions[tag], plus.missions[tag])
        links[tag] = setup_links(problem.missions[tag], plus.missions[tag], first=True)

    # the change of what the setup leaves with the variables, from one pass on JAX values
    try:
        setup = traced_setup_derivatives(problem, design, links, names)
    except (jax.errors.ConcretizationTypeError, jax.errors.TracerArrayConversionError, jax.errors.TracerBoolConversionError) as error:
        stopped = [frame for frame in traceback.extract_tb(error.__traceback__) if 'RCAIDE' in frame.filename][-1]
        raise ValueError(f"reverse derivatives run the setup on JAX values, and {stopped.name} ({os.path.basename(stopped.filename)}, "
                         f"line {stopped.lineno}) converts a value to a float or a NumPy array, or branches on it. "
                         f"Use derivative_method 'mission_derivative' until it is written with array operations.") from error

    # all outputs of a mission share one backward sweep
    adjoints = {name: {} for name in names}
    for tag in tags:
        reached = [name for name in names if len(seeds[name][tag]) > 0]
        swept   = mission_adjoint(problem.missions[tag], [seeds[name][tag] for name in reached], plus.missions[tag], input_paths[tag],
                                  links[tag], setup.moved_paths[tag]) if len(reached) > 0 else []
        for name in names:
            adjoints[name][tag] = swept[reached.index(name)] if name in reached else None

    # the part through the surrogate tables: dJ/d(tables), then one reverse pass to the numbers they are trained from
    table_weights = {name: {tag: table_cotangents(problem.missions[tag], adjoints[name][tag]) for tag in tags} for name in names}
    table_numbers = {}
    for tag in tags:
        owner = training_analysis(problem.missions[tag])
        if owner is None or all(len(table_weights[name][tag]) == 0 for name in names):
            continue
        if tag in setup.table_errors:
            raise ValueError(setup.table_errors[tag])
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

    # each derivative: the weights of the sweep and of the training times the changes, and the outputs read directly
    derivatives = {name: np.array(setup.outputs[name], dtype=float) for name in names}
    for tag in tags:
        for name in names:
            adjoint = adjoints[name][tag]
            if adjoint is None:
                continue
            for derivative in adjoint:
                for path, weight in zip(derivative.setup_paths, derivative.setup_inputs):
                    change = setup.changes[tag][derivative.tag][path]
                    derivatives[name] += np.tensordot(np.broadcast_to(weight, change.shape[:-1]), change, axes=change.ndim - 1)
        if tag in table_numbers:
            for name, cotangents in table_numbers[tag].items():
                for weight, change in zip(cotangents, setup.numbers[tag]):
                    derivatives[name] += np.tensordot(np.asarray(weight), change, axes=change.ndim - 1)
    return derivatives

# ----------------------------------------------------------------------------------------------------------------------
#  Derivatives of the setup
# ----------------------------------------------------------------------------------------------------------------------
def traced_setup_derivatives(problem, design, links, names, tolerance=1e-9):
    """
    The derivative of what the setup leaves with respect to the variables, from one pass of the setup on JAX values
    (forward mode, every variable at once).

    Parameters
    ----------
    problem : Design_Problem
        Its missions solved and its performance evaluated at the design.
    design : dict
        {variable path: value}
    links : dict
        {mission tag: setup_links of the mission}
    names : list
        Names of the outputs.
    tolerance : float
        Largest relative difference at which the training numbers explain the surrogate inputs.

    Returns
    -------
    setup : Data
        moved_paths    {mission tag: {segment tag: paths of the inputs of the segment's setup that the design moves}}
        changes        {mission tag: {segment tag: {path: derivative of that input}}}
        numbers        {mission tag: derivative of each of the numbers the tables are trained from}
        outputs        {output name: derivative of the output as read from the vehicle and the performance
                       evaluations, at the solved states of the design}
        table_errors   {mission tag: message} where a variable reaches the surrogate inputs through anything but
                       the training numbers
        A derivative is an array of the shape of its value with one more axis, the variables.

    Notes
    -----
    The design is written to the minus copy and its missions are initialized on plain values, which leaves the
    analyses holding the structure (lattice and beam layouts). The pass on JAX values then runs on a copy of it that
    is dropped afterwards: a setup keeps some of what it computes for the next one (the takeoff mass it computed), and
    a traced value may not outlive the pass. An input is moved when the traced pass leaves a traced value at its path.
    """
    import jax
    import jax.numpy as jnp
    from RCAIDE.Library.Mission.Solver.compiled_residual import values_by_path
    from RCAIDE.Library.Mission.Common.Pre_Process.configurations import apply_configuration

    paths  = [variable[0] for variable in problem.variables]
    scales = np.array([variable[4] for variable in problem.variables], dtype=float)
    tags   = list(problem.missions.keys())

    def initialize(model, values):
        set_design(problem, model, values)
        for tag in tags:
            hold_training(problem.missions[tag], model.missions[tag])
            model.missions[tag].process.initialize(model.missions[tag])

    initialize(problem.moved_models.minus, design)
    model = copy.deepcopy(problem.moved_models.minus)

    located = []
    def values_of(x):
        initialize(model, {**design, **dict(zip(paths, x))})
        located.clear()
        values = []

        # what the mission setup leaves each segment
        for tag in tags:
            for segment, link in zip(model.missions[tag].segments.values(), links[tag]):
                apply_configuration(segment.analyses.vehicle, segment.configuration)
                segment.process.initialize.expand_state(segment)
                read = values_by_path(segment, link.compiled)
                for path, value, shape in zip(link.compiled.paths, read, link.compiled.input_shapes):
                    if path.startswith('initials.') or not isinstance(value, jax.core.Tracer):
                        continue
                    if np.shape(value) != shape:
                        raise ValueError(f"{segment.tag}: the setup on JAX values leaves {path} with shape {np.shape(value)}, not {shape}")
                    located.append(('input', tag, segment.tag, path))
                    values.append(jnp.asarray(value, dtype=float))

        # the numbers the tables are trained from, and what they leave unexplained of the surrogate inputs
        for tag in tags:
            owner, traced_owner = training_analysis(problem.missions[tag]), training_analysis(model.missions[tag])
            if owner is None:
                continue
            for number in training_numbers(traced_owner):
                located.append(('number', tag))
                values.append(jnp.asarray(number, dtype=float))
            for path, difference in table_number_differences(owner, traced_owner).items():
                located.append(('table check', tag, path))
                values.append(difference)

        # the performance evaluations, then the outputs at the solved states of the design
        for evaluation_tag, evaluation in problem.performance.items():
            evaluation.evaluate_traced(model.performance[evaluation_tag])
        for tag in tags:
            for segment, traced_segment in zip(problem.missions[tag].segments.values(), model.missions[tag].segments.values()):
                traced_segment.state      = segment.state
                traced_segment.conditions = segment.state.conditions
        read = output_entries(problem.outputs(model.vehicle, model.missions, model.performance))
        for name in names:
            located.append(('output', name))
            values.append(jnp.asarray(read[name], dtype=float))
        return values, values

    jacobians, values = jax.jacfwd(values_of, has_aux=True)(jnp.asarray([design[path] for path in paths], dtype=float))

    setup = Data(moved_paths={tag: {} for tag in tags}, changes={tag: {} for tag in tags}, numbers={tag: [] for tag in tags},
                 outputs={}, table_errors={})
    for entry, jacobian, value in zip(located, jacobians, values):
        jacobian = np.asarray(jacobian)
        if entry[0] == 'input':
            kind, tag, segment_tag, path = entry
            setup.moved_paths[tag].setdefault(segment_tag, []).append(path)
            setup.changes[tag].setdefault(segment_tag, {})[path] = jacobian
        elif entry[0] == 'number':
            setup.numbers[entry[1]].append(jacobian)
        elif entry[0] == 'table check':
            kind, tag, path = entry
            if np.any(np.abs(np.asarray(value)) > tolerance) or np.any(np.abs(jacobian * scales) > tolerance):
                setup.table_errors[tag] = setup.table_errors.get(tag, "a variable reaches the surrogate tables through values the reverse pass does not cover:") + ' ' + path
        else:
            setup.outputs[entry[1]] = jacobian
    return setup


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
            values = output_entries(problem.outputs(problem.vehicle, problem.missions, problem.performance))
            return tuple(jnp.asarray(values[name], dtype=float) for name in names)
        finally:
            for (_, _, container, key, _), array in zip(located, originals):
                container[key] = array

    try:
        # the outputs read few of the state arrays, and the backward pass makes a zero array for every array it is
        # given and does not reach (12 s of a 50-variable design): one trace names the arrays that are read, and only
        # those are differentiated
        traced  = jax.make_jaxpr(values_of)([jnp.asarray(array, dtype=float) for array in originals]).jaxpr
        read    = {id(variable) for equation in traced.eqns for variable in equation.invars} | {id(variable) for variable in traced.outvars}
        located = [entry for entry, variable in zip(located, traced.invars) if id(variable) in read]
        originals = [container[key] for (_, _, container, key, _) in located]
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
