# RCAIDE/Framework/Optimization/Common/reverse_derivatives.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import numpy as np

from RCAIDE.Framework.Core import Data
from RCAIDE.Framework.Optimization.Common.Design_Problem import set_design, output_entries
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.surrogate_table_derivatives import (
    training_analysis, hold_training, is_table_path, table_cotangents, training_numbers, table_number_cotangents,
    check_table_numbers)


# ----------------------------------------------------------------------------------------------------------------------
#  reverse_derivatives
# ----------------------------------------------------------------------------------------------------------------------
def reverse_derivatives(problem, design, outputs, check_structure=True):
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
    check_structure : bool
        False reads the inputs of the moved segments by their paths without walking the segments
        (moved_segment_inputs).

    Returns
    -------
    derivatives : dict
        {output name: array, one entry per variable}

    Notes
    -----
    Per variable, the two moved copies are set up without training and without solving, which gives the change of
    each segment's inputs, of the numbers the tables are trained from (the defining numbers of every wing, the
    reference values and the center of gravity) and of the outputs read from the vehicle. Per output, one backward
    sweep over each mission (mission_adjoint) gives its derivative with respect to the inputs a variable moves and
    to the surrogate tables, and one reverse pass of the surrogate training gives the part through the tables with
    respect to the numbers they are trained from. The weights times the changes are the derivative. A variable that
    reaches the tables through anything else raises a ValueError.
    """
    from RCAIDE.Library.Mission.Solver.mission_adjoint import mission_adjoint, inputs_after_setup, setup_links
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, unknowns_vector, signature_difference

    names        = list(outputs.keys())
    plus, minus  = problem.moved_models.plus, problem.moved_models.minus
    tags         = list(problem.missions.keys())

    # the compiled residual of each segment of the design, the same for every variable
    compiled_segments = {tag: [compile_segment(segment)[0] for segment in problem.missions[tag].segments.values()] for tag in tags}

    # per variable, the two moved copies set up without training and without solving: the change of each segment's
    # inputs, of the numbers the tables are trained from, and of the outputs read from the vehicle
    input_changes, number_changes, direct_changes = [], [], []
    table_errors = {}
    for variable in problem.variables:
        path, initial, lower, upper, scale = variable
        step = problem.relative_steps.get(path, problem.relative_step) * scale
        for moved, move in ((plus, +step), (minus, -step)):
            moved_design       = dict(design)
            moved_design[path] = design[path] + move
            set_design(problem, moved, moved_design)
            for tag in tags:
                hold_training(problem.missions[tag], moved.missions[tag])
                moved.missions[tag].process.initialize(moved.missions[tag])

        changes, numbers = {}, {}
        for tag in tags:
            mission  = problem.missions[tag]
            segments = list(mission.segments.values())

            # {input path: change} of each segment, set up at the moved designs from the solved segment before it
            changes[tag] = []
            for k, segment in enumerate(segments):
                compiled = compiled_segments[tag][k]
                sides    = []
                for moved in (plus, minus):
                    moved_segment = list(moved.missions[tag].segments.values())[k]
                    initials      = segments[k - 1].state if k > 0 else moved_segment.state.initials
                    values        = inputs_after_setup(moved_segment, initials, unknowns_vector(segment.state.unknowns), compiled, check_structure)
                    if values is None:
                        raise ValueError(f"{path}: the moved setup of segment {segment.tag} has another structure "
                                         f"({signature_difference(segment, moved_segment)})")
                    sides.append(values)
                changes[tag].append({input_path: (upper - lower) / (2 * step) for input_path, upper, lower in zip(compiled.paths, sides[0], sides[1])
                                     if np.any(upper != lower) and not is_table_path(input_path)})

            # the change of the numbers the tables are trained from, checked to explain the change of the surrogate
            # inputs; a failed check is an error only when an output reaches the tables
            owner = training_analysis(mission)
            if owner is not None:
                both = [training_numbers(training_analysis(moved.missions[tag])) for moved in (plus, minus)]
                try:
                    for moved in (plus, minus):
                        check_table_numbers(owner, training_analysis(moved.missions[tag]))
                except ValueError as error:
                    table_errors.setdefault(tag, error)
                numbers[tag] = [(upper - lower) / (2 * step) for upper, lower in zip(both[0], both[1])]

        # the performance evaluations at the two moved designs, from their setup alone
        for evaluation_tag, evaluation in problem.performance.items():
            evaluation.evaluate_moved(plus.performance[evaluation_tag], minus.performance[evaluation_tag], step, False)

        # outputs that read the moved vehicle and the moved evaluations directly, at the solved state of the design
        # the moved segments are lent the solved states for the reading and given their own back
        direct = []
        for moved in (plus, minus):
            own = []
            for tag in tags:
                for segment, moved_segment in zip(problem.missions[tag].segments.values(), moved.missions[tag].segments.values()):
                    own.append((moved_segment, moved_segment.state, moved_segment.conditions))
                    moved_segment.state      = segment.state
                    moved_segment.conditions = segment.state.conditions
            direct.append(output_entries(problem.outputs(moved.vehicle, moved.missions, moved.performance)))
            for moved_segment, state, conditions in own:
                moved_segment.state      = state
                moved_segment.conditions = conditions
        input_changes.append(changes)
        number_changes.append(numbers)
        direct_changes.append({name: (float(direct[0][name]) - float(direct[1][name])) / (2 * step) for name in names})

    # the inputs of each segment the backward sweep is asked for: the surrogate tables
    input_paths = {}
    for tag in tags:
        input_paths[tag] = {}
        for k, segment in enumerate(problem.missions[tag].segments.values()):
            input_paths[tag][segment.tag] = {input_path for input_path in compiled_segments[tag][k].paths if is_table_path(input_path)}

    # the setup of each segment; the setup copy is the plus copy at the design itself, which builds its surrogates
    # from the tables of the design without training
    seeds = output_seeds(problem, names)
    set_design(problem, plus, design)
    links = {}
    for tag in tags:
        hold_training(problem.missions[tag], plus.missions[tag])
        links[tag] = setup_links(problem.missions[tag], plus.missions[tag], first=True)

    # the change of what the mission setup leaves each segment with the variables, from one traced pass
    setup = setup_derivatives(problem, design, links)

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
        if tag in table_errors:
            raise table_errors[tag]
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

    # each derivative: the weights of the sweep and of the training times the changes of the variable
    derivatives = {name: np.zeros(len(problem.variables)) for name in names}
    for tag in tags:
        for name in names:
            adjoint = adjoints[name][tag]
            if adjoint is None:
                continue
            for derivative in adjoint:
                for path, weight in zip(derivative.setup_paths, derivative.setup_inputs):
                    change = setup.changes[tag][derivative.tag][path]
                    derivatives[name] += np.tensordot(np.broadcast_to(weight, change.shape[:-1]), change, axes=change.ndim - 1)
    for index in range(len(problem.variables)):
        for tag in tags:
            if tag in table_numbers:
                for name, cotangents in table_numbers[tag].items():
                    for weight, change in zip(cotangents, number_changes[index][tag]):
                        derivatives[name][index] += float(np.sum(np.asarray(weight) * change))
        for name in names:
            derivatives[name][index] += direct_changes[index][name]
    return derivatives

# ----------------------------------------------------------------------------------------------------------------------
#  Derivatives of the setup
# ----------------------------------------------------------------------------------------------------------------------
def setup_derivatives(problem, design, links):
    """
    The derivative of what the mission setup leaves each segment with respect to the variables, from one pass of the
    setup on JAX values (forward mode, every variable at once).

    Parameters
    ----------
    problem : Design_Problem
    design : dict
        {variable path: value}
    links : dict
        {mission tag: setup_links of the mission}

    Returns
    -------
    setup : Data
        moved_paths   {mission tag: {segment tag: paths of the inputs of the segment's setup that the design moves}}
        changes       {mission tag: {segment tag: {path: derivative, an array of the shape of the input with one
                      more axis, the variables}}}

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

    paths = [variable[0] for variable in problem.variables]
    tags  = list(problem.missions.keys())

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
                    located.append((tag, segment.tag, path))
                    values.append(jnp.asarray(value, dtype=float))
        return values

    jacobians = jax.jacfwd(values_of)(jnp.asarray([design[path] for path in paths], dtype=float))

    setup = Data(moved_paths={tag: {} for tag in tags}, changes={tag: {} for tag in tags})
    for (tag, segment_tag, path), jacobian in zip(located, jacobians):
        setup.moved_paths[tag].setdefault(segment_tag, []).append(path)
        setup.changes[tag].setdefault(segment_tag, {})[path] = np.asarray(jacobian)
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
