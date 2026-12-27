# RCAIDE/Framework/Optimization/Common/setup_derivatives.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import numpy as np

from RCAIDE.Framework.Core import Data, array_namespace
from RCAIDE.Framework.Optimization.Common.design_values import set_design, output_entries
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.surrogate_table_derivatives import (
    training_analysis, hold_training, is_table_path, training_numbers, table_number_differences)

# ----------------------------------------------------------------------------------------------------------------------
#  setup_derivatives
# ----------------------------------------------------------------------------------------------------------------------
def setup_derivatives(problem, design, links, names, read, tolerance=1e-9, first_move=0.01, round_off=1e-12):
    """
    The derivative of what the setup leaves with respect to the variables, from one pass of the setup on JAX values
    (forward mode, every variable at once). The pass is one compiled program, made on the first design.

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
    read : list
        The state arrays of the solved missions that problem.outputs reads (states_read_by_outputs).
    tolerance : float
        Largest relative difference at which the training numbers explain the surrogate inputs.
    first_move : float
        Largest move of a variable, relative to its scale, of the plain setups that find on the first design which
        floats change with the design. ASSUMED 1%: a move of one finite-difference step (1e-4) left six floats of
        the Cessna 172 wing unchanged that a move of 5% changed. Three setups are run, each with the variables moved
        by different amounts and signs, since one move of every variable by the same fraction leaves their ratios
        (the taper of a wing segment) unchanged.
    round_off : float
        Relative difference below which a float has not changed. ASSUMED 1e-12: a float that does not depend on
        the design, computed from floats that do, changes in its last digits (1e-16) with them (the taper of a wing
        segment computed from its chords). A constant of the compiled program is therefore within round_off of the
        value of the design, four orders of magnitude below the differences the derivative checks resolve.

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
    The compiled program is a function of the variables and of everything else the pass reads that changes from one
    design to the next, so that no value of an earlier design stays in it:
       floats             the floats of the vehicle, the analyses, the segments and the performance evaluations
                          (model_floats) that change between designs, as the plain setup of this design leaves them
       states             the state arrays of the solved missions that the outputs read
       design_numbers     what each performance evaluation found at this design (Evaluation.design_numbers)
    A float that has never changed is a constant of the program. Which floats change is found on the first design,
    by plain setups at three designs with the variables moved by up to first_move, to which the surrogate tables
    are added (written_by_every_design). The floats of a lattice or beam layout that an analysis holds are structure
    found on NumPy values: one that jumps when the geometry crosses a threshold (the span fraction of a lattice
    station at a wing break) is caught by the comparison below and the program is made again.
    Every later design is compared with the constants of the program: a float that changed by more than round-off
    and is not an argument becomes one, and the program is made again. Everything that is not a float (types, tags, flags, integers, array
    shapes) is structure, and the program is also made again when the structure changes.
    """
    # imported here: the mission solver imports the optimization package
    from RCAIDE.Library.Mission.Solver.compiled_residual import read_input

    minus  = problem.moved_models.minus
    paths  = []
    scales = []
    for path, initial, lower, upper, scale in problem.variables:
        paths.append(path)
        scales.append(scale)
    scales = np.array(scales, dtype=float)
    tags   = list(problem.missions.keys())

    def plain_setup(values):
        # the setup on plain values, on the minus copy; the floats it leaves and the structure of the model
        set_design(problem, minus, values)
        for tag in tags:
            hold_training(problem.missions[tag], minus.missions[tag])
            minus.missions[tag].process.initialize(minus.missions[tag])
        references, structure = model_floats(minus)
        floats = []
        for reference in references:
            floats.append(np.asarray(read_input(reference), dtype=float))
        return references, structure, floats

    # ------------------------------------------------------------------------------------------------------------
    # Step 1: on the first design, the floats that a change of the design changes
    # ------------------------------------------------------------------------------------------------------------
    if problem.compiled_setup is None:
        # the first setup of a model also fills in what a vehicle script left unset (a cargo mass, a payload), which
        # later setups keep: one setup at the design settles these before the two that are compared
        plain_setup(design)
        moved_floats = []
        for trial in range(3):
            moved_design = {}
            for index, (path, initial, lower, upper, scale) in enumerate(problem.variables):
                # a different fraction of first_move for each variable and trial, between 0.5 and 1, with either sign
                fraction = 0.5 + 0.5 * ((7 * index + 3 * trial) % 11) / 10.
                sign     = 1. if (index + trial) % 2 == 0 else -1.
                moved_design[path] = design[path] + sign * fraction * first_move * scale
            references, structure, floats_of_trial = plain_setup(moved_design)
            moved_floats.append(floats_of_trial)

    # ------------------------------------------------------------------------------------------------------------
    # Step 2: the setup of this design on plain values
    # ------------------------------------------------------------------------------------------------------------
    # It leaves the analyses holding the structure the pass reads (lattice and beam layouts) and the values a setup
    # keeps for the next one (the takeoff mass it computed)
    references, structure, floats = plain_setup(design)
    x = np.array([design[path] for path in paths], dtype=float)

    if problem.compiled_setup is None:
        changing = set()
        for index, (reference, value) in enumerate(zip(references, floats)):
            container, key, kind, float_path = reference
            moved = False
            for floats_of_trial in moved_floats:
                if float_changed(value, floats_of_trial[index], round_off):
                    moved = True
            if written_by_every_design(float_path) or moved:
                changing.add(index)
    else:
        # a float that differs from the constant the program holds becomes an argument
        changing = set(problem.compiled_setup.changing)
        if problem.compiled_setup.structure == structure:
            for index, (value, constant) in enumerate(zip(floats, problem.compiled_setup.constants)):
                if index not in changing and float_changed(value, constant, round_off):
                    changing.add(index)

    # ------------------------------------------------------------------------------------------------------------
    # Step 3: the other arguments of the pass at this design
    # ------------------------------------------------------------------------------------------------------------

    states = []
    for tag, segment_tag, container, key, path in read:
        states.append(np.asarray(container[key], dtype=float))

    design_numbers = []
    for evaluation in problem.performance.values():
        design_numbers.append(evaluation.design_numbers())

    # ------------------------------------------------------------------------------------------------------------
    # Step 4: the compiled pass, made on the first design and again when the structure or the arguments change
    # ------------------------------------------------------------------------------------------------------------
    key = (structure, tuple(sorted(changing)), tuple(names), tuple(paths),
           tuple((tag, segment_tag, path) for tag, segment_tag, container, key, path in read))
    if problem.compiled_setup is None or problem.compiled_setup.key != key:
        problem.compiled_setup           = compile_setup_pass(problem, links, names, read, paths, sorted(changing), x, floats, states, design_numbers)
        problem.compiled_setup.key       = key
        problem.compiled_setup.structure = structure
        problem.compiled_setup.changing  = sorted(changing)
        problem.compiled_setup.constants = floats
    compiled = problem.compiled_setup

    # ------------------------------------------------------------------------------------------------------------
    # Step 5: the values the setup leaves and their derivatives with respect to the variables
    # ------------------------------------------------------------------------------------------------------------
    arguments = []
    for index in compiled.changing:
        arguments.append(floats[index])
    jacobians, values = compiled.function(x, arguments, states, design_numbers)

    # ------------------------------------------------------------------------------------------------------------
    # Step 6: sorted by what each value is
    # ------------------------------------------------------------------------------------------------------------
    setup              = Data()
    setup.moved_paths  = {}
    setup.changes      = {}
    setup.numbers      = {}
    setup.outputs      = {}
    setup.table_errors = {}
    for tag in tags:
        setup.moved_paths[tag] = {}
        setup.changes[tag]     = {}
        setup.numbers[tag]     = []

    for entry, jacobian, value in zip(compiled.entries, jacobians, values):
        jacobian = np.asarray(jacobian)
        kind     = entry[0]
        if kind == 'input':
            kind, tag, segment_tag, path = entry
            setup.moved_paths[tag].setdefault(segment_tag, []).append(path)
            setup.changes[tag].setdefault(segment_tag, {})[path] = jacobian
        elif kind == 'number':
            kind, tag = entry
            setup.numbers[tag].append(jacobian)
        elif kind == 'table check':
            kind, tag, path = entry
            unexplained = np.any(np.abs(np.asarray(value)) > tolerance) or np.any(np.abs(jacobian * scales) > tolerance)
            if unexplained:
                message = setup.table_errors.get(tag, "a variable reaches the surrogate tables through values the reverse pass does not cover:")
                setup.table_errors[tag] = message + ' ' + path
        else:
            kind, name = entry
            setup.outputs[name] = jacobian
    return setup

# ----------------------------------------------------------------------------------------------------------------------
#  The compiled pass
# ----------------------------------------------------------------------------------------------------------------------
def compile_setup_pass(problem, links, names, read, paths, changing, x, floats, states, design_numbers):
    """
    The pass of the setup on JAX values as one compiled program.

    Parameters
    ----------
    problem, links, names, read
        As in setup_derivatives.
    paths : list
        Paths of the variables.
    changing : list
        Positions, among the floats of the model, of those that are arguments of the program.
    x, floats, states, design_numbers
        The variables, every float of the model, the states and the numbers of the evaluations at the design the
        program is made on (see setup_derivatives).

    Returns
    -------
    compiled : Data
        compiled.function(x, arguments, states, design_numbers) gives (jacobians, values): one value per entry and
        its derivative with respect to x. arguments holds the floats at the positions of changing.
        compiled.entries     what each value is: ('input', mission tag, segment tag, path), ('number', mission tag),
                             ('table check', mission tag, path) or ('output', name)

    Notes
    -----
    The pass runs on copies of the minus model that only this program uses. It is traced twice. The first trace
    finds which of the inputs of the segments and of the table checks depend on the variables, by following the
    variables through the operations of the trace. The second is the program, which returns only those.
    """
    import jax
    import jax.numpy as jnp

    # the model as the plain setup of this design left it. Each trace runs on its own copy of it: a trace leaves
    # traced values on the model it ran on, which a later trace may not read
    plain_model = copy.deepcopy(problem.moved_models.minus)
    arguments   = []
    for index in changing:
        arguments.append(floats[index])

    # every value the pass could return, and what it is
    every_entry = []
    def every_value(x, arguments, states, design_numbers):
        model                 = copy.deepcopy(plain_model)
        references, structure = model_floats(model)
        written               = []
        for index in changing:
            written.append(references[index])

        values = []
        every_entry.clear()
        setup_pass(problem, model, written, links, names, read, paths, x, arguments, states, design_numbers, every_entry, values)
        return values

    # first trace: an entry depends on the variables when an operation that takes them, or a result of one, leads to it
    traced    = jax.make_jaxpr(every_value)(jnp.asarray(x), arguments, states, design_numbers).jaxpr
    dependent = {traced.invars[0]}
    for equation in traced.eqns:
        for variable in equation.invars:
            if type(variable).__name__ != 'Literal' and variable in dependent:
                dependent.update(equation.outvars)
                break

    kept    = []
    entries = []
    for index, (entry, variable) in enumerate(zip(every_entry, traced.outvars)):
        moved = type(variable).__name__ != 'Literal' and variable in dependent
        # the numbers of the tables and the outputs are returned whether they move or not: they are read by position
        if moved or entry[0] in ('number', 'output'):
            kept.append(index)
            entries.append(entry)

    # second trace: the program, which returns the kept values and their derivatives with respect to the variables
    def kept_values(x, arguments, states, design_numbers):
        values = every_value(x, arguments, states, design_numbers)
        chosen = []
        for index in kept:
            chosen.append(values[index])
        return chosen, chosen

    compiled          = Data()
    compiled.function = jax.jit(jax.jacfwd(kept_values, has_aux=True))
    compiled.entries  = entries
    return compiled


def setup_pass(problem, model, references, links, names, read, paths, x, floats, states, design_numbers, entries, values):
    """
    One pass of the setup on JAX values: appends to values every value the setup leaves that the derivatives need,
    and to entries what each one is (see compile_setup_pass).

    references and floats are the arguments among the floats of the model: where each is written and its value.
    The pass, in order: these floats of this design are written on the model, then the variables; the missions are
    initialized; the inputs of each segment's setup are read; the numbers the tables are trained from are read and
    checked to explain the surrogate inputs; the performance evaluations are run; the outputs are read at the solved
    states of the design.
    """
    import jax.numpy as jnp
    from RCAIDE.Library.Mission.Solver.compiled_residual import values_by_path, write_input, copy_state, state_arrays
    from RCAIDE.Library.Mission.Common.Pre_Process.configurations import apply_configuration

    tags = list(problem.missions.keys())

    # Step 1: the model at this design, then the variables on top
    for reference, value in zip(references, floats):
        write_input(reference, value)

    # the training vehicle as the plain setup left it, for the check of the table numbers below
    design_training_vehicles = {}
    for tag in tags:
        owner = training_analysis(model.missions[tag])
        if owner is not None:
            design_training_vehicles[tag] = copy.deepcopy(owner.training_vehicle)

    set_design(problem, model, dict(zip(paths, x)))

    # Step 2: the missions initialized, with the tables the model holds and no training
    for tag in tags:
        hold_training(model.missions[tag], model.missions[tag])
        model.missions[tag].process.initialize(model.missions[tag])

    # Step 3: what the mission setup leaves each segment, at the inputs of the segment's own setup
    for tag in tags:
        for segment, link in zip(model.missions[tag].segments.values(), links[tag]):
            apply_configuration(segment.analyses.vehicle, segment.configuration)
            segment.process.initialize.expand_state(segment)
            left = values_by_path(segment, link.compiled)
            for path, value, shape in zip(link.compiled.paths, left, link.compiled.input_shapes):
                # the end state of the segment before is passed on by the sweep, not by the setup of the mission
                if path.startswith('initials.'):
                    continue
                if value is None:
                    raise ValueError(f"{segment.tag}: {path} is an input of the segment's setup and is not on the model the pass runs on")
                # a plain number has not been touched by the variables
                if array_namespace(value) is np:
                    continue
                if np.shape(value) != shape:
                    raise ValueError(f"{segment.tag}: the setup on JAX values leaves {path} with shape {np.shape(value)}, not {shape}")
                entries.append(('input', tag, segment.tag, path))
                values.append(jnp.asarray(value, dtype=float))

    # Step 4: the numbers the tables are trained from, and what they leave unexplained of the surrogate inputs
    for tag in tags:
        owner = training_analysis(model.missions[tag])
        if owner is None:
            continue
        for number in training_numbers(owner):
            entries.append(('number', tag))
            values.append(jnp.asarray(number, dtype=float))
        differences = table_number_differences(design_training_vehicles[tag], owner)
        for path, difference in differences.items():
            entries.append(('table check', tag, path))
            values.append(difference)

    # Step 5: the performance evaluations, each given what it found at the design
    for evaluation, numbers in zip(problem.performance.values(), design_numbers):
        evaluation.evaluate_traced(model.performance[evaluation.tag], numbers)

    # Step 6: the outputs, read with each segment at a copy of its solved state that holds the states given
    given = {}
    for (tag, segment_tag, container, key, path), array in zip(read, states):
        given[(tag, segment_tag, path)] = array

    for tag in tags:
        solved_segments = problem.missions[tag].segments.values()
        traced_segments = model.missions[tag].segments.values()
        for solved, traced in zip(solved_segments, traced_segments):
            lent = copy_state(solved.state, np.array)
            for container, key, path in state_arrays(lent):
                if (tag, solved.tag, path) in given:
                    container[key] = given[(tag, solved.tag, path)]
            traced.state      = lent
            traced.conditions = lent.conditions

    read_outputs = output_entries(problem.outputs(model.vehicle, model.missions, model.performance))
    for name in names:
        entries.append(('output', name))
        values.append(jnp.asarray(read_outputs[name], dtype=float))
    return

# ----------------------------------------------------------------------------------------------------------------------
#  The floats of a model
# ----------------------------------------------------------------------------------------------------------------------
def model_floats(model):
    """
    Walks a model (vehicle, missions and performance evaluations) for what a setup reads.

    Returns
    -------
    references : list
        One (container, key, kind, path) per float or float array: of the vehicle, of each segment (its settings,
        its configuration and its analyses) and of each performance evaluation (its analyses, configuration and
        inputs). A value held in two places is listed once.
    structure : tuple
        Everything else, by value (types, tags, flags, integers, the shapes of the floats): two models with equal
        structures run the same compiled pass.

    Notes
    -----
    The states of the segments are left out: the pass sizes and writes them itself. So are the results a performance
    evaluation keeps, which it hands over as its design_numbers.
    """
    from RCAIDE.Library.Mission.Solver.compiled_residual import collect_inputs

    references = []
    static     = []
    seen       = set()
    collect_inputs(model.vehicle, 'vehicle', references, static, seen)

    for tag, mission in model.missions.items():
        for segment in mission.segments.values():
            path = f'missions.{tag}.{segment.tag}'
            collect_inputs(segment, path, references, static, seen,
                           skip=('analyses', 'state', 'conditions', 'process', 'tag', 'mission_tag', 'converged'))
            collect_inputs(segment.analyses, path + '.analyses', references, static, seen)

    for evaluation in model.performance.values():
        path = f'performance.{evaluation.tag}'
        if evaluation.analyses is not None:
            collect_inputs(evaluation.analyses, path + '.analyses', references, static, seen)
        if evaluation.configuration is not None:
            collect_inputs(evaluation.configuration, path + '.configuration', references, static, seen)
        collect_inputs(evaluation.inputs, path + '.inputs', references, static, seen)
    return references, tuple(static)


def written_by_every_design(path):
    """True for the path of a value of a surrogate or of a trained table. These change with every design that is
    solved, though not with a setup that holds the tables, so the plain setups at moved designs do not show it."""
    if is_table_path(path):
        return True
    for regime in ('.training.subsonic.', '.training.supersonic.', '.training.transonic.'):
        if regime in path:
            return True
    return False


def float_changed(value, other, round_off):
    """True when two floats or float arrays differ by more than round_off, relative to the larger of the two, or
    have different shapes."""
    if np.shape(value) != np.shape(other):
        return True
    size = np.maximum(np.abs(value), np.abs(other))
    return bool(np.any(np.abs(value - other) > round_off * size))
