# RCAIDE/Framework/Optimization/Common/Design_Problem.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import time
import numpy as np
from RCAIDE.Framework.Core import Data, DataOrdered
from .minimize              import minimize

# ----------------------------------------------------------------------------------------------------------------------
#  Design_Problem
# ----------------------------------------------------------------------------------------------------------------------
class Design_Problem(Data):
    """
    A design optimization problem on one vehicle, flown over one or more missions or over none (a component such as
    a rotor), with gradients from the mission derivative.

    Attributes
    ----------
    vehicle : Vehicle or Component
        The vehicle as the vehicle script built it, or the component being designed.
    missions : Data
        {tag: mission}, built on that vehicle and not solved; empty for a problem without missions.
    variables : list
        [path, initial, lower bound, upper bound, scale] per variable. A path starts at 'vehicle' or 'missions', such
        as 'vehicle.wings.main_wing.spans.projected' or 'missions.design.segments.cruise.distance'.
    update_vehicle : function, optional
        update_vehicle(vehicle), run after the variables are written: couplings only, such as a tail sized with the
        wing. It may only change values that a class declares.
    update_missions : function, optional
        update_missions(missions), run after update_vehicle: couplings only, such as a climb that ends at the cruise
        altitude. It may only change declared floats of the segments.
    performance : Performance
        The performance evaluations of the vehicle (Framework.Performance), appended by tag and run in order after
        the missions, such as the takeoff field length or the wing structure at limit loads; empty for a problem
        without them.
    outputs : function
        outputs(vehicle, missions, performance) gives {name: value} read from the vehicle, the solved missions and the
        results of the evaluations (performance.limit_loads.results), written with array operations (no float()) so
        that a reverse derivative can trace it. A value may be a one-dimensional array, such as the utilization of
        a wing at every load case: its entries are then the outputs name[0], name[1], ...
    objective : list
        [output name, scale], minimized.
    constraints : list
        [output name, sense, edge, scale] per constraint, sense '>', '<' or '='. A constraint on an output that is
        an array applies to each of its entries.
    relative_step : float
        Step of the finite differences, relative to each variable's scale.
    relative_steps : dict
        {variable path: relative step} for variables that need their own step (see sweep_relative_steps).
    derivative_method : str
        'mission_derivative' differences the setup and solves the linear system of every segment;
        'finite_difference' solves the missions again at the two moved designs (the baseline without gradients);
        'reverse' takes one pass of the setup on JAX values, one backward sweep of the missions and one reverse pass
        of the surrogate training per output, for every variable at once (see reverse_derivatives); the setup, the
        performance methods and outputs must then run on JAX values (array operations, no float()).
    compile_cache_folder : str, optional
        Folder where JAX keeps the compiled programs of the problem, so a later session reads them instead of
        compiling. None compiles in every session. Share the folder only with users you trust: JAX runs what it
        reads from it.
    check_structure_every_design : bool
        For 'mission_derivative'. The derivatives are exact only while a moved design has the structure of the design
        (the same components, array sizes, flags and methods). On the first design every moved segment is walked to
        check it. On later designs the inputs of the moved segments are read by their paths and the segments are not
        walked; True walks them on every design, to confirm a result.
    setup_on_jax : bool
        For 'reverse'. None until the first derivative finds whether the setup, the performance methods and outputs
        run on JAX values: True takes the change of what the setup leaves from one pass on JAX values, False from
        two plain setups per variable (the check of the first, and the way for an aircraft whose setup reaches a
        method not yet written for JAX values).
    compilations : Data
        The programs JAX has traced and compiled since the first evaluation of the problem, and the seconds it spent
        compiling them (traced, compiled, seconds), kept by count_compilations. A design after the first that compiles
        has changed the structure of the problem. None with 'finite_difference'.
    moved_models : Data
        Two copies of the vehicle, missions and performance evaluations, made by check_design_problem: for the setup
        at the moved designs and, with 'reverse', for the setup of the segments and the pass on JAX values.
    compiled_lattice_cases : dict
        {mission tag: Compiled_Lattice_Cases} of the surrogate training, made by the first reverse derivative.

    Notes
    -----
    A variable must be a float that a component or a mission segment class declares, that the setup does not
    compute, and that changes the missions or the outputs. check_design_problem refuses any other path.

    'mission_derivative' and 'finite_difference' take one pass per variable; 'reverse' takes one pass per output.
    """
    def __defaults__(self):
        # imported here: the performance package imports the mission package, which imports this one
        from RCAIDE.Framework.Performance import Performance

        self.vehicle           = None
        self.missions          = Data()
        self.performance       = Performance()
        self.variables         = []
        self.update_vehicle    = None
        self.update_missions   = None
        self.outputs           = None
        self.objective         = None
        self.constraints       = []
        self.relative_step     = 1e-4
        self.relative_steps    = {}
        self.derivative_method = 'mission_derivative'
        self.compile_cache_folder = None
        self.check_structure_every_design = False
        self.setup_on_jax      = None
        self.compilations      = None
        self.moved_models      = None
        self.compiled_lattice_cases = None

# ----------------------------------------------------------------------------------------------------------------------
#  check_design_problem
# ----------------------------------------------------------------------------------------------------------------------
def check_design_problem(problem):
    """
    Checks the variables, update_vehicle and update_missions of a design problem, and makes the copies for the moved
    designs.

    Parameters
    ----------
    problem : Design_Problem
        Not yet evaluated.

    Returns
    -------
    None
        problem.moved_models holds two copies of the vehicle, missions and performance evaluations.

    Notes
    -----
    Each check raises a ValueError naming the path:
       1. no segment is split by hp_decomposition, since paths to a split segment would not resolve;
       2. the path resolves;
       3. the value's owner is a component, the vehicle or a mission segment, and its class declares the key;
       4. the value is a float (an integer is structure);
       5. update_vehicle adds no value that no class declares, changes no undeclared value and no variable;
       6. update_missions adds no value to a segment and changes only declared floats of the segments, not variables.
    That the setup does not compute a variable, and that a variable changes something, is checked by the first
    evaluation.
    """
    from RCAIDE.Library.Mission.Common.Pre_Process import undeclared_vehicle_paths
    from RCAIDE.Library.Mission.Common.Pre_Process.hp_decompose_mission import is_decomposed

    # the pieces of a decomposed segment replace it in the mission, so paths to it would not resolve
    for tag, mission in problem.missions.items():
        for key, segment in mission.segments.items():
            if is_decomposed(segment):
                raise ValueError(f"missions.{tag}.segments.{key}: hp_decomposition splits this segment into pieces; "
                                 f"set state.numerics.hp_decomposition.enabled = False on it")

    model = Data(vehicle=problem.vehicle, missions=problem.missions, performance=problem.performance)
    for variable in problem.variables:
        if len(variable) != 5:
            raise ValueError(f"{variable}: a variable is [path, initial, lower bound, upper bound, scale]")
    paths = [path for path, initial, lower, upper, scale in problem.variables]
    for path in paths:
        check_variable_path(model, path)

    if problem.update_vehicle is not None:
        undeclared = undeclared_vehicle_paths(problem.vehicle)
        before     = {path: copy.deepcopy(value_at(model, path)) for path in undeclared + paths}
        problem.update_vehicle(problem.vehicle)
        added      = [path for path in undeclared_vehicle_paths(problem.vehicle) if path not in undeclared]
        if len(added) > 0:
            raise ValueError('update_vehicle added values that no class declares: ' + ', '.join(added))
        for path, value in before.items():
            if not same_value(value, value_at(model, path)):
                kind = 'a variable' if path in paths else 'a value that no class declares'
                raise ValueError(f"update_vehicle changed {path}, {kind}")

    if problem.update_missions is not None:
        before = segment_values(problem.missions)
        problem.update_missions(problem.missions)
        after  = segment_values(problem.missions)
        added  = [path for path in after if path not in before]
        if len(added) > 0:
            raise ValueError('update_missions added values to segments: ' + ', '.join(added))
        for path, value in before.items():
            if same_value(value, after[path]):
                continue
            if path in paths:
                raise ValueError(f"update_missions changed {path}, a variable")
            check_variable_path(model, path)

    # copied before any setup, together so that the copied missions fly the copied vehicle
    problem.moved_models = Data(plus=copy.deepcopy(model), minus=copy.deepcopy(model))

    # the undeclared values of the vehicle script are listed once, by the problem's own missions
    for moved in problem.moved_models.values():
        for mission in moved.missions.values():
            mission.undeclared_vehicle_values = []
    return


def check_variable_path(model, path):
    """Raises a ValueError unless the path is a float that a component, the vehicle or a segment class declares."""
    keys = path.split('.')
    if keys[0] not in ('vehicle', 'missions'):
        raise ValueError(f"{path}: a variable path starts at 'vehicle' or 'missions'")

    # the nearest owner with its own class (not a plain Data) declares the rest of the path
    node  = model
    owner = None
    start = 0
    for index, key in enumerate(keys):
        if not isinstance(node, (Data, DataOrdered)) or key not in node.keys():
            raise ValueError(f"{path}: '{key}' does not resolve")
        if index == len(keys) - 1:
            break
        node = node[key]
        if isinstance(node, (Data, DataOrdered)) and type(node) not in (Data, DataOrdered):
            owner = node
            start = index + 1
    value = node[keys[-1]]

    module = type(owner).__module__ if owner is not None else ''
    if not (module.startswith('RCAIDE.Library.Components') or module == 'RCAIDE.Vehicle' or module.startswith('RCAIDE.Framework.Mission.Segments')):
        raise ValueError(f"{path}: the owner is not a component, the vehicle or a mission segment")

    default = type(owner)()
    for key in keys[start:]:
        if not isinstance(default, (Data, DataOrdered)) or key not in default.keys():
            raise ValueError(f"{path}: {type(owner).__name__} does not declare '{'.'.join(keys[start:])}'")
        default = default[key]

    if isinstance(value, bool) or not isinstance(value, (float, np.floating)):
        raise ValueError(f"{path}: the value is a {type(value).__name__}, not a float")
    return


def segment_values(missions):
    """{path: copy of the value} of every value a mission's segments hold, outside their state, analyses and process."""
    values = {}
    for tag, mission in missions.items():
        for key, segment in mission.segments.items():
            path = f"missions.{tag}.segments.{key}"
            collect_values(segment, path, values, set(), skip=('state', 'analyses', 'process', 'conditions', 'configuration'))
    return values


def collect_values(node, path, values, seen, skip=()):
    """Adds a copy of every value under node that is not itself a Data, by path."""
    if id(node) in seen:
        return
    seen.add(id(node))
    for key in node.keys():
        if key in skip:
            continue
        value = node[key]
        if isinstance(value, (Data, DataOrdered)):
            collect_values(value, path + '.' + str(key), values, seen)
        else:
            values[path + '.' + str(key)] = copy.deepcopy(value)
    return


def value_at(model, path):
    """The value at a path from the model (vehicle, missions and performance)."""
    node = model
    for key in path.split('.'):
        node = node[key]
    return node


def write_value(model, path, value):
    """Writes a value at a path from the model."""
    keys = path.split('.')
    node = model
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    return


def same_value(first, second):
    """True when two values are equal, arrays element by element and dictionaries entry by entry."""
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(same_value(first[key], second[key]) for key in first)
    try:
        return bool(np.all(np.asarray(first) == np.asarray(second)))
    except Exception:
        return first is second

# ----------------------------------------------------------------------------------------------------------------------
#  evaluate_design
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_design(problem, design, derivatives=True):
    """
    The outputs of a design and, when asked, their derivatives with respect to every variable.

    The missions are solved and the performance evaluations run once on the problem's vehicle. For each variable the
    two moved copies are set up, not solved, at the design moved up and down by one step; mission_derivative gives the
    change of every segment's converged state between them, each evaluation gives its results at the two moved designs
    (evaluate_moved), and the outputs are read from the moved copies at their moved states and results. The central
    difference of the two is the derivative, so the setup and the output formulas are differenced and the solve is
    not. With problem.derivative_method 'finite_difference' the moved copies are solved instead.

    Parameters
    ----------
    problem : Design_Problem
        Checked by check_design_problem.
    design : dict
        {variable path: value}
    derivatives : bool
        False gives the outputs only.

    Returns
    -------
    result : Data
        result.outputs       {output name: value}
        result.derivatives   {output name: array, one entry per variable in the order of problem.variables}
    """
    from .reverse_derivatives import reverse_derivatives

    if problem.derivative_method not in ('mission_derivative', 'finite_difference', 'reverse'):
        raise ValueError(f"Unsupported derivative method '{problem.derivative_method}'. Supported values are "
                         f"'mission_derivative', 'finite_difference' and 'reverse'.")

    if problem.compile_cache_folder is not None and problem.derivative_method != 'finite_difference':
        set_compile_cache(problem.compile_cache_folder)

    # set before the check and the setup: a segment with compiled derivatives is solved whole, not split
    set_mission_jacobian(problem)
    # Step 1: on the first evaluation, check the problem and make the two copies used for the derivatives
    first_evaluation = problem.moved_models is None
    if first_evaluation:
        check_design_problem(problem)
        if problem.derivative_method != 'finite_difference':
            problem.compilations = count_compilations()

    # Step 2: write the design onto the vehicle and the missions
    model = Data(vehicle=problem.vehicle, missions=problem.missions, performance=problem.performance)
    set_design(problem, model, design)

    # a variable the setup computes is overwritten by it: checked before anything is solved
    if first_evaluation:
        for mission in problem.missions.values():
            mission.process.initialize(mission)
        for path, value in design.items():
            if value_at(model, path) != value:
                raise ValueError(f"{path}: the setup computes this value ({value} written, {value_at(model, path)} after the setup)")

    # Step 3: solve the missions, then run the performance evaluations in the order they were appended
    for mission in problem.missions.values():
        mission.evaluate()
    problem.performance.evaluate()

    # Step 4: read the outputs from the vehicle, the solved missions and the results of the evaluations
    outputs = read_outputs(problem, model)
    result  = Data(outputs=outputs, derivatives=None)

    # Step 5: the derivative of every output with respect to every variable
    if not derivatives:
        return result

    check_structure = first_evaluation or problem.check_structure_every_design
    if problem.derivative_method == 'reverse':
        result.derivatives = reverse_derivatives(problem, design, outputs)
    else:
        result.derivatives = forward_derivatives(problem, design, outputs, first_evaluation, check_structure)
    return result


def read_outputs(problem, model):
    """{output name: float} of a model (vehicle, missions and performance) that has been solved and evaluated."""
    values  = problem.outputs(model.vehicle, model.missions, model.performance)
    outputs = {}
    for name, value in output_entries(values).items():
        outputs[name] = float(value)
    return outputs


def output_entries(values):
    """{name: value} with one value per name: an output that is a one-dimensional array gives name[0], name[1], ..."""
    entries = {}
    for name, value in values.items():
        if np.ndim(value) == 0:
            entries[name] = value
        else:
            for k in range(len(value)):
                entries[f'{name}[{k}]'] = value[k]
    return entries


def set_compile_cache(folder):
    """
    Points JAX's on-disk cache of compiled programs at a folder.

    Parameters
    ----------
    folder : str
        Programs compiled from here on are written to it, and programs already in it are read instead of compiled.
    """
    import jax
    from jax.experimental.compilation_cache import compilation_cache

    # JAX opens its cache once, so a change of folder starts it again
    if jax.config.jax_compilation_cache_dir != folder:
        compilation_cache.reset_cache()
        compilation_cache.set_cache_dir(folder)
    return


def count_compilations():
    """
    Counts the programs JAX traces and compiles from here on.

    Returns
    -------
    compilations : Data
        traced     programs traced, each a new jax.jit program or a known one called with a new structure
        compiled   programs compiled; one read from the compile cache on disk is traced and not compiled
        seconds    time spent compiling
        The listener adds to this Data for as long as the session lasts.
    """
    import jax.monitoring

    compilations = Data(traced=0, compiled=0, seconds=0.)
    def listener(event, duration, **arguments):
        if event == '/jax/core/compile/jaxpr_trace_duration':
            compilations.traced += 1
        if event == '/jax/core/compile/backend_compile_duration':
            compilations.compiled += 1
            compilations.seconds  += duration
    jax.monitoring.register_event_duration_secs_listener(listener)
    return compilations


def set_mission_jacobian(problem):
    """
    The derivatives the solver of each segment takes: those of the segment's compiled residual for the derivative
    methods that compile that residual anyway ('mission_derivative' and 'reverse'), and finite differences for
    'finite_difference', which then runs without JAX from end to end. A segment whose solver cannot take compiled
    derivatives (compiled_jacobian_unavailable) keeps finite differences. The moved copies take the same.
    """
    from RCAIDE.Library.Mission.Solver.solver import compiled_jacobian_unavailable

    compiled = problem.derivative_method in ('mission_derivative', 'reverse')
    models   = [problem] if problem.moved_models is None else [problem, problem.moved_models.plus, problem.moved_models.minus]
    for model in models:
        for mission in model.missions.values():
            for segment in mission.segments.values():
                available = compiled_jacobian_unavailable(segment) == ""
                segment.state.numerics.mission_solver.jacobian = 'compiled' if compiled and available else 'finite_difference'
    return


def forward_derivatives(problem, design, outputs, first_evaluation, check_structure=True):
    """
    Derivatives of every output with respect to every variable, one central difference per variable: the two moved
    copies set up at the design moved up and down by one step, then moved along the mission derivative of every
    segment's converged state ('mission_derivative') or solved again ('finite_difference').

    Returns
    -------
    derivatives : dict
        {output name: array, one entry per variable in the order of problem.variables}
    """
    # imported here: the mission solver itself imports the optimization package
    from RCAIDE.Library.Mission.Solver.mission_derivative import mission_derivative, moved_state
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.surrogate_table_derivatives import training_analysis

    # the moved copies train their own surrogates (a reverse derivative may have left them holding the design's)
    for moved in problem.moved_models.values():
        for mission in moved.missions.values():
            owner = training_analysis(mission)
            if owner is not None:
                owner.settings.train_surrogates = True

    derivatives = {name: np.zeros(len(problem.variables)) for name in outputs}
    plus, minus = problem.moved_models.plus, problem.moved_models.minus

    # the compiled residual and the inputs of each segment of the design, the same for every variable
    compiled_segments = {}
    if problem.derivative_method == 'mission_derivative':
        for tag, mission in problem.missions.items():
            compiled_segments[tag] = [compile_segment(segment) for segment in mission.segments.values()]
    for index, variable in enumerate(problem.variables):
        path, initial, lower, upper, scale = variable
        step = problem.relative_steps.get(path, problem.relative_step) * scale
        for moved, move in ((plus, +step), (minus, -step)):
            moved_design       = dict(design)
            moved_design[path] = design[path] + move
            set_design(problem, moved, moved_design)

        changed = False
        if problem.derivative_method == 'finite_difference':
            # each moved copy solved again
            for moved in (plus, minus):
                for moved_mission in moved.missions.values():
                    moved_mission.evaluate()
        else:
            # each moved copy at its moved converged state: the solved state moved along its derivative
            for tag, mission in problem.missions.items():
                states = mission_derivative(mission, plus.missions[tag], step, minus.missions[tag], check_structure, compiled_segments[tag])
                for moved, move in ((plus, +step), (minus, -step)):
                    for segment, moved_segment, derivative in zip(mission.segments.values(), moved.missions[tag].segments.values(), states):
                        moved_segment.state      = moved_state(segment.state, derivative.state, move)
                        moved_segment.conditions = moved_segment.state.conditions
                for derivative in states:
                    for array in derivative.state.values():
                        if np.any(np.asarray(array) != 0):
                            changed = True

        # the performance evaluations at the two moved designs
        solve = problem.derivative_method == 'finite_difference'
        for tag, evaluation in problem.performance.items():
            evaluation.evaluate_moved(plus.performance[tag], minus.performance[tag], step, solve)

        plus_outputs  = read_outputs(problem, plus)
        minus_outputs = read_outputs(problem, minus)
        for name in plus_outputs:
            derivatives[name][index] = (plus_outputs[name] - minus_outputs[name]) / (2 * step)

        for name in outputs:
            if derivatives[name][index] != 0:
                changed = True

        if first_evaluation and not changed:
            raise ValueError(f"{path}: a step of this value changes no mission state and no output")
    return derivatives


def sweep_relative_steps(problem, design, relative_steps):
    """
    The derivatives of a design at several relative steps, to choose a step per variable: too large a step mixes in
    the curvature, too small a step is lost in the noise of the solve and the surrogates.

    Parameters
    ----------
    problem : Design_Problem
    design : dict
        {variable path: value}
    relative_steps : list of float
        Steps relative to each variable's scale, applied to every variable at once.

    Returns
    -------
    sweep : dict
        {relative step: {output name: array, one entry per variable}}
    """
    stored = problem.relative_steps
    sweep  = {}
    try:
        for relative_step in relative_steps:
            problem.relative_steps = {path: relative_step for path, initial, lower, upper, scale in problem.variables}
            sweep[relative_step]   = evaluate_design(problem, design).derivatives
    finally:
        problem.relative_steps = stored
    return sweep


def set_design(problem, model, design):
    """Writes the design onto a model (vehicle, missions and performance) and runs update_vehicle and update_missions."""
    for path, value in design.items():
        write_value(model, path, value)
    if problem.update_vehicle is not None:
        problem.update_vehicle(model.vehicle)
    if problem.update_missions is not None:
        problem.update_missions(model.missions)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  solve_design_problem
# ----------------------------------------------------------------------------------------------------------------------
def solve_design_problem(problem, optimizer='SLSQP', iterations=100, tolerance=1e-6, package='scipy'):
    """
    Minimizes the objective of a design problem with an optimizer that takes gradients. Variables, objective and
    constraints are divided by their scales.

    Parameters
    ----------
    problem : Design_Problem
    optimizer : str
        'SLSQP' with package 'scipy', or 'IPOPT' with package 'pyopt'.
    iterations : int
        Most optimizer iterations.
    tolerance : float
        Optimizer tolerance on the scaled problem.
    package : str
        'scipy' or 'pyopt' (pyoptsparse).

    Returns
    -------
    solution : Data
        solution.design      {variable path: value} at the optimum
        solution.outputs     {output name: value} at the optimum
        solution.history     one Data(design, outputs, time, traced, compiled, compile_time) per design evaluated, in
                             order: its time [s], and the programs JAX traced and compiled for it (count_compilations)
        solution.optimizer   the optimizer's result (see minimize)
    """
    # Step 1: the variables as the optimizer sees them, each divided by its scale
    paths  = []
    scales = []
    x0     = []
    bounds = []
    for path, initial, lower, upper, scale in problem.variables:
        paths.append(path)
        scales.append(scale)
        x0.append(initial / scale)
        bounds.append((lower / scale, upper / scale))
    scales = np.array(scales, dtype=float)
    x0     = np.array(x0, dtype=float)

    # Step 2: one evaluation per design. The optimizer asks for the objective, each constraint and their gradients
    # in separate calls at the same design, so the last evaluation is kept and given back until the design changes
    history = []
    last    = Data(x=None, result=None)

    def evaluate(x):
        if last.x is None or not np.array_equal(x, last.x):
            design = {}
            for path, value in zip(paths, x * scales):
                design[path] = float(value)
            # the time of the design and what JAX traced and compiled for it: none after the first design, unless
            # the structure of the problem changed
            start       = time.perf_counter()
            before      = Data(traced=0, compiled=0, seconds=0.) if problem.compilations is None else copy.copy(problem.compilations)
            last.result = evaluate_design(problem, design)
            last.x      = np.array(x)
            after       = before if problem.compilations is None else problem.compilations
            history.append(Data(design=design, outputs=last.result.outputs, time=time.perf_counter() - start,
                                traced=after.traced - before.traced, compiled=after.compiled - before.compiled,
                                compile_time=after.seconds - before.seconds))
            print(f"  design {len(history)}: {history[-1].time:.1f} s, {history[-1].traced} programs traced, "
                  f"{history[-1].compiled} compiled in {history[-1].compile_time:.1f} s")
            print("     " + ", ".join(f"{path} = {value:.6g}" for path, value in design.items()))
            print("     " + ", ".join(f"{name} = {value:.6g}" for name, value in last.result.outputs.items()))
        return last.result

    # Step 3: the objective and its gradient, divided by the objective's scale. The gradient is with respect to
    # the scaled variables, so each entry is multiplied by its variable's scale
    objective_name, objective_scale = problem.objective

    def objective(x):
        return evaluate(x).outputs[objective_name] / objective_scale

    def objective_gradient(x):
        return evaluate(x).derivatives[objective_name] * scales / objective_scale

    # Step 4: the constraints. The starting design is evaluated to learn the names of the outputs, since a
    # constraint on an output that is an array becomes one constraint on each of its entries
    output_names = list(evaluate(x0).outputs.keys())
    constraints  = []
    for output_name, sense, edge, scale in problem.constraints:
        for name in constrained_entries(output_name, sense, output_names):
            constraints.append(optimizer_constraint(evaluate, name, sense, edge, scale, scales))

    # Step 5: minimize, then evaluate the design the optimizer returns
    result = minimize(objective, x0, bounds, constraints, objective_gradient=objective_gradient, package=package,
                      method=optimizer, iterations=iterations, tolerance=tolerance)
    final  = evaluate(result.x)

    optimum = {}
    for path, value in zip(paths, result.x * scales):
        optimum[path] = float(value)
    return Data(design=optimum, outputs=final.outputs, history=history, optimizer=result)


def constrained_entries(output_name, sense, output_names):
    """
    The names of the outputs a constraint applies to: the output itself, or each entry name[0], name[1], ... of an
    output that is an array. Raises a ValueError for a sense other than '>', '<' or '=' and for a name that is not
    an output.
    """
    if sense not in ('>', '<', '='):
        raise ValueError(f"Unsupported constraint sense '{sense}' for {output_name}. Supported values are '>', '<', '='.")

    entries = []
    for name in output_names:
        if name == output_name or name.startswith(output_name + '['):
            entries.append(name)
    if len(entries) == 0:
        raise ValueError(f"Constraint on '{output_name}', which is not an output of the problem")
    return entries


def optimizer_constraint(evaluate, name, sense, edge, scale, scales):
    """
    One constraint in the form the optimizer takes: a value that is positive when the constraint is met (zero for
    an equality) and its gradient with respect to the scaled variables.

    Parameters
    ----------
    evaluate : function
        evaluate(x) gives the outputs and derivatives of the design at the scaled variables x.
    name : str
        Output the constraint is on.
    sense : str
        '>' (output above the edge), '<' (output below the edge) or '=' (output at the edge).
    edge, scale : float
        The edge of the constraint and the scale its distance from the edge is divided by.
    scales : ndarray
        Scales of the variables.

    Returns
    -------
    constraint : dict
        'type' ('ineq' or 'eq'), 'fun' and 'jac', as scipy.optimize.minimize takes them.
    """
    # 'output < edge' is written as 'edge - output > 0'
    sign = 1.
    if sense == '<':
        sign = -1.

    def value(x):
        return sign * (evaluate(x).outputs[name] - edge) / scale

    def gradient(x):
        return sign * evaluate(x).derivatives[name] * scales / scale

    kind = 'ineq'
    if sense == '=':
        kind = 'eq'
    return {'type': kind, 'fun': value, 'jac': gradient}
