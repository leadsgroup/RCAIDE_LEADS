# RCAIDE/Framework/Optimization/Common/Design_Problem.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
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
        'reverse' takes one backward sweep of the missions and one reverse pass of the surrogate training per output,
        for every variable at once (see reverse_derivatives); outputs must then be written with array operations.
    compile_cache_folder : str, optional
        Folder where JAX keeps the compiled programs of the problem, so a later session reads them instead of
        compiling. None compiles in every session. Share the folder only with users you trust: JAX runs what it
        reads from it.
    moved_models : Data
        Two copies of the vehicle, missions and performance evaluations for the setup at the moved designs, made by check_design_problem.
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
    first_evaluation = problem.moved_models is None
    if first_evaluation:
        check_design_problem(problem)

    model = Data(vehicle=problem.vehicle, missions=problem.missions, performance=problem.performance)
    set_design(problem, model, design)

    # a variable the setup computes is overwritten by it: checked before anything is solved
    if first_evaluation:
        for mission in problem.missions.values():
            mission.process.initialize(mission)
        for path, value in design.items():
            if value_at(model, path) != value:
                raise ValueError(f"{path}: the setup computes this value ({value} written, {value_at(model, path)} after the setup)")

    for mission in problem.missions.values():
        mission.evaluate()
    for evaluation in problem.performance.values():
        evaluation.evaluate()
    outputs = {name: float(value) for name, value in output_entries(problem.outputs(problem.vehicle, problem.missions, problem.performance)).items()}
    result  = Data(outputs=outputs, derivatives=None)

    if not derivatives:
        return result

    if problem.derivative_method == 'reverse':
        result.derivatives = reverse_derivatives(problem, design, outputs)
    else:
        result.derivatives = forward_derivatives(problem, design, outputs, first_evaluation)
    return result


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


def forward_derivatives(problem, design, outputs, first_evaluation):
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
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.surrogate_table_derivatives import training_analysis

    # the moved copies train their own surrogates (a reverse derivative may have left them holding the design's)
    for moved in problem.moved_models.values():
        for mission in moved.missions.values():
            owner = training_analysis(mission)
            if owner is not None:
                owner.settings.train_surrogates = True

    derivatives = {name: np.zeros(len(problem.variables)) for name in outputs}
    plus, minus = problem.moved_models.plus, problem.moved_models.minus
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
                states = mission_derivative(mission, plus.missions[tag], step, minus.missions[tag])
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

        plus_outputs  = {name: float(value) for name, value in output_entries(problem.outputs(plus.vehicle, plus.missions, plus.performance)).items()}
        minus_outputs = {name: float(value) for name, value in output_entries(problem.outputs(minus.vehicle, minus.missions, minus.performance)).items()}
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
        solution.history     one Data(design, outputs) per design evaluated, in order
        solution.optimizer   the optimizer's result (see minimize)
    """
    paths   = [path for path, initial, lower, upper, scale in problem.variables]
    scales  = np.array([scale for path, initial, lower, upper, scale in problem.variables], dtype=float)
    x0      = np.array([initial for path, initial, lower, upper, scale in problem.variables], dtype=float) / scales
    bounds  = [(lower / scale, upper / scale) for path, initial, lower, upper, scale in problem.variables]
    history = []
    last    = Data(x=None, result=None)

    # the optimizer asks for the objective, the constraints and their gradients separately at the same design
    def evaluate(x):
        if last.x is None or not np.array_equal(x, last.x):
            design      = {path: float(value) for path, value in zip(paths, x * scales)}
            last.result = evaluate_design(problem, design)
            last.x      = np.array(x)
            history.append(Data(design=design, outputs=last.result.outputs))
            print(f"  design {len(history)}: " + ", ".join(f"{path} = {value:.6g}" for path, value in design.items()))
            print("     " + ", ".join(f"{name} = {value:.6g}" for name, value in last.result.outputs.items()))
        return last.result

    objective_name, objective_scale = problem.objective
    def objective(x):
        return evaluate(x).outputs[objective_name] / objective_scale

    def objective_gradient(x):
        return evaluate(x).derivatives[objective_name] * scales / objective_scale

    # SciPy inequality constraints are satisfied when positive. A constraint on an output that is an array is one
    # constraint on each of its entries, named at the starting design
    entry_names = list(evaluate(x0).outputs.keys())
    constraints = []
    for output_name, sense, edge, scale in problem.constraints:
        if sense not in ('>', '<', '='):
            raise ValueError(f"Unsupported constraint sense '{sense}' for {output_name}. Supported values are '>', '<', '='.")
        sign    = -1. if sense == '<' else 1.
        entries = [name for name in entry_names if name == output_name or name.startswith(output_name + '[')]
        if len(entries) == 0:
            raise ValueError(f"Constraint on '{output_name}', which is not an output of the problem")
        for name in entries:
            def value(x, name=name, edge=edge, scale=scale, sign=sign):
                return sign * (evaluate(x).outputs[name] - edge) / scale
            def gradient(x, name=name, scale=scale, sign=sign):
                return sign * evaluate(x).derivatives[name] * scales / scale
            constraints.append({'type': 'eq' if sense == '=' else 'ineq', 'fun': value, 'jac': gradient})

    result = minimize(objective, x0, bounds, constraints, objective_gradient=objective_gradient, package=package,
                      method=optimizer, iterations=iterations, tolerance=tolerance)
    final  = evaluate(result.x)
    return Data(design={path: float(value) for path, value in zip(paths, result.x * scales)}, outputs=final.outputs,
                history=history, optimizer=result)
