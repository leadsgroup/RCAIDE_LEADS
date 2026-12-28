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
    a rotor), with gradients from central finite differences of the design evaluated again.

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
        the missions, such as the takeoff field length; empty for a problem without them.
    outputs : function
        outputs(vehicle, missions, performance) gives {name: value} read from the vehicle, the solved missions and the
        results of the evaluations (performance.takeoff.results). A value may be a one-dimensional array: its
        entries are then the outputs name[0], name[1], ...
    objective : list
        [output name, scale], minimized.
    constraints : list
        [output name, sense, edge, scale] per constraint, sense '>', '<' or '='. A constraint on an output that is
        an array applies to each of its entries.
    relative_step : float
        Step of the finite differences, relative to each variable's scale.
    relative_steps : dict
        {variable path: relative step} for variables that need their own step (see sweep_relative_steps).
    moved_models : Data
        Two copies of the vehicle, missions and performance evaluations solved at the moved designs, made by check_design_problem.

    Notes
    -----
    A variable must be a float that a component or a mission segment class declares, that the setup does not
    compute, and that changes the missions or the outputs. check_design_problem refuses any other path.

    The derivatives take two mission solves per variable.
    """
    def __defaults__(self):
        # imported here: the performance package imports the mission package, which imports this one
        from RCAIDE.Framework.Performance import Performance

        self.vehicle         = None
        self.missions        = Data()
        self.performance     = Performance()
        self.variables       = []
        self.update_vehicle  = None
        self.update_missions = None
        self.outputs         = None
        self.objective       = None
        self.constraints     = []
        self.relative_step   = 1e-4
        self.relative_steps  = {}
        self.moved_models    = None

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

    The missions are solved once on the problem's vehicle. For each variable the two moved copies are set up and
    solved at the design moved up and down by one step, and the central difference of their outputs is the
    derivative.

    Parameters
    ----------
    problem : Design_Problem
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
    # Step 1: on the first evaluation, check the problem and make the two copies used for the derivatives
    first_evaluation = problem.moved_models is None
    if first_evaluation:
        check_design_problem(problem)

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
    if derivatives:
        result.derivatives = finite_difference_derivatives(problem, design, outputs, first_evaluation)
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


def finite_difference_derivatives(problem, design, outputs, first_evaluation):
    """
    Derivatives of every output with respect to every variable, one central difference per variable: the two moved
    copies set up and solved at the design moved up and down by one step.

    Returns
    -------
    derivatives : dict
        {output name: array, one entry per variable in the order of problem.variables}
    """
    derivatives = {}
    for name in outputs:
        derivatives[name] = np.zeros(len(problem.variables))

    # the two copies of the vehicle, missions and performance evaluations kept for the moved designs
    plus  = problem.moved_models.plus
    minus = problem.moved_models.minus

    for index, variable in enumerate(problem.variables):
        path, initial, lower, upper, scale = variable
        step = problem.relative_steps.get(path, problem.relative_step) * scale

        # the design with this one variable moved up by a step, solved on the plus copy
        design_plus        = dict(design)
        design_plus[path]  = design[path] + step
        outputs_plus       = evaluate_moved_design(problem, plus, design_plus)

        # the design with this one variable moved down by a step, solved on the minus copy
        design_minus       = dict(design)
        design_minus[path] = design[path] - step
        outputs_minus      = evaluate_moved_design(problem, minus, design_minus)

        # central difference of every output
        changed = False
        for name in outputs:
            derivatives[name][index] = (outputs_plus[name] - outputs_minus[name]) / (2 * step)
            if derivatives[name][index] != 0:
                changed = True

        # a variable that changes nothing is a mistake in the problem, caught on the first evaluation
        if first_evaluation and not changed:
            raise ValueError(f"{path}: a step of this value changes no output")
    return derivatives


def evaluate_moved_design(problem, moved, moved_design):
    """The outputs of a moved design: written onto a copy (vehicle, missions and performance), solved and evaluated."""
    set_design(problem, moved, moved_design)
    for mission in moved.missions.values():
        mission.evaluate()
    moved.performance.evaluate()
    return read_outputs(problem, moved)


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
            last.result = evaluate_design(problem, design)
            last.x      = np.array(x)
            history.append(Data(design=design, outputs=last.result.outputs))
            print(f"  design {len(history)}: " + ", ".join(f"{path} = {value:.6g}" for path, value in design.items()))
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
