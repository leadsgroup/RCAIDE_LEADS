# RCAIDE/Framework/Optimization/Common/Design_Problem.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import time
import numpy as np

from RCAIDE.Framework.Core   import Data
from .minimize               import minimize
from .check_design_problem   import check_design_problem
from .design_values          import set_design, read_outputs, value_at
from .compiled_programs      import set_compile_cache, count_compilations, set_mission_jacobian

# ----------------------------------------------------------------------------------------------------------------------
#  Design_Problem
# ----------------------------------------------------------------------------------------------------------------------
class Design_Problem(Data):
    """
    A design optimization problem on one vehicle: what may change (the variables), what is computed (the outputs),
    what is minimized (the objective) and what must hold (the constraints).

    This file reads from top to bottom:
       Design_Problem                       the problem, filled in by the user as in the example below
       evaluate_design(problem, design)     the outputs of one design and their derivatives
       solve_design_problem(problem)        the design that minimizes the objective

    Example
    -------
    The fuel burned by one mission, minimized over the wing span with fuel left in the tanks at the end:

        def outputs(vehicle, missions, performance):
            mass = missions.design.segments.cruise.conditions.weights.vehicle.mass
            return {'fuel_burn': mass[0, 0] - mass[-1, 0], 'span': vehicle.wings.main_wing.spans.projected}

        problem                   = Design_Problem()
        problem.vehicle           = vehicle
        problem.missions          = Data(design=mission)
        problem.variables         = [['vehicle.wings.main_wing.spans.projected', 28., 24., 36., 28.]]
        problem.outputs           = outputs
        problem.objective         = ['fuel_burn', 1000.]
        problem.constraints       = [['span', '<', 36., 36.]]
        problem.derivative_method = 'reverse'
        solution                  = solve_design_problem(problem)

    Attributes set by the user
    --------------------------
    vehicle : Vehicle or Component
        The vehicle as the vehicle script built it, or the component being designed.
    missions : Data
        {tag: mission}, built on that vehicle and not solved; empty for a problem without missions (a component such
        as a rotor).
    performance : Performance
        The performance evaluations of the vehicle (Framework.Performance), appended by tag and run in order after
        the missions, such as the takeoff field length or the wing structure at limit loads; empty for a problem
        without them.
    variables : list
        [path, initial, lower bound, upper bound, scale] per variable. A path starts at 'vehicle' or 'missions', such
        as 'vehicle.wings.main_wing.spans.projected' or 'missions.design.segments.cruise.distance'.
    update_vehicle : function, optional
        update_vehicle(vehicle), run after the variables are written: couplings only, such as a tail sized with the
        wing. It may only change values that a class declares.
    update_missions : function, optional
        update_missions(missions), run after update_vehicle: couplings only, such as a climb that ends at the cruise
        altitude. It may only change declared floats of the segments.
    outputs : function
        outputs(vehicle, missions, performance) gives {name: value} read from the vehicle, the solved missions and the
        results of the evaluations (performance.limit_loads.results). It is written with array operations (no
        float()) so that a reverse derivative can trace it. A value may be a one-dimensional array, such as the
        utilization of a wing at every load case: its entries are then the outputs name[0], name[1], ...
    objective : list
        [output name, scale], minimized.
    constraints : list
        [output name, sense, edge, scale] per constraint, sense '>', '<' or '='. A constraint on an output that is
        an array applies to each of its entries.
    derivative_method : str
        How the derivatives of the outputs with respect to the variables are taken.
        'finite_difference'    solves the missions again at two moved designs per variable. No JAX. The baseline.
        'mission_derivative'   sets up two moved designs per variable without solving them, and solves the linear
                               system of every segment for the change of its converged state. One pass per variable.
        'reverse'              runs the setup once on JAX values, then takes one backward sweep of the missions and
                               one reverse pass of the surrogate training (see reverse_derivatives). One pass per
                               output, for every variable at once. The setup, the performance methods and outputs
                               must run on JAX values; a method that does not is named in a ValueError, and
                               'mission_derivative' serves until it is converted.
    relative_step : float
        Step of the finite differences, relative to each variable's scale.
    relative_steps : dict
        {variable path: relative step} for variables that need their own step (see sweep_relative_steps).
    compile_cache_folder : str, optional
        Folder where JAX keeps the compiled programs of the problem, so a later session reads them instead of
        compiling. None compiles in every session. Share the folder only with users you trust: JAX runs what it
        reads from it.
    check_structure_every_design : bool
        For 'mission_derivative'. The derivatives are exact only while a moved design has the structure of the design
        (the same components, array sizes, flags and methods). On the first design every moved segment is walked to
        check it. On later designs the inputs of the moved segments are read by their paths and the segments are not
        walked; True walks them on every design, to confirm a result.

    Attributes the problem keeps for itself
    ---------------------------------------
    compilations : Data
        The programs JAX has traced and compiled since the first evaluation of the problem, and the seconds it spent
        compiling them (traced, compiled, seconds), kept by count_compilations. A design after the first that compiles
        has changed the structure of the problem. None with 'finite_difference'.
    moved_models : Data
        Two copies of the vehicle, missions and performance evaluations, made by check_design_problem: for the setup
        at the moved designs and, with 'reverse', for the setup of the segments and the pass on JAX values.
    compiled_lattice_cases : dict
        {mission tag: Compiled_Lattice_Cases} of the surrogate training, made by the first reverse derivative.
    compiled_setup : Data
        The compiled pass of the setup on JAX values, with the structure it was made for (setup_derivatives), made
        by the first reverse derivative.

    Notes
    -----
    A variable must be a float that a component or a mission segment class declares, that the setup does not
    compute, and that changes the missions or the outputs. check_design_problem refuses any other path.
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
        self.derivative_method = 'mission_derivative'
        self.relative_step     = 1e-4
        self.relative_steps    = {}
        self.compile_cache_folder = None
        self.check_structure_every_design = False
        self.compilations      = None
        self.moved_models      = None
        self.compiled_lattice_cases = None
        self.compiled_setup    = None

# ----------------------------------------------------------------------------------------------------------------------
#  evaluate_design
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_design(problem, design, derivatives=True):
    """
    The outputs of one design and, when asked, their derivatives with respect to every variable.

    Parameters
    ----------
    problem : Design_Problem
    design : dict
        {variable path: value}, one entry per variable of the problem.
    derivatives : bool
        False gives the outputs only.

    Returns
    -------
    result : Data
        result.outputs       {output name: value}
        result.derivatives   {output name: array, one entry per variable in the order of problem.variables}; None
                             when derivatives is False

    Notes
    -----
    The design is written onto the problem's own vehicle and missions, the missions are solved and the performance
    evaluations are run, once. The derivatives are then taken by problem.derivative_method without solving the
    design again (see Design_Problem), except with 'finite_difference'.

    The first evaluation of a problem also checks it (check_design_problem) and makes the two copies of the vehicle
    and missions that the derivatives are taken on.
    """
    # imported here: these modules import the mission solver, which imports the optimization package
    from .forward_derivatives import forward_derivatives
    from .reverse_derivatives import reverse_derivatives

    # ------------------------------------------------------------------------------------------------------------
    # Step 1: settings of the derivative method
    # ------------------------------------------------------------------------------------------------------------
    method = problem.derivative_method
    if method not in ('mission_derivative', 'finite_difference', 'reverse'):
        raise ValueError(f"Unsupported derivative method '{method}'. Supported values are "
                         f"'mission_derivative', 'finite_difference' and 'reverse'.")

    # compiled programs are kept in a folder between sessions, when one is given
    if problem.compile_cache_folder is not None and method != 'finite_difference':
        set_compile_cache(problem.compile_cache_folder)

    # the solver of each segment takes compiled derivatives, or finite differences with 'finite_difference'. Set
    # before the check and the setup: a segment with compiled derivatives is solved whole, not split
    set_mission_jacobian(problem)

    # ------------------------------------------------------------------------------------------------------------
    # Step 2: on the first evaluation, check the problem and make the two copies used for the derivatives
    # ------------------------------------------------------------------------------------------------------------
    first_evaluation = problem.moved_models is None
    if first_evaluation:
        check_design_problem(problem)
        if method != 'finite_difference':
            problem.compilations = count_compilations()

    # ------------------------------------------------------------------------------------------------------------
    # Step 3: write the design onto the vehicle and the missions
    # ------------------------------------------------------------------------------------------------------------
    model = Data(vehicle=problem.vehicle, missions=problem.missions, performance=problem.performance)
    set_design(problem, model, design)

    # a variable that the setup computes would be overwritten by it: refused before anything is solved
    if first_evaluation:
        for mission in problem.missions.values():
            mission.process.initialize(mission)
        for path, value in design.items():
            value_after_setup = value_at(model, path)
            if value_after_setup != value:
                raise ValueError(f"{path}: the setup computes this value ({value} written, {value_after_setup} after the setup)")

    # ------------------------------------------------------------------------------------------------------------
    # Step 4: solve the missions, then run the performance evaluations in the order they were appended
    # ------------------------------------------------------------------------------------------------------------
    for mission in problem.missions.values():
        mission.evaluate()
    problem.performance.evaluate()

    # ------------------------------------------------------------------------------------------------------------
    # Step 5: read the outputs from the vehicle, the solved missions and the results of the evaluations
    # ------------------------------------------------------------------------------------------------------------
    outputs = read_outputs(problem, model)
    result  = Data(outputs=outputs, derivatives=None)
    if not derivatives:
        return result

    # ------------------------------------------------------------------------------------------------------------
    # Step 6: the derivative of every output with respect to every variable
    # ------------------------------------------------------------------------------------------------------------
    if method == 'reverse':
        result.derivatives = reverse_derivatives(problem, design, outputs)
    else:
        check_structure    = first_evaluation or problem.check_structure_every_design
        result.derivatives = forward_derivatives(problem, design, outputs, first_evaluation, check_structure)
    return result

# ----------------------------------------------------------------------------------------------------------------------
#  solve_design_problem
# ----------------------------------------------------------------------------------------------------------------------
def solve_design_problem(problem, optimizer='SLSQP', iterations=100, tolerance=1e-6, package='scipy'):
    """
    Minimizes the objective of a design problem with an optimizer that takes gradients.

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

    Notes
    -----
    The optimizer works on scaled numbers: each variable, the objective and each constraint is divided by its scale,
    so that all are of order one. A derivative with respect to a scaled variable is the derivative with respect to
    the variable times the variable's scale.
    """
    # ------------------------------------------------------------------------------------------------------------
    # Step 1: the variables as the optimizer sees them, each divided by its scale
    # ------------------------------------------------------------------------------------------------------------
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

    # ------------------------------------------------------------------------------------------------------------
    # Step 2: one evaluation per design
    # ------------------------------------------------------------------------------------------------------------
    # The optimizer asks for the objective, each constraint and their gradients in separate calls at the same design.
    # The last evaluation is therefore kept, and given back until the optimizer moves to another design.
    history = []
    last    = Data(x=None, result=None)

    def evaluate(x):
        same_design = last.x is not None and np.array_equal(x, last.x)
        if same_design:
            return last.result

        # the scaled variables back to the values of the design
        design = {}
        for path, value in zip(paths, x * scales):
            design[path] = float(value)

        # evaluate, with the time and the programs JAX traced and compiled for this design. A design after the first
        # compiles nothing unless the structure of the problem changed
        start       = time.perf_counter()
        before      = programs_so_far(problem)
        last.result = evaluate_design(problem, design)
        last.x      = np.array(x)
        after       = programs_so_far(problem)

        record              = Data()
        record.design       = design
        record.outputs      = last.result.outputs
        record.time         = time.perf_counter() - start
        record.traced       = after.traced - before.traced
        record.compiled     = after.compiled - before.compiled
        record.compile_time = after.seconds - before.seconds
        history.append(record)
        print_design(len(history), record)
        return last.result

    # ------------------------------------------------------------------------------------------------------------
    # Step 3: the objective and its gradient, as the optimizer sees them
    # ------------------------------------------------------------------------------------------------------------
    objective_name, objective_scale = problem.objective

    def objective(x):
        return evaluate(x).outputs[objective_name] / objective_scale

    def objective_gradient(x):
        return evaluate(x).derivatives[objective_name] * scales / objective_scale

    # ------------------------------------------------------------------------------------------------------------
    # Step 4: the constraints
    # ------------------------------------------------------------------------------------------------------------
    # The starting design is evaluated to learn the names of the outputs, since a constraint on an output that is an
    # array becomes one constraint on each of its entries
    output_names = list(evaluate(x0).outputs.keys())
    constraints  = []
    for output_name, sense, edge, scale in problem.constraints:
        for name in constrained_entries(output_name, sense, output_names):
            constraints.append(optimizer_constraint(evaluate, name, sense, edge, scale, scales))

    # ------------------------------------------------------------------------------------------------------------
    # Step 5: minimize, then evaluate the design the optimizer returns
    # ------------------------------------------------------------------------------------------------------------
    result = minimize(objective, x0, bounds, constraints, objective_gradient=objective_gradient, package=package,
                      method=optimizer, iterations=iterations, tolerance=tolerance)
    final  = evaluate(result.x)

    optimum = {}
    for path, value in zip(paths, result.x * scales):
        optimum[path] = float(value)

    solution           = Data()
    solution.design    = optimum
    solution.outputs   = final.outputs
    solution.history   = history
    solution.optimizer = result
    return solution


def programs_so_far(problem):
    """A copy of problem.compilations now (traced, compiled, seconds); zeros for a problem that does not count them."""
    if problem.compilations is None:
        return Data(traced=0, compiled=0, seconds=0.)
    return copy.copy(problem.compilations)


def print_design(number, record):
    """Prints one evaluated design of an optimization: its time, what JAX compiled for it, its variables and outputs."""
    print(f"  design {number}: {record.time:.1f} s, {record.traced} programs traced, "
          f"{record.compiled} compiled in {record.compile_time:.1f} s")

    variables = []
    for path, value in record.design.items():
        variables.append(f"{path} = {value:.6g}")
    print("     " + ", ".join(variables))

    outputs = []
    for name, value in record.outputs.items():
        outputs.append(f"{name} = {value:.6g}")
    print("     " + ", ".join(outputs))
    return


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
