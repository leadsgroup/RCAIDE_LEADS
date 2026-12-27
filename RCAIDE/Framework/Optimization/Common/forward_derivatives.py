# RCAIDE/Framework/Optimization/Common/forward_derivatives.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

from .design_values import set_design, read_outputs

# ----------------------------------------------------------------------------------------------------------------------
#  forward_derivatives
# ----------------------------------------------------------------------------------------------------------------------
def forward_derivatives(problem, design, outputs, first_evaluation, check_structure=True):
    """
    Derivatives of every output with respect to every variable, one variable at a time, for the methods
    'mission_derivative' and 'finite_difference'.

    Parameters
    ----------
    problem : Design_Problem
        Its missions solved and its performance evaluated at the design.
    design : dict
        {variable path: value}
    outputs : dict
        {output name: value} at the design.
    first_evaluation : bool
        True on the first evaluation of the problem: a variable whose step changes nothing is then refused.
    check_structure : bool
        True walks every moved segment to check that it has the structure of the design's segment.

    Returns
    -------
    derivatives : dict
        {output name: array, one entry per variable in the order of problem.variables}

    Notes
    -----
    For each variable the two moved copies of the problem are written at the design moved up and down by one step,
    and the derivative of each output is the central difference of the outputs read from the two copies:
        derivative = (output at design + step  -  output at design - step) / (2 step)
    What differs between the two methods is how a moved copy reaches its converged missions.
        'finite_difference'    the missions of each moved copy are solved again.
        'mission_derivative'   the moved copies are set up but not solved. The change of every segment's converged
                               state with the variable comes from one linear solve per segment (mission_derivative),
                               and each moved copy is given the solved state moved along that change.
    """
    # imported here: the mission solver itself imports the optimization package
    from RCAIDE.Library.Mission.Solver.mission_derivative import mission_derivative, moved_state
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.surrogate_table_derivatives import training_analysis

    plus   = problem.moved_models.plus
    minus  = problem.moved_models.minus
    method = problem.derivative_method

    # ------------------------------------------------------------------------------------------------------------
    # Step 1: the moved copies train their own surrogates (a reverse derivative may have left them holding the
    # design's tables)
    # ------------------------------------------------------------------------------------------------------------
    for moved in (plus, minus):
        for mission in moved.missions.values():
            owner = training_analysis(mission)
            if owner is not None:
                owner.settings.train_surrogates = True

    # ------------------------------------------------------------------------------------------------------------
    # Step 2: the compiled residual and the inputs of each segment of the design, the same for every variable
    # ------------------------------------------------------------------------------------------------------------
    compiled_segments = {}
    if method == 'mission_derivative':
        for tag, mission in problem.missions.items():
            compiled_segments[tag] = []
            for segment in mission.segments.values():
                compiled_segments[tag].append(compile_segment(segment))

    # ------------------------------------------------------------------------------------------------------------
    # Step 3: one variable at a time
    # ------------------------------------------------------------------------------------------------------------
    derivatives = {}
    for name in outputs:
        derivatives[name] = np.zeros(len(problem.variables))

    for index, variable in enumerate(problem.variables):
        path, initial, lower, upper, scale = variable
        step = problem.relative_steps.get(path, problem.relative_step) * scale

        # Step 3.1: write the design moved up on one copy and moved down on the other
        for moved, move in ((plus, +step), (minus, -step)):
            moved_design       = dict(design)
            moved_design[path] = design[path] + move
            set_design(problem, moved, moved_design)

        # Step 3.2: the converged missions of each moved copy
        changed = False
        if method == 'finite_difference':
            for moved in (plus, minus):
                for moved_mission in moved.missions.values():
                    moved_mission.evaluate()
        else:
            for tag, mission in problem.missions.items():
                # the change of every segment's converged state with this variable
                states = mission_derivative(mission, plus.missions[tag], step, minus.missions[tag], check_structure, compiled_segments[tag])

                # each moved copy is given the solved state moved along that change
                for moved, move in ((plus, +step), (minus, -step)):
                    moved_segments = moved.missions[tag].segments.values()
                    for segment, moved_segment, derivative in zip(mission.segments.values(), moved_segments, states):
                        moved_segment.state      = moved_state(segment.state, derivative.state, move)
                        moved_segment.conditions = moved_segment.state.conditions

                for derivative in states:
                    for array in derivative.state.values():
                        if np.any(np.asarray(array) != 0):
                            changed = True

        # Step 3.3: the performance evaluations at the two moved designs
        solve = method == 'finite_difference'
        for tag, evaluation in problem.performance.items():
            evaluation.evaluate_moved(plus.performance[tag], minus.performance[tag], step, solve)

        # Step 3.4: the central difference of the outputs read from the two copies
        plus_outputs  = read_outputs(problem, plus)
        minus_outputs = read_outputs(problem, minus)
        for name in plus_outputs:
            derivatives[name][index] = (plus_outputs[name] - minus_outputs[name]) / (2 * step)
            if derivatives[name][index] != 0:
                changed = True

        if first_evaluation and not changed:
            raise ValueError(f"{path}: a step of this value changes no mission state and no output")
    return derivatives
