# RCAIDE/Framework/Optimization/Common/sweep_relative_steps.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from .Design_Problem import evaluate_design

# ----------------------------------------------------------------------------------------------------------------------
#  sweep_relative_steps
# ----------------------------------------------------------------------------------------------------------------------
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
            problem.relative_steps = {}
            for path, initial, lower, upper, scale in problem.variables:
                problem.relative_steps[path] = relative_step
            sweep[relative_step]   = evaluate_design(problem, design).derivatives
    finally:
        problem.relative_steps = stored
    return sweep
