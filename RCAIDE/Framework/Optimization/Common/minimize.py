# RCAIDE/Framework/Optimization/Common/minimize.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Data

import numpy as np
import scipy.optimize

# ----------------------------------------------------------------------------------------------------------------------
#  minimize
# ----------------------------------------------------------------------------------------------------------------------
def minimize(objective, x0, bounds, constraints=(), objective_gradient=None, package='scipy', method='SLSQP',
             iterations=200, tolerance=1e-6, step=1.4901161193847656e-08):
    """
    Minimizes a function of x subject to bounds and constraints, with SciPy or pyoptsparse.

    Parameters
    ----------
    objective : function
        objective(x) gives a float.
    x0 : array
        Starting point.
    bounds : list
        (lower, upper) per entry of x.
    constraints : list
        One dict per constraint group, as SciPy writes them: {'type': 'eq' or 'ineq', 'fun': fun(x) -> array,
        'jac': jac(x) -> array, optional}. An inequality is satisfied when fun(x) >= 0.
    objective_gradient : function, optional
        objective_gradient(x) gives the gradient. Without it, and for a constraint without 'jac', the gradients are
        forward differences of the given step.
    package : str
        'scipy' (scipy.optimize.minimize; RCAIDE uses and tests 'SLSQP') or 'pyopt' (pyoptsparse, method 'IPOPT').
    method : str
    iterations : int
        Most iterations.
    tolerance : float
        Convergence tolerance of the optimizer.
    step : float
        Step of the forward differences.

    Returns
    -------
    result : Data
        result.x          the solution
        result.success    True when the optimizer reports convergence
        result.message    the optimizer's message
        result.optimizer  the optimizer's own result

    Notes
    -----
    pyoptsparse is used with IPOPT only: SNOPT needs a commercial license, and CONMIN and pyoptsparse's SLSQP were
    observed reporting false convergence or not converging on RCAIDE's equality-constrained mission segments.
    """
    x0 = np.array(x0, dtype=float)
    if package == 'scipy':
        options = {'maxiter': iterations}
        if method == 'SLSQP':
            options['eps'] = step
        result  = scipy.optimize.minimize(objective, x0, jac=objective_gradient, method=method, bounds=bounds,
                                          constraints=list(constraints), tol=tolerance, options=options)
        return Data(x=result.x, success=bool(result.success), message=str(result.message), optimizer=result)

    if package == 'pyopt':
        return minimize_with_pyoptsparse(objective, x0, bounds, constraints, objective_gradient, method, iterations,
                                         tolerance, step)

    raise ValueError(f"Unsupported optimization package '{package}'. Supported values are 'scipy', 'pyopt'.")


def minimize_with_pyoptsparse(objective, x0, bounds, constraints, objective_gradient, method, iterations, tolerance, step):
    """The pyoptsparse branch of minimize, with the same inputs and result."""
    try:
        import pyoptsparse
    except ImportError:
        raise ImportError('pyoptsparse not found. Install it with: pip install git+https://github.com/mdolab/pyoptsparse.git '
                          '(requires a working Fortran compiler; IPOPT support additionally needs the native IPOPT '
                          'library and `pip install cyipopt`).')
    if method != 'IPOPT':
        raise ValueError(f"Unsupported pyopt method '{method}'. Supported values are 'IPOPT'.")

    def functions(xdict):
        x     = np.array(xdict['x'], dtype=float)
        funcs = {'objective': objective(x)}
        for index, constraint in enumerate(constraints):
            funcs[f'constraint_{index}'] = np.atleast_1d(constraint['fun'](x))
        failed = not all(np.all(np.isfinite(value)) for value in funcs.values())
        return funcs, failed

    problem = pyoptsparse.Optimization('RCAIDE', functions)
    problem.addVarGroup('x', len(x0), 'c', value=x0, lower=[lower for lower, upper in bounds], upper=[upper for lower, upper in bounds])
    problem.addObj('objective')
    for index, constraint in enumerate(constraints):
        size  = np.atleast_1d(constraint['fun'](x0)).size
        upper = 0. if constraint['type'] == 'eq' else None
        problem.addConGroup(f'constraint_{index}', size, lower=0., upper=upper)

    # exact gradients when every one is given, otherwise forward differences
    exact = objective_gradient is not None and all('jac' in constraint for constraint in constraints)
    if exact:
        def sensitivities(xdict, funcs):
            x     = np.array(xdict['x'], dtype=float)
            sens  = {'objective': {'x': np.atleast_1d(objective_gradient(x))}}
            for index, constraint in enumerate(constraints):
                sens[f'constraint_{index}'] = {'x': np.atleast_2d(constraint['jac'](x))}
            return sens, False
    else:
        sensitivities = 'FD'

    optimizer = pyoptsparse.IPOPT(options={'max_iter': iterations, 'tol': tolerance, 'print_level': 0})
    solution  = optimizer(problem, sens=sensitivities, sensStep=step)
    inform    = solution.optInform
    success   = inform is not None and inform['value'] == 0
    message   = inform['text'] if inform is not None else 'pyoptsparse returned no status'
    return Data(x=np.array(solution.xStar['x'], dtype=float), success=success, message=message, optimizer=solution)
