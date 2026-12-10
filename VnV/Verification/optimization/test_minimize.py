# VnV/Verification/optimization/test_minimize.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

from RCAIDE.Framework.Optimization.Common import minimize

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # minimize x1^2 + x2^2 with x1 = 0 and x2 >= 1 inside [-2, 2]: the solution is x = (0, 1) with objective 1, by
    # hand. Each optimizer minimize offers must find it.
    check_solution('scipy', 'SLSQP',        exact_gradients=False)
    check_solution('scipy', 'SLSQP',        exact_gradients=True)
    try:
        import pyoptsparse
    except ImportError:
        print('  pyoptsparse not installed: IPOPT not checked')
    else:
        check_solution('pyopt', 'IPOPT', exact_gradients=False)
        check_solution('pyopt', 'IPOPT', exact_gradients=True)
    print('test_minimize passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_solution(package, method, exact_gradients):
    def objective(x):
        return x[0]**2 + x[1]**2

    def objective_gradient(x):
        return np.array([2. * x[0], 2. * x[1]])

    # x1 = 0 and x2 - 1 >= 0
    constraints = [{'type': 'eq',   'fun': lambda x: np.array([x[0]])},
                   {'type': 'ineq', 'fun': lambda x: np.array([x[1] - 1.])}]
    if exact_gradients:
        constraints[0]['jac'] = lambda x: np.array([[1., 0.]])
        constraints[1]['jac'] = lambda x: np.array([[0., 1.]])

    result = minimize(objective, [1., 1.5], [(-2., 2.), (-2., 2.)], constraints,
                      objective_gradient=objective_gradient if exact_gradients else None,
                      package=package, method=method, iterations=200, tolerance=1e-10)
    error = np.max(np.abs(result.x - np.array([0., 1.])))
    print(f"  {package} {method}, exact gradients {exact_gradients}: x = {result.x}, error {error:.1e}, {result.message}")
    assert result.success, f"{package} {method} did not converge: {result.message}"
    assert error < 1e-6, f"{package} {method}: x = {result.x}, not (0, 1)"
    assert abs(objective(result.x) - 1.) < 1e-6
    return


if __name__ == '__main__':
    main()
