# test_compiled_jacobian_fallback.py
#
# Where the compiled Jacobian of a segment is not finite (a point only NumPy evaluates, such as a turbofan point routed
# to its idle fallback deck), the root finder takes the Jacobian at that iterate by forward differences with the step
# fsolve itself takes. Checked here on a function with a known Jacobian, with stored values.

import numpy as np
from RCAIDE.Library.Mission.Solver.solver import forward_difference_jacobian


def main():
    check_forward_differences()
    return


def function(x):
    return np.array([x[0]**2 + 3.*x[1], np.sin(x[0]) * x[1], np.exp(0.5 * x[1])])


def exact_jacobian(x):
    return np.array([[2.*x[0], 3.],
                     [np.cos(x[0]) * x[1], np.sin(x[0])],
                     [0., 0.5 * np.exp(0.5 * x[1])]])


def check_forward_differences():
    # at a point with a zero entry, where the step is the root of the relative step itself
    x        = np.array([1.3, 0.0])
    computed = forward_difference_jacobian(function, x, 1e-8)
    error    = np.max(np.abs(computed - exact_jacobian(x)))
    print('forward-difference Jacobian:', computed.tolist())
    # the step is sqrt(1e-8) = 1e-4 relative (1.3e-4 at x[0] = 1.3), so the truncation error of the first column is
    # about that step: d(x0**2) is off by exactly the step
    print(f'largest error against the exact Jacobian {error:.2e}')
    assert error < 2e-4, f'forward-difference Jacobian is off by {error:.2e}'

    # stored values: the forward differences themselves, so a change of step shows
    stored = [[2.6001299999984107, 2.9999999999996696], [0.0, 0.963558185417193], [0.0, 0.5000125002085909]]
    change = np.max(np.abs(computed - np.array(stored)))
    assert change < 1e-12, f'forward-difference Jacobian moved from its stored values by {change:.2e}'
    return


if __name__ == '__main__':
    main()
