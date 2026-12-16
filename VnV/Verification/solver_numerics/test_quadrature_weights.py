# VnV/Verification/solver_numerics/test_quadrature_weights.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
from RCAIDE.Library.Methods.Utilities.Chebyshev import chebyshev_data, linear_data, quadrature_weights

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # quadrature_weights gives the weight of every control point in the integral over a segment. On the cosine-spaced
    # points they are the Clenshaw-Curtis weights, checked here against their definition (the integral of the
    # polynomial through the points, built with numpy's Chebyshev series, not with the closed form in the function),
    # against integrals known in closed form, and against the end weight Trefethen gives. On other points they are
    # the trapezoid weights, checked against numpy's trapezoid rule.
    for N in (4, 5, 8, 16, 17, 32):
        check_against_interpolant(N, tolerance=1e-13)
        check_polynomials(N, tolerance=1e-13)
        check_end_weight(N, tolerance=1e-15)
    check_first_point_counts(16)
    check_trapezoid(16, tolerance=1e-14)
    check_single_point()
    print('test_quadrature_weights passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_against_interpolant(N, tolerance):
    # weight k is the integral over [0, 1] of the polynomial that is 1 at point k and 0 at the others
    from numpy.polynomial import chebyshev
    x = chebyshev_data(N)[0]
    w = quadrature_weights(x)
    expected = np.zeros(N)
    for k in range(N):
        values       = np.zeros(N); values[k] = 1.
        coefficients = np.linalg.solve(chebyshev.chebvander(2. * x - 1., N - 1), values)
        integral     = chebyshev.chebint(coefficients)
        expected[k]  = 0.5 * (chebyshev.chebval(1., integral) - chebyshev.chebval(-1., integral))
    error = np.max(np.abs(w - expected))
    print(f"  {N} points: against the integral of the polynomial through the points {error:.1e}")
    assert error <= tolerance, f"{N} points: the weights differ from the interpolant's integral by {error}"
    return


def check_polynomials(N, tolerance):
    # x^k integrates to 1 / (k + 1) for every degree the polynomial through N points holds
    x = chebyshev_data(N)[0]
    w = quadrature_weights(x)
    error = max(abs(np.sum(w * x**k) - 1. / (k + 1.)) for k in range(N))
    print(f"  {N} points: x^0 to x^{N - 1} integrated to {error:.1e}")
    assert error <= tolerance, f"{N} points: a polynomial is integrated with error {error}"
    assert np.all(w > 0.), f"{N} points: a weight is not positive"
    return


def check_end_weight(N, tolerance):
    # Trefethen (2000), clencurt: the end weights on [-1, 1] are 1 / (n^2 - 1) for even n and 1 / n^2 for odd n,
    # with n = N - 1 intervals; halved on [0, 1]
    n        = N - 1
    expected = 0.5 / (n**2 - 1.) if n % 2 == 0 else 0.5 / n**2
    w        = quadrature_weights(chebyshev_data(N)[0])
    assert abs(w[0] - expected) <= tolerance and abs(w[-1] - expected) <= tolerance, f"{N} points: end weights {w[0]}, {w[-1]} against {expected}"
    return


def check_first_point_counts(N):
    # the reason for the weights: the integration operator gives the first point none
    x, D, I = chebyshev_data(N)
    w       = quadrature_weights(x)
    assert np.all(I[:, 0] == 0.), "the integration operator now counts the first point"
    assert w[0] > 0., "the first point has no weight"
    # both integrate a smooth function over the segment to the same value
    f       = np.exp(-x) * np.cos(3. * x)
    exact   = (np.exp(-1.) * (3. * np.sin(3.) - np.cos(3.)) + 1.) / 10.
    print(f"  {N} points, exp(-x) cos(3x): weights {abs(np.sum(w * f) - exact):.1e}, integration operator {abs(np.dot(I, f)[-1] - exact):.1e}")
    assert abs(np.sum(w * f) - exact) <= 1e-12
    return


def check_trapezoid(N, tolerance):
    x     = linear_data(N)[0]
    w     = quadrature_weights(x)
    f     = np.exp(-x) * np.cos(3. * x)
    error = abs(np.sum(w * f) - np.trapezoid(f, x))
    print(f"  {N} evenly spaced points: against numpy's trapezoid rule {error:.1e}")
    assert error <= tolerance and abs(np.sum(w) - 1.) <= tolerance
    # column arrays keep their shape
    assert quadrature_weights(x[:, None]).shape == (N, 1)
    return


def check_single_point():
    assert quadrature_weights(np.array([[0.]])).shape == (1, 1)
    return


if __name__ == '__main__':
    main()
