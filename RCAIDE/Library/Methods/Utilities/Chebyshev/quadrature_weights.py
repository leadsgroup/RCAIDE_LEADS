# RCAIDE/Library/Methods/Utilities/Chebyshev/quadrature_weights.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  quadrature_weights
# ----------------------------------------------------------------------------------------------------------------------
def quadrature_weights(x):
    """
    Weights of the control points in the integral of a function over the whole segment: sum(w * f) is the integral
    of f over [0, 1], with every control point counted. The integration operator of chebyshev_data gives the first
    point no weight, so a quantity to minimize is integrated with these weights instead.

    Assumptions:
        Cosine-spaced points take the Clenshaw-Curtis weights, exact for the polynomial through the points.
        Any other points take the trapezoid weights.

    Source:
        Trefethen, L. N., "Spectral Methods in MATLAB", SIAM, 2000, Chapter 12 (clencurt).

    Args:
        x (numpy.ndarray): control points in [0, 1], increasing [-]

    Returns:
        w (numpy.ndarray): weight of each control point, in the shape of x [-]
    """
    points = np.ravel(np.asarray(x, dtype=float))
    N      = len(points)
    if N == 1:
        return np.ones(np.shape(x))

    n      = N - 1
    theta  = np.pi * np.arange(N) / n
    cosine = 0.5 * (1. - np.cos(theta))
    if np.allclose(points, cosine, rtol=0., atol=1e-12):
        # Clenshaw-Curtis on [-1, 1], halved for [0, 1]
        w        = np.zeros(N)
        interior = np.ones(N - 2)
        if n % 2 == 0:
            w[0] = w[-1] = 1. / (n**2 - 1.)
            for k in range(1, n // 2):
                interior = interior - 2. * np.cos(2. * k * theta[1:-1]) / (4. * k**2 - 1.)
            interior = interior - np.cos(n * theta[1:-1]) / (n**2 - 1.)
        else:
            w[0] = w[-1] = 1. / n**2
            for k in range(1, (n - 1) // 2 + 1):
                interior = interior - 2. * np.cos(2. * k * theta[1:-1]) / (4. * k**2 - 1.)
        w[1:-1] = 2. * interior / n
        w       = 0.5 * w
    else:
        # trapezoid: half of the interval on each side of a point
        w       = np.zeros(N)
        spacing = np.diff(points)
        w[:-1] += 0.5 * spacing
        w[1:]  += 0.5 * spacing
    return np.reshape(w, np.shape(x))
