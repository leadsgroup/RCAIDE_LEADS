# RCAIDE/Library/Methods/Powertrain/Converters/Rotor/Performance/Lifting_Line_Theory/anderson_mixing.py
#
# Created: Nov 2026, H. Hussien -- factored out of evaluate_bound_vortex_circulation.py so
#          free_wake.py can use the same mixing scheme on its own fixed-point iteration
#          (wake-node position relaxation) without a circular import (evaluate_bound_vortex_
#          circulation.py imports free_wake.py at module level).

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  _anderson_mix
# ----------------------------------------------------------------------------------------------------------------------
def _anderson_mix(x, g, history, depth, damping):
    """One Anderson-mixing step on a flat state vector x with fixed-point residual g = F(x) - x.
    Replaces plain damped relaxation (x_new = x + omega*g) on the same residual -- same cost per
    iteration (no extra F evaluations), far fewer iterations needed (toy comparison, 2026-11-21:
    depth=5 Anderson needed 40-73 iterations on a representative stiff case vs. 2469-3000+ for
    damped relaxation at omega=0.1).

    `history` is a mutable {'x': [...], 'g': [...], 'last_res': float} dict the caller owns and
    must reset (to {'x': [], 'g': []}) whenever the underlying fixed-point map changes -- e.g. a
    new outer CT iteration's wake geometry -- since mixing across a materially different
    problem's history would be meaningless, same principle as Gamma_b's own
    no-warm-start-across-calls rule.

    Confirmed directly in production (2026-11-21): a bounded-step-size safeguard is NOT the
    right fix here -- legitimate Anderson extrapolation routinely (and correctly) takes jumps
    many times larger than the raw residual, so bounding step size against the residual rejects
    good steps along with bad ones (verified: it inflated iteration counts ~5-10x on both toy
    problems below). The REAL failure mode is that this residual isn't globally smooth the way
    a toy nonlinearity is -- a large Gamma_b extrapolation can push a radial station into a
    different, badly-approximated airfoil-polar regime, so a step that looked fine from the
    secant model's perspective can land somewhere genuinely worse (observed: residual jumped
    from 0.93 to 7.62 after one such step, then took ~10 iterations to recover). The fix that
    actually matches this failure: detect it after the fact (the next iteration's residual,
    computed by the caller anyway -- no extra evaluation needed) and discard the history that
    produced the bad step, rather than trying to predict/bound it in advance.
    """
    res = np.max(np.abs(g))
    if history.get('last_res') is not None and res > 2.0 * history['last_res']:
        history['x'] = []
        history['g'] = []

    history['g'].append(g)
    history['x'].append(x)
    if len(history['g']) > depth + 1:
        history['g'].pop(0)
        history['x'].pop(0)

    m = len(history['g']) - 1
    if m == 0:
        x_new = x + damping * g
    else:
        dG       = np.array([history['g'][k] - history['g'][-1] for k in range(m)]).T
        coef, *_ = np.linalg.lstsq(dG, -history['g'][-1], rcond=1e-6)
        alpha    = np.append(coef, 1.0 - np.sum(coef))
        x_bar    = sum(alpha[k] * history['x'][k] for k in range(m + 1))
        g_bar    = sum(alpha[k] * history['g'][k] for k in range(m + 1))
        x_new    = x_bar + damping * g_bar

    history['last_res'] = res
    return x_new
