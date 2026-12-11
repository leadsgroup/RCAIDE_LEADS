# RCAIDE/Library/Methods/Powertrain/Sources/Fuel_Tanks/Cryogenic_Tank/march_cryogenic_tank.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORTS
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Implicit march of the cryogenic tank states
# ----------------------------------------------------------------------------------------------------------------------
def march_cryogenic_tank(rates, t, y0, refuel_pts, refuel_target, net_volume, liquid_density, liquid_floor, liquid_band,
                         rtol, xp, steps_per_interval=64, first_step=0.1, growth=2.0, shrink=0.2, safety=0.9,
                         tolerance=1e-10, iterations=20, halvings=10, failure=1e-6):
    """
    Integrates the four tank states (ullage mass, liquid mass, ullage temperature, liquid temperature) across a
    segment by variable-step BDF2 with local error control, on NumPy or JAX, landing on every control point.

    Each step is solved by Newton's method to convergence (solve_step). Its local error is estimated by Milne's device
    from the difference between the step and the polynomial through the previous points (local_error_factor); a step
    whose error exceeds rtol times the state scale, or whose Newton iteration fails, is rejected and retried shorter.
    The next step is h * safety * error^(-1/(p+1)), between shrink and growth times h (Hairer, Norsett and Wanner,
    Solving Ordinary Differential Equations I, 2nd ed., Sec. II.4), with growth below 1 + sqrt(2), where variable-step
    BDF2 is zero-stable (Sec. III.5). Each step is an equal share of what is left of its interval between control
    points, so the last one ends on the control point.

    On JAX the march is one lax.scan over steps_per_interval slots per interval, which finished slots pass through, so
    it is compiled and differentiable in forward and reverse mode. The step-size choices are held constant in the
    derivative (stop_gradient), which is then that of the steps taken, with each step's derivative by the implicit
    function theorem.

    The first two steps, and the step where the fill stops or the liquid enters the availability gate and the one
    after it, are implicit Euler (order 1), since BDF2 carries the previous step's change past a switch. Inside the
    gate the steps are BDF2 again. A refuel fills at the refuel rate
    until the liquid reaches refuel_target or net_volume, then holds with no fill: the step that would pass either
    takes the part of the fill that reaches it, and later steps none.

    Parameters
    ----------
    rates : callable
        rates(time, y, fill_fraction) -> the four state rates, with the refuel rate scaled by fill_fraction.
    t : array
        Control-point times [s].
    y0 : array
        States at the first control point.
    refuel_pts : array
        Refuel rate at the control points [kg/s].
    refuel_target : float
        Liquid mass the refuel stops at [kg]; NaN outside refuel segments.
    net_volume : float
        Liquid volume the refuel stops at [m^3].
    liquid_density : callable
        liquid_density(T_l) [kg/m^3].
    liquid_floor : float
        Liquid mass at which the availability gate has stopped every liquid outflow [kg].
    liquid_band : float
        Width of the gate above liquid_floor, over which the outflows fall from full to none [kg].
    rtol : float
        Local error allowed per step, relative to each state's scale (the larger of its starting value and 1e-3 kg
        or 1 K).
    steps_per_interval : int
        Step attempts, accepted or rejected, per interval between control points, pooled over the segment.
    first_step : float
        First step as a fraction of the first interval.
    growth, shrink, safety : float
        Largest and smallest ratio of a step to the one before, and the safety factor of the step-size rule.
    tolerance : float
        Newton stops when no state changes by more than tolerance times its scale.
    iterations : int
        Most Newton iterations per step.
    halvings : int
        Most halvings of a Newton step in its backtracking line search.
    failure : float
        A step whose last Newton update is larger than failure times the scale has not converged and is retried.

    Returns
    -------
    states : array
        States at the control points, shape (4, n); NaN on JAX (and an error on NumPy) when the step attempts run out.
    refuel_eff : array
        Refuel rate at the control points with the fill stopped [kg/s].
    volume_capped : bool
        The fill stopped at net_volume, or ended within 2 percent of it.
    """
    from RCAIDE.Framework.Core import set_at
    t          = xp.asarray(t)
    n          = t.shape[0]
    # no target outside refuel segments; masked, since a target of infinity gives 0 * inf = NaN derivatives
    has_target = xp.isfinite(refuel_target)
    target     = xp.where(has_target, refuel_target, 0.0)
    if xp is np:
        def constant(value):
            return value
    else:
        import jax
        constant = jax.lax.stop_gradient
    scale = constant(xp.maximum(xp.abs(y0), xp.array([1e-3, 1e-3, 1.0, 1.0])))

    def written(A, index, value):
        # A with A[index] = value, leaving A as it was (set_at writes NumPy arrays in place)
        return set_at(A.copy() if xp is np else A, index, value)

    def attempt(carry):
        # one step from carry['time'] toward the next control point, in equal steps over what is left of the interval
        time, y, y_previous = carry['time'], carry['y'], carry['y_previous']
        remaining  = t[carry['node']] - time
        pieces     = xp.maximum(1.0, xp.ceil(constant(remaining / carry['h_next']) - 1e-9))
        h          = remaining / pieces
        m_dot_fill = xp.interp(time + h, t, refuel_pts)
        rho_l      = liquid_density(y[3])
        m_dot_other = carry['m_dot_other']

        def fill_fraction(a, b, c):
            # the part of the fill that takes the liquid mass of the step's update, a m_current - b m_previous +
            # c h (m_dot_fill + m_dot_other), to the target mass or to net_volume at the starting density, with
            # m_dot_other (boil-off, engine draw, condensation) from the end of the previous step
            planned  = xp.maximum(c * h * m_dot_fill, 1e-30)
            history  = a * y[1] - b * y_previous[1] + c * h * m_dot_other
            s_mass   = xp.where(has_target, xp.clip((target - history) / planned, 0.0, 1.0), 1.0)
            s_volume = xp.clip((net_volume * rho_l - history) / planned, 0.0, 1.0)
            return xp.where(carry['filled'], 0.0, xp.minimum(s_mass, s_volume)), s_volume < s_mass

        omega       = xp.where((carry['accepted'] < 2) | carry['restart'], 0.0, h / carry['h_previous'])
        a, b, c     = bdf2_coefficients(omega)
        fraction, _ = fill_fraction(a, b, c)
        predicted   = a * y[1] - b * y_previous[1] + c * h * (m_dot_other + fraction * m_dot_fill)
        gate_top    = liquid_floor + liquid_band
        running_dry = (predicted < gate_top) | (y[1] < gate_top)
        entering    = running_dry & (y[1] >= gate_top)
        omega       = xp.where(((fraction < 1.0) & (m_dot_fill > 0.0) & ~carry['filled']) | entering, 0.0, omega)
        a, b, c     = bdf2_coefficients(omega)
        fraction, volume_bound = fill_fraction(a, b, c)
        stopping    = (fraction < 1.0) & (m_dot_fill > 0.0) & ~carry['filled']

        def residual(z):
            return z - a * y + b * y_previous - c * h * rates(time + h, z, fraction)

        # the gate has no slope outside its band, so Newton started outside it bounces between full outflow and none:
        # a step that runs dry starts in the middle of the band and moves the liquid by at most the band's width per
        # iteration, which keeps it where the gate has a slope (the step's mass balance is monotone in the liquid mass)
        guess   = y + omega * (y - y_previous)
        outside = running_dry & ((guess[1] > gate_top) | (guess[1] < liquid_floor))
        guess   = xp.concatenate([guess[:1], xp.where(outside, liquid_floor + 0.5 * liquid_band, guess[1])[None], guess[2:]])
        limit   = xp.stack([xp.inf + 0. * h, xp.where(running_dry, liquid_band, xp.inf), xp.inf + 0. * h, xp.inf + 0. * h])
        y_next, update = solve_step(residual, guess, scale, limit, tolerance, iterations, halvings, xp)

        # local error by Milne's device, against the polynomial through the last points (two for implicit Euler,
        # three for BDF2) at the end of the step
        euler     = omega == 0.0
        h_1, h_2  = carry['h_previous'], carry['h_previous_2']
        linear    = y + (h / h_1) * (y - y_previous)
        quadratic = (y * (h + h_1) * (h + h_1 + h_2) / (h_1 * (h_1 + h_2)) - y_previous * h * (h + h_1 + h_2) / (h_1 * h_2)
                     + carry['y_previous_2'] * h * (h + h_1) / (h_2 * (h_1 + h_2)))
        factor    = local_error_factor(h, h_1, h_2, a, b, euler, xp)
        # inside the availability gate the liquid mass is measured against the gate's band, which it must not overshoot
        in_gate   = running_dry & (y_next[1] < gate_top)
        measure   = xp.concatenate([scale[:1], xp.where(in_gate, xp.minimum(scale[1], liquid_band), scale[1])[None], scale[2:]])
        error     = constant(xp.max(xp.abs(factor * (y_next - xp.where(euler, linear, quadratic))) / (rtol * measure)))
        converged = update <= failure
        accept    = converged & (error <= 1.0)
        order     = xp.where(euler, 1.0, 2.0)
        ratio     = xp.clip(safety * xp.maximum(error, 1e-10)**(-1 / (order + 1)), shrink, growth)
        h_next    = constant(h * xp.where(converged, ratio, 0.5))

        # the liquid mass rate at the end of the step from the converged BDF2 relation, less the fill
        m_dot_next = (y_next[1] - a * y[1] + b * y_previous[1]) / (c * h) - fraction * m_dot_fill
        landed     = pieces == 1.0
        node       = carry['node']
        accepted   = {'time'        : xp.where(landed, t[node], time + h),
                      'y'           : y_next, 'y_previous': y, 'y_previous_2': y_previous,
                      'h_previous'  : h, 'h_previous_2': h_1,
                      'accepted'    : carry['accepted'] + 1,
                      'node'        : node + xp.where(landed, 1, 0),
                      'filled'      : carry['filled'] | stopping,
                      'capped'      : carry['capped'] | (stopping & volume_bound),
                      'restart'     : stopping | entering,
                      'm_dot_other' : m_dot_next,
                      # the fill fraction of the first step of each interval, and of the last step at the last point
                      'fill'        : written(xp.where(carry['interval_start'], written(carry['fill'], node - 1, fraction), carry['fill']),
                                              node, xp.where(landed & (node == n - 1), fraction, carry['fill'][node])),
                      'states'      : xp.where(landed, written(carry['states'], node, y_next), carry['states']),
                      'interval_start': landed}
        rejected = dict(carry)
        out      = {key: xp.where(accept, accepted[key], rejected[key]) for key in carry if key != 'h_next'}
        out['h_next'] = h_next
        return out

    # the first steps see a previous point one first step back along the starting rates, so their error is estimated
    # against explicit Euler
    h_first = first_step * (t[1] - t[0])
    back    = y0 - h_first * rates(t[0], y0, 1.0)
    carry   = {'time': t[0] + 0. * h_first, 'y': y0, 'y_previous': back, 'y_previous_2': 2 * back - y0,
               'h_previous': h_first, 'h_previous_2': h_first, 'h_next': constant(h_first),
               'accepted': xp.asarray(0), 'node': xp.asarray(1), 'filled': xp.asarray(False), 'capped': xp.asarray(False),
               'restart': xp.asarray(False), 'm_dot_other': xp.zeros_like(y0[0]),
               'fill': xp.zeros_like(t), 'states': set_at(xp.zeros((n, 4), dtype=y0.dtype), 0, y0), 'interval_start': xp.asarray(True)}
    slots = steps_per_interval * (n - 1)
    if xp is np:
        for slot in range(slots):
            if carry['node'] >= n:
                break
            carry = attempt(carry)
        if carry['node'] < n:
            raise RuntimeError(f'BDF2 march: {slots} step attempts did not reach the end of the segment '
                               f'(t = {carry["time"]:.1f} s of {t[-1]:.1f} s)')
    else:
        def slot(carry, index):
            return jax.lax.cond(carry['node'] >= n, lambda c: c, attempt, carry), None
        carry = jax.lax.scan(slot, carry, xp.arange(slots))[0]

    done   = carry['node'] >= n
    states = xp.where(done, carry['states'], xp.nan).T
    refuel_eff    = refuel_pts * carry['fill']
    rho_end       = liquid_density(states[3, -1])
    volume_capped = carry['capped'] | (states[1, -1] / rho_end >= net_volume * (1 - 2e-2))
    return states, refuel_eff, volume_capped


def local_error_factor(h, h_1, h_2, a, b, euler, xp):
    """
    Milne's device (Lambert, Numerical Methods for Ordinary Differential Systems, 1991, Sec. 4.3): with the step's
    error C y^(p+1) and the extrapolating polynomial's P y^(p+1), the step's error is C / (P - C) times the step less
    the polynomial. Implicit Euler: C = -h^2/2, P = h (h + h_1)/2. Variable-step BDF2 (y_next - a y + b y_previous =
    c h f): C = (a h^3 - b (h + h_1)^3)/6, P = h (h + h_1)(h + h_1 + h_2)/6; with equal steps C/(P - C) = -2/11.
    """
    C = xp.where(euler, -h**2 / 2, (a * h**3 - b * (h + h_1)**3) / 6)
    P = xp.where(euler, h * (h + h_1) / 2, h * (h + h_1) * (h + h_1 + h_2) / 6)
    return C / (P - C)


def solve_step(residual, guess, scale, limit, tolerance, iterations, halvings, xp, contraction=0.25):
    """
    Root of a step residual by simplified Newton iterations from guess, until the update changes no state by more
    than tolerance times its scale or after iterations. The Jacobian is kept from one iteration to the next and
    recomputed only on the first iteration, after a shortened step, or when the update shrank by less than the factor
    contraction since the previous iteration (simplified Newton with a contraction estimate, Hairer and Wanner,
    Solving Ordinary Differential Equations II, 2nd ed., Sec. IV.8; the value of contraction is an assumption, tuned
    on the BWB cruise tank). An update that would change a state by more than its limit is shortened, all states
    alike, to that limit. Each step is then halved, at most halvings times, until the largest scaled residual falls
    (backtracking line search, Dennis and Schnabel, Numerical Methods for Unconstrained Optimization and Nonlinear
    Equations, 1983, Sec. 6.3), so the iteration crosses the tank's switches (heater, vent, availability gate) where
    the full step overshoots. The Jacobian is exact on JAX and by forward differences on NumPy. On JAX the root's
    derivative comes from the implicit function theorem (jax.lax.custom_root), not from the iterations.

    Returns the root and the size of the last update relative to the scale.
    """
    if xp is np:
        y, r     = guess, residual(guess)
        previous = np.inf
        length   = 1.0
        for iteration in range(iterations):
            if iteration == 0 or length < 1.0 or size > contraction * previous:
                jacobian = state_jacobian(residual, y, scale, r)
            previous = np.inf if iteration == 0 else size
            newton   = np.linalg.solve(jacobian, r)
            update   = newton / max(1.0, np.max(np.abs(newton) / limit))
            size     = np.max(np.abs(newton) / scale)
            if size <= tolerance:
                # a converged update is taken without its residual, which only the line search and the next iteration use
                y = y - update
                break
            norm    = np.max(np.abs(r) / scale)
            length  = 1.0
            trial   = y - update
            r_trial = residual(trial)
            for halving in range(halvings):
                if np.max(np.abs(r_trial) / scale) <= (1 - 1e-4 * length) * norm:
                    break
                length  = 0.5 * length
                trial   = y - length * update
                r_trial = residual(trial)
            y, r = trial, r_trial
        return y, size

    import jax
    import jax.numpy as jnp

    def newton(residual, guess):
        def iterate(carry):
            y, r, jacobian, iteration, size, previous, length = carry
            stale    = (iteration == 0) | (length < 1.0) | (size > contraction * previous)
            jacobian = jax.lax.cond(stale, jax.jacfwd(residual), lambda y: jacobian, y)
            previous = jnp.where(iteration == 0, jnp.inf, size)
            newton   = jnp.linalg.solve(jacobian, r)
            update   = newton / jnp.maximum(1.0, jnp.max(jnp.abs(newton) / limit))
            norm     = jnp.max(jnp.abs(r) / scale)
            def worse(search):
                length, trial, r_trial, halving = search
                return (jnp.max(jnp.abs(r_trial) / scale) > (1 - 1e-4 * length) * norm) & (halving < halvings)
            def halve(search):
                length, trial, r_trial, halving = search
                trial = y - 0.5 * length * update
                return 0.5 * length, trial, residual(trial), halving + 1
            size = jnp.max(jnp.abs(newton) / scale)
            def search(y):
                first = y - update
                length, trial, r_trial, _ = jax.lax.while_loop(worse, halve, (jnp.ones_like(norm), first, residual(first), 0))
                return trial, r_trial, length
            # a converged update is taken without its residual, which only the line search and the next iteration use
            trial, r_trial, length = jax.lax.cond(size <= tolerance, lambda y: (y - update, r, jnp.ones_like(norm)), search, y)
            return trial, r_trial, jacobian, iteration + 1, size, previous, length
        def unconverged(carry):
            return (carry[3] < iterations) & (carry[4] > tolerance)
        infinity = jnp.asarray(jnp.inf, dtype=guess.dtype)
        start    = (guess, residual(guess), jnp.zeros((guess.size, guess.size), guess.dtype), 0, infinity, infinity,
                    jnp.ones((), guess.dtype))
        y, _, _, _, size, _, _ = jax.lax.while_loop(unconverged, iterate, start)
        return y, size

    def tangent_solve(linear_map, y):
        return jnp.linalg.solve(jax.jacfwd(linear_map)(y), y)

    return jax.lax.custom_root(residual, guess, newton, tangent_solve, has_aux=True)


def bdf2_coefficients(omega):
    """
    Coefficients of variable-step BDF2, y_next - a y_current + b y_previous = c h f(t_next, y_next), with omega the
    ratio of the step to the previous one (Hairer, Norsett and Wanner, Solving Ordinary Differential Equations I,
    2nd ed., Sec. III.5). omega = 0 gives implicit Euler.
    """
    a = (1 + omega)**2 / (1 + 2 * omega)
    b = omega**2 / (1 + 2 * omega)
    c = (1 + omega) / (1 + 2 * omega)
    return a, b, c


def state_jacobian(residual, y, scale, r0):
    """Jacobian of a step residual in the states by forward differences (NumPy), with r0 = residual(y)."""
    jacobian = np.empty((y.size, y.size))
    for j in range(y.size):
        step           = np.sqrt(np.finfo(float).eps) * max(abs(y[j]), scale[j])
        shifted        = y.copy()
        shifted[j]    += step
        jacobian[:, j] = (residual(shifted) - r0) / step
    return jacobian
