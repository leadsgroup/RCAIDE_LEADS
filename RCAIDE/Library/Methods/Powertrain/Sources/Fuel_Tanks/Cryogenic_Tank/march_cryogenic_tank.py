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
def march_cryogenic_tank(rates, t, y0, refuel_pts, refuel_target, net_volume, liquid_density, liquid_floor, liquid_band, substeps, xp,
                         tolerance=1e-10, iterations=20, halvings=10, failure=1e-6):
    """
    Integrates the four tank states (ullage mass, liquid mass, ullage temperature, liquid temperature) across a
    segment with a fixed number of implicit steps, on NumPy or JAX: each interval between control points is split into
    substeps equal steps of variable-step BDF2 (implicit Euler on the first step). Each step is solved by Newton's
    method to convergence (solve_step), so NumPy and JAX reach the same states. On JAX the march is one lax.scan,
    compiled and differentiable in forward and reverse mode, with the derivative of each step by the implicit function
    theorem.

    A refuel fills at the refuel rate until the liquid reaches refuel_target or net_volume, then holds with no fill:
    the step that would pass either takes the part of the fill that reaches it, and later steps none.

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
    substeps : int
        Steps per interval between control points.
    tolerance : float
        Newton stops when no state changes by more than tolerance times its scale.
    iterations : int
        Most Newton iterations per step.
    halvings : int
        Most halvings of a Newton step in its backtracking line search.
    failure : float
        A step whose last Newton update is larger than failure times the scale has not converged: the march raises on
        NumPy and returns NaN states on JAX.

    Returns
    -------
    states : array
        States at the control points, shape (4, n).
    refuel_eff : array
        Refuel rate at the control points with the fill stopped [kg/s].
    volume_capped : bool
        The fill stopped at net_volume, or ended within 2 percent of it.
    """
    times      = march_times(t, substeps, xp)
    n_steps    = (t.shape[0] - 1) * substeps
    # no target outside refuel segments; masked, since a target of infinity gives 0 * inf = NaN derivatives
    has_target = xp.isfinite(refuel_target)
    target     = xp.where(has_target, refuel_target, 0.0)
    scale      = xp.maximum(xp.abs(y0), xp.array([1e-3, 1e-3, 1.0, 1.0]))
    if xp is not np:
        import jax
        scale = jax.lax.stop_gradient(scale)

    def step(carry, k):
        y_previous, y_current, h_previous, filled, capped, worst, restart, m_dot_other = carry
        h          = times[k + 1] - times[k]
        m_dot_fill = xp.interp(times[k + 1], t, refuel_pts)
        rho_l      = liquid_density(y_current[3])

        def fill_fraction(a, b, c):
            # the part of the fill that takes the liquid mass of the step's update, a m_current - b m_previous +
            # c h (m_dot_fill + m_dot_other), to the target mass or to net_volume at the starting density, with
            # m_dot_other (boil-off, engine draw, condensation) from the end of the previous step
            planned  = xp.maximum(c * h * m_dot_fill, 1e-30)
            history  = a * y_current[1] - b * y_previous[1] + c * h * m_dot_other
            s_mass   = xp.where(has_target, xp.clip((target - history) / planned, 0.0, 1.0), 1.0)
            s_volume = xp.clip((net_volume * rho_l - history) / planned, 0.0, 1.0)
            return xp.where(filled, 0.0, xp.minimum(s_mass, s_volume)), s_volume < s_mass

        # BDF2 carries the previous step's change, which would carry the fill past its stop and the engine draw past
        # empty: the step where the fill stops or the liquid reaches liquid_floor, and the one after it, are implicit
        # Euler steps (omega = 0), which keep the liquid above the availability gate's floor
        omega       = xp.where((k == 0) | restart, 0.0, h / h_previous)
        a, b, c     = bdf2_coefficients(omega)
        fraction, _ = fill_fraction(a, b, c)
        predicted   = a * y_current[1] - b * y_previous[1] + c * h * (m_dot_other + fraction * m_dot_fill)
        gate_top    = liquid_floor + liquid_band
        running_dry = (predicted < gate_top) | (y_current[1] < gate_top)
        omega       = xp.where(((fraction < 1.0) & (m_dot_fill > 0.0) & ~filled) | running_dry, 0.0, omega)
        a, b, c     = bdf2_coefficients(omega)
        fraction, volume_bound = fill_fraction(a, b, c)
        stopping    = (fraction < 1.0) & (m_dot_fill > 0.0) & ~filled
        filled      = filled | stopping
        capped      = capped | (stopping & volume_bound)

        def residual(y):
            return y - a * y_current + b * y_previous - c * h * rates(times[k + 1], y, fraction)

        # the gate has no slope outside its band, so Newton started outside it bounces between full outflow and none:
        # a step that runs dry starts in the middle of the band and moves the liquid by at most the band's width per
        # iteration, which keeps it where the gate has a slope (the step's mass balance is monotone in the liquid mass)
        guess          = y_current + omega * (y_current - y_previous)
        outside        = running_dry & ((guess[1] > gate_top) | (guess[1] < liquid_floor))
        guess          = xp.concatenate([guess[:1], xp.where(outside, liquid_floor + 0.5 * liquid_band, guess[1])[None], guess[2:]])
        limit          = xp.stack([xp.inf + 0. * h, xp.where(running_dry, liquid_band, xp.inf), xp.inf + 0. * h, xp.inf + 0. * h])
        y_next, update = solve_step(residual, guess, scale, limit, tolerance, iterations, halvings, xp)
        worst          = xp.maximum(worst, update)
        # the liquid mass rate at the end of the step from the converged BDF2 relation, less the fill
        m_dot_other    = (y_next[1] - a * y_current[1] + b * y_previous[1]) / (c * h) - fraction * m_dot_fill
        return (y_current, y_next, h, filled, capped, worst, stopping | running_dry, m_dot_other), (y_next, fraction)

    zero  = xp.zeros_like(y0[0])
    carry = (y0, y0, xp.ones_like(y0[0]), xp.asarray(False), xp.asarray(False), zero, xp.asarray(False), zero)
    if xp is np:
        path, fractions = np.empty((n_steps, 4)), np.empty(n_steps)
        for k in range(n_steps):
            carry, (path[k], fractions[k]) = step(carry, k)
    else:
        carry, (path, fractions) = jax.lax.scan(step, carry, xp.arange(n_steps))

    worst  = carry[5]
    if xp is np and not worst <= failure:
        raise RuntimeError(f'BDF2 march: a step did not converge (last Newton update {worst:.1e} of the state scale)')
    states = xp.concatenate([y0[None, :], path], axis=0)[::substeps].T
    states = xp.where(worst <= failure, states, xp.nan)

    # the fill fraction of the step after each control point, and of the last step at the last point
    node_fill     = xp.concatenate([fractions[::substeps], fractions[-1:]])
    refuel_eff    = refuel_pts * node_fill
    rho_end       = liquid_density(states[3, -1])
    volume_capped = carry[4] | (states[1, -1] / rho_end >= net_volume * (1 - 2e-2))
    return states, refuel_eff, volume_capped


def solve_step(residual, guess, scale, limit, tolerance, iterations, halvings, xp):
    """
    Root of a step residual by Newton's method from guess, until the Newton update changes no state by more than
    tolerance times its scale or after iterations. A Newton step that would change a state by more than its limit is
    shortened, all states alike, to that limit. Each Newton step is then halved, at most halvings times, until the
    largest scaled residual falls (backtracking line search, Dennis and Schnabel, Numerical Methods for Unconstrained
    Optimization and Nonlinear Equations, 1983, Sec. 6.3), so the iteration crosses the tank's switches (heater, vent,
    availability gate) where the full Newton step overshoots. The Jacobian is exact on JAX and by forward differences
    on NumPy. On JAX the root's derivative comes from the implicit function theorem (jax.lax.custom_root), not from
    the iterations.

    Returns the root and the size of the last Newton update relative to the scale.
    """
    if xp is np:
        y, r = guess, residual(guess)
        for iteration in range(iterations):
            newton  = np.linalg.solve(state_jacobian(residual, y, scale, r), r)
            update  = newton / max(1.0, np.max(np.abs(newton) / limit))
            size    = np.max(np.abs(newton) / scale)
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
            y, r, iteration, size = carry
            newton = jnp.linalg.solve(jax.jacfwd(residual)(y), r)
            update = newton / jnp.maximum(1.0, jnp.max(jnp.abs(newton) / limit))
            norm   = jnp.max(jnp.abs(r) / scale)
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
                return jax.lax.while_loop(worse, halve, (jnp.ones_like(norm), first, residual(first), 0))[1:3]
            # a converged update is taken without its residual, which only the line search and the next iteration use
            trial, r_trial = jax.lax.cond(size <= tolerance, lambda y: (y - update, r), search, y)
            return trial, r_trial, iteration + 1, size
        def unconverged(carry):
            return (carry[2] < iterations) & (carry[3] > tolerance)
        y, _, _, size = jax.lax.while_loop(unconverged, iterate,
                                            (guess, residual(guess), 0, jnp.asarray(jnp.inf, dtype=guess.dtype)))
        return y, size

    def tangent_solve(linear_map, y):
        return jnp.linalg.solve(jax.jacfwd(linear_map)(y), y)

    return jax.lax.custom_root(residual, guess, newton, tangent_solve, has_aux=True)


def march_times(t, substeps, xp):
    """Step times of the march: each interval between control points split into substeps equal steps."""
    fractions = xp.arange(1, substeps + 1) / substeps
    return xp.concatenate([t[:1], xp.ravel(t[:-1, None] + (t[1:] - t[:-1])[:, None] * fractions[None, :])])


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
