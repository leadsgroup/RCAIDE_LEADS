# VnV/Verification/powertrain/test_cryogenic_tank_rates_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

from RCAIDE.Framework.Core import array_namespace
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.compute_cryogenic_tank_performance import tank_state_rates
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.compute_cryogenic_tank_heat_leak import (
    CYLINDER, CUBOID, heat_balance_residual_cylinder, heat_balance_residual_cuboid, heat_balance_cylinder, heat_balance_cuboid)

from test_cryogenic_tank_rates_kernel import build_tank_case, regime_state, REGIMES, MAX_HEATER_POWER

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The cryogenic tank right-hand side (tank_state_rates: rates of the ullage and liquid mass and temperature, and
    # the diagnostics) runs on NumPy and on JAX. On JAX the heat leak is solved by bracketed Newton and the liquid
    # height by bisection, with derivatives by the implicit function theorem, in place of Brent's method per node.
    # Checked here on a liquid hydrogen tank at 35,000 ft, at every control point of the segment, for each regime of
    # the model (nominal, heater, vent, availability gate, thermal floor, temperatures out of the tables) and each
    # geometry: the array heat balances against the numba ones, the JAX heat leak against Brent over the range of
    # ambient and cryogen temperatures and insulation, NumPy against JAX and compiled JAX, the derivatives against
    # central differences, and stored values.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    check_heat_balances()
    check_heat_leak_range()
    for geometry, symmetric in (('cylindrical', False), ('cylindrical', True), ('conformal', False)):
        for regime in REGIMES:
            check_numpy_against_jax(geometry, symmetric, regime)
    check_stored_values()
    for regime in ('nominal', 'heater', 'vent'):
        check_derivatives_against_finite_differences(regime)
    print('test_cryogenic_tank_rates_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_heat_balances():
    # the array heat balances equal the numba kernels' at a range of surface temperatures
    cylinder = (0.05, 230.0, 20.0, 25.0, 0.02, 0.024, 1.5e-5, 2.1e-5, 0.71, 0.04, 1.2, 1.19, 5.0)
    cuboid   = (0.05, 230.0, 20.0, 25.0, 0.02, 0.024, 1.5e-5, 2.1e-5, 0.71, 0.04, 6.1, 1.7, 1.5, 0.004)
    worst    = 0.
    for Te in np.linspace(25.0, 229.0, 9):
        for numba_balance, array_balance, p in ((heat_balance_residual_cylinder, heat_balance_cylinder, cylinder),
                                                (heat_balance_residual_cuboid, heat_balance_cuboid, cuboid)):
            expected = getattr(numba_balance, 'py_func', numba_balance)(Te, np.array(p))
            computed = array_balance(Te, *p, np)
            for a, b in zip(computed, expected):
                worst = max(worst, abs(a - b) / max(abs(b), 1e-12))
    print(f'  array heat balances against the numba kernels: {worst:.1e}')
    assert worst < 1e-12, f'array heat balances differ from the numba kernels by {worst:.1e}'
    return


def check_heat_leak_range():
    # the JAX heat leak (bracketed Newton) against Brent's method (solve_heat_leak) for ambient air from a cold
    # stratosphere to a hot ramp, cryogens from liquid hydrogen to liquid natural gas, and insulation from thin to thick
    # and from good to poor, for both geometries
    import jax
    import jax.numpy as jnp
    from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.compute_cryogenic_tank_heat_leak import solve_heat_leak, heat_leak_jax
    T_env, T_cold, t_ins, k_ins = (np.ravel(v) for v in np.meshgrid([200.0, 216.65, 260.0, 288.15, 330.0], [18.0, 20.3, 25.0, 111.7, 140.0],
                                                                     [0.01, 0.05, 0.2], [0.005, 0.03, 0.5], indexing='ij'))
    air   = (0.024, 1.5e-5, 2.1e-5, 0.71)            # k_air, nu, alpha_th, Pr
    worst = 0.
    for geometry, dimensions in ((CYLINDER, (1.2, 1.19, 5.0)), (CUBOID, (6.1, 1.7, 1.5, 0.004))):
        solve    = jax.jit(lambda *a: heat_leak_jax(geometry, *a[:2], a[2], 0.02, a[3], *air, 0.04, dimensions))
        Te, Q    = (np.asarray(v) for v in solve(*(jnp.asarray(v) for v in (T_env, T_cold, t_ins, k_ins))))
        for i in range(T_env.size):
            Te_b, Q_b = solve_heat_leak(geometry, (t_ins[i], T_env[i], T_cold[i], 0.02, k_ins[i], *air, 0.04, *dimensions))
            worst     = max(worst, abs(Te[i] - Te_b) / (T_env[i] - T_cold[i]), abs(Q[i] - Q_b) / abs(Q_b))
    print(f'  JAX heat leak against Brent over {2 * T_env.size} conditions: {worst:.1e} (surface temperature and heat leak, relative)')
    assert worst < 1e-10, f'the JAX heat leak differs from Brent by {worst:.1e}'
    return


def check_numpy_against_jax(geometry, symmetric, regime):
    import jax
    import jax.numpy as jnp
    tank, R, bounds, tables, t, inputs, y0 = build_tank_case(geometry, symmetric)
    states  = [np.full_like(t, v) for v in regime_state(tank, bounds, y0, regime)]
    drivers = [np.array(row) for row in inputs]

    def rates(*arguments):
        derivatives, diagnostics = tank_state_rates(tank, tank.fuel, R, *arguments, *bounds, MAX_HEATER_POWER)
        xp = jnp if isinstance(arguments[0], jax.Array) else np
        return xp.concatenate([xp.ravel(value) for value in derivatives] +
                              [xp.ravel(diagnostics[name]) for name in ('P', 'm_dot_vent', 'm_dot_bo_final', 'heater_power', 'Q_e_l', 'Q_e_g')])

    expected = rates(*states, *drivers)
    computed = np.asarray(rates(*[jnp.asarray(value) for value in states + drivers]))
    compiled = np.asarray(jax.jit(rates)(*[jnp.asarray(value) for value in states + drivers]))
    # relative, with an absolute floor per quantity: a closed vent flows about 1e-12 kg/s, the roundoff of a smoothed
    # zero, whose relative value means nothing (rates kg/s and K/s, pressure Pa, flows kg/s, powers and heat leaks W)
    n        = t.size
    floor    = np.concatenate([np.full(4 * n, 1e-12), np.full(n, 1e-6), np.full(2 * n, 1e-12), np.full(3 * n, 1e-9)])
    scale    = np.abs(expected) + floor / 1e-9
    error    = np.max(np.abs(computed - expected) / scale)
    error_c  = np.max(np.abs(compiled - expected) / scale)
    print(f'  {geometry}{" pair" if symmetric else ""}, {regime}: JAX against NumPy {error:.1e}, compiled {error_c:.1e}')
    assert error < 1e-9 and error_c < 1e-9, f'{geometry}, {regime}: the JAX right-hand side differs from NumPy by {max(error, error_c):.1e}'
    return


def check_stored_values():
    # rates of the ullage mass [kg/s], liquid mass [kg/s], ullage and liquid temperature [K/s] at the first control
    # point, nominal regime, cylindrical tank
    import jax.numpy as jnp
    tank, R, bounds, tables, t, inputs, y0 = build_tank_case()
    states   = [jnp.full(t.shape, v) for v in y0]
    drivers  = [jnp.asarray(row) for row in inputs]
    computed = [float(np.asarray(value)[0]) for value in tank_state_rates(tank, tank.fuel, R, *states, *drivers, *bounds, MAX_HEATER_POWER)[0]]
    print(f'  rates at the first control point: {computed}')
    for value, stored in zip(computed, STORED_RATES):
        assert abs(value - stored) <= 1e-9 * abs(stored), f'tank rates moved from their stored values: {computed} against {STORED_RATES}'
    return


def check_derivatives_against_finite_differences(regime):
    # derivatives of the rates with respect to the four states and the two main drivers (fuel demand, ambient
    # temperature) at every control point, against central differences of the NumPy path
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    tank, R, bounds, tables, t, inputs, y0 = build_tank_case()
    y       = regime_state(tank, bounds, y0, regime)
    # the liquid property tables are linear between nodes 1 K apart, so their derivative jumps at a node: the case's
    # 20 K liquid sits on one, where AD takes one side's slope and central differences the mean (3.7 percent apart).
    # Checked between nodes
    y[3]    = y[3] + 0.3
    rest    = [np.array(row) for row in inputs[2:]]
    def rates(m_g, m_l, T_g, T_l, chemical_power, T_env):
        derivatives = tank_state_rates(tank, tank.fuel, R, m_g, m_l, T_g, T_l, chemical_power, T_env, *rest, *bounds, MAX_HEATER_POWER)[0]
        return array_namespace(m_g).concatenate(derivatives)
    arguments = tuple(np.full_like(t, v) for v in y) + (np.array(inputs[0]), np.array(inputs[1]))
    report = check_derivatives(rates, arguments, steps=(1e-5, 1e-6, 1e-7), value_tolerance=1e-9, derivative_tolerance=1e-5)
    print(f'  {regime}: JVP against central differences {report.jvp_error:.1e}, JVP against VJP {report.vjp_consistency_error:.1e}')
    assert report.passed, report
    return


STORED_RATES = [-0.0005672749549783115, -0.0010993917127898492, 0.01893787873082122, 0.0002478872223323191]   # kg/s, kg/s, K/s, K/s


if __name__ == '__main__':
    main()
