# VnV/Verification/powertrain/test_cryogenic_tank_march.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import warnings
import numpy as np

from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.march_cryogenic_tank import march_cryogenic_tank, local_error_factor, bdf2_coefficients
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.compute_cryogenic_tank_performance import solve_cryogenic_tank, tank_heater_power_cap

from test_cryogenic_tank_rates_kernel import build_tank_case, regime_state

STATES = ('ullage_mass', 'fuel_mass', 'ullage_temperature', 'fuel_temperature')

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The BDF2 march of the cryogenic tank (boil_off_solver = 'BDF2'): variable-step BDF2 with local error control,
    # each step solved by Newton to convergence, on NumPy and JAX. Checked here: the local error estimate against the
    # exact local error, the global error against an exact solution as the tolerance falls, the tank against LSODA at
    # tight tolerance (each regime, a refuel that stops at its target, and a tank that runs dry), NumPy against JAX
    # and compiled JAX, forward and reverse derivatives against central differences, and stored values. The tank is
    # the liquid hydrogen tank of test_cryogenic_tank_rates_kernel, 2 h at 35,000 ft.
    warnings.simplefilter('ignore')     # the fixture tank has no network, so its heater cap is the fallback (warned)
    check_local_error_estimate()
    check_global_error()
    for regime in ('nominal', 'heater', 'vent'):
        check_against_lsoda(regime, refuel=False)
    check_against_lsoda('nominal', refuel=True)
    check_running_dry()
    check_stored_values()
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)
    for regime, refuel in (('nominal', False), ('heater', False), ('vent', False), ('nominal', True)):
        check_numpy_against_jax(regime, refuel)
    check_numpy_against_jax('nominal', False, power=2.0e7)
    check_derivatives_against_finite_differences()
    print('test_cryogenic_tank_march passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_local_error_estimate():
    # one step of y' = -k y from exact history on uneven steps (h_1 = 1.6 h, h_2 = 0.7 h): the estimate of
    # local_error_factor against the exact local error, whose ratio tends to 1 as the step falls
    k, ratios = 0.3, []
    for h in (0.2, 0.1, 0.05, 0.025):
        h_1, h_2 = 1.6 * h, 0.7 * h
        y, y_1, y_2, exact = np.exp(-k * np.array([0., -h_1, -h_1 - h_2, h]))
        for euler in (True, False):
            a, b, c   = bdf2_coefficients(0.0 if euler else h / h_1)
            y_next    = (a * y - b * y_1) / (1 + c * h * k)
            linear    = y + (h / h_1) * (y - y_1)
            quadratic = (y * (h + h_1) * (h + h_1 + h_2) / (h_1 * (h_1 + h_2)) - y_1 * h * (h + h_1 + h_2) / (h_1 * h_2)
                         + y_2 * h * (h + h_1) / (h_2 * (h_1 + h_2)))
            estimate  = local_error_factor(h, h_1, h_2, a, b, euler, np) * (y_next - (linear if euler else quadratic))
            ratios.append(estimate / (exact - y_next))
    ratios = np.array(ratios).reshape(4, 2)
    print(f'  local error estimate / exact local error, h = 0.2 to 0.025: Euler {", ".join(f"{r:.3f}" for r in ratios[:, 0])}; '
          f'BDF2 {", ".join(f"{r:.3f}" for r in ratios[:, 1])}')
    assert np.all(np.abs(ratios[-1] - 1) < 0.05), f'the local error estimate is off: {ratios[-1]}'
    assert np.all(np.abs(ratios[-1] - 1) < np.abs(ratios[0] - 1)), 'the local error estimate does not improve as the step falls'
    return


def check_global_error():
    # y' = -k y, exact y0 exp(-k t), on unevenly spaced control points: the march error, relative to each state's
    # scale, against the tolerance
    t     = 100. * (1 - np.cos(np.linspace(0, np.pi, 9))) / 2
    k     = np.array([0.01, 0.03, 0.002, 0.05])
    y0    = np.array([1.0, 2.0, 3.0, 4.0])
    exact = y0[:, None] * np.exp(-k[:, None] * t[None, :])
    errors = []
    for rtol in (1e-3, 1e-4, 1e-5, 1e-6):
        states = march_cryogenic_tank(lambda time, y, fraction: -k * y, t, y0, 0 * t, np.nan, 1.0, lambda T: 1.0,
                                      0.0, 0.0, rtol, np)[0]
        errors.append(np.max(np.abs(states - exact) / y0[:, None]))
    # a second-order march with its error per step held to the tolerance has a global error near tolerance^(2/3)
    errors = np.array(errors)
    slope  = np.log(errors[0] / errors[-1]) / np.log(1e3)
    print(f'  global error against y0 exp(-k t) at tolerance 1e-3 to 1e-6: {", ".join(f"{e:.1e}" for e in errors)} (tolerance^{slope:.2f})')
    assert np.all(errors[1:] < errors[:-1]) and slope > 0.5, f'the march error does not follow the tolerance: {errors}'
    return


def check_against_lsoda(regime, refuel):
    # the march at tolerance 1e-5 against LSODA at rtol 1e-11, error relative to each state's change over the segment
    tank, drivers = tank_case(regime, refuel)
    reference = solve_cryogenic_tank(tank, tank_heater_power_cap(tank, None), *drivers, rtol=1e-11, atol=1e-13)
    march     = solve_cryogenic_tank(tank, tank_heater_power_cap(tank, None), *drivers, method='BDF2', tolerance=1e-5)
    worst     = 0.
    for field in STATES:
        change = max(np.ptp(reference[field]), 1e-12)
        worst  = max(worst, np.max(np.abs(march[field] - reference[field])) / change)
    label = f'{regime}{" refuel" if refuel else ""}'
    print(f'  {label}: march (tolerance 1e-5) against LSODA {worst:.1e} of the change over the segment')
    assert worst < BOUNDS_AGAINST_LSODA[label], f'{label}: the march differs from LSODA by {worst:.1e} of the change'
    if refuel:
        # the fill stops at the target, as LSODA's terminal event
        target = drivers[8][0]
        stop   = np.max(march['fuel_mass'])
        print(f'  refuel: largest liquid mass {stop:.3f} kg against the target {target:.3f} kg (LSODA {np.max(reference["fuel_mass"]):.3f} kg)')
        assert stop <= target + 0.01, f'the fill passed its target: {stop:.3f} kg against {target:.3f} kg'
    return


def check_running_dry():
    # a 20 MW draw empties the tank about two thirds into the segment: the availability gate stops the draw at the
    # unusable liquid, which the march (default tolerance) must reach without passing it
    tank, drivers = tank_case('nominal', False)
    drivers       = (drivers[0], np.full_like(drivers[0], 2.0e7)) + drivers[2:]
    reference     = solve_cryogenic_tank(tank, tank_heater_power_cap(tank, None), *drivers, rtol=1e-11, atol=1e-13)
    march         = solve_cryogenic_tank(tank, tank_heater_power_cap(tank, None), *drivers, method='BDF2')
    error         = np.max(np.abs(march['fuel_mass'] - reference['fuel_mass'])) / np.ptp(reference['fuel_mass'])
    lowest        = np.min(march['fuel_mass'])
    print(f'  running dry: liquid mass against LSODA {error:.1e} of the change, lowest {lowest:.4f} kg (LSODA {np.min(reference["fuel_mass"]):.4f} kg)')
    assert error < 1e-3, f'running dry: the march liquid mass differs from LSODA by {error:.1e} of the change'
    assert lowest >= 1e-3 * tank.design_full_liquid_mass * (1 - 1e-3), f'running dry: the liquid fell to {lowest:.4f} kg, below the unusable liquid'
    return


def check_stored_values():
    # states at the last control point, nominal regime, default tolerance
    tank, drivers = tank_case('nominal', False)
    march    = solve_cryogenic_tank(tank, tank_heater_power_cap(tank, None), *drivers, method='BDF2')
    computed = [float(march[field][-1]) for field in STATES]
    print(f'  states at the last control point: {computed}')
    for value, stored in zip(computed, STORED_STATES):
        assert abs(value - stored) <= 1e-9 * abs(stored), f'march moved from its stored values: {computed} against {STORED_STATES}'
    return


def check_numpy_against_jax(regime, refuel, power=None):
    import jax
    import jax.numpy as jnp
    tank, drivers = tank_case(regime, refuel)
    if power is not None:
        drivers = (drivers[0], np.full_like(drivers[0], power)) + drivers[2:]
    fields   = STATES + ('pressure', 'heater_power', 'refuel_mass_flow_rate', 'boil_off_flow_rate')
    expected = solve_cryogenic_tank(tank, tank_heater_power_cap(tank, None), *drivers, method='BDF2')
    arrays   = [jnp.asarray(driver) for driver in drivers]
    computed = solve_cryogenic_tank(tank, tank_heater_power_cap(tank, None), *arrays, method='BDF2')
    compiled = jax.jit(lambda *values: solve_cryogenic_tank(tank, tank_heater_power_cap(tank, None), *values, method='BDF2'))(*arrays)
    worst    = 0.
    for field in fields:
        scale = np.max(np.abs(expected[field])) + 1e-12
        worst = max(worst, np.max(np.abs(np.asarray(computed[field]) - expected[field])) / scale,
                    np.max(np.abs(np.asarray(compiled[field]) - expected[field])) / scale)
    label = f'{regime}{" refuel" if refuel else ""}{" running dry" if power is not None else ""}'
    print(f'  {label}: JAX and compiled JAX against NumPy {worst:.1e}')
    assert worst < 1e-10, f'{label}: the JAX march differs from NumPy by {worst:.1e}'
    return


def check_derivatives_against_finite_differences():
    # derivatives of the states and pressure at every control point with respect to the initial states and the two
    # main drivers (fuel demand, ambient temperature), forward and reverse, against central differences of NumPy
    from RCAIDE.Framework.Core import array_namespace
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    tank, drivers = tank_case('nominal', False)
    t, rest = drivers[0], drivers[3:9]

    def march(m_g, m_l, T_g, T_l, chemical_power, T_env):
        xp     = array_namespace(m_g, chemical_power)
        solved = solve_cryogenic_tank(tank, tank_heater_power_cap(tank, None), t, chemical_power, T_env, *rest, xp.stack([m_g, m_l, T_g, T_l]), method='BDF2')
        return xp.concatenate([solved[field] for field in STATES + ('pressure',)])

    # the liquid property tables are linear between nodes 1 K apart, so their derivative jumps at a node: the case's
    # 20 K liquid sits on one, where AD takes one side's slope and central differences the mean (3 percent apart in
    # the pressure at the first point). Checked between nodes
    y0        = drivers[9] + np.array([0., 0., 0., 0.3])
    arguments = tuple(np.asarray(v) for v in y0) + (drivers[1], drivers[2])
    report    = check_derivatives(march, arguments, steps=(1e-5, 1e-6, 1e-7), value_tolerance=1e-10, derivative_tolerance=1e-5)
    print(f'  derivatives: JVP against central differences {report.jvp_error:.1e}, JVP against VJP {report.vjp_consistency_error:.1e}')
    assert report.passed, report
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Case
# ----------------------------------------------------------------------------------------------------------------------
def tank_case(regime, refuel):
    """The fixture tank and the drivers of solve_cryogenic_tank. A refuel starts half full on the ground at 0.05 kg/s,
    with a target of 80 percent of the starting load of the fixture."""
    tank, R, bounds, tables, t, inputs, y0 = build_tank_case()
    y0        = regime_state(tank, bounds, y0, regime)
    n         = t.size
    power     = np.array(inputs[0])
    fill      = np.array(inputs[5])
    target    = np.full(n, np.nan)
    if refuel:
        power     = 0. * power
        fill      = np.full(n, 0.05)
        target    = np.full(n, 0.8 * y0[1])
        y0        = y0.copy()
        y0[1]     = 0.5 * y0[1]
    drivers = (t, power, np.array(inputs[1]), np.array(inputs[2]), np.array(inputs[3]), np.array(inputs[4]), fill,
               np.array(inputs[6]), target, y0)
    return tank, drivers


BOUNDS_AGAINST_LSODA = {'nominal': 1e-3, 'heater': 1e-3, 'vent': 1e-3, 'nominal refuel': 1e-3}
STORED_STATES        = [1.3775342762349247, 859.56729533048, 23.82614127968961, 20.64323994617104]   # kg, kg, K, K


if __name__ == '__main__':
    main()
