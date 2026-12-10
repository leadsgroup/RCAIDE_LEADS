# RCAIDE/Library/Methods/Powertrain/Sources/Fuel_Tanks/Cryogenic_Tank/compute_cryogenic_tank_performance.py
#
# Created: Jun 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORTS
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
import warnings
from scipy.optimize import brentq
from scipy.integrate import solve_ivp

import RCAIDE
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.compute_cryogenic_tank_heat_leak import compute_cryogenic_tank_heat_leak, compute_cryogenic_tank_heat_leak_cuboid, heat_leak_jax, CYLINDER, CUBOID
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.compute_cryogenic_tank_heater_design_power import compute_cryogenic_tank_heater_design_power
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.march_cryogenic_tank import march_cryogenic_tank
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.cryogenic_tank_rates_kernel import cryogenic_tank_rates, cryogenic_tank_rates_tables, cryogenic_tank_node_diagnostics, soft_temperature_barrier, liquid_height_residual, DELTA_T
from RCAIDE.Framework.Core.Physical_Constants import UNIVERSAL_GAS_CONSTANT
from RCAIDE.Framework.Core import Units, array_namespace, set_at

# Tank condition fields written by a solve, each one value per control point
SOLVED_FIELDS = ('ullage_mass', 'fuel_mass', 'ullage_volume', 'fuel_volume', 'ullage_temperature', 'fuel_temperature',
                 'pressure', 'vent_rate', 'boil_off_flow_rate', 'heater_power', 'refuel_mass_flow_rate',
                 'environmental_heat_leak_liquid', 'environmental_heat_leak_ullage', 'temperature_out_of_range',
                 'liquid_thermal_floor_active', 'fuel_deficit_rate', 'liquid_availability_gate',
                 'heater_saturated', 'refuel_volume_capped', 'mass_flow_rate', 'refuel_return_rate', 'energy_balance_error',
                 'mixer_power')

# ----------------------------------------------------------------------------------------------------------------------
#  Cryogenic Tank In-Flight Boil-Off Performance
# ----------------------------------------------------------------------------------------------------------------------
def compute_cryogenic_tank_performance(tank, state, network, rtol=1e-8, atol=1e-10, method=None, derivative_step=1e-5,
                                       derivative_rtol=1e-11, derivative_atol=1e-13):
    """
    Two-phase lumped-parameter boil-off model of a cryogenic tank, after Adler & Martins (2025).

    The four states (ullage and liquid mass and temperature) are integrated across the segment with
    scipy's solve_ivp, driven by the engine fuel demand and freestream conditions interpolated between the
    segment's control points, and sampled back at those points. They are not mission solver unknowns. Fluid
    liquid properties come from the propellant's saturated-liquid table and ullage properties from its
    real-gas vapor table at the ullage temperature and density.

    The heater adds boil-off below minimum_operating_pressure and the tank vents above design_pressure.
    Bulk boiling and cloud condensation keep the liquid and ullage at or on the correct side of saturation.
    Liquid outflows stop at empty, and demand the tank cannot meet is reported as fuel_deficit_rate. Each tank
    uses its fixed power_split_ratio share for the segment; an empty tank's unmet demand is not reassigned to
    other tanks on the same distributor.

    This function gathers the driving inputs and the heater power cap, solves the tank (solve_cryogenic_tank, which
    does not read the network), evaluates the first-law check and writes the tank conditions.

    The time integration is the tank's boil_off_solver unless method is given. 'BDF2' marches by variable-step BDF2
    with local error boil_off_tolerance (march_cryogenic_tank), the same scheme on NumPy and JAX; on JAX it is part
    of the compiled graph, with exact derivatives in forward and reverse mode.

    Any other method is a scipy solve_ivp method (default LSODA) to rtol and atol (1e-8 and 1e-10). The solve is
    differentiated by finite differences, by the mission solver on NumPy and by central differences of relative size
    derivative_step along each direction on JAX (solve_cryogenic_tank_jax), so integration error must stay well below
    those perturbations. On JAX the two solves of a difference are integrated to derivative_rtol and derivative_atol:
    at rtol 1e-8 the difference of two solves is good to about 0.5 percent, at 1e-11 to about 2e-6, for 2.3 times the
    time of a solve.

    Notes
    -----
    A Ground.Refuel segment fills at refuel_mass_flow_rate until the liquid reaches refuel_target_mass or
    the volume cutoff, then holds. The cutoff is lowered until the liquid stays within net_volume for the
    whole segment. Incoming fuel is at the bulk liquid temperature. The heater responds with time constant
    pressure_regulation_time_constant; its thermal inertia is not modeled.
    """
    tank_conditions = state.conditions.energy.sources[tank.tag]
    distributor     = state.conditions.energy.distributors[tank.assigned_distributors[0][0]]
    freestream      = state.conditions.freestream
    xp              = array_namespace(state.numerics.time.control_points, distributor.outputs.power.chemical, freestream.temperature,
                                      tank_conditions.ullage_mass, tank_conditions.fuel_mass, tank_conditions.fuel_temperature)

    # Driving-input trajectories at the mission's own (sparse) collocation points; the integration resamples them
    # onto the adaptive stepper's intermediate times
    t                  = xp.ravel(state.numerics.time.control_points)
    chemical_power_pts = tank_conditions.power_split_ratio[:,0] * distributor.outputs.power.chemical[:,0]
    T_env_pts          = freestream.temperature[:,0]
    nu_air_pts         = freestream.kinematic_viscosity[:,0]
    Pr_air_pts         = freestream.prandtl_number[:,0]
    k_air_pts          = freestream.thermal_conductivity[:,0]
    refuel_pts         = tank_conditions.refuel_mass_flow_rate[:,0]

    # stationary on the ground (no sloshing to mix the liquid); without a freestream speed the tank is taken as airborne
    speed          = freestream.get('velocity', None)
    stationary_pts = xp.where(xp.abs(speed[:,0]) < 1.0, 1.0, 0.0) if speed is not None else 0. * t

    y0 = xp.stack([tank_conditions.ullage_mass[0,0], tank_conditions.fuel_mass[0,0],
                   tank_conditions.ullage_temperature[0,0], tank_conditions.fuel_temperature[0,0]])
    refuel_target_arr = tank_conditions.refuel_target_mass[:,0]
    drivers = (t, chemical_power_pts, T_env_pts, nu_air_pts, Pr_air_pts, k_air_pts, refuel_pts, stationary_pts,
               refuel_target_arr, y0)

    # the solve of the last evaluation is kept on NumPy: a segment evaluates its tanks again with the same drivers
    method = tank.boil_off_solver if method is None else method
    cached = tank_conditions.boil_off_solve_cache if xp is np else None
    if cached is not None and cache_key_matches(cached[0], drivers):
        solved = cached[1]
    else:
        max_heater_power = tank_heater_power_cap(tank, network)
        if xp is np or method == 'BDF2':
            solved = solve_cryogenic_tank(tank, max_heater_power, *drivers, rtol=rtol, atol=atol, method=method, tolerance=tank.boil_off_tolerance)
        else:
            solved = solve_cryogenic_tank_jax(tank, max_heater_power, drivers, rtol, atol, method, derivative_step, derivative_rtol, derivative_atol)
        solved['energy_balance_error'] = compute_tank_energy_balance_error(tank.fuel, solved, state.numerics.time.integrate)
        if xp is np:
            tank_conditions.boil_off_solve_cache = (tuple(np.array(driver, copy=True) for driver in drivers), solved)

    for field in SOLVED_FIELDS:
        tank_conditions[field] = set_at(tank_conditions[field], np.s_[:,0], solved[field])
    tank_conditions.outputs.power.chemical = set_at(tank_conditions.outputs.power.chemical, np.s_[:,0], solved['chemical_power'])

    return tank_conditions.inputs, tank_conditions.outputs, True, tank.tag


def cache_key_matches(cached, current):
    # equal_nan=True since refuel_target_mass is NaN outside Refuel segments.
    return len(cached) == len(current) and all(np.array_equal(a, b, equal_nan=True) for a, b in zip(cached, current))


def solved_tank_fields(fuel, m_g, m_l, T_g, T_l, diag, refuel_pts, volume_capped):
    """The arrays a solve writes to the tank conditions, by field, and the chemical power drawn."""
    ones = array_namespace(m_g).ones_like(m_g)
    return {'ullage_mass'                    : m_g,
            'fuel_mass'                      : m_l,
            # the volumes are algebraic outputs (V_l = m_l/rho_l(T_l)), not states
            'ullage_volume'                  : diag['V_g'] * ones,
            'fuel_volume'                    : diag['V_l'] * ones,
            'ullage_temperature'             : T_g,
            'fuel_temperature'               : T_l,
            'pressure'                       : diag['P'] * ones,
            'vent_rate'                      : diag['m_dot_vent'] * ones,
            'boil_off_flow_rate'             : diag['m_dot_bo_final'] * ones,
            'heater_power'                   : diag['heater_power'] * ones,
            'refuel_mass_flow_rate'          : refuel_pts * ones,
            # diagnostics: the heat leak into the shell the liquid and the ullage touch, against design_total_heat_transfer
            'environmental_heat_leak_liquid' : diag['Q_e_l'] * ones,
            'environmental_heat_leak_ullage' : diag['Q_e_g'] * ones,
            'temperature_out_of_range'       : diag['T_out_of_range'] * ones,
            'liquid_thermal_floor_active'    : diag['m_l_thermal_floored'] * ones,
            'fuel_deficit_rate'              : diag['m_dot_deficit'] * ones,
            'liquid_availability_gate'       : diag['m_dot_avail'] * ones,
            'heater_saturated'               : diag['heater_saturated'] * ones,
            'refuel_volume_capped'           : volume_capped * ones,
            # net mass leaving the tank system: engine offtake, vented boil-off and refuel vapor return less the refuel inflow
            'mass_flow_rate'                 : (diag['m_dot_l_engine'] + diag['m_dot_vent'] + diag['m_dot_return'] - refuel_pts) * ones,
            'refuel_return_rate'             : diag['m_dot_return'] * ones,
            'mixer_power'                    : diag['mixer_power'] * ones,
            'engine_mass_flow_rate'          : diag['m_dot_l_engine'] * ones,
            'chemical_power'                 : diag['m_dot_l_engine'] * fuel.lower_heating_value * ones}


def solve_cryogenic_tank(tank, max_heater_power, t, chemical_power_pts, T_env_pts, nu_air_pts, Pr_air_pts, k_air_pts,
                         refuel_pts, stationary_pts, refuel_target_arr, y0, rtol=1e-8, atol=1e-10, method='LSODA',
                         tolerance=1e-3):
    """
    Integrates the tank across a segment from its state y0 (ullage mass, liquid mass, ullage temperature, liquid
    temperature) at the first control point, the driving inputs at the control points t and the heater power cap.

    method 'BDF2' marches by variable-step BDF2 with local error tolerance relative to each state's scale
    (march_cryogenic_tank), on NumPy or JAX. Any other method is a scipy solve_ivp method to tolerances rtol and atol, on NumPy only.

    Outputs:
       solved    dict of 1-D arrays, one value per control point, for every name in SOLVED_FIELDS except
                 energy_balance_error, and 'engine_mass_flow_rate' and 'chemical_power'
    """
    xp         = array_namespace(t, chemical_power_pts, T_env_pts, refuel_pts, y0)
    tag        = tank.tag
    fuel       = tank.fuel
    (T_l_lo, T_l_hi), (P_lo, P_hi) = fuel.property_table_range(phase='liquid')
    T_g_lo, T_g_hi                 = fuel.vapor_temperature_range()
    R_specific = UNIVERSAL_GAS_CONSTANT / fuel.molecular_weight  # J/(kg*K)

    if t.shape[0] < 2:
        m_g, m_l, T_g, T_l = (xp.atleast_1d(v) for v in y0)
        _, diag = tank_state_rates(
            tank, fuel, R_specific, m_g, m_l, T_g, T_l,
            chemical_power_pts, T_env_pts, nu_air_pts, Pr_air_pts, k_air_pts, refuel_pts, stationary_pts,
            T_g_lo, T_g_hi, T_l_lo, T_l_hi, P_lo, P_hi, max_heater_power)
        return solved_tank_fields(fuel, m_g, m_l, T_g, T_l, diag, refuel_pts, 0.0)

    if xp is np:
        # Compiled right-hand side (cryogenic_tank_rates_kernel); the Python one below only runs when the kernel
        # flags a heat-leak solve that needs its fallback path.
        rate_tables = cryogenic_tank_rates_tables(tank, R_specific, T_g_lo, T_g_hi, T_l_lo, T_l_hi, P_lo, P_hi, max_heater_power)
        t_nodes     = np.ascontiguousarray(t, dtype=float)

    def build_rhs(refuel_pts_local):
        inputs = np.ascontiguousarray(np.vstack([chemical_power_pts, T_env_pts, nu_air_pts, Pr_air_pts, k_air_pts, refuel_pts_local, stationary_pts]), dtype=float)
        def rhs(t_i, y):
            rates, _, status = cryogenic_tank_rates(t_i, np.asarray(y, dtype=float), t_nodes, inputs, *rate_tables)
            if status == 0:
                return rates
            m_g, m_l, T_g, T_l = y
            chemical_power = np.interp(t_i, t, chemical_power_pts)
            T_env          = np.interp(t_i, t, T_env_pts)
            nu_air         = np.interp(t_i, t, nu_air_pts)
            Pr_air         = np.interp(t_i, t, Pr_air_pts)
            k_air          = np.interp(t_i, t, k_air_pts)
            refuel         = np.interp(t_i, t, refuel_pts_local)
            stationary     = np.interp(t_i, t, stationary_pts)
            (dm_g, dm_l, dT_g, dT_l), _ = tank_state_rates(
                tank, fuel, R_specific,
                np.array([m_g]), np.array([m_l]), np.array([T_g]), np.array([T_l]),
                np.array([chemical_power]), np.array([T_env]), np.array([nu_air]), np.array([Pr_air]), np.array([k_air]), np.array([refuel]),
                np.array([stationary]),
                T_g_lo, T_g_hi, T_l_lo, T_l_hi, P_lo, P_hi, max_heater_power)
            return [dm_g[0], dm_l[0], dT_g[0], dT_l[0]]
        return rhs

    if method == 'BDF2':
        if xp is np:
            inputs_fill = np.ascontiguousarray(np.vstack([chemical_power_pts, T_env_pts, nu_air_pts, Pr_air_pts, k_air_pts, refuel_pts, stationary_pts]), dtype=float)
            def rates(t_i, y, fraction):
                inputs     = inputs_fill.copy()
                inputs[5] *= fraction
                values, _, status = cryogenic_tank_rates(t_i, y, t_nodes, inputs, *rate_tables)
                return values if status == 0 else np.asarray(build_rhs(refuel_pts * fraction)(t_i, y))
        else:
            def rates(t_i, y, fraction):
                inputs = [xp.interp(t_i, t, row)[None] for row in (chemical_power_pts, T_env_pts, nu_air_pts, Pr_air_pts, k_air_pts)]
                refuel = fraction * xp.interp(t_i, t, refuel_pts)[None]
                still  = xp.interp(t_i, t, stationary_pts)[None]
                derivatives = tank_state_rates(tank, fuel, R_specific, y[0:1], y[1:2], y[2:3], y[3:4], *inputs, refuel, still,
                                               T_g_lo, T_g_hi, T_l_lo, T_l_hi, P_lo, P_hi, max_heater_power)[0]
                return xp.concatenate(derivatives)

        def liquid_density(T_l):
            return fuel.cryogen_properties(xp.atleast_1d(xp.clip(T_l, T_l_lo, T_l_hi)), "Density (kg/m3)", phase='liquid')[0]

        states, refuel_pts_eff, volume_capped = march_cryogenic_tank(
            rates, t, xp.asarray(y0, dtype=float), refuel_pts, refuel_target_arr[0], tank.volume_properties.net_volume,
            liquid_density, 1e-3 * tank.design_full_liquid_mass, 5e-4 * tank.design_full_liquid_mass, tolerance, xp)   # tank_state_rates' availability gate
        m_g, m_l, T_g, T_l = states
    else:
        # Per-state atol instead of one scalar across mass/temp.
        state_floors = np.array([1e-3, 1e-3, 1.0, 1.0])
        atol_vec = atol * np.maximum(np.abs(y0), state_floors)

        refuel_target = refuel_target_arr[0]
        net_volume    = tank.volume_properties.net_volume
        filling       = np.isfinite(refuel_target) and y0[1] < refuel_target
        volume_capped = False

        if filling:
            def liquid_volume(m_l, T_l):
                rho_l = fuel.cryogen_properties(np.atleast_1d(np.clip(T_l, T_l_lo, T_l_hi)), "Density (kg/m3)", phase='liquid')
                return m_l / rho_l

            def solve_refuel(volume_limit):
                """Fills until the mass target or volume_limit is reached, then holds with no fill."""
                def tank_full(t_i, y):
                    return y[1] - refuel_target
                tank_full.terminal  = True
                tank_full.direction = 1

                def tank_volume_full(t_i, y):
                    return liquid_volume(y[1], y[3])[0] - volume_limit
                tank_volume_full.terminal  = True
                tank_volume_full.direction = 1

                rhs_hold = build_rhs(np.zeros_like(refuel_pts))
                if liquid_volume(y0[1], y0[3])[0] >= volume_limit:
                    sol = solve_ivp(rhs_hold, (t[0], t[-1]), y0, method=method, t_eval=t, rtol=rtol, atol=atol_vec)
                    if not sol.success:
                        raise RuntimeError(f"Cryogenic tank '{tag}' boil-off IVP failed to integrate: {sol.message}")
                    return sol.y, np.zeros_like(refuel_pts), True

                rhs_fill = build_rhs(refuel_pts)
                sol      = solve_ivp(rhs_fill, (t[0], t[-1]), y0, method=method, t_eval=t,
                                     rtol=rtol, atol=atol_vec, events=[tank_full, tank_volume_full])
                if not sol.success:
                    raise RuntimeError(f"Cryogenic tank '{tag}' boil-off IVP failed to integrate: {sol.message}")
                fired_events = [i for i, te in enumerate(sol.t_events) if te.size]
                if not fired_events:
                    return sol.y, refuel_pts, False

                # Fill reached the target or the volume limit: splice in a zero-fill hold
                event_idx        = fired_events[0]
                t_event, y_event = sol.t_events[event_idx][0], sol.y_events[event_idx][0]
                t_before, t_after = t[t <= t_event], t[t > t_event]
                sol_before = solve_ivp(rhs_fill, (t[0], t_event), y0, method=method, t_eval=t_before, rtol=rtol, atol=atol_vec)
                if not sol_before.success:
                    raise RuntimeError(f"Cryogenic tank '{tag}' boil-off IVP failed to integrate (fill): {sol_before.message}")
                y_all = sol_before.y
                if t_after.size:
                    sol_after = solve_ivp(rhs_hold, (t_event, t[-1]), y_event, method=method, t_eval=t_after, rtol=rtol, atol=atol_vec)
                    if not sol_after.success:
                        raise RuntimeError(f"Cryogenic tank '{tag}' boil-off IVP failed to integrate (hold): {sol_after.message}")
                    y_all = np.concatenate([y_all, sol_after.y], axis=1)
                return y_all, np.where(t <= t_event, refuel_pts, 0.0), event_idx == 1

            # Condensation and warming after the fill stops keep expanding the liquid, so the volume cutoff is
            # lowered by the overshoot until the liquid stays within net_volume for the whole segment
            volume_limit = net_volume
            for iteration in range(4):
                y_all, refuel_pts_eff, volume_capped = solve_refuel(volume_limit)
                overshoot = np.max(liquid_volume(y_all[1], y_all[3])) - net_volume
                if overshoot <= 1e-6 * net_volume:
                    break
                volume_limit -= overshoot
            m_g, m_l, T_g, T_l = y_all

            # A fill that approaches net_volume without crossing it is still volume limited
            volume_capped = volume_capped or bool(liquid_volume(m_l[-1], T_l[-1])[0] >= net_volume * (1 - 2e-2))
        else:
            if np.isfinite(refuel_target):
                # Already at/above target (e.g. topping off a nearly-full tank) -- don't add fuel.
                refuel_pts = np.zeros_like(refuel_pts)
            rhs = build_rhs(refuel_pts)
            sol = solve_ivp(rhs, (t[0], t[-1]), y0, method=method, t_eval=t, rtol=rtol, atol=atol_vec)
            if not sol.success:
                raise RuntimeError(
                    f"Cryogenic tank '{tag}' internal boil-off IVP failed to integrate: {sol.message}")
            m_g, m_l, T_g, T_l = sol.y
            refuel_pts_eff = refuel_pts

    # Recover diagnostic outputs (pressure, vent/boil-off split, heater power) at
    # the collocation points, using their own real (not re-interpolated) inputs.
    diag = None
    if xp is np:
        inputs_eff = np.ascontiguousarray(np.vstack([chemical_power_pts, T_env_pts, nu_air_pts, Pr_air_pts, k_air_pts, refuel_pts_eff, stationary_pts]), dtype=float)
        diag       = cryogenic_tank_node_diagnostics(t_nodes, m_g, m_l, T_g, T_l, inputs_eff, rate_tables)
    if diag is None:
        _, diag = tank_state_rates(
            tank, fuel, R_specific, m_g, m_l, T_g, T_l,
            chemical_power_pts, T_env_pts, nu_air_pts, Pr_air_pts, k_air_pts, refuel_pts_eff, stationary_pts,
            T_g_lo, T_g_hi, T_l_lo, T_l_hi, P_lo, P_hi, max_heater_power)
    return solved_tank_fields(fuel, m_g, m_l, T_g, T_l, diag, refuel_pts_eff, 1.0 * volume_capped)


def solved_by_heater(tank, network):
    """True when an active heater on the network supplies the tank: the heater solves it in the converter loop."""
    return network is not None and any(isinstance(converter, RCAIDE.Library.Components.Powertrain.Converters.Heater) and converter.active
                                       and converter.assigned_tank == tank.tag for converter in getattr(network, 'converters', []))


def tank_heater_power_cap(tank, network):
    """Heater cap: Heater.design_power when set, else sized to the takeoff pressurant demand, else a multiple of the
    design heat leak."""
    max_heater_power = compute_cryogenic_tank_heater_design_power(tank, network) if network is not None else None
    heater_sized     = max_heater_power is not None
    if max_heater_power is None:
        max_heater_power = tank.heater_heat_leak_power_ratio * tank.design_total_heat_transfer
    if network is not None:
        for converter in getattr(network, 'converters', []):
            if isinstance(converter, RCAIDE.Library.Components.Powertrain.Converters.Heater) and \
               getattr(converter, 'assigned_tank', None) == tank.tag and converter.design_power is not None:
                max_heater_power = converter.design_power
                heater_sized     = True
                break
        if not heater_sized:
            warnings.warn(f"Cryogenic tank '{tank.tag}': no propulsor on its fuel line reports sealevel_static_chemical_power; "
                          f"heater capped at heater_heat_leak_power_ratio x the design heat leak. Set Heater.design_power to size it.")
    return max_heater_power


def solve_cryogenic_tank_jax(tank, max_heater_power, drivers, rtol, atol, method, derivative_step, derivative_rtol, derivative_atol):
    """
    The tank solve called from JAX: solve_cryogenic_tank runs on NumPy outside the compiled graph (jax.pure_callback),
    so the values are those of the NumPy path, and its derivative along a direction is a central difference of two
    such solves. Forward mode only: a reverse pass through the tank is not available.

    Everything numeric the NumPy solve reads travels as an argument of the callback: the drivers, the heater power
    cap and every traced value of the tank. Nothing is frozen at the values of the design the function was compiled
    with. They travel packed into one vector, so a call moves one array to the host, and
    every direction of a Jacobian (jacfwd) reaches the host in one call.

    The step of the central difference along a direction d is chosen so that the largest change of any input, relative
    to the size of its array, is derivative_step, and its two solves are integrated to derivative_rtol and
    derivative_atol.
    """
    import jax
    import jax.numpy as jnp

    leaves = []
    traced_leaves(tank, leaves, set())
    drivers   = tuple(drivers) + (max_heater_power,)
    n_drivers = len(drivers)
    n_points  = drivers[0].shape[0]
    fields    = tuple(field for field in SOLVED_FIELDS if field != 'energy_balance_error') + ('engine_mass_flow_rate', 'chemical_power')
    shape     = (len(fields), n_points)

    arguments = [jnp.asarray(driver, dtype=jnp.float64) for driver in drivers]
    arguments = arguments + [jnp.asarray(container[key], dtype=jnp.float64) for container, key in leaves]
    shapes    = [argument.shape for argument in arguments]
    sizes     = [int(np.prod(argument_shape)) for argument_shape in shapes]
    packed    = jnp.concatenate([jnp.ravel(argument) for argument in arguments])
    n_packed  = packed.shape[0]

    def unpack(vector):
        values = np.split(vector, np.cumsum(sizes)[:-1])
        return [value.reshape(argument_shape) for value, argument_shape in zip(values, shapes)]

    def solve_one(vector, rtol=rtol, atol=atol):
        values = unpack(vector)
        # a fuel demand the propulsors could not evaluate (NaN on JAX where NumPy uses an idle fallback deck) has no
        # tank solve: the outputs are NaN, as every other JAX function's are
        chemical_power = values[1]
        if not np.all(np.isfinite(chemical_power)):
            return np.full(shape, np.nan)
        saved  = [container[key] for container, key in leaves]
        try:
            for (container, key), value in zip(leaves, values[n_drivers:]):
                container[key] = float(value) if value.ndim == 0 else value
            solved = solve_cryogenic_tank(tank, float(values[n_drivers - 1]), *values[:n_drivers - 1], rtol=rtol, atol=atol, method=method)
        finally:
            for (container, key), value in zip(leaves, saved):
                container[key] = value
        return np.stack([solved[field] * np.ones(n_points) for field in fields])

    def derivative_one(vector, direction):
        values, directions = unpack(vector), unpack(direction)
        # largest change of an input relative to the size of its array, per unit step
        relative = 0.
        for value, value_direction in zip(values, directions):
            finite = np.isfinite(value)
            if np.any(value_direction[finite] != 0.):
                size     = np.max(np.abs(value[finite]))
                relative = max(relative, np.max(np.abs(value_direction[finite])) / (size if size > 0. else 1.))
        if relative == 0.:
            return np.zeros(shape)
        step     = derivative_step / relative
        shift    = step * np.where(np.isfinite(vector), direction, 0.)
        plus     = solve_one(vector + shift, rtol=derivative_rtol, atol=derivative_atol)
        minus    = solve_one(vector - shift, rtol=derivative_rtol, atol=derivative_atol)
        return (plus - minus) / (2. * step)

    # under vmap (jacfwd over the unknowns, or batched designs) every argument arrives with the batch axes in front:
    # each row is solved in turn within one host call
    def solve_numpy(vector):
        vector = np.asarray(vector, dtype=float)
        batch  = vector.shape[:-1]
        rows   = [solve_one(row) for row in vector.reshape(-1, n_packed)]
        return np.stack(rows).reshape(batch + shape)

    def derivative_numpy(vector, direction):
        vector, direction = np.broadcast_arrays(np.asarray(vector, dtype=float), np.asarray(direction, dtype=float))
        batch  = vector.shape[:-1]
        rows   = [derivative_one(row, row_direction) for row, row_direction in zip(vector.reshape(-1, n_packed), direction.reshape(-1, n_packed))]
        return np.stack(rows).reshape(batch + shape)

    output = jax.ShapeDtypeStruct(shape, jnp.float64)

    @jax.custom_jvp
    def solve(vector):
        return jax.pure_callback(solve_numpy, output, vector, vmap_method='broadcast_all')

    @solve.defjvp
    def solve_jvp(values, directions):
        return solve(values[0]), jax.pure_callback(derivative_numpy, output, values[0], directions[0], vmap_method='broadcast_all')

    stacked = solve(packed)
    return {field: stacked[k] for k, field in enumerate(fields)}


def traced_leaves(item, leaves, seen):
    """Appends the (container, key) of every JAX value under a component to leaves, each container walked once."""
    import jax
    if id(item) in seen:
        return
    seen.add(id(item))
    for key, value in (dict.items(item) if isinstance(item, dict) else enumerate(item)):
        if isinstance(value, (dict, list)):
            traced_leaves(value, leaves, seen)
        elif isinstance(value, jax.Array):
            leaves.append((item, key))
    return


def tank_state_rates(tank, fuel, R_specific, m_g, m_l, T_g, T_l,
                     chemical_power, T_env, nu_air, Pr_air, k_air, m_dot_refuel, stationary,
                     T_g_lo, T_g_hi, T_l_lo, T_l_hi, P_lo, P_hi, max_heater_power):
    """Tank ODE right-hand side and diagnostics (pressure, volumes, boil-off and vent flows, heater power).
    State and input arguments are 1-D arrays of equal length: one value for an integrator call, one per node
    for the diagnostic pass.

    Liquid and ullage volumes are algebraic, V_l = m_l / rho_l(T_l) and V_g = gross_volume - V_l. Because
    -P dV_l enters the liquid energy balance and dV_l depends on dT_l, dT_l is solved in closed form. Masses
    and temperatures are clamped before property lookups; the temperature barrier still sees the raw value.
    """
    xp    = array_namespace(m_g, m_l, T_g, T_l, chemical_power, T_env, m_dot_refuel)
    m_g_c = xp.clip(m_g, 1e-6, None)
    m_l_c = xp.clip(m_l, 1e-6, None)
    T_g_c = xp.clip(T_g, T_g_lo, T_g_hi)
    T_l_c = xp.clip(T_l, T_l_lo, T_l_hi)

    # Liquid volume/density and their derivative, needed for V_g below and the
    # -P*dV_l coupling further down. drho_l_dT_l is a centered finite difference
    # (the property tables don't expose an analytic derivative).
    rho_l, cp_liq, mu_liq, k_liq, h_l, u_l = fuel.cryogen_property_set(
        T_l_c, ("Density (kg/m3)", "Cp (J/g*K)", "Viscosity (Pa*s)", "Therm. Cond. (W/m*K)", "Enthalpy (kJ/kg)", "Internal Energy (kJ/kg)"), phase='liquid')
    cp_liq = cp_liq * 1000.0
    h_l    = h_l    * 1000.0
    u_l    = u_l    * 1000.0
    V_l_c = m_l_c / rho_l
    V_g_c = xp.clip(tank.volume_properties.gross_volume - V_l_c, 1e-6, None)

    dT_fd   = 0.01  # K
    T_plus  = xp.clip(T_l_c + dT_fd, T_l_lo, T_l_hi)
    T_minus = xp.clip(T_l_c - dT_fd, T_l_lo, T_l_hi)
    rho_l_plus  = fuel.cryogen_properties(T_plus,  "Density (kg/m3)", phase='liquid')
    rho_l_minus = fuel.cryogen_properties(T_minus, "Density (kg/m3)", phase='liquid')
    drho_l_dT_l = (rho_l_plus - rho_l_minus) / xp.clip(T_plus - T_minus, 1e-6, None)

    # Engine fuel offtake demand: distributor's chemical power demand, split by power_split_ratio.
    m_dot_l_engine = chemical_power / fuel.lower_heating_value

    # Ullage pressure and properties from the real-gas vapor table at the ullage temperature and density
    # (Adler & Martins 2025, Sec. II.A.6); a superheated ullage is not on the saturation line
    rho_g = m_g_c / V_g_c
    Z, cp_g, cv_g, mu_g, k_g, h_g, u_g = fuel.vapor_properties(
        T_g_c, rho_g, ("Compressibility", "Cp (J/g*K)", "Cv (J/g*K)", "Viscosity (Pa*s)", "Therm. Cond. (W/m*K)", "Enthalpy (kJ/kg)", "Internal Energy (kJ/kg)"))
    cp_g = cp_g * 1000.0  # Prandtl-number convection correlation (Q_gas_to_int) uses Cp by convention
    cv_g = cv_g * 1000.0  # ullage energy balance (Eq. 16) uses Cv, a fixed-volume control mass
    h_g  = h_g  * 1000.0
    u_g  = u_g  * 1000.0
    P         = Z * rho_g * R_specific * T_g_c   # Pa
    P_clamped = xp.clip(P / Units.MPa, P_lo, P_hi)          # table pressure column is in MPa
    T_int     = fuel.saturation_temperature(P_clamped)

    # Interface geometry from the current liquid volume. A symmetric pair's stored geometry is one side of it,
    # so each side holds half the liquid and the pair has twice the interface and shell area.
    n_sides = 2 if tank.xz_plane_symmetric else 1
    L_int, A_int, A_wet_frac = compute_interface_geometric_properties(tank, V_l_c / n_sides, xp)
    A_int = A_int * n_sides

    # Bulk ullage/liquid enthalpy and internal energy, at each region's own bulk
    # temperature (not the interface/saturation temperature): per Adler & Martins
    # (2025) Eq. 8/20, boil-off gas enters the interface as liquid at h_l/u_l(T_l)
    # and exits as gas at h_g/u_g(T_g); T_int drives only the interface heat transfer below.

    # Interface heat transfer (natural convection, bulk liquid/gas -> interface)
    Q_l_i = Q_liq_to_int(T_l_c, T_int, A_int, L_int, rho_l, cp_liq, mu_liq, k_liq, C=tank.liquid_interface_convection_coefficient)
    Q_g_i = Q_gas_to_int(T_g_c, T_int, A_int, L_int, rho_g, cp_g,  mu_g,  k_g, C=tank.ullage_interface_convection_coefficient)

    # Environment heat leak through the sized wall + insulation, at actual flight
    # ambient conditions, split liquid/ullage by current wetted-area fraction
    # (same conduction-network physics as the design-time insulation sizing solve).
    T_env  = xp.atleast_1d(T_env)
    nu_air = xp.atleast_1d(nu_air)
    Pr_air = xp.atleast_1d(Pr_air)
    k_air  = xp.atleast_1d(k_air)
    alpha_air = nu_air / Pr_air

    t_ins     = tank.insulation.thickness
    k_mat     = tank.inner_structure.material.thermal_conductivity
    k_ins_mat = tank.insulation.material.thermal_conductivity

    if xp is np:
        n_nodes   = len(T_env)
        Q_env_liq = np.zeros(n_nodes)
        Q_env_gas = np.zeros(n_nodes)

        # the heat-leak root solves are scalar; Python floats make each residual evaluation several times cheaper than numpy scalars
        scalar  = lambda v: np.asarray(v, dtype=float).item()
        t_ins_s, k_mat_s, k_ins_s = scalar(t_ins), scalar(k_mat), scalar(k_ins_mat)
        T_env_l, T_l_l, T_g_l     = T_env.tolist(), np.ravel(T_l_c).tolist(), np.ravel(T_g_c).tolist()
        k_air_l, nu_l, alpha_l, Pr_l = k_air.tolist(), nu_air.tolist(), alpha_air.tolist(), Pr_air.tolist()

        if tank.geometry_type == 'cylindrical':
            ro = scalar(tank.inner_structure.diameters.external / 2)
            ri = scalar(tank.inner_structure.diameters.internal / 2)
            li = scalar(tank.inner_structure.lengths.internal)
            for i in range(n_nodes):
                _, Q_env_liq[i] = compute_cryogenic_tank_heat_leak(
                    t_ins_s, T_env_l[i], T_l_l[i], k_mat_s, k_ins_s, k_air_l[i], nu_l[i], alpha_l[i], Pr_l[i], tank.surface_emissivity, ro, ri, li)
                _, Q_env_gas[i] = compute_cryogenic_tank_heat_leak(
                    t_ins_s, T_env_l[i], T_g_l[i], k_mat_s, k_ins_s, k_air_l[i], nu_l[i], alpha_l[i], Pr_l[i], tank.surface_emissivity, ro, ri, li)
        else:
            # Conformal/prismatic tanks: same heat-leak model, using flat-plate
            # free-convection correlations per face instead of cylinder/sphere ones.
            l_o = scalar(tank.inner_structure.lengths.external)
            w_o = scalar(tank.inner_structure.widths.external)
            h_o = scalar(tank.inner_structure.heights.external)
            th  = scalar(tank.inner_structure.thickness)
            for i in range(n_nodes):
                _, Q_env_liq[i] = compute_cryogenic_tank_heat_leak_cuboid(
                    t_ins_s, T_env_l[i], T_l_l[i], k_mat_s, k_ins_s, k_air_l[i], nu_l[i], alpha_l[i], Pr_l[i], tank.surface_emissivity, l_o, w_o, h_o, th)
                _, Q_env_gas[i] = compute_cryogenic_tank_heat_leak_cuboid(
                    t_ins_s, T_env_l[i], T_g_l[i], k_mat_s, k_ins_s, k_air_l[i], nu_l[i], alpha_l[i], Pr_l[i], tank.surface_emissivity, l_o, w_o, h_o, th)

    else:
        # the same heat balances, solved for every node at once on JAX with exact derivatives (heat_leak_jax)
        parameters = (t_ins, k_mat, k_ins_mat, k_air, nu_air, alpha_air, Pr_air, tank.surface_emissivity)
        if tank.geometry_type == 'cylindrical':
            geometry   = CYLINDER
            dimensions = (tank.inner_structure.diameters.external / 2, tank.inner_structure.diameters.internal / 2,
                          tank.inner_structure.lengths.internal)
        else:
            geometry   = CUBOID
            dimensions = (tank.inner_structure.lengths.external, tank.inner_structure.widths.external,
                          tank.inner_structure.heights.external, tank.inner_structure.thickness)
        Q_env_liq = heat_leak_jax(geometry, T_env, T_l_c, *parameters, dimensions)[1]
        Q_env_gas = heat_leak_jax(geometry, T_env, T_g_c, *parameters, dimensions)[1]

    Q_e_l = n_sides * Q_env_liq * A_wet_frac
    Q_e_g = n_sides * Q_env_gas * (1 - A_wet_frac)

    # A mixer run while stationary dissipates its power into the liquid (Lin, Van Dresar and Hasan 2004, Eq. 7)
    mixer_power = xp.atleast_1d(stationary) * tank.mixer_power

    # Natural boil-off from interfacial heat transfer
    m_dot_bo = (Q_l_i + Q_g_i) / (h_g - h_l)

    # Liquid availability: 1 above the unusable liquid (m_l_floor) plus a smoothing band, exactly 0 at or below it.
    # Every liquid outflow is gated, so an undersized tank stops at empty, conserves mass, and stays within the
    # model's 0-100% fill validity (Adler & Martins 2025, Sec. III); demand it cannot meet is reported as a deficit.
    m_l_floor   = 1e-3 * tank.design_full_liquid_mass
    m_avail_eps = 5e-4 * tank.design_full_liquid_mass
    s_avail     = xp.clip((m_l - m_l_floor) / m_avail_eps, 0.0, 1.0)
    m_dot_avail = s_avail**2 * (3 - 2 * s_avail)
    m_dot_bo    = m_dot_bo * m_dot_avail

    # Pressure regulation with a deadband (Adler & Martins 2025, Sec. I): the heater adds boil-off below
    # minimum_operating_pressure, the tank vents above design_pressure, and in between it self-pressurizes.
    # Each flow is a finite-gain law with response time tau, smoothed so the mission Jacobian stays continuous.
    tau              = tank.pressure_regulation_time_constant
    tau_vent         = tank.vent_time_constant if tank.vent_time_constant is not None else tau
    # Heater feed-forward below the setpoint: vapor to backfill drawn liquid, less natural boil-off
    P_min            = tank.minimum_operating_pressure
    gain             = V_g_c / (R_specific * T_g_c * tau)
    s_ff             = 1.0 / (1.0 + xp.exp(xp.clip(100.0 * (P - P_min) / P_min, -50.0, 50.0)))
    m_dot_ff         = rho_g * (m_dot_l_engine * m_dot_avail - m_dot_refuel) / rho_l - m_dot_bo
    m_dot_heat       = gain * (P_min - P) + s_ff * m_dot_ff
    m_dot_relief     = V_g_c / (R_specific * T_g_c * tau_vent) * (P - tank.design_pressure)
    eps              = 1e-6  # kg/s, smoothing width
    m_dot_heater_boi = 0.5 * (m_dot_heat + xp.sqrt(m_dot_heat**2 + eps**2)) * m_dot_avail
    m_dot_vent       = 0.5 * (m_dot_relief + xp.sqrt(m_dot_relief**2 + eps**2))

    # Refuel vapor return to the ground, holding minimum_operating_pressure (Mangold et al. 2022, Sec. 2.4.1)
    m_dot_recover = V_g_c / (R_specific * T_g_c * tau_vent) * (P - tank.minimum_operating_pressure)
    m_dot_return  = xp.where(m_dot_refuel > 0.0, 0.5 * (m_dot_recover + xp.sqrt(m_dot_recover**2 + eps**2)), 0.0)

    # Heater power split, Adler & Martins (2025) Eqs. 13, 17 and 24: a fraction eta_h of heater power boils
    # liquid at the interface and the rest warms the liquid. eta_h = 0 is guarded against division by zero.
    eta_h                 = tank.heater_direct_boiloff_fraction
    heater_power_uncapped = m_dot_heater_boi * (h_g - h_l) / xp.maximum(eta_h, 1e-9)

    # Cap at the heater's rated power and rescale the heater boil-off to match; heater_saturated reports the cap
    heater_power      = xp.minimum(heater_power_uncapped, max_heater_power)
    heater_saturated  = heater_power_uncapped > max_heater_power
    m_dot_heater_boi  = heater_power * eta_h / (h_g - h_l)
    m_dot_bo_final    = m_dot_bo + m_dot_heater_boi
    Q_h_to_liquid     = heater_power * (1 - eta_h)

    # Mass / volume / energy balances (the ODE right-hand side)
    dm_g = m_dot_bo_final - m_dot_vent - m_dot_return
    # Incoming fuel assumed thermally equilibrated with the tank's own bulk
    # liquid, so no separate enthalpy term is needed here.
    m_dot_deficit  = m_dot_l_engine * (1 - m_dot_avail)
    m_dot_l_engine = m_dot_l_engine * m_dot_avail
    dm_l = -m_dot_bo_final - m_dot_l_engine + m_dot_refuel

    # dV_l = dm_l/rho_l - (m_l/rho_l^2) drho_l/dT_l dT_l enters the liquid energy balance through -P dV_l, so
    # dT_l = RHS0 / (m_l_thermal cp_liq - P (m_l_c/rho_l^2) drho_l/dT_l); m_l_thermal floors the mass near empty
    m_l_thermal = xp.maximum(m_l_c, m_l_floor)
    A_thermal   = m_l_thermal * cp_liq
    B_coupling  = P * m_l_c / rho_l**2 * drho_l_dT_l
    RHS0        = -Q_l_i + Q_e_l + mixer_power + Q_h_to_liquid - P * dm_l / rho_l + dm_l * (h_l - u_l)
    dT_l = RHS0 / (A_thermal - B_coupling)

    dV_l = dm_l / rho_l - (m_l_c / rho_l**2) * drho_l_dT_l * dT_l
    dV_g = -dV_l

    dT_g = (-Q_g_i + Q_e_g - P * dV_g + dm_g * (h_g - u_g)) / (m_g_c * cv_g)

    # Bulk boiling and cloud condensation, Adler & Martins (2025) Eqs. 36-59: mass flows that cancel the
    # pressure falling below the liquid's vapor pressure (bulk boiling) and the ullage temperature falling below
    # its saturation temperature (cloud condensation), each switched on smoothly by a sigmoid (w_s = 100).
    W_S        = 100.0
    P_dot      = P * (dm_g / m_g_c + dT_g / T_g_c - dV_g / V_g_c)
    P_sat_l    = fuel.cryogen_properties(T_l_c, "Pressure (MPa)", phase='liquid') * Units.MPa
    dPsat_dT_l = (fuel.cryogen_properties(T_plus,  "Pressure (MPa)", phase='liquid') -
                  fuel.cryogen_properties(T_minus, "Pressure (MPa)", phase='liquid')) * Units.MPa / xp.clip(T_plus - T_minus, 1e-6, None)
    dP_fd      = 1e-3 * P_clamped
    dTsat_dP   = (fuel.saturation_temperature(xp.clip(P_clamped + dP_fd, P_lo, P_hi)) -
                  fuel.saturation_temperature(xp.clip(P_clamped - dP_fd, P_lo, P_hi))) / (2 * dP_fd * Units.MPa)
    m_dot_bb   = xp.abs(V_g_c / (Z * R_specific * T_g_c) * (dPsat_dT_l * dT_l - P_dot))
    m_dot_cc   = xp.abs(P * V_g_c / (Z * R_specific * T_g_c**2) * (dTsat_dP * P_dot - dT_g))
    s_bb       = 1.0 / (1.0 + xp.exp(xp.clip(W_S * (P - P_sat_l) / P_sat_l, -50, 50)))
    s_cc       = 1.0 / (1.0 + xp.exp(xp.clip(W_S * (T_g_c - T_int) / T_int, -50, 50)))
    m_dot_bb   = s_bb * m_dot_bb * m_dot_avail
    m_dot_cc   = s_cc * m_dot_cc
    m_dot_bbcc = m_dot_bb - m_dot_cc

    dm_g = dm_g + m_dot_bbcc
    dm_l = dm_l - m_dot_bbcc
    dT_l = dT_l + (-m_dot_bb * (h_g - h_l) + P * m_dot_bbcc / rho_l - m_dot_bbcc * (h_l - u_l)) / (A_thermal - B_coupling)
    dT_g = dT_g + (m_dot_cc * (h_g - h_l) - P * m_dot_bbcc / rho_l + m_dot_bbcc * (h_g - u_g)) / (m_g_c * cv_g)
    dV_l = dm_l / rho_l - (m_l_c / rho_l**2) * drho_l_dT_l * dT_l
    dV_g = -dV_l
    m_dot_bo_final = m_dot_bo_final + m_dot_bbcc

    # Smooth restoring term outside the property tables' range, so the integrator cannot drift beyond the tabulated states
    T_barrier_rate = 0.05  # 1/s, restoring-rate strength per K of excess
    T_eps          = 0.1   # K, smoothing width
    dT_g = dT_g + T_barrier_rate * temperature_barrier(xp.atleast_1d(T_g), T_g_lo, T_g_hi, T_eps, xp)
    dT_l = dT_l + T_barrier_rate * temperature_barrier(xp.atleast_1d(T_l), T_l_lo, T_l_hi, T_eps, xp)

    # Observability, not correction: exported as-is so a run relying on the
    # floors/barriers above to stay numerically alive is visible in the output.
    T_out_of_range      = (T_g < T_g_lo) | (T_g > T_g_hi) | (T_l < T_l_lo) | (T_l > T_l_hi)
    m_l_thermal_floored = m_l_c < m_l_floor

    derivatives = (dm_g, dm_l, dT_g, dT_l)
    diagnostics = dict(P=P, m_dot_vent=m_dot_vent, m_dot_bo_final=m_dot_bo_final,
                        heater_power=heater_power, m_dot_l_engine=m_dot_l_engine,
                        Q_e_l=Q_e_l, Q_e_g=Q_e_g,
                        # V_l/V_g are algebraic outputs here (not states) -- returned so
                        # the caller can store them without recomputing the density lookup.
                        V_l=V_l_c, V_g=V_g_c,
                        # Diagnostic-only additions for tracing dT_l's individual terms:
                        Q_l_i=Q_l_i, P_dV_l_term=-P * dV_l, enthalpy_flux_l=dm_l * (h_l - u_l),
                        Q_h_to_liquid=Q_h_to_liquid, dT_l=dT_l, rho_l=rho_l, m_l_thermal=m_l_thermal,
                        # Observability of where a run is leaning on a floor/cap/barrier:
                        T_out_of_range=T_out_of_range, m_l_thermal_floored=m_l_thermal_floored,
                        m_dot_deficit=m_dot_deficit, m_dot_avail=m_dot_avail,
                        heater_saturated=heater_saturated, m_dot_return=m_dot_return, mixer_power=mixer_power)
    return derivatives, diagnostics


def temperature_barrier(T, T_lo, T_hi, eps, xp):
    """soft_temperature_barrier (the numba kernel's) on NumPy or JAX: the restoring temperature excess outside
    [T_lo, T_hi], zero inside, quadratic over the first eps of the excess and linear beyond it."""
    above = xp.minimum(xp.maximum(T - T_hi, 0.0), eps)**2 / (2 * eps) + xp.maximum(T - T_hi - eps, 0.0)
    below = xp.minimum(xp.maximum(T_lo - T, 0.0), eps)**2 / (2 * eps) + xp.maximum(T_lo - T - eps, 0.0)
    return below - above


def compute_tank_energy_balance_error(fuel, solved, integrate):
    """
    First-law check of a solved segment: the change of the tank's internal energy against the heat and enthalpy
    that crossed its boundary (heat leak, heater and mixer power in; engine draw out as liquid, vent and refuel return
    out as vapor, refuel in as liquid at the bulk temperature). The tank volume is fixed, so no boundary work.

    Inputs:
       solved     the fields of solve_cryogenic_tank
       integrate  the segment's integration matrix

    Returns
    -------
    error : ndarray
        Running energy imbalance at each control point over the heat that has entered so far [-]. A few percent
        come from the model's own energy balances (cp form of the liquid node on saturated-liquid properties).
    """
    xp       = array_namespace(solved['ullage_mass'], solved['fuel_mass'], solved['ullage_temperature'], solved['fuel_temperature'])
    # one point in time has no integration: nothing has crossed the boundary yet
    if xp.size(solved['fuel_mass']) < 2:
        return xp.zeros_like(solved['fuel_mass'])

    (T_l_lo, T_l_hi), _ = fuel.property_table_range(phase='liquid')
    m_l, m_g = solved['fuel_mass'], solved['ullage_mass']
    T_l      = xp.clip(solved['fuel_temperature'],   T_l_lo, T_l_hi)
    T_g      = xp.clip(solved['ullage_temperature'], *fuel.vapor_temperature_range())
    rho_g    = m_g / xp.clip(solved['ullage_volume'], 1e-9, None)

    u_l, h_l = (v * 1000. for v in fuel.cryogen_property_set(T_l, ("Internal Energy (kJ/kg)", "Enthalpy (kJ/kg)"), phase='liquid'))
    u_g, h_g = (v * 1000. for v in fuel.vapor_properties(T_g, rho_g, ("Internal Energy (kJ/kg)", "Enthalpy (kJ/kg)")))

    energy     = m_l * u_l + m_g * u_g
    heat_in    = solved['environmental_heat_leak_liquid'] + solved['environmental_heat_leak_ullage'] + solved['heater_power'] + solved['mixer_power']
    enthalpy   = (solved['refuel_mass_flow_rate'] - solved['engine_mass_flow_rate']) * h_l - (solved['vent_rate'] + solved['refuel_return_rate']) * h_g
    heat_total = (integrate @ heat_in[:, None])[:, 0]
    balance    = energy - energy[0] - heat_total - (integrate @ enthalpy[:, None])[:, 0]
    return balance / xp.maximum(xp.abs(heat_total), 1e-12)


def Q_liq_to_int(T_liq, T_int, A_int, L_int, rho_l, cp_l, mu_l, k_l, C=0.27, n=0.25):
    xp = array_namespace(T_liq, T_int)
    beta_l = 1.0 / T_liq
    dT = T_liq - T_int
    GrPr = (L_int**3 * rho_l**2 * 9.81 * beta_l *
            xp.sqrt(dT**2 + DELTA_T**2) * cp_l) / (mu_l * k_l + 1e-12)
    alpha = C * (k_l / L_int) * (GrPr**n)
    return alpha * A_int * dT


def Q_gas_to_int(T_g, T_int, A_int, L_int, rho_g, cp_g, mu_g, k_g, C=0.27, n=0.25):
    xp = array_namespace(T_g, T_int)
    beta_g = 1.0 / T_g
    dT = T_g - T_int
    GrPr = (L_int**3 * rho_g**2 * 9.81 * beta_g *
            xp.sqrt(dT**2 + DELTA_T**2) * cp_g) / (mu_g * k_g + 1e-12)
    alpha = C * (k_g / L_int) * (GrPr**n)
    return alpha * A_int * dT


# ----------------------------------------------------------------------------------------------------------------------
#  Liquid height and interface geometry for a rounded-end cylindrical tank
#  (cylinder + hemispherical caps), from the current liquid volume
# ----------------------------------------------------------------------------------------------------------------------
def compute_liquid_height(r, l, v_array):
    """Vectorized: solves for liquid height given an array of liquid volumes."""
    v_array  = np.clip(np.atleast_1d(np.asarray(v_array, dtype=float)), 0.0, None)
    v_full   = np.pi * r**2 * l + (4 / 3) * np.pi * r**3
    v_clipped = np.clip(v_array, 1e-9, v_full - 1e-9)
    h_array = np.fromiter(
        (brentq(liquid_height_residual, 1e-9, 2 * r - 1e-9, args=(r, l, vv)) for vv in v_clipped),
        dtype=float
    )
    return h_array


def compute_interface_geometric_properties(tank, v_l, xp=np):
    """
    Returns the interface length/area (liquid-vapor free surface) and the
    fraction of the tank's shell surface currently wetted by liquid, from the
    current liquid volume.

    Cylindrical tanks (cylinder + hemispherical caps) use the rounded-cylinder
    liquid-height solve below. Conformal/prismatic tanks are sized as a box
    (``inner_structure.lengths/widths/heights.internal``, no diameters) and are
    treated as a simple flat-bottomed slab -- height is a direct h = V_l/(l*w)
    (no root solve needed), the free surface is the constant top area l*w, and
    the wetted-area fraction is the liquid height fraction of the box.
    """
    if tank.geometry_type == 'cylindrical':
        r_in = tank.inner_structure.diameters.internal / 2
        l_in = tank.inner_structure.lengths.internal

        h = compute_liquid_height(r_in, l_in, v_l) if xp is np else liquid_height_jax(r_in, l_in, v_l)

        lamda = h / (2 * r_in)
        L_int = 4 * r_in * xp.sqrt(lamda - lamda**2)
        A_int = (np.pi * 2 * r_in * L_int**2 / 4) + L_int * l_in

        A_wet_frac = xp.arccos(xp.clip((r_in - h) / r_in, -1.0, 1.0)) / np.pi

        return L_int, A_int, A_wet_frac

    else:
        l_in = tank.inner_structure.lengths.internal
        w_in = tank.inner_structure.widths.internal
        H_in = tank.inner_structure.heights.internal

        v_l   = xp.clip(xp.atleast_1d(v_l), 0.0, l_in * w_in * H_in)
        h     = v_l / (l_in * w_in)
        L_int = np.sqrt(l_in * w_in) * xp.ones_like(h)
        A_int = l_in * w_in * xp.ones_like(h)
        A_wet_frac = xp.clip(h / H_in, 0.0, 1.0)

        return L_int, A_int, A_wet_frac


def liquid_height_jax(r, l, v, bisections=80):
    """Liquid height in a rounded-end cylinder on JAX: bisection on liquid_height_residual over (1e-9, 2r - 1e-9),
    with the volume clipped as compute_liquid_height, and derivatives by the implicit function theorem."""
    import jax
    import jax.numpy as jnp
    from RCAIDE.Framework.Core import fori_loop
    v_full = np.pi * r**2 * l + (4 / 3) * np.pi * r**3
    v      = jnp.clip(jnp.clip(jnp.atleast_1d(v), 0.0, None), 1e-9, v_full - 1e-9)

    def residual(h):
        return l * (r**2 * jnp.arccos((r - h) / r) - (r - h) * jnp.sqrt(2 * r * h - h**2)) + (np.pi / 3) * h**2 * (3 * r - h) - v

    lower = jax.lax.stop_gradient(1e-9 + 0. * v)
    upper = jax.lax.stop_gradient(2 * r - 1e-9 + 0. * v)

    def solve(residual, guess):
        def halve(iteration, bracket):
            a, b     = bracket
            middle   = 0.5 * (a + b)
            positive = residual(middle) > 0.0                    # the residual increases with the height
            return jnp.where(positive, a, middle), jnp.where(positive, middle, b)
        a, b = fori_loop(bisections, halve, (lower, upper), jnp)
        return 0.5 * (a + b)

    def tangent_solve(linear_map, y):
        return y / linear_map(jnp.ones_like(y))

    return jax.lax.custom_root(residual, 0.5 * (lower + upper), solve, tangent_solve)
