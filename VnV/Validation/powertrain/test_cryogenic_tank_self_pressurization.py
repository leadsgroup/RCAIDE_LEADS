# VnV/Validation/powertrain/test_cryogenic_tank_self_pressurization.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core import Units, Data
from RCAIDE.Framework.Mission.Common import State, Conditions
from RCAIDE.Library.Methods.Utilities.Chebyshev.chebyshev_data import chebyshev_data
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Non_Integral_Tank.compute_rounded_end_cylindrical_tank_volume import compute_rounded_end_cylindrical_tank_volume
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.compute_cryogenic_cylindrical_tank_volume import compute_cryogenic_cylindrical_tank_volume
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.append_cryogenic_tank_conditions import append_cryogenic_tank_conditions
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.compute_cryogenic_tank_performance import compute_cryogenic_tank_performance

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------------------------------------------------
#  NASA Lewis K-site self-pressurization tests of a 4.89 m^3 liquid hydrogen tank (2219 aluminum, multilayer
#  insulation, near-spherical: 2.2 m major diameter, axis ratio 1.2), steady boil-off starting condition, normal gravity.
#  Quasi-steady pressure rise rates measured after the initial transient, and the homogeneous (well-mixed) rates
#  reported with them, from:
#    [1] Hasan, Lin and Van Dresar, NASA TM-103804, 1991, Table 1 (83 percent fill)
#    [2] Van Dresar, Hasan and Lin, NASA TM-105411 (AIAA 92-0818), 1992, Table 1 (29 and 49 percent fill)
#  Columns: heat flux [W/m^2], fill [-], pressure window [kPa], measured [kPa/h], homogeneous [kPa/h], source
# ----------------------------------------------------------------------------------------------------------------------
NASA_CASES = [
    (2.0,  0.29, (159., 172.), 3.82,  2.73,  '[2]'),
    (3.5,  0.29, (186., 200.), 8.21,  4.83,  '[2]'),
    (2.0,  0.49, (145., 159.), 2.72,  1.86,  '[2]'),
    (3.5,  0.49, (186., 200.), 6.07,  3.71,  '[2]'),
    (0.35, 0.835, (121., 128.), 0.223, 0.198, '[1]'),
    (2.0,  0.835, (159., 172.), 3.47,  1.46,  '[1]'),
    (3.5,  0.835, (186., 200.), 8.14,  2.63,  '[1]'),
]
TANK_VOLUME      = 4.89           # m^3, [1]
START_PRESSURE   = 103. * 1e3     # Pa, back-pressure at lock-up, [1]

# RCAIDE two-node quasi-steady rates [kPa/h], same case order, regression values from the 2026-12-02 run
RCAIDE_RATES_TRUTH = np.array([2.485269, 4.503301, 1.754383, 3.427221, 0.199461, 1.364772, 2.431556])


def main():
    results = [run_case(*case) for case in NASA_CASES]
    print_comparison(results)
    check_homogeneous_rate_matches_nasa(results)
    check_energy_conservation(results)
    check_rcaide_rate_near_homogeneous_and_below_measured(results)
    check_regression(results)
    check_mixer_follows_lin_equation_7()
    plot_rates(results)
    return


# ----------------------------------------------------------------------------------------------------------------------
#  One test case
# ----------------------------------------------------------------------------------------------------------------------
def run_case(heat_flux, fill, pressure_window, measured_rate, nasa_homogeneous_rate, source, mixer_power=0.0):
    lh2         = RCAIDE.Library.Attributes.Propellants.Liquid_Hydrogen()
    tank        = build_tank(lh2, heat_flux, fill)
    tank.mixer_power = mixer_power

    # run long enough for the homogeneous rate to carry the tank past the top of the pressure window
    hours       = 1.5 * (pressure_window[1] - START_PRESSURE / 1e3) / nasa_homogeneous_rate
    state       = build_state(48, hours * 3600.)
    segment     = Data()
    segment.state = state
    append_cryogenic_tank_conditions(tank, segment)
    compute_cryogenic_tank_performance(tank, state, network=None)

    conditions  = state.conditions.energy.sources[tank.tag]
    time_hr     = np.ravel(state.numerics.time.control_points) / 3600.
    pressure    = conditions.pressure[:, 0] / 1e3
    heat_leak   = conditions.environmental_heat_leak_liquid[:, 0] + conditions.environmental_heat_leak_ullage[:, 0]

    # quasi-steady rate: slope of pressure against time inside the measured pressure window
    window      = (pressure >= pressure_window[0]) & (pressure <= pressure_window[1])
    rcaide_rate = np.polyfit(time_hr[window], pressure[window], 1)[0]

    # independent homogeneous rate from the same heat input, volume and fluid properties
    total_mass  = conditions.fuel_mass[0, 0] + conditions.ullage_mass[0, 0]
    volume      = tank.volume_properties.gross_volume
    homogeneous = homogeneous_pressure_rise_rate(lh2, total_mass, volume, np.mean(heat_leak[window]), np.mean(pressure_window))

    # energy check: a closed rigid tank's internal energy rises by the heat it takes in
    liquid_energy = conditions.fuel_mass[:, 0] * lh2.cryogen_properties(conditions.fuel_temperature[:, 0], "Internal Energy (kJ/kg)", phase='liquid') * 1e3
    ullage_energy = conditions.ullage_mass[:, 0] * lh2.vapor_properties(conditions.ullage_temperature[:, 0],
                    conditions.ullage_mass[:, 0] / conditions.ullage_volume[:, 0], ("Internal Energy (kJ/kg)",))[0] * 1e3
    heat_input    = heat_leak + conditions.heater_power[:, 0] + conditions.mixer_power[:, 0]
    seconds       = np.ravel(state.numerics.time.control_points)
    energy_ratio  = (liquid_energy[-1] + ullage_energy[-1] - liquid_energy[0] - ullage_energy[0]) / np.sum(0.5 * (heat_input[1:] + heat_input[:-1]) * np.diff(seconds))

    return dict(energy_ratio=energy_ratio, heat_flux=heat_flux, fill=fill, window=pressure_window, measured=measured_rate,
                nasa_homogeneous=nasa_homogeneous_rate, homogeneous=homogeneous, rcaide=rcaide_rate, source=source,
                vented=float(conditions.vent_rate.max()), volume=volume,
                applied_flux=float(heat_leak[0] / (np.pi * tank.inner_structure.diameters.internal**2)))


def build_tank(fuel, heat_flux, fill):
    """Near-spherical rounded-end cylinder of the test volume. The insulation is sized at the test environment to
    heat_flux times the sizing margin, so the tank then takes in heat_flux there. Heater and vent are kept out of
    the way: the minimum operating pressure is below the start pressure and the design pressure far above the test."""
    storage_temperature              = float(fuel.saturation_temperature(np.array([START_PRESSURE / 1e6]))[0])
    tank                             = RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank()
    tank.tag                         = 'kset_tank'
    tank.fuel                        = fuel
    tank.design_inlet_temperature    = storage_temperature
    tank.design_altitude             = 0.0
    tank.design_heat_flux            = tank.insulation_heat_leak_margin * heat_flux
    tank.insulation.material         = RCAIDE.Library.Attributes.Materials.Vacuum_Jacketed_Multilayer_Insulation()
    tank.operating_pressure_floor    = 0.5 * Units.bar
    tank.minimum_operating_pressure  = 0.5 * Units.bar
    tank.pressure_margin             = 5.0 * Units.bar
    tank.ullage_volume_fraction      = 1. - fill - 0.01
    tank.xz_plane_symmetric          = False
    tank.assigned_distributors       = [['fuel_line']]
    tank.power_split_ratio           = 1.0

    # outer diameter chosen so the sized tank holds the test volume (the insulation thickness depends on the heat flux)
    diameter = 2.2
    for iteration in range(6):
        tank.diameters.external = diameter
        tank.lengths.external   = diameter + 0.01
        compute_rounded_end_cylindrical_tank_volume(tank)
        compute_cryogenic_cylindrical_tank_volume(tank)
        diameter *= (TANK_VOLUME / tank.volume_properties.gross_volume)**(1/3)

    rho_l = float(fuel.cryogen_properties(storage_temperature, "Density (kg/m3)", phase='liquid'))
    tank.fuel.mass_properties.mass = fill * tank.volume_properties.gross_volume * rho_l
    return tank


def build_state(n_nodes, duration):
    """Stationary sea-level ground hold: no fuel draw, sea-level standard air outside the insulation (the sizing
    environment)."""
    state       = State()
    state._size = n_nodes
    x, D, I     = chebyshev_data(n_nodes, integration=True)
    state.numerics.time.differentiate  = D / duration
    state.numerics.time.integrate      = I * duration
    state.numerics.time.control_points = x * duration

    state.conditions.weights                  = Conditions()
    state.conditions.weights.components       = Conditions()
    state.conditions.weights.components.mass  = Conditions()
    state.conditions.energy                   = Conditions()
    state.conditions.energy.sources           = Conditions()
    state.conditions.energy.distributors      = Conditions()
    state.conditions.energy.distributors['fuel_line']               = Conditions()
    state.conditions.energy.distributors['fuel_line'].outputs       = Conditions()
    state.conditions.energy.distributors['fuel_line'].outputs.power = Conditions()
    state.conditions.energy.distributors['fuel_line'].outputs.power.chemical = 0. * state.ones_row(1)

    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    atmo       = atmosphere.compute_values(0.0)
    state.conditions.freestream                      = Conditions()
    state.conditions.freestream.temperature          = float(np.ravel(atmo.temperature)[0])         * state.ones_row(1)
    state.conditions.freestream.kinematic_viscosity  = float(np.ravel(atmo.kinematic_viscosity)[0]) * state.ones_row(1)
    state.conditions.freestream.prandtl_number       = float(np.ravel(atmo.prandtl_number)[0])       * state.ones_row(1)
    state.conditions.freestream.thermal_conductivity = float(np.ravel(atmo.thermal_conductivity)[0]) * state.ones_row(1)
    state.conditions.freestream.velocity             = 0. * state.ones_row(1)   # a stationary ground tank
    return state


def homogeneous_pressure_rise_rate(fuel, total_mass, volume, heat_rate, pressure_kpa):
    """Closed, rigid tank of saturated liquid and vapor in equilibrium: dP/dt = (dP_sat/dT) Q / (dU/dT) at fixed
    mass and volume, with the mixture energy from the saturation tables. Returns kPa/h."""
    def internal_energy(T):
        v_l = 1. / fuel.cryogen_properties(T, "Density (kg/m3)", phase='liquid')
        v_g = 1. / fuel.cryogen_properties(T, "Density (kg/m3)", phase='vapor')
        u_l = fuel.cryogen_properties(T, "Internal Energy (kJ/kg)", phase='liquid') * 1e3
        u_g = fuel.cryogen_properties(T, "Internal Energy (kJ/kg)", phase='vapor') * 1e3
        quality = (volume / total_mass - v_l) / (v_g - v_l)
        return total_mass * (u_l + quality * (u_g - u_l))

    T  = float(fuel.saturation_temperature(np.array([pressure_kpa / 1e3]))[0])
    dT = 0.01
    dU_dT    = (internal_energy(T + dT) - internal_energy(T - dT)) / (2 * dT)
    dPsat_dT = (fuel.cryogen_properties(T + dT, "Pressure (MPa)", phase='liquid') -
                fuel.cryogen_properties(T - dT, "Pressure (MPa)", phase='liquid')) * 1e6 / (2 * dT)
    return float(dPsat_dT * heat_rate / dU_dT) * 3600. / 1e3


# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def print_comparison(results):
    print('\nK-site LH2 self-pressurization: quasi-steady pressure rise rate [kPa/h]')
    print(f"{'q W/m2':>7} {'fill':>5} {'window kPa':>11} {'measured':>9} {'NASA hom.':>10} {'RCAIDE hom.':>12} {'RCAIDE':>8} {'RCAIDE/meas':>12}")
    for r in results:
        print(f"{r['heat_flux']:7.2f} {r['fill']:5.2f} {r['window'][0]:5.0f}-{r['window'][1]:<5.0f} {r['measured']:9.3f} "
              f"{r['nasa_homogeneous']:10.3f} {r['homogeneous']:12.3f} {r['rcaide']:8.3f} {r['rcaide']/r['measured']:12.2f}")
    return


def check_homogeneous_rate_matches_nasa(results):
    """Same heat input, volume, fill and fluid as the test: the homogeneous rate from RCAIDE's tables reproduces
    NASA's homogeneous rate. This checks the case setup, not the tank model."""
    for r in results:
        error = abs(r['homogeneous'] - r['nasa_homogeneous']) / r['nasa_homogeneous']
        assert error < 0.15, f"q {r['heat_flux']} fill {r['fill']}: homogeneous rate off NASA's by {error:.1%}"
        assert abs(r['applied_flux'] - r['heat_flux']) / r['heat_flux'] < 0.05, 'heat flux not applied as in the test'
        assert r['vented'] < 1e-8, 'the tank vented in a closed self-pressurization test'
    return


def check_energy_conservation(results):
    """The tank's internal energy rises by its heat input; the few percent left are the model's cp form of the
    liquid energy balance on saturated-liquid properties."""
    for r in results:
        print(f"q {r['heat_flux']} fill {r['fill']}: internal energy rise / heat input = {r['energy_ratio']:.3f}")
        assert abs(r['energy_ratio'] - 1.) < 0.05, f"q {r['heat_flux']} fill {r['fill']}: energy not conserved ({r['energy_ratio']:.3f})"
    return


def check_rcaide_rate_near_homogeneous_and_below_measured(results):
    """The two-node model has one well-mixed liquid node, so it cannot hold the warm liquid layer that forms under the
    interface and sets the pressure of a stratified tank. Its rate stays within 10 percent of the homogeneous rate and
    below the measured one: close to the measurement at 0.35 W/m^2, 0.30 to 0.65 of it at 2.0 and 3.5 W/m^2."""
    for r in results:
        assert abs(r['rcaide'] / r['homogeneous'] - 1.) < 0.10, f"q {r['heat_flux']} fill {r['fill']}: not near the homogeneous rate"
        assert r['rcaide'] < 1.10 * r['measured'], f"q {r['heat_flux']} fill {r['fill']}: above the measured rate"
    return


def check_mixer_follows_lin_equation_7():
    """A continuously mixed tank pressurizes at the homogeneous rate times (1 + W_mix / Q_w) (Lin, Van Dresar and
    Hasan, J. Propulsion and Power 20(3), 2004, Eq. 7). A mixer as strong as the heat leak doubles the rate."""
    case        = NASA_CASES[5]                                     # 2.0 W/m^2, 83 percent fill
    without    = run_case(*case)
    heat_leak   = without['applied_flux'] * np.pi * 2.1**2           # about the heat leak of the near-spherical tank
    with_mixer  = run_case(*case, mixer_power=heat_leak)
    ratio       = with_mixer['rcaide'] / without['rcaide']
    print(f"mixer of {heat_leak:.1f} W on a {heat_leak:.1f} W heat leak: pressure rise rate x {ratio:.3f} (Lin Eq. 7: x 2)")
    assert abs(ratio - 2.0) < 0.10, f"mixer heating does not follow Lin et al. Eq. 7 (ratio {ratio:.3f})"
    assert abs(with_mixer['energy_ratio'] - 1.) < 0.05, 'energy not conserved with the mixer on'
    return


def check_regression(results):
    rates = np.array([r['rcaide'] for r in results])
    print('RCAIDE rates:', np.array2string(rates, precision=6, separator=', '))
    if RCAIDE_RATES_TRUTH is not None:
        np.testing.assert_allclose(rates, RCAIDE_RATES_TRUTH, rtol=1e-3)
    return


def plot_rates(results):
    fig, ax = plt.subplots(figsize=(6, 5))
    measured = [r['measured'] for r in results]
    ax.loglog(measured, [r['nasa_homogeneous'] for r in results], 's', mfc='none', color='gray', label='Homogeneous (NASA)')
    ax.loglog(measured, [r['rcaide'] for r in results], 'o', color='C0', label='RCAIDE two-node')
    limits = [0.15, 12]
    ax.plot(limits, limits, 'k--', lw=1, label='Measured')
    ax.set_xlabel('Measured pressure rise rate (kPa/h)')
    ax.set_ylabel('Predicted pressure rise rate (kPa/h)')
    ax.legend()
    fig.tight_layout()
    return


if __name__ == '__main__':
    main()
    plt.show()
