# VnV/Verification/powertrain/test_air_cooled_performance.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Methods.Powertrain.Converters.Air_Cooled.air_cooled_performance import air_cooled_performance

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # Heat removed from an air-cooled battery module, modeled as a staggered tube bank in cross flow. The reference is
    # the correlation written out here from Clarke and Alonso, "Lithium-Ion Battery Modeling for Aerospace
    # Applications", Journal of Aircraft 58(6), 2021 (after Zukauskas, and Incropera et al. Chapter 7): the Nusselt
    # number with the wall Prandtl number at the cell surface, the temperature difference at the outlet from the
    # exponential decay along the bank, and the log-mean temperature difference, with the wall at the cell temperature.
    # The effectiveness reported is the rise of the air temperature over the most it could rise.
    check_heat_removed(cell_temperature=320.)
    check_heat_removed(cell_temperature=300.)
    check_no_heat_removed_at_ambient_temperature()
    print('test_air_cooled_performance passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_heat_removed(cell_temperature):
    system, module, line, state, air = module_in_air()
    T_cell           = cell_temperature * np.ones((3, 1))
    dT_dt, Q_convec  = air_cooled_performance(system, module, line, 0. * T_cell, T_cell, state)

    # the correlation, written from the reference
    f      = state.conditions.freestream
    D      = module.cell.diameter
    S_T    = module.geometric_configuration.normal_spacing
    S_L    = module.geometric_configuration.parallel_spacing
    N_T    = module.geometric_configuration.normal_count
    N      = N_T * module.geometric_configuration.parallel_count
    S_D    = np.sqrt(S_T**2 + S_L**2)
    V_max  = f.velocity * S_T / (2 * (S_D - D)) if 2 * (S_D - D) < (S_T - D) else f.velocity * S_T / (S_T - D)
    Re     = V_max * D / f.kinematic_viscosity
    C, m   = (0.35 * (S_T / S_L)**0.2, 0.6) if np.all(Re > 1e3) else (0.51, 0.5)
    Pr_w   = air.compute_prandtl_number(T_cell)
    Nu     = C * Re**m * f.prandtl_number**0.36 * (f.prandtl_number / Pr_w)**0.25
    h      = Nu * f.thermal_conductivity / D
    inlet  = T_cell - f.temperature
    outlet = inlet * np.exp(-np.pi * D * N * h / (f.density * f.velocity * N_T * S_T * air.compute_cp(f.temperature, f.pressure)))
    Q      = h * np.pi * D * module.cell.height * N * (inlet - outlet) / np.log(inlet / outlet)

    error = float(np.max(np.abs(Q_convec - Q) / Q))
    print(f"  cell at {cell_temperature:.0f} K in air at {float(f.temperature[0, 0]):.0f} K: heat removed {float(Q_convec[0, 0]):.2f} W, by the correlation {float(Q[0, 0]):.2f} W, relative difference {error:.1e}")
    assert error <= 1e-12, f"heat removed {Q_convec[0, 0]} W against {Q[0, 0]} W by the correlation"

    # the effectiveness is the rise of the air temperature over the most it could rise, 1 - (T_w - T_o)/(T_w - T_i)
    effectiveness = state.conditions.energy.distributors[line.tag][system.tag].effectiveness
    expected      = 1. - outlet / inlet
    assert np.all((effectiveness > 0.) & (effectiveness < 1.)), f"effectiveness {effectiveness[0, 0]} is not between 0 and 1"
    assert np.allclose(effectiveness, expected, rtol=1e-12), f"effectiveness {effectiveness[0, 0]} against {expected[0, 0]}"
    print(f"     effectiveness {float(effectiveness[0, 0]):.4f}, 1 - (T_w - T_o)/(T_w - T_i) = {float(expected[0, 0]):.4f}")
    return


def check_no_heat_removed_at_ambient_temperature():
    system, module, line, state, air = module_in_air()
    T_cell          = state.conditions.freestream.temperature.copy()
    with np.errstate(divide='ignore', invalid='ignore'):
        dT_dt, Q_convec = air_cooled_performance(system, module, line, 0. * T_cell, T_cell, state)
    assert np.all(Q_convec == 0.), f"a cell at the air temperature loses {Q_convec[0, 0]} W"
    print('  a cell at the air temperature loses no heat')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Module
# ----------------------------------------------------------------------------------------------------------------------
def module_in_air():
    """An NMC module of 10 by 20 cells in sea-level air at 15 m/s, three control points."""
    module = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules.Lithium_Ion_NMC()
    module.geometric_configuration.normal_count   = 10
    module.geometric_configuration.parallel_count = 20
    system = RCAIDE.Library.Components.Powertrain.Converters.Air_Cooled_Heat_Aquisition_System()
    line   = Data(tag='coolant_line')
    air    = system.cooling_fluid

    ones        = np.ones((3, 1))
    temperature = 288.15 * ones
    pressure    = 101325. * ones
    state       = Data()
    state.conditions = Data()
    state.conditions.freestream = Data()
    state.conditions.freestream.temperature          = temperature
    state.conditions.freestream.pressure             = pressure
    state.conditions.freestream.density              = air.compute_density(temperature, pressure)
    state.conditions.freestream.velocity             = 15. * ones
    state.conditions.freestream.thermal_conductivity = air.compute_thermal_conductivity(temperature, pressure)
    state.conditions.freestream.prandtl_number       = air.compute_prandtl_number(temperature)
    state.conditions.freestream.kinematic_viscosity  = air.compute_absolute_viscosity(temperature, pressure) / state.conditions.freestream.density
    state.conditions.energy = Data()
    state.conditions.energy.distributors = Data()
    state.conditions.energy.distributors[line.tag] = Data()
    state.conditions.energy.distributors[line.tag][system.tag] = Data()
    return system, module, line, state, air


if __name__ == '__main__':
    main()
