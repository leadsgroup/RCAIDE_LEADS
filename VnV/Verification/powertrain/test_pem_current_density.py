# VnV/Verification/powertrain/test_pem_current_density.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
import scipy.optimize

import RCAIDE
from RCAIDE.Library.Methods.Powertrain.Converters.Fuel_Cells.Common.design_fuel_cell import design_fuel_cell
from RCAIDE.Library.Methods.Powertrain.Converters.Fuel_Cells.Proton_Exchange_Membrane.compute_fuel_cell_performance import (
    compute_current_density, evaluate_PEM, calculate_P_O2, calculate_limiting_current_density_LT, calculate_limiting_current_density_HT)

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The current density of a PEM cell at a net power demand. The net power rises to one maximum below the limiting
    # current density and then falls, so the cell runs on the rising side, and a demand above the maximum is held at
    # the maximum. Checked on the default low-temperature cell at sea level: the maximum against the largest net
    # power on a fine grid, and the demand against SciPy's Brent root finder on the rising side.
    stack, conditions, floor, ceiling = cell_at_sea_level()
    peak = check_maximum_net_power(stack, conditions, floor, ceiling)
    check_demand_met_on_the_rising_side(stack, conditions, floor, ceiling, peak)
    check_demand_above_the_maximum(stack, conditions, floor, ceiling, peak)
    print('test_pem_current_density passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_maximum_net_power(stack, conditions, floor, ceiling, grid_points=400001):
    # the reference is the largest net power on a fine grid of the bracket
    peak      = float(compute_current_density(stack, conditions, np.array([1e12]), floor, ceiling)[0])
    grid      = np.linspace(float(floor[0]), float(ceiling[0]), grid_points)
    with np.errstate(all='ignore'):
        powers = evaluate_PEM(stack, conditions_for(stack, conditions, grid_points), grid).net_power
    best      = int(np.nanargmax(powers))
    power     = net_power(stack, conditions, peak)
    spacing   = grid[1] - grid[0]
    print(f"  maximum net power {power:.6f} W at {peak:.6f} A/cm^2; largest on a grid of {grid_points} points {powers[best]:.6f} W at {grid[best]:.6f} A/cm^2")
    assert power >= powers[best] and power - powers[best] <= 1e-6 * power, f"maximum net power {power} W against {powers[best]} W on the grid"
    assert abs(peak - grid[best]) <= spacing, f"maximum at {peak} A/cm^2 against {grid[best]} on the grid"
    return peak


def check_demand_met_on_the_rising_side(stack, conditions, floor, ceiling, peak):
    maximum = net_power(stack, conditions, peak)
    largest = 0.
    for fraction in (0.1, 0.3, 0.5, 0.7, 0.9, 0.99):
        demand    = fraction * maximum
        density   = float(compute_current_density(stack, conditions, np.array([demand]), floor, ceiling)[0])
        reference = scipy.optimize.brentq(lambda i: net_power(stack, conditions, i) - demand, float(floor[0]), peak, xtol=1e-14, rtol=1e-14)
        assert density < peak, f"{density} A/cm^2 lies beyond the maximum net power at {peak}"
        assert abs(net_power(stack, conditions, density) - demand) <= 1e-9 * demand, f"the cell does not deliver {demand} W"
        largest = max(largest, abs(density - reference) / reference)
    print(f"  six demands from 10 to 99 percent of the maximum met on the rising side, equal to SciPy's root to {largest:.1e}")
    assert largest <= 1e-8, f"current density differs from SciPy's root by {largest}"
    return


def check_demand_above_the_maximum(stack, conditions, floor, ceiling, peak):
    maximum = net_power(stack, conditions, peak)
    density = float(compute_current_density(stack, conditions, np.array([3. * maximum]), floor, ceiling)[0])
    at_end  = net_power(stack, conditions, float(ceiling[0]))
    assert density == peak, f"a demand above the maximum gives {density} A/cm^2, not the maximum-power current density {peak}"
    assert maximum > at_end, "the net power at the end of the bracket is not below the maximum"
    print(f"  a demand above the maximum holds the maximum, {maximum:.3f} W; at the end of the bracket the cell gives {at_end:.3f} W")
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Cell
# ----------------------------------------------------------------------------------------------------------------------
def cell_at_sea_level():
    """The default PEM stack, designed, with its conditions at sea level, one control point, and the current density bracket of
    compute_fuel_cell_performance: from 1e-6 A/cm^2 to 0.999 of the limiting current density."""
    stack      = RCAIDE.Library.Components.Powertrain.Converters.Proton_Exchange_Membrane_Fuel_Cell()
    fuel_cell  = stack.fuel_cell
    # the design sets the rated current density, which scales the pressure drops of the stack and the humidifier
    design_fuel_cell(stack)
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976().compute_values(0.)
    segment    = RCAIDE.Framework.Mission.Segments.Segment()
    segment.state.conditions = RCAIDE.Framework.Mission.Common.Results()
    stack.append_operating_conditions(segment)
    conditions = segment.state.conditions.energy.converters[stack.tag]
    conditions.stagnation_temperature[0, 0] = atmosphere.temperature[0, 0]
    conditions.stagnation_pressure[0, 0]    = atmosphere.pressure[0, 0]
    conditions.stack_temperature[0, 0]      = fuel_cell.stack_temperature

    stack_temperature = conditions.stack_temperature[:, 0]
    limit   = calculate_limiting_current_density_LT if fuel_cell.type == "LT" else calculate_limiting_current_density_HT
    P_O2    = calculate_P_O2(stack, fuel_cell.rated_air_pressure, stack_temperature, fuel_cell.oxygen_relative_humidity, fuel_cell.air_excess_ratio, 0., 0.)
    ceiling = 0.999 * limit(stack, stack_temperature, P_O2, fuel_cell.oxygen_relative_humidity, fuel_cell.air_excess_ratio, 0., 0.) * np.ones(1)
    return stack, conditions, 1e-6 + 0. * ceiling, ceiling


def conditions_for(stack, conditions, points):
    """The conditions of the one control point repeated over a number of points."""
    segment = RCAIDE.Framework.Mission.Segments.Segment()
    segment.state.conditions = RCAIDE.Framework.Mission.Common.Results()
    segment.state.numerics.number_of_control_points = points
    segment.state.conditions.expand_rows(points)
    stack.append_operating_conditions(segment)
    repeated = segment.state.conditions.energy.converters[stack.tag]
    for name in ('stagnation_temperature', 'stagnation_pressure', 'stack_temperature', 'degradation'):
        repeated[name] = conditions[name][0, 0] * np.ones((points, 1))
    return repeated


def net_power(stack, conditions, current_density):
    return float(evaluate_PEM(stack, conditions, np.array([current_density])).net_power[0])


if __name__ == '__main__':
    main()
