# VnV/Verification/powertrain/test_larminie_current_density.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
import scipy.optimize

import RCAIDE
from RCAIDE.Library.Methods.Powertrain.Converters.Fuel_Cells.Larminie_Model.compute_current_density import (
    compute_current_density, compute_maximum_power_current_density, cell_power, cell_power_slope)

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The current density of a Larminie cell at a power demand. The cell power rises to one maximum and falls, so a
    # demand below the maximum is met at two current densities; the cell runs at the lower one. Checked on the
    # default cell against the power it then delivers, against SciPy's bounded scalar minimizer on the rising branch,
    # and against SciPy's maximum of the power.
    fuel_cell = RCAIDE.Library.Components.Powertrain.Converters.Generic_Fuel_Cell_Stack().fuel_cell
    check_maximum_power(fuel_cell)
    check_demand_met_on_the_rising_branch(fuel_cell)
    check_demand_above_the_maximum(fuel_cell)
    print('test_larminie_current_density passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_maximum_power(fuel_cell, lower=1., upper=12000.):
    peak      = float(compute_maximum_power_current_density(fuel_cell))
    reference = scipy.optimize.minimize_scalar(lambda i: -cell_power(i, fuel_cell), bounds=(lower, upper), method='bounded',
                                               options={'xatol': 1e-10}).x
    assert abs(peak - reference) <= 1e-6 * reference, f"maximum power at {peak} A/m^2 against SciPy's {reference}"
    assert abs(float(cell_power_slope(peak, fuel_cell))) <= 1e-9 * cell_power(peak, fuel_cell), "the slope of the power is not zero at its maximum"
    print(f"  maximum cell power {cell_power(peak, fuel_cell):.4f} W at {peak:.4f} A/m^2, SciPy {reference:.4f} A/m^2")
    return


def check_demand_met_on_the_rising_branch(fuel_cell, lower=1.):
    peak    = float(compute_maximum_power_current_density(fuel_cell))
    demands = cell_power(peak, fuel_cell) * np.linspace(0.05, 0.95, 10)
    density = compute_current_density(fuel_cell, demands)
    assert np.all(density < peak), "a current density lies beyond the maximum power"
    assert np.allclose(cell_power(density, fuel_cell), demands, rtol=1e-12), "the cell does not deliver the power demanded"
    for demand, value in zip(demands, density):
        reference = scipy.optimize.minimize_scalar(lambda i: (cell_power(i, fuel_cell) - demand)**2, bounds=(lower, peak),
                                                   method='bounded', options={'xatol': 1e-10}).x
        assert abs(value - reference) <= 1e-5 * reference, f"{value} A/m^2 against SciPy's {reference} at {demand} W"
    print(f"  ten demands from 5 to 95 percent of the maximum met on the rising branch, equal to SciPy's to 1e-5")
    return


def check_demand_above_the_maximum(fuel_cell):
    peak    = float(compute_maximum_power_current_density(fuel_cell))
    density = compute_current_density(fuel_cell, cell_power(peak, fuel_cell) * np.array([1.0, 1.5, 10.]))
    assert np.allclose(density, peak, rtol=1e-12), f"a demand above the maximum gives {density}, not the maximum-power current density {peak}"
    print('  a demand above the maximum power holds the maximum-power current density')
    return


if __name__ == '__main__':
    main()
