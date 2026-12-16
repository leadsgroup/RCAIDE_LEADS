# RCAIDE/Library/Methods/Powertrain/Converters/Fuel_Cells/Larminie_Model/compute_current_density.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Powertrain.Converters.Fuel_Cells.Larminie_Model.compute_voltage import compute_voltage

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Cell power and its slope
# ----------------------------------------------------------------------------------------------------------------------
def cell_power(current_density, fuel_cell):
    """Power of one cell at a current density [W] (Larminie and Dicks voltage, see compute_voltage)."""
    return compute_voltage(fuel_cell, current_density) * current_density * fuel_cell.interface_area

def cell_power_slope(current_density, fuel_cell):
    """d(cell power)/d(current density) [W m^2/A], from the derivative of compute_voltage."""
    scale = 0.001 / (Units.cm ** 2.)                          # current density of 1 mA/cm^2 [A/m^2]
    r     = fuel_cell.r / (1000 * (Units.cm ** 2))
    i1    = current_density / scale
    dv_di = (-r - fuel_cell.A1 / i1 - fuel_cell.m * fuel_cell.n * np.exp(fuel_cell.n * i1)) / scale
    return fuel_cell.interface_area * (compute_voltage(fuel_cell, current_density) + current_density * dv_di)

def bisect(function, lower, upper, bisections=80):
    """Point where function changes sign from positive to negative on [lower, upper], by bisection. The bracket of
    the current density has a ratio of 1.2e4, so 80 halvings reach its last bit."""
    for iteration in range(bisections):
        middle   = 0.5 * (lower + upper)
        positive = function(middle) > 0.0
        lower    = np.where(positive, middle, lower)
        upper    = np.where(positive, upper, middle)
    return 0.5 * (lower + upper)

# ----------------------------------------------------------------------------------------------------------------------
#  compute_maximum_power_current_density
# ----------------------------------------------------------------------------------------------------------------------
def compute_maximum_power_current_density(fuel_cell, shape_reference=0.0, lower_current_density=0.0001 / (Units.cm ** 2.),
                                          upper_current_density=1.2 / (Units.cm ** 2.)):
    """
    Current density of the cell's maximum power within its bounds.

    The cell power v(i) i A with v = Eoc - r i - A1 ln(i) - m exp(n i) is strictly concave in i
    (P'' = A (-2 r - A1/i - m n exp(n i) (2 + n i)) < 0), so its slope falls through zero once; the maximum is found
    by bisection on the slope, or is a bound where the slope does not change sign.

    Inputs:
       fuel_cell               Larminie fuel cell (r, Eoc, A1, m, n, interface_area)
       shape_reference         array whose shape the result takes (default: a float)
       lower_current_density   lower bound of the current density of a cell [A/m^2]
       upper_current_density   upper bound of the current density of a cell [A/m^2]

    Outputs:
       current density of maximum power [A/m^2]
    """
    lower = lower_current_density + 0 * np.asarray(shape_reference, dtype=float)
    upper = upper_current_density + 0 * np.asarray(shape_reference, dtype=float)
    peak  = bisect(lambda i: cell_power_slope(i, fuel_cell), lower, upper)
    peak  = np.where(cell_power_slope(upper, fuel_cell) >= 0.0, upper, peak)
    return np.where(cell_power_slope(lower, fuel_cell) <= 0.0, lower, peak)

# ----------------------------------------------------------------------------------------------------------------------
#  compute_current_density
# ----------------------------------------------------------------------------------------------------------------------
def compute_current_density(fuel_cell, cell_power_demand, lower_current_density=0.0001 / (Units.cm ** 2.),
                            upper_current_density=1.2 / (Units.cm ** 2.)):
    """
    Current density at which each cell delivers its power demand, on the low-current branch of the power curve.

    Below the maximum power the power rises monotonically with current density from the lower bound, so the demand is
    met at one current density, found by bisection; a demand above the maximum power is held at the maximum-power
    current density, and one below the lower bound's power at the lower bound.

    Inputs:
       fuel_cell               Larminie fuel cell
       cell_power_demand       power demanded of one cell at each control point, 1-D [W]
       lower_current_density   lower bound of the current density of a cell [A/m^2]
       upper_current_density   upper bound of the current density of a cell [A/m^2]

    Outputs:
       current density at each control point [A/m^2]
    """
    peak      = compute_maximum_power_current_density(fuel_cell, cell_power_demand, lower_current_density, upper_current_density)
    lower     = lower_current_density + 0 * peak
    saturated = cell_power_demand >= cell_power(peak, fuel_cell)
    at_lower  = cell_power_demand <= cell_power(lower, fuel_cell)
    matched   = bisect(lambda i: cell_power_demand - cell_power(i, fuel_cell), lower, peak)
    return np.where(saturated, peak, np.where(at_lower, lower, matched))
