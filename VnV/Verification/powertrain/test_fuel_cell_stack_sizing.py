# VnV/Verification/powertrain/test_fuel_cell_stack_sizing.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import io
import contextlib
import numpy as np

import RCAIDE
from RCAIDE.Library.Methods.Powertrain.Converters.Fuel_Cells.Common.design_fuel_cell import design_fuel_cell

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A fuel cell stack given a design voltage and a design power is sized from them, for the Larminie model and
    # for the PEM model alike: cells in series to reach the voltage, strings in parallel to reach the power, each
    # rounded up. The stack must then deliver at least its design point, and not more than one string and one cell
    # above it. A stack given by its cell counts keeps them.
    converters = RCAIDE.Library.Components.Powertrain.Converters
    for stack_type in (converters.Generic_Fuel_Cell_Stack, converters.Proton_Exchange_Membrane_Fuel_Cell):
        check_sized_from_design_point(stack_type, design_voltage=509., design_power=1.65e6)
        check_cell_counts_kept(stack_type)
    print('test_fuel_cell_stack_sizing passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_sized_from_design_point(stack_type, design_voltage, design_power):
    stack = stack_type()
    stack.design_voltage, stack.design_power = design_voltage, design_power
    with contextlib.redirect_stdout(io.StringIO()):
        design_fuel_cell(stack)
    series, parallel = stack.electrical_configuration.series, stack.electrical_configuration.parallel
    cell_voltage     = stack.maximum_voltage / series
    cell_power       = stack.maximum_power / (series * parallel)
    assert design_voltage <= stack.maximum_voltage < design_voltage + cell_voltage, f"{stack_type.__name__}: {stack.maximum_voltage} V for a design voltage of {design_voltage} V"
    assert design_power <= stack.maximum_power < design_power + series * cell_power, f"{stack_type.__name__}: {stack.maximum_power} W for a design power of {design_power} W"
    print(f"  {stack_type.__name__}: {series} cells in series by {parallel} in parallel, {stack.maximum_voltage:.1f} V and {stack.maximum_power / 1e6:.3f} MW "
          f"for {design_voltage:.0f} V and {design_power / 1e6:.2f} MW")
    return


def check_cell_counts_kept(stack_type):
    stack = stack_type()
    stack.electrical_configuration.series, stack.electrical_configuration.parallel = 12, 3
    stack.geometric_configuration.normal_count, stack.geometric_configuration.parallel_count = 12, 3
    with contextlib.redirect_stdout(io.StringIO()):
        design_fuel_cell(stack)
    assert (stack.electrical_configuration.series, stack.electrical_configuration.parallel) == (12, 3), f"{stack_type.__name__}: the cell counts given were changed"
    return


if __name__ == '__main__':
    main()
