# VnV/Verification/powertrain/test_lfp_cell_voltage.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules.Lithium_Ion_LFP import load_battery_results
from RCAIDE.Library.Methods.Powertrain.Sources.Batteries.Lithium_Ion_LFP.compute_lfp_cell_performance import compute_lfp_cell_state

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The voltage under load of the LFP cell is read from discharge curves measured at 13 C-rates and 11
    # temperatures. The lookup is checked against the measured curves themselves at the measured rates and
    # temperatures, for a multilinear blend between two measured temperatures, and for the end of a curve: a cell
    # past its cut-off holds the cut-off voltage, where the raw data runs to voltages that are not physical.
    module   = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules.Lithium_Ion_LFP()
    raw_data = load_battery_results()
    check_table_within_cell_limits(module)
    check_measured_curves(module, raw_data)
    check_blend_between_temperatures(module)
    check_cutoff_held(module)
    print('test_lfp_cell_voltage passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_table_within_cell_limits(module, cutoff_voltage=2.0, charge_voltage=3.6):
    values = module.cell.discharge_performance_map.values
    assert np.all(np.isfinite(values)) and values.min() >= cutoff_voltage and values.max() <= charge_voltage, \
           f"table voltages from {values.min()} to {values.max()} V"
    print(f"  table of {values.shape[0]} C-rates, {values.shape[1]} temperatures and {values.shape[2]} capacities: {values.min():.2f} to {values.max():.2f} V")
    return


def check_measured_curves(module, raw_data, cutoff_voltage=2.0, charge_voltage=3.6, lowest_temperature=-10., highest_temperature=60.):
    # at each measured C-rate and temperature, at a tenth and at a half of the capacity the curve reaches in limits.
    # The cell model holds the temperature within -10 to 60 deg C, so the curves measured at -20 deg C are left out.
    capacity = module.cell.nominal_capacity
    largest  = 0.
    for c_rate_key, by_temperature in raw_data.items():
        for temperature_key, data in by_temperature.items():
            if not lowest_temperature <= int(temperature_key.split()[-1]) <= highest_temperature:
                continue
            discharge, voltage = np.asarray(data['discharge'], dtype=float), np.asarray(data['voltage'], dtype=float)
            outside            = (voltage < cutoff_voltage) | (voltage > charge_voltage)
            last               = np.argmax(outside) - 1 if np.any(outside) else len(voltage) - 1
            if last < 2:
                continue
            for fraction in (0.1, 0.5):
                q        = min(fraction * discharge[last], 0.999 * capacity)
                measured = np.interp(q, discharge, voltage)
                computed = voltage_at(module, float(c_rate_key), int(temperature_key.split()[-1]), q)
                largest  = max(largest, abs(computed - measured))
    print(f"  lookup against the measured curves at their own C-rates and temperatures: largest difference {largest:.1e} V")
    assert largest <= 5e-3, f"the lookup differs from a measured curve by {largest} V"
    return


def check_blend_between_temperatures(module):
    c_rates, temperatures, capacities = module.cell.discharge_performance_map.grid
    c_rate, q   = c_rates[3], 0.3 * module.cell.nominal_capacity
    low, high   = temperatures[4], temperatures[5]
    middle      = voltage_at(module, c_rate, 0.5 * (low + high), q)
    expected    = 0.5 * (voltage_at(module, c_rate, low, q) + voltage_at(module, c_rate, high, q))
    assert abs(middle - expected) <= 1e-12, f"{middle} V halfway between two temperatures against the mean {expected} V"
    assert voltage_at(module, c_rate, low, q) != voltage_at(module, c_rate, high, q), "the voltage does not change with temperature"
    print(f"  halfway between {low:.0f} and {high:.0f} deg C the voltage is the mean of the two ({middle:.4f} V)")
    return


def check_cutoff_held(module, cutoff_voltage=2.0):
    c_rates, temperatures, capacities = module.cell.discharge_performance_map.grid
    voltage = voltage_at(module, c_rates[-1], temperatures[1], 0.98 * module.cell.nominal_capacity)
    assert abs(voltage - cutoff_voltage) <= 1e-12, f"{voltage} V at the highest rate, coldest and almost empty, not the cut-off"
    print(f"  at {c_rates[-1]:.0f}C, {temperatures[1]:.0f} deg C and 98 percent discharged the cell holds its cut-off, {voltage:.1f} V")
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Cell
# ----------------------------------------------------------------------------------------------------------------------
def voltage_at(module, c_rate, temperature_celsius, discharged_capacity):
    """Voltage under load from the cell model at a C-rate, a temperature and a discharged capacity [Ah]."""
    capacity = module.cell.nominal_capacity
    SOC      = np.array([[1. - discharged_capacity / capacity]])
    T        = np.array([[temperature_celsius + 273.]])
    I        = np.array([[c_rate * capacity]])
    return float(compute_lfp_cell_state(module, module.cell.discharge_performance_map, SOC, T, I)[0, 0])


if __name__ == '__main__':
    main()
