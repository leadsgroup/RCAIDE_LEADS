# scripts/generate_cryogen_property_tables.py
#
# Created: Dec 2026, M. Clarke

"""
Writes the cryogen property tables bundled with RCAIDE's propellants from the reference equations of state
(CoolProp; Leachman et al. 2009 for para-hydrogen, Setzmann & Wagner 1991 for methane):

    H2_properties.res          saturated liquid and vapor of para-hydrogen, 15 to 32.9 K
    H2_vapor_properties.res    real-gas ullage vapor of para-hydrogen over (temperature, density ratio)
    LNG_vapor_properties.res   real-gas ullage vapor of methane over (temperature, density ratio)

The vapor tables are indexed by temperature T and the density ratio s = rho / rho_ref(T). Below the
saturation temperature of the cap pressure, rho_ref is the saturated vapor density, so s = 1 is the
saturated vapor line. Above it, rho_ref is the density on the cap isobar. CoolProp is only needed to
run this script, not to run RCAIDE.

Run from the repository root:  python scripts/generate_cryogen_property_tables.py
"""

import json
import os
import numpy as np
import CoolProp
import CoolProp.CoolProp as CP

PROPELLANT_DIRECTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'RCAIDE', 'Library', 'Attributes', 'Propellants')


def main():
    write_saturation_table('ParaHydrogen', list(np.arange(15.0, 33.0, 1.0)) + [32.9], 'H2_properties.res')

    hydrogen_temperatures = np.concatenate([np.arange(15.0, 60.0, 0.25), np.arange(60.0, 200.01, 1.0)])
    write_vapor_table('ParaHydrogen', hydrogen_temperatures, 1.0e6, 'H2_vapor_properties.res')

    methane_temperatures = np.arange(91.0, 300.01, 1.0)
    write_vapor_table('Methane', methane_temperatures, 2.0e6, 'LNG_vapor_properties.res')
    return


def write_saturation_table(fluid, temperatures, file_name):
    """Saturated liquid rows then saturated vapor rows, in the column layout of the NIST WebBook."""
    table = {name: [] for name in ("Temperature (K)", "Pressure (MPa)", "Density (kg/m3)", "Volume (m3/kg)",
                                   "Internal Energy (kJ/kg)", "Enthalpy (kJ/kg)", "Entropy (J/g*K)", "Cv (J/g*K)",
                                   "Cp (J/g*K)", "Sound Spd. (m/s)", "Joule-Thomson (K/MPa)", "Viscosity (Pa*s)",
                                   "Therm. Cond. (W/m*K)", "Phase")}
    for phase, quality in (('liquid', 0), ('vapor', 1)):
        for T in temperatures:
            density = CP.PropsSI('D', 'T', T, 'Q', quality, fluid)
            table["Temperature (K)"].append(float(T))
            table["Pressure (MPa)"].append(CP.PropsSI('P', 'T', T, 'Q', quality, fluid) * 1e-6)
            table["Density (kg/m3)"].append(density)
            table["Volume (m3/kg)"].append(1.0 / density)
            table["Internal Energy (kJ/kg)"].append(CP.PropsSI('Umass', 'T', T, 'Q', quality, fluid) * 1e-3)
            table["Enthalpy (kJ/kg)"].append(CP.PropsSI('Hmass', 'T', T, 'Q', quality, fluid) * 1e-3)
            table["Entropy (J/g*K)"].append(CP.PropsSI('Smass', 'T', T, 'Q', quality, fluid) * 1e-3)
            table["Cv (J/g*K)"].append(CP.PropsSI('Cvmass', 'T', T, 'Q', quality, fluid) * 1e-3)
            table["Cp (J/g*K)"].append(CP.PropsSI('Cpmass', 'T', T, 'Q', quality, fluid) * 1e-3)
            table["Sound Spd. (m/s)"].append(CP.PropsSI('A', 'T', T, 'Q', quality, fluid))
            # Joule-Thomson coefficient (dT/dP at constant enthalpy), K/Pa to K/MPa
            table["Joule-Thomson (K/MPa)"].append(CP.PropsSI('d(T)/d(P)|Hmass', 'T', T, 'Q', quality, fluid) * 1e6)
            table["Viscosity (Pa*s)"].append(CP.PropsSI('V', 'T', T, 'Q', quality, fluid))
            table["Therm. Cond. (W/m*K)"].append(CP.PropsSI('L', 'T', T, 'Q', quality, fluid))
            table["Phase"].append(phase)
    save(table, fluid, file_name)
    return


def write_vapor_table(fluid, temperatures, cap_pressure, file_name):
    """Real-gas vapor properties on a (temperature, density ratio) grid; s = 1 is saturated vapor (or the cap isobar)."""
    density_ratios = np.concatenate([[1e-3], np.arange(0.05, 1.0001, 0.05)])
    cap_temperature = CP.PropsSI('T', 'P', cap_pressure, 'Q', 1, fluid)

    # Each entry: table name, CoolProp output, scale to the saturation table's units
    columns = (("Compressibility", 'Z', 1.0),
               ("Cp (J/g*K)", 'Cpmass', 1e-3),
               ("Cv (J/g*K)", 'Cvmass', 1e-3),
               ("Viscosity (Pa*s)", 'V', 1.0),
               ("Therm. Cond. (W/m*K)", 'L', 1.0),
               ("Enthalpy (kJ/kg)", 'Hmass', 1e-3),
               ("Internal Energy (kJ/kg)", 'Umass', 1e-3))

    table = {"Temperature (K)": [float(T) for T in temperatures],
             "Density Ratio": [float(s) for s in density_ratios],
             "Reference Density (kg/m3)": [],
             "Cap Pressure (MPa)": cap_pressure * 1e-6}
    for name, _, _ in columns:
        table[name] = []

    for T in temperatures:
        if T <= cap_temperature:
            reference_density = CP.PropsSI('D', 'T', T, 'Q', 1, fluid)
        else:
            reference_density = CP.PropsSI('D', 'T', T, 'P', cap_pressure, fluid)
        table["Reference Density (kg/m3)"].append(reference_density)

        rows = {name: [] for name, _, _ in columns}
        for s in density_ratios:
            for name, output, scale in columns:
                if s < 1.0:
                    value = CP.PropsSI(output, 'T', T, 'D', s * reference_density, fluid)
                elif T <= cap_temperature:
                    # saturated vapor side of the dome, not the two-phase value at this density
                    value = CP.PropsSI(output, 'T', T, 'Q', 1, fluid)
                else:
                    value = CP.PropsSI(output, 'T', T, 'P', cap_pressure, fluid)
                rows[name].append(value * scale)
        for name, _, _ in columns:
            table[name].append(rows[name])
    save(table, fluid, file_name)
    return


def save(table, fluid, file_name):
    path = os.path.join(PROPELLANT_DIRECTORY, file_name)
    with open(path, 'w') as f:
        json.dump(table, f, indent=1)
    print(f"wrote {os.path.normpath(path)} ({fluid}, CoolProp {CoolProp.__version__})")
    return


if __name__ == '__main__':
    main()
