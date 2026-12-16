# VnV/Verification/powertrain/test_vapor_table_interpolator.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
import pytest

import RCAIDE
from RCAIDE.Framework.Core.Physical_Constants import UNIVERSAL_GAS_CONSTANT
from RCAIDE.Library.Attributes.Propellants.vapor_table_interpolator import vapor_table_arrays
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank.cryogenic_tank_rates_kernel import (
    VAPOR_COLUMNS, vapor_properties)

# Superheated vapor from the NIST Chemistry WebBook, SRD 69, isothermal properties, default reference state,
# retrieved 2026-12-02: https://webbook.nist.gov/chemistry/fluid/ (parahydrogen ID B5000001, methane ID C74828).
# Columns: T [K], P [MPa], rho [kg/m^3], u [kJ/kg], h [kJ/kg], cv [J/g/K], cp [J/g/K], mu [Pa s], k [W/m/K]
NIST_PARAHYDROGEN = np.array([
    [24.0, 0.10, 1.0741168, 396.13785, 489.23760, 6.2484064, 11.175317, 1.2111882e-06, 0.019574593],
    [29.0, 0.20, 1.8079749, 421.74032, 532.36133, 6.2620435, 11.492820, 1.4832464e-06, 0.024222542],
    [29.0, 0.30, 2.8392389, 413.94852, 519.61064, 6.3398075, 12.385782, 1.4947316e-06, 0.025115722],
    [45.0, 0.30, 1.6724282, 522.82269, 702.20259, 6.2734357, 10.950590, 2.2270522e-06, 0.035353792]])
NIST_METHANE = np.array([
    [130.0, 0.10, 1.5181597, 484.90462, 550.77384, 1.5810195, 2.1459287, 5.0442077e-06, 0.013443804],
    [130.0, 0.30, 4.7916699, 478.59504, 541.20370, 1.6437496, 2.3333208, 5.0135972e-06, 0.013982012],
    [160.0, 0.60, 7.8426033, 522.25819, 598.76339, 1.6238475, 2.3263566, 6.2411686e-06, 0.017781081],
    [160.0, 1.00, 13.965332, 512.62426, 584.23015, 1.6824336, 2.5878233, 6.2797886e-06, 0.018759237]])

NAMES = ("Compressibility", "Internal Energy (kJ/kg)", "Enthalpy (kJ/kg)", "Cv (J/g*K)", "Cp (J/g*K)",
         "Viscosity (Pa*s)", "Therm. Cond. (W/m*K)")


def fuels():
    propellants = RCAIDE.Library.Attributes.Propellants
    return [(propellants.Liquid_Hydrogen(), NIST_PARAHYDROGEN), (propellants.Liquid_Natural_Gas(), NIST_METHANE)]


# ----------------------------------------------------------------------------------------------------------------------
#  Against NIST
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fuel, nist", fuels())
def test_vapor_properties_match_nist(fuel, nist):
    R = UNIVERSAL_GAS_CONSTANT / fuel.molecular_weight
    T, P, rho = nist[:, 0], nist[:, 1] * 1e6, nist[:, 2]
    Z, u, h, cv, cp, mu, k = fuel.vapor_properties(T, rho, NAMES)

    # pressure from the state the tank model carries (temperature and density); 0.05% covers the propellant
    # molecular weights rounded to four digits
    np.testing.assert_allclose(Z * rho * R * T, P, rtol=5e-4)
    np.testing.assert_allclose(u, nist[:, 3], atol=0.05)
    np.testing.assert_allclose(h, nist[:, 4], atol=0.05)
    np.testing.assert_allclose(cv, nist[:, 5], rtol=2e-3)
    np.testing.assert_allclose(cp, nist[:, 6], rtol=2e-3)
    # transport properties come from different correlations in CoolProp and the WebBook
    np.testing.assert_allclose(mu, nist[:, 7], rtol=2.5e-2)
    np.testing.assert_allclose(k, nist[:, 8], rtol=2.5e-2)


def test_saturated_compressibility_misses_superheated_hydrogen():
    """The saturation-line compressibility the tank model used before underpredicts the pressure of a
    superheated hydrogen ullage, by about 28% at 29 K and 0.2 MPa."""
    fuel  = RCAIDE.Library.Attributes.Propellants.Liquid_Hydrogen()
    R     = UNIVERSAL_GAS_CONSTANT / fuel.molecular_weight
    T, P, rho = NIST_PARAHYDROGEN[1, :3]
    P_sat     = fuel.cryogen_properties(T, "Pressure (MPa)", phase='vapor') * 1e6
    rho_sat   = fuel.cryogen_properties(T, "Density (kg/m3)", phase='vapor')
    Z_saturated = P_sat / (rho_sat * R * T)
    assert Z_saturated * rho * R * T / (P * 1e6) == pytest.approx(0.72, abs=0.01)


# ----------------------------------------------------------------------------------------------------------------------
#  Continuity with the saturation table and inside the dome
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fuel, nist", fuels())
def test_saturated_vapor_matches_saturation_table(fuel, nist):
    R    = UNIVERSAL_GAS_CONSTANT / fuel.molecular_weight
    sat  = fuel.saturation_table('vapor')
    # s = 1 is the saturated vapor line only below the table's cap pressure
    keep = sat["Pressure (MPa)"] < fuel.vapor_table()["Cap Pressure (MPa)"]
    T, P_sat, rho_sat, h_sat = (sat[name][keep] for name in ("Temperature (K)", "Pressure (MPa)", "Density (kg/m3)", "Enthalpy (kJ/kg)"))
    Z, h = fuel.vapor_properties(T, rho_sat, ("Compressibility", "Enthalpy (kJ/kg)"))
    np.testing.assert_allclose(Z * rho_sat * R * T, P_sat * 1e6, rtol=5e-4)
    np.testing.assert_allclose(h, h_sat, atol=0.05)

    # denser than saturated vapor: properties hold their saturated values and the pressure rises linearly
    Z_dense, h_dense     = fuel.vapor_properties(T, 1.5 * rho_sat, ("Compressibility", "Enthalpy (kJ/kg)"))
    Z_denser, h_denser   = fuel.vapor_properties(T, 3.0 * rho_sat, ("Compressibility", "Enthalpy (kJ/kg)"))
    np.testing.assert_allclose(Z_denser, Z_dense, rtol=1e-12)
    np.testing.assert_allclose(h_denser, h_dense, rtol=1e-12)
    np.testing.assert_allclose(Z_dense, Z, rtol=1e-6)


@pytest.mark.parametrize("fuel, nist", fuels())
def test_outside_temperature_range_raises(fuel, nist):
    T_lo, T_hi = fuel.vapor_temperature_range()
    with pytest.raises(ValueError):
        fuel.vapor_properties(T_hi + 1.0, 1.0, ("Compressibility",))
    with pytest.raises(ValueError):
        fuel.vapor_properties(T_lo - 1.0, 1.0, ("Compressibility",))


# ----------------------------------------------------------------------------------------------------------------------
#  Compiled scalar lookup against the propellant's interpolator
# ----------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fuel, nist", fuels())
@pytest.mark.parametrize("compiled", [True, False])
def test_kernel_lookup_matches_interpolator(fuel, nist, compiled):
    lookup     = vapor_properties if compiled else getattr(vapor_properties, 'py_func', vapor_properties)
    arrays     = vapor_table_arrays(fuel.vapor_table(), VAPOR_COLUMNS)
    T_lo, T_hi = fuel.vapor_temperature_range()
    rng        = np.random.default_rng(0)
    for T, rho in zip(rng.uniform(T_lo, T_hi, 50), 10**rng.uniform(-3, 2, 50)):
        expected = [v.item() for v in fuel.vapor_properties(T, rho, VAPOR_COLUMNS)]
        np.testing.assert_allclose(lookup(T, rho, *arrays), expected, rtol=1e-13)
