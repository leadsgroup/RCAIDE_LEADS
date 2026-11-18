# RCAIDE/Library/Methods/Powertrain/Propulsors/Common/offdesign_matching_terms.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import array_namespace

# ----------------------------------------------------------------------------------------------------------------------
#  Pieces of the gas turbine matching equations on NumPy or JAX, as in the compiled kernels, with branches as where
# ----------------------------------------------------------------------------------------------------------------------
def mass_flow_parameter(mach_number, gamma, gas_constant, xp):
    """Mass flow parameter of a stream at a Mach number."""
    return xp.sqrt(gamma / gas_constant) * mach_number * (1 + (gamma - 1) / 2 * mach_number ** 2) ** (-(gamma + 1) / (2 * (gamma - 1)))

def nozzle_state(pressure_ratio, gamma, xp):
    """Exit static-to-ambient pressure ratio and exit Mach number of a nozzle: no flow, subsonic or choked."""
    critical_ratio = ((gamma + 1) / 2) ** (gamma / (gamma - 1))
    subsonic_mach  = xp.sqrt(2 / (gamma - 1) * (xp.maximum(pressure_ratio, 1.0) ** ((gamma - 1) / gamma) - 1))
    exit_ratio     = xp.where(pressure_ratio < critical_ratio, 1.0, pressure_ratio / critical_ratio)
    exit_mach      = xp.where(pressure_ratio < 1.0, 0.0, xp.where(pressure_ratio < critical_ratio, subsonic_mach, 1.0))
    return exit_ratio, exit_mach

def constant_efficiency_pressure_ratio(temperature_ratio, efficiency, gamma, xp):
    """Compressor pressure ratio from its temperature ratio at constant efficiency."""
    return xp.maximum(1 + efficiency * (temperature_ratio - 1), 1e-6) ** (gamma / (gamma - 1))

def exit_area(mass_flow_rate, static_pressure, static_temperature, gas_constant, gamma, mach_number, xp):
    """Nozzle exit area passing a mass flow at its exit state; a zero Mach number is replaced to keep it finite."""
    mach_number = xp.where(mach_number > 0, mach_number, 1.0)
    stagnation_pressure    = static_pressure * (1 + (gamma - 1) / 2 * mach_number ** 2) ** (gamma / (gamma - 1))
    stagnation_temperature = static_temperature * (1 + (gamma - 1) / 2 * mach_number ** 2)
    return mass_flow_rate * xp.sqrt(stagnation_temperature) / (stagnation_pressure * mass_flow_parameter(mach_number, gamma, gas_constant, xp))

def flight_terms(M0, T0, Tt4, d, xp):
    """Ram, inlet and burner terms set by the flight condition and the combustor exit temperature."""
    tau_r      = 1 + (d['gamma_c'] - 1) / 2 * M0 ** 2
    pi_r       = tau_r ** (d['gamma_c'] / (d['gamma_c'] - 1))
    supersonic = M0 > 1
    eta_r      = xp.where(supersonic, 1 - 0.075 * xp.where(supersonic, M0 - 1, 1.0) ** 1.35, 1.0)
    pi_d       = d['pi_dmax'] * eta_r
    tau_lambda = d['cpt'] * Tt4 / (d['cpc'] * T0)
    return tau_r, pi_r, pi_d, tau_lambda

def reference_terms(d, r):
    """flight_terms at the reference point (inputs themselves when the design is a JAX input)."""
    return flight_terms(r['M0'], r['T0'], r['Tt4'], d, array_namespace(r['M0'], d['gamma_c']))
