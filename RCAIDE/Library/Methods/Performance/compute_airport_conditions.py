# RCAIDE/Library/Methods/Performance/compute_airport_conditions.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Mission.Common import Results

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  compute_airport_conditions
# ----------------------------------------------------------------------------------------------------------------------
def compute_airport_conditions(analyses=None, altitude=0., delta_ISA=0.):
    """
    The atmosphere at an airport as one row of results, which the performance methods fill in with their answers.

    Parameters
    ----------
    analyses : Analyses
        Analyses of the configuration, with the atmosphere.
    altitude : float, optional
        Airport altitude [m], default 0
    delta_ISA : float, optional
        Temperature offset from ISA conditions [K], default 0

    Returns
    -------
    results : Results
        One row, with freestream.altitude, delta_ISA, pressure, temperature, density, speed_of_sound,
        dynamic_viscosity and gravity set.
    """
    atmosphere  = analyses.atmosphere
    atmo_values = atmosphere.compute_values(altitude, delta_ISA)

    results = Results()
    results.expand_rows(1)
    results.freestream.altitude          = np.array([[altitude]]) * 1.0
    results.freestream.delta_ISA         = np.array([[delta_ISA]]) * 1.0
    results.freestream.pressure          = atmo_values.pressure
    results.freestream.temperature       = atmo_values.temperature
    results.freestream.density           = atmo_values.density
    results.freestream.speed_of_sound    = atmo_values.speed_of_sound
    results.freestream.dynamic_viscosity = atmo_values.dynamic_viscosity
    results.freestream.gravity           = np.array([[atmosphere.planet.sea_level_gravity]])
    return results
