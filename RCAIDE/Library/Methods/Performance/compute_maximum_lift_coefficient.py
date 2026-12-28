# RCAIDE/Library/Methods/Performance/compute_maximum_lift_coefficient.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Performance.compute_airport_conditions import compute_airport_conditions
from RCAIDE.Library.Methods.Aerodynamics.Common.Lift.compute_max_lift_coeff import compute_max_lift_coeff
from RCAIDE.Library.Mission.Common.Pre_Process import geometry_preprocess_routine

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  compute_maximum_lift_coefficient
# ----------------------------------------------------------------------------------------------------------------------
def compute_maximum_lift_coefficient(analyses=None, altitude=0., delta_ISA=0.):
    """
    Estimates the maximum lift coefficient of an aircraft configuration at an airport, from its wings and the
    deflections of its slats and flaps (compute_max_lift_coeff).

    Parameters
    ----------
    analyses : Analyses
        Analyses of the configuration, with the atmosphere and the aerodynamics. Their vehicle is the configuration.
    altitude : float, optional
        Airport altitude [m], default 0
    delta_ISA : float, optional
        Temperature offset from ISA conditions [K], default 0

    Returns
    -------
    results : Conditions
        One row at the airport, with
        maximum_lift_coefficient : ndarray
            Maximum lift coefficient of the configuration, on the vehicle's reference area [unitless]

    Notes
    -----
    **Major Assumptions**
        * The Reynolds number of the estimate is taken at 90 KTAS at the airport (ASSUMED, as the field length
          methods have used it)
    """
    # the wing's mean chord, areas and flapped area come from the geometry pre-process
    geometry_preprocess_routine(analyses)

    results                     = compute_airport_conditions(analyses, altitude, delta_ISA)
    results.freestream.velocity = np.array([[90. * Units.knots]])

    state                       = RCAIDE.Framework.Mission.Common.State()
    state.conditions            = results
    maximum_lift_coefficient = compute_max_lift_coeff(state, analyses.aerodynamics.settings, analyses.vehicle)

    results.maximum_lift_coefficient = maximum_lift_coefficient
    return results
