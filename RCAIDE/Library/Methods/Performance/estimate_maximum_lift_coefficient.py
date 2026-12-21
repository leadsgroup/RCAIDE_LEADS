# RCAIDE/Library/Methods/Performance/estimate_maximum_lift_coefficient.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core import Data, Units
from RCAIDE.Library.Methods.Aerodynamics.Common.Lift.compute_max_lift_coeff import compute_max_lift_coeff

# ----------------------------------------------------------------------------------------------------------------------
#  estimate_maximum_lift_coefficient
# ----------------------------------------------------------------------------------------------------------------------
def estimate_maximum_lift_coefficient(analyses=None, altitude=0., delta_ISA=0.):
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
    results : Data
        maximum_lift_coefficient : ndarray
            Maximum lift coefficient of the configuration, on the vehicle's reference area [unitless]

    Notes
    -----
    **Major Assumptions**
        * The Reynolds number of the estimate is taken at 90 KTAS at the airport (ASSUMED, as the field length
          methods have used it)
    """
    vehicle     = analyses.vehicle
    atmo_values = analyses.atmosphere.compute_values(altitude, delta_ISA)

    state                                         = RCAIDE.Framework.Mission.Common.State()
    state.conditions                              = RCAIDE.Framework.Mission.Common.Results()
    state.conditions.freestream.density           = atmo_values.density
    state.conditions.freestream.velocity          = 90. * Units.knots
    state.conditions.freestream.dynamic_viscosity = atmo_values.dynamic_viscosity

    maximum_lift_coefficient, induced_drag_high_lift = compute_max_lift_coeff(state, analyses.aerodynamics.settings, vehicle)

    results                          = Data()
    results.maximum_lift_coefficient = maximum_lift_coefficient
    return results
