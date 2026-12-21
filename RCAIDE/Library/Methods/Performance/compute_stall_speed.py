# RCAIDE/Methods/Performance/compute_stall_speed.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE imports 
from RCAIDE.Library.Methods.Performance.estimate_maximum_lift_coefficient import estimate_maximum_lift_coefficient
 
# Pacakge imports 
import numpy as np  

#------------------------------------------------------------------------------
# Stall Speed Estimation
#------------------------------------------------------------------------------ 
def compute_stall_speed(analyses=None, altitude=0., delta_ISA=0., weight=None):
    r"""
    Calculates the stall speed of an aircraft configuration at an altitude, from its estimated maximum lift
    coefficient (estimate_maximum_lift_coefficient).

    Parameters
    ----------
    analyses : Analyses
        Analyses of the configuration, with the atmosphere and the aerodynamics. Their vehicle is the configuration.
    altitude : float, optional
        Flight altitude [m], default 0
    delta_ISA : float, optional
        Temperature offset from ISA conditions [K], default 0
    weight : float, optional
        Vehicle mass at which the stall speed is taken [kg]. If None, the vehicle's takeoff mass.

    Returns
    -------
    results : Results
        One row at the altitude, with
        performance.stall_speed : ndarray
            Stall speed [m/s]
        performance.maximum_lift_coefficient : ndarray
            Maximum lift coefficient of the configuration

    Notes
    -----
    The stall speed is calculated using the standard lift equation solved for velocity:

    .. math::
        V_{stall} = \sqrt{\frac{2W}{\rho S C_{L_{max}}}}

    where:
        * W = mg (vehicle weight)
        * ρ = air density at altitude
        * S = reference area
        * CL_max = maximum lift coefficient

    **Major Assumptions**
        * Steady, level flight
        * Incompressible flow
        * No wind or atmospheric disturbances
        * Rigid aircraft structure

    See Also
    --------
    RCAIDE.Library.Attributes.Atmospheres
    RCAIDE.Library.Methods.Performance.estimate_take_off_field_length
    """
    
    vehicle    = analyses.vehicle
    if weight is None:
        weight = vehicle.mass_properties.takeoff

    results    = estimate_maximum_lift_coefficient(analyses, altitude, delta_ISA)
    density    = results.freestream.density
    gravity    = results.freestream.gravity
    CL_max     = results.performance.maximum_lift_coefficient

    results.weights.vehicle.mass    = np.array([[weight]]) * 1.0
    results.performance.stall_speed = np.sqrt((2. * weight * gravity) / (density * vehicle.reference_area * CL_max))
    results.freestream.velocity     = results.performance.stall_speed
    return results
