# RCAIDE/Methods/Performance/compute_stall_speed.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE imports 
from RCAIDE.Framework.Core import array_namespace
from RCAIDE.Library.Methods.Performance.compute_maximum_lift_coefficient import compute_maximum_lift_coefficient

#------------------------------------------------------------------------------
# Stall Speed Estimation
#------------------------------------------------------------------------------ 
def compute_stall_speed(analyses=None, altitude=0., delta_ISA=0., weight=None):
    r"""
    Calculates the stall speed of an aircraft configuration at an altitude, from its estimated maximum lift
    coefficient (compute_maximum_lift_coefficient).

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
    results : Conditions
        One row at the altitude, with
        stall_speed : ndarray
            Stall speed [m/s]
        maximum_lift_coefficient : ndarray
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
    RCAIDE.Library.Methods.Performance.compute_take_off_field_length
    """
    
    vehicle    = analyses.vehicle
    if weight is None:
        weight = vehicle.mass_properties.takeoff

    results    = compute_maximum_lift_coefficient(analyses, altitude, delta_ISA)
    density    = results.freestream.density
    gravity    = results.freestream.gravity
    CL_max     = results.maximum_lift_coefficient

    xp                           = array_namespace(weight, density, CL_max, vehicle.reference_area)
    results.weights.vehicle.mass = xp.reshape(xp.asarray(weight, dtype=float), (1, 1))
    results.stall_speed          = xp.sqrt((2. * weight * gravity) / (density * vehicle.reference_area * CL_max))
    results.freestream.velocity  = results.stall_speed
    return results
