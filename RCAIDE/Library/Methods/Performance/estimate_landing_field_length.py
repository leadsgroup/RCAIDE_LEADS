# RCAIDE/Library/Methods/Performance/estimate_landing_field_length.py
#
# Created:  Jun 2014, T. Orra, C. Ilario, Celso, 
# Modified: Apr 2015, M. Vegh 
#           Jan 2016, E. Botero 
#           Mar 2020, M. Clarke
#           Jul 2020, E. Botero 

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import  RCAIDE
from   RCAIDE.Framework.Core import Data, Units
from   RCAIDE.Library.Methods.Performance.estimate_maximum_lift_coefficient import estimate_maximum_lift_coefficient
from   RCAIDE.Library.Methods.Performance.compute_airport_conditions import compute_airport_conditions
from RCAIDE.Library.Mission.Common.Pre_Process  import geometry_preprocess_routine 

import numpy as np

# ----------------------------------------------------------------------
#  Compute field length required for landing
# ----------------------------------------------------------------------
def estimate_landing_field_length(analyses = None, altitude=0, delta_ISA=0):
    r"""
    Computes the landing field length required for a given vehicle configuration at specified airport conditions.

    Parameters
    ----------
    vehicle : Vehicle
        The vehicle instance containing:
            - mass_properties.landing : float
                Landing weight [kg]
            - reference_area : float
                Wing reference area [m^2]
            - maximum_lift_coefficient : float, optional
                Maximum lift coefficient if pre-computed
            - flight_envelope.Vref_VS_ratio : float
                Ratio of approach to stall speed, default 1.23
    analyses : Analyses
        Container with aerodynamic analyses for computing maximum lift coefficient
    altitude : float, optional
        Airport altitude [ft], default 0
    delta_ISA : float, optional
        Temperature offset from ISA conditions [K], default 0

    Returns
    -------
    results : Results
        One row: the airport, the aircraft at its reference landing speed, and
        performance.field_length : ndarray
            Required landing field length [m]
        performance.stall_speed, performance.maximum_lift_coefficient : ndarray
            Stall speed [m/s] and maximum lift coefficient of the configuration

    Notes
    -----
    The landing distance is computed using a semi-empirical approach:

    .. math::
        LFL = k_1 + k_2 V_{ref}^2

    where:
      * k₁ = 250 (constant)
      * k₂ = 2.485/g for two-wheel trucks
      * Vref = 1.23 * Vstall (default)

    **Major Assumptions**
      * Two-wheel truck landing gear configuration
      * Sea level standard atmospheric conditions unless specified
      * Standard approach speed ratio (1.23 × stall speed)
      * No wind conditions

    **Theory**
    The stall speed is computed as:

    .. math::
        V_{stall} = \sqrt{\frac{2W}{\rho S C_{L_{max}}}}

    References
    ----------
    [1] Torenbeek, E. (2013). Advanced Aircraft Design: Conceptual Design, Analysis and Optimization of Subsonic Civil Airplanes. Equation 9.25.

    See Also
    --------
    RCAIDE.Library.Methods.Aerodynamics.Common.Lift.compute_max_lift_coeff
    """            

    if not isinstance(analyses, RCAIDE.Framework.Analyses.Analysis.Container):
        raise AttributeError('RCAIDE analyses must be defined')
    #------------------------------------------------------------------------   
    # Preprocess Geometry 
    #------------------------------------------------------------------------ 
    geometry_preprocess_routine(analyses) 
   
    #------------------------------------------------------------------------ 
    # Unpack
    #------------------------------------------------------------------------ 
    delta_ISA       = delta_ISA
    vehicle         = analyses.vehicle
    weight          = vehicle.mass_properties.landing
    reference_area  = vehicle.reference_area
    Vref_VS_ratio   = vehicle.flight_envelope.Vref_VS_ratio
        
    #------------------------------------------------------------------------ 
    # Computing atmospheric conditions
    #------------------------------------------------------------------------ 
    atmo              = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    atmo_values       = atmo.compute_values(altitude,delta_ISA) 
    p                 = atmo_values.pressure
    T                 = atmo_values.temperature
    rho               = atmo_values.density
    a                 = atmo_values.speed_of_sound
    mu                = atmo_values.dynamic_viscosity
    sea_level_gravity = atmo.planet.sea_level_gravity
   
    #------------------------------------------------------------------------ 
    # Determining vehicle maximum lift coefficient
    #------------------------------------------------------------------------ 
    maximum_lift_coefficient = estimate_maximum_lift_coefficient(analyses, altitude, delta_ISA).performance.maximum_lift_coefficient

    #------------------------------------------------------------------------ 
    # Computing speeds (Vs, Vref)
    #------------------------------------------------------------------------ 
    stall_speed  = (2 * weight * sea_level_gravity / (rho * reference_area * maximum_lift_coefficient)) ** 0.5
    Vref         = stall_speed * Vref_VS_ratio
    
    #------------------------------------------------------------------------ 
    # Computing landing distance, according to Torenbeek equation
    #     Landing Field Length = k1 + k2 * Vref**2
    #------------------------------------------------------------------------ 

    # Defining landing distance equation coefficients 
    landing_constants    = np.zeros(3)
    landing_constants[0] = 250.
    landing_constants[1] =   0.
    landing_constants[2] =  2.485  / sea_level_gravity  # Two-wheels truck : [ (1.56 / 0.40 + 1.07) / (2*sea_level_gravity) ]
    
    # Calculating landing field length
    landing_field_length = 0.
    for idx,constant in enumerate(landing_constants):
        landing_field_length += constant * Vref**idx
    
    # return
    results                                      = compute_airport_conditions(analyses, altitude, delta_ISA)
    results.freestream.velocity                  = Vref
    results.weights.vehicle.mass                 = np.array([[weight]]) * 1.0
    results.performance.field_length             = landing_field_length
    results.performance.stall_speed              = stall_speed
    results.performance.maximum_lift_coefficient = maximum_lift_coefficient
    return results
