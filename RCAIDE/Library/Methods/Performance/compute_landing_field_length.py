# RCAIDE/Library/Methods/Performance/compute_landing_field_length.py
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
from   RCAIDE.Library.Methods.Performance.compute_stall_speed import compute_stall_speed
from RCAIDE.Library.Mission.Common.Pre_Process  import geometry_preprocess_routine 

# ----------------------------------------------------------------------
#  Compute field length required for landing
# ----------------------------------------------------------------------
def compute_landing_field_length(analyses = None, altitude=0, delta_ISA=0):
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
    results : Conditions
        One row: the airport, the aircraft at its reference landing speed, and
        field_length : ndarray
            Required landing field length [m]
        stall_speed, maximum_lift_coefficient : ndarray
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
    # Stall speed at the landing mass
    #------------------------------------------------------------------------ 
    vehicle = analyses.vehicle
    results = compute_stall_speed(analyses, altitude, delta_ISA, vehicle.mass_properties.landing)

    #------------------------------------------------------------------------ 
    # Landing distance, according to Torenbeek equation: Landing Field Length = k1 + k2 * Vref**2
    #------------------------------------------------------------------------ 
    Vref = results.stall_speed * vehicle.flight_envelope.Vref_VS_ratio
    k1   = 250.
    k2   = 2.485 / results.freestream.gravity  # Two-wheels truck : [ (1.56 / 0.40 + 1.07) / (2*sea_level_gravity) ]

    results.freestream.velocity = Vref
    results.field_length        = k1 + k2 * Vref**2
    return results
