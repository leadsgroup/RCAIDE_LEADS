# RCAIDE/Library/Missions/Segments/Descent/Constant_CAS_Constant_Rate.py
# 
# 
# Created:  Jul 2023, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------  
#  IMPORT 
# ---------------------------------------------------------------------------------------------------------------------- 
# RCAIDE imports 
import RCAIDE
from RCAIDE.Framework.Core import Units

# package imports 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace

# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------  
def initialize_conditions(segment):
    """
    Initializes conditions for constant calibrated air speed descent at fixed rate

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - descent_rate : float
                Rate of descent [m/s]
            - calibrated_air_speed : float
                Calibrated air speed to maintain [m/s]
            - altitude_start : float
                Initial altitude [m]
            - altitude_end : float
                Final altitude [m]
            - sideslip_angle : float
                Aircraft sideslip angle [rad]
            - temperature_deviation : float
                Temperature offset from standard day [K]
            - state:
                numerics.dimensionless.control_points : array
                    Discretization points [-]
                conditions : Data
                    State conditions container
            - analyses:
                atmosphere : Model
                    Atmospheric model for property calculations
    
    Returns
    -------
    None

    Notes
    -----
    This function sets up the initial conditions for a descent segment with constant
    calibrated air speed (CAS) and constant descent rate. It handles the conversion
    between CAS and true air speed accounting for pressure and density variations
    with altitude. Updates segment conditions directly with velocity_vector [m/s], altitude [m],
    and position_vector [m].

    **Calculation Process**
        1. Discretize altitude profile
        2. Get atmospheric properties at each altitude
        3. Convert CAS to true air speed using:
            - Pressure ratio (δ)
            - Compressibility effects
            - Equivalent air speed (EAS) conversion
        4. Decompose velocity into components using:
            - Fixed descent rate
            - Sideslip angle
            - Computed true air speed

    **Major Assumptions**
        * Constant calibrated air speed
        * Constant descent rate
        * Standard atmosphere model with temperature deviation
        * Small angle approximations
        * Quasi-steady flight

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    RCAIDE.Library.Mission.Common.Update.atmosphere
    """
    # the start altitude is that of the segment before when not set
    alt0 = start_altitude(segment, segment.altitude_start)

    # altitude linear over the segment; the true airspeed from the set calibrated airspeed and the atmosphere there
    # (with the segment's temperature deviation), or the end speed of the segment before
    altitude  = altitude_profile(segment, alt0, segment.altitude_end)
    alt_data  = segment.analyses.atmosphere.compute_values(altitude, segment.temperature_deviation)
    density   = alt_data.density[:,0]
    pressure  = alt_data.pressure[:,0]
    MSL_data  = segment.analyses.atmosphere.compute_values(0.0, segment.temperature_deviation)
    pressure0 = MSL_data.pressure[0]
    cas       = segment.calibrated_air_speed
    if cas is None:
        speed = start_speed(segment, None)
    else:
        kcas  = cas / Units.knots
        delta = pressure / pressure0
        mach  = 2.236*((((1+4.575e-7*kcas**2)**3.5-1)/delta + 1)**0.2857 - 1)**0.5
        qc    = pressure * ((1+0.2*mach**2)**3.5 - 1)
        eas   = cas * (pressure/pressure0)**0.5*(((qc/pressure+1)**0.286-1)/((qc/pressure0+1)**0.286-1))**0.5
        speed = eas / array_namespace(density, cas).sqrt(density / MSL_data.density[0])
    velocity = velocity_components(speed, segment.sideslip_angle, climb_rate=-segment.descent_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

