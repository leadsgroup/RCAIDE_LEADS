# RCAIDE/Library/Missions/Segments/Climb/Constant_CAS_Constant_Rate.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE 
from RCAIDE.Library.Mission.Common.Update.atmosphere import atmosphere
from RCAIDE.Framework.Core import Units

# Package imports  
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for constant calibrated airspeed climb segment

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function sets up the initial conditions for a climb segment with constant
    calibrated airspeed (CAS) and constant rate of climb. It handles the conversion
    between CAS and true airspeed accounting for atmospheric effects. Also updates segment 
    conditions with velocity vector, position vector, and altitude. 

    **Required Segment Components**

    segment:
        - climb_rate : float
            Rate of climb [m/s]
        - calibrated_air_speed : float
            Calibrated airspeed [m/s]
        - altitude_start : float
            Initial altitude [m]
        - altitude_end : float
            Final altitude [m]
        - sideslip_angle : float
            Aircraft sideslip angle [rad]
        - state:
            numerics.dimensionless.control_points : array
                Discretization points [-]
            conditions : Data
                State conditions container
        - analyses:
            atmosphere : Model
                Atmospheric model for property calculations

    **Conversion Process**
        1. Compute atmospheric properties at altitude
        2. Convert CAS to equivalent airspeed (EAS)
        3. Convert EAS to true airspeed (TAS)
        4. Decompose TAS into velocity components

    **Major Assumptions**
        * Constant calibrated airspeed
        * Constant rate of climb
        * Standard atmosphere model
        * Small angle approximations
        * Subsonic flow

    Returns
    -------
    None
        
    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    RCAIDE.Library.Mission.Common.Update.atmosphere
    """
    # the start altitude is that of the segment before when not set
    alt0 = start_altitude(segment, segment.altitude_start)

    # altitude linear over the segment; the true airspeed from the set calibrated airspeed and the atmosphere there,
    # or the end speed of the segment before
    altitude = altitude_profile(segment, alt0, segment.altitude_end)
    cas      = segment.calibrated_air_speed
    if cas is None:
        speed = start_speed(segment, None)
    else:
        xp        = array_namespace(cas, altitude)
        freestream = freestream_at(segment, altitude)
        density   = freestream.density[:,0]
        pressure  = freestream.pressure[:,0]
        MSL_data  = segment.analyses.atmosphere.compute_values(0.0, 0.0)
        pressure0 = MSL_data.pressure[0]
        kcas  = cas / Units.knots
        delta = pressure / pressure0
        mach  = 2.236*((((1+4.575e-7*kcas**2)**3.5-1)/delta + 1)**0.2857 - 1)**0.5
        qc    = pressure * ((1+0.2*mach**2)**3.5 - 1)
        eas   = cas * (pressure/pressure0)**0.5*(((qc/pressure+1)**0.286-1)/((qc/pressure0+1)**0.286-1))**0.5
        speed = eas / xp.sqrt(density / MSL_data.density[0])
    velocity = velocity_components(speed, segment.sideslip_angle, climb_rate=segment.climb_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

