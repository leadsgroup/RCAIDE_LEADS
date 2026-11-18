# RCAIDE/Library/Missions/Segments/Climb/Constant_Speed_Linear_Altitude.py 
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 

# Package imports  
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for constant speed climb with linear altitude change

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function sets up the initial conditions for a climb segment with constant
    true airspeed and linear altitude variation. The climb angle is determined by
    the distance and altitude change.

    **Required Segment Components**

    segment:
        - air_speed : float
            True airspeed to maintain [m/s]
        - altitude_start : float
            Initial altitude [m]
        - altitude_end : float
            Final altitude [m]
        - distance : float
            Ground distance to cover [m]
        - sideslip_angle : float
            Aircraft sideslip angle [rad]
        - state:
            numerics.dimensionless.control_points : array
                Discretization points [-]
            conditions : Data
                State conditions container

    **Calculation Process**
        1. Calculate climb angle from altitude change and distance
        2. Discretize altitude profile
        3. Decompose constant velocity into components using:
            - Computed climb angle
            - Sideslip angle
            - Constant speed requirement

    **Major Assumptions**
        * Constant true airspeed
        * Linear altitude change
        * Small angle approximations
        * Quasi-steady flight

    Returns
    -------
    None
        Updates segment conditions directly:

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """
    # the start altitude and speed are those of the segment before when not set
    air_speed = start_speed(segment, segment.air_speed)
    alt0      = start_altitude(segment, segment.altitude_start)
    altf      = segment.altitude_end

    # a straight path from the start to the end altitude over the set distance, at a constant speed
    xp          = array_namespace(air_speed, alt0, altf, segment.distance)
    climb_angle = xp.arctan((altf - alt0) / segment.distance)
    altitude    = altitude_profile(segment, alt0, altf)
    velocity    = velocity_components(air_speed, segment.sideslip_angle, climb_angle=climb_angle)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

