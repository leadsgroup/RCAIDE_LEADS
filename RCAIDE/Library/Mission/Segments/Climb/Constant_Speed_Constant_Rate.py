# RCAIDE/Library/Missions/Segments/Climb/Constant_Speed_Constant_Rate.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 

# Package imports  
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, velocity_components, write_flight_path
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    
    """
    Initializes conditions for constant speed climb segment

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function sets up the initial conditions for a climb segment with constant
    true airspeed and constant rate of climb.

    **Required Segment Components**

    segment:
        - climb_rate : float
            Rate of climb [m/s]
        - air_speed : float
            True airspeed to maintain [m/s]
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

    **Calculation Process**
        1. Discretize altitude profile
        2. Decompose constant velocity into components using:
            - Climb rate constraint
            - Sideslip angle
            - Constant speed requirement

    **Major Assumptions**
        * Constant true airspeed
        * Constant rate of climb
        * Small angle approximations
        * Quasi-steady flight

    Returns
    -------
    None
        Updates segment conditions directly:
        - conditions.frames.inertial.velocity_vector [m/s]
        - conditions.frames.inertial.position_vector [m]
        - conditions.freestream.altitude [m]

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """

    # the start altitude and speed are those of the segment before when not set
    air_speed = start_speed(segment, segment.air_speed)
    alt0      = start_altitude(segment, segment.altitude_start)

    # altitude linear over the segment, the speed constant along a path climbing at the set rate
    altitude = altitude_profile(segment, alt0, segment.altitude_end)
    velocity = velocity_components(air_speed, segment.sideslip_angle, climb_rate=segment.climb_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

