# RCAIDE/Library/Missions/Segments/Climb/Linear_Speed_Constant_Rate.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 

# Package imports  
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for linear speed climb segment

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function sets up the initial conditions for a climb segment with linearly
    varying airspeed and constant rate of climb. The airspeed varies linearly
    between the start and end values.

    **Required Segment Components**

    segment:
        - climb_rate : float
            Rate of climb [m/s]
        - air_speed_start : float
            Initial true airspeed [m/s]
        - air_speed_end : float
            Final true airspeed [m/s]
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
        2. Calculate velocity magnitude variation
        3. Decompose velocity into components using:
            - Climb rate constraint
            - Sideslip angle
            - Linear speed profile

    **Major Assumptions**
        * Linear airspeed variation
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
    v0   = start_speed(segment, segment.air_speed_start)
    alt0 = start_altitude(segment, segment.altitude_start)

    # altitude and speed linear over the segment, climbing at the set rate
    t_nondim = segment.state.numerics.dimensionless.control_points
    altitude = altitude_profile(segment, alt0, segment.altitude_end)
    speed    = (segment.air_speed_end - v0) * t_nondim + v0
    velocity = velocity_components(speed, segment.sideslip_angle, climb_rate=segment.climb_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

