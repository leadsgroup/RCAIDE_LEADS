# RCAIDE/Library/Missions/Segments/Cruise/Constant_Acceleration_Constant_Altitude.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 
# Package imports 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, time_profile, freestream_at, velocity_components, write_flight_path
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for constant acceleration cruise at fixed altitude

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function sets up the initial conditions for a cruise segment with constant
    acceleration and constant altitude. The velocity changes linearly with time
    based on the specified acceleration.

    **Required Segment Components**

    segment:
        - altitude : float
            Cruise altitude [m]. If not specified, the altitude from the previous segment is used.
        - air_speed_start : float
            Initial true airspeed [m/s]. If not specified, the airspeed from the previous segment is used.
        - air_speed_end : float
            Final true airspeed [m/s]
        - acceleration : float
            Constant acceleration [m/s^2]
        - sideslip_angle : float
            Aircraft sideslip angle [rad]
        - state:
            numerics.dimensionless.control_points : array
                Discretization points [-]
            conditions : Data
                State conditions container

    **Calculation Process**
        1. Calculate time required for speed change
        2. Discretize time points
        3. Calculate velocity profile using:
            - Initial velocity
            - Constant acceleration
            - Sideslip angle for lateral components

    **Major Assumptions**
        * Constant acceleration
        * Constant altitude
        * Small angle approximations
        * Quasi-steady flight
        * No wind effects

    Returns
    -------
    None
        Updates segment conditions directly:
        - conditions.frames.inertial.velocity_vector [m/s]
        - conditions.frames.inertial.position_vector [m]
        - conditions.freestream.altitude [m]
        - conditions.frames.inertial.time [s]

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """
    # the altitude and start speed are those of the segment before when not set
    altitude = start_altitude(segment, segment.altitude)
    v0       = start_speed(segment, segment.air_speed_start)

    # level flight accelerating from the start to the end speed
    t_initial     = segment.state.conditions.frames.inertial.time[0,0]
    time          = time_profile(segment, (segment.air_speed_end - v0) / segment.acceleration)
    speed         = v0 + (time - t_initial) * segment.acceleration
    v_x, v_y, v_z = velocity_components(speed, segment.sideslip_angle, climb_angle=0.)
    write_flight_path(segment, altitude=altitude, velocity=(v_x, v_y, None), time=time)
    return

