# RCAIDE/Library/Missions/Segments/Descent/Constant_Speed_Constant_Angle.py
# 
# 
# Created:  Jul 2023, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------  
#  IMPORT 
# ----------------------------------------------------------------------------------------------------------------------  
# package imports 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path

# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------  
def initialize_conditions(segment):
    """
    Initializes conditions for constant speed descent at fixed angle

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - descent_angle : float
                Fixed descent angle [rad]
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

    Returns
    -------
    None

    Notes
    -----
    This function sets up the initial conditions for a descent segment with constant
    true airspeed and constant descent angle. The vertical speed is determined by
    the descent angle. Updates segment conditions directly with velocity_vector [m/s],
    altitude [m], and position_vector [m].

    **Calculation Process**
        1. Discretize altitude profile
        2. Decompose velocity into components using:
            - Fixed descent angle
            - Sideslip angle
            - Constant true airspeed
        3. Components calculated as:
                - v_x = V * cos(β) * cos(-γ)
                - v_y = V * sin(β) * cos(-γ)
                - v_z = -V * sin(-γ)
            where:
                - V is true airspeed
                - β is sideslip angle
                - γ is descent angle

    **Major Assumptions**
        * Constant true airspeed
        * Fixed descent angle
        * Small angle approximations
        * Quasi-steady flight
        * No wind effects

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """
    # the start altitude and speed are those of the segment before when not set
    air_speed = start_speed(segment, segment.air_speed)
    alt0      = start_altitude(segment, segment.altitude_start)

    # altitude linear over the segment, the speed constant along a path descending at the set angle
    altitude = altitude_profile(segment, alt0, segment.altitude_end)
    velocity = velocity_components(air_speed, segment.sideslip_angle, climb_angle=-segment.descent_angle)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

