# RCAIDE/Library/Missions/Segments/Untrimmed/Untrimmed.py
# 
# 
# Created:  Jul 2023, M. Clarke 
 
# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------  

import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import single_point_conditions

# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------   
def initialize_conditions(segment):
    """
    Initializes conditions for untrimmed flight analysis at fixed state

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude : float
                Flight altitude [m]
            - air_speed : float
                True airspeed [m/s]
            - sideslip_angle : float
                Aircraft sideslip angle [rad]
            - linear_acceleration_x : float
                Acceleration in x-direction [m/s^2]
            - linear_acceleration_y : float
                Acceleration in y-direction [m/s^2]
            - linear_acceleration_z : float
                Acceleration in z-direction [m/s^2]
            - roll_rate : float
                Aircraft roll rate [rad/s]
            - pitch_rate : float
                Aircraft pitch rate [rad/s]
            - yaw_rate : float
                Aircraft yaw rate [rad/s]
            - state:
                conditions : Data
                    State conditions container
                initials : Data, optional
                    Initial conditions from previous segment

    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.freestream.altitude [m]
            - conditions.frames.inertial.position_vector [m]
            - conditions.frames.inertial.velocity_vector [m/s]
            - conditions.frames.inertial.acceleration_vector [m/s^2]
            - conditions.static_stability.roll_rate [rad/s]
            - conditions.static_stability.pitch_rate [rad/s]
            - conditions.static_stability.yaw_rate [rad/s]

    Notes
    -----
    This function sets up the initial conditions for an untrimmed flight analysis
    at fixed speed and altitude. It allows specification of full 6-DOF motion 
    states without enforcing trim constraints.

    **Calculation Process**
        1. Check initial altitude
        2. Decompose velocity into components using sideslip angle:
            - v_x = V * cos(β)
            - v_y = V * sin(β)
            where:
            - V is true airspeed
            - β is sideslip angle
        3. Set position and altitude
        4. Set full acceleration vector
        5. Set angular rates

    **Major Assumptions**
        * Fixed speed and altitude point
        * No trim constraints enforced
        * Full 6-DOF motion allowed
        * Small angle approximations
        * No atmospheric variations

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """
    # a single point at the set altitude and speed, with the set linear acceleration and body rates
    single_point_conditions(segment, segment.linear_acceleration_x)
    return

