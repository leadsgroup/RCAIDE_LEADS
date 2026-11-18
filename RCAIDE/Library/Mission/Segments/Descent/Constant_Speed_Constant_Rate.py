# RCAIDE/Library/Missions/Segments/Descent/Constant_Speed_Constant_Rate.py
# 
# 
# Created:  Jul 2023, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------  
#  IMPORT 
# ----------------------------------------------------------------------------------------------------------------------  
# package imports 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, velocity_components, write_flight_path

# ---------------------------------------------------------------------------------------------------------------------- 
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------  
def initialize_conditions(segment):
    """
    Initializes conditions for constant speed descent at fixed rate

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - descent_rate : float
                Rate of descent [m/s]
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
    true airspeed and constant descent rate. The horizontal velocity components are
    determined from the airspeed and descent rate constraints. Updates segment conditions
    directly with velocity_vector [m/s], altitude [m], and position_vector [m].

    **Calculation Process**
        1. Discretize altitude profile
        2. Calculate horizontal velocity magnitude:
        v_xy = sqrt(V^2 - v_z^2) where:
            - V is true airspeed
            - v_z is descent rate
        3. Decompose horizontal velocity using sideslip angle:
            - v_x = v_xy * cos(β)
            - v_y = v_xy * sin(β)

            where β is sideslip angle

    **Major Assumptions**
        * Constant true airspeed
        * Constant descent rate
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

    # altitude linear over the segment, the speed constant along a path descending at the set rate
    altitude = altitude_profile(segment, alt0, segment.altitude_end)
    velocity = velocity_components(air_speed, segment.sideslip_angle, climb_rate=-segment.descent_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

