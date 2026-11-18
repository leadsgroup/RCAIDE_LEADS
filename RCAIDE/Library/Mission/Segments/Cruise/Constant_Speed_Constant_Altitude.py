# RCAIDE/Library/Missions/Segments/Cruise/Constant_Speed_Constant_Altitude.py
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
    Initializes conditions for constant speed cruise at fixed altitude

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude : float
                Cruise altitude [m]
            - distance : float
                Ground distance to cover [m]
            - air_speed : float
                True airspeed to maintain [m/s]
            - sideslip_angle : float
                Aircraft sideslip angle [rad]
            - state:
                numerics.dimensionless.control_points : array
                    Discretization points [-]
                conditions : Data
                    State conditions container
                initials : Data, optional
                    Initial conditions from previous segment
    
    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.frames.inertial.velocity_vector [m/s]
            - conditions.frames.inertial.position_vector [m]
            - conditions.freestream.altitude [m]
            - conditions.frames.inertial.time [s]

    Notes
    -----
    This function sets up the initial conditions for a cruise segment with constant
    true airspeed and constant altitude. The segment duration is determined by the
    specified ground distance to cover.

    **Calculation Process**
        1. Check for initial conditions
        2. Calculate time required based on distance and speed:
            t = x/V where:
                - x is ground distance
                - V is true airspeed
        3. Discretize time points
        4. Decompose velocity into components using sideslip angle

    **Major Assumptions**
        * Constant true airspeed
        * Constant altitude
        * Small angle approximations
        * Quasi-steady flight
        * No wind effects

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """

    # the altitude and speed are those of the segment before when not set
    air_speed = start_speed(segment, segment.air_speed)
    altitude  = start_altitude(segment, segment.altitude)

    # level flight at a constant speed: the time follows from the distance
    v_x, v_y, v_z = velocity_components(air_speed, segment.sideslip_angle, climb_angle=0.)
    t_initial     = segment.state.conditions.frames.inertial.time[0,0]
    t_final       = segment.distance / air_speed + t_initial
    t_nondim      = segment.state.numerics.dimensionless.control_points
    time          = t_nondim * (t_final - t_initial) + t_initial
    write_flight_path(segment, altitude=altitude, velocity=(v_x, v_y, None), time=time)
    return

