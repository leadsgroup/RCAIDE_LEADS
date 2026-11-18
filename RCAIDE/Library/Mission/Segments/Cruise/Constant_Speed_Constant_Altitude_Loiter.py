# RCAIDE/Library/Missions/Segments/Cruise/Constant_Mach_Constant_Altitude_Loiter.py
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
    Initializes conditions for constant speed loiter at fixed altitude

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude : float
                Loiter altitude [m]
            - time : float
                Loiter duration [s]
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
    This function sets up the initial conditions for a loiter segment with constant
    true airspeed and constant altitude. The segment duration is specified by time
    rather than distance.

    **Calculation Process**
        1. Check for initial conditions
        2. Discretize time points over loiter duration
        3. Decompose velocity into components using:
            - Constant airspeed
            - Sideslip angle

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

    # level flight at a constant speed for the set time
    v_x, v_y, v_z = velocity_components(air_speed, segment.sideslip_angle, climb_angle=0.)
    time          = time_profile(segment, segment.time)
    write_flight_path(segment, altitude=altitude, velocity=(v_x, v_y, None), time=time)
    return

