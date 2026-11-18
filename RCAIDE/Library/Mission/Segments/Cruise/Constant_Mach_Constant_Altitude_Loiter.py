# RCAIDE/Library/Missions/Segments/Cruise/Constant_Mach_Constant_Altitude_Loiter.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE 
import RCAIDE 

# Package imports 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, time_profile, freestream_at, velocity_components, write_flight_path
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for constant Mach loiter at fixed altitude

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude : float
                Loiter altitude [m]
            - time : float
                Loiter duration [s]
            - mach_number : float
                Mach number to maintain [-]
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
    Mach number and constant altitude. The true airspeed is determined from the
    Mach number and local speed of sound.      

    **Calculation Process**
        1. Get atmospheric properties at altitude
        2. Calculate true airspeed from Mach number:
            V = M * a where:
                - M is Mach number
                - a is speed of sound
        3. Discretize time points
        4. Decompose velocity into components using sideslip angle

    **Major Assumptions**
        * Constant Mach number
        * Constant altitude
        * Standard atmosphere model
        * Small angle approximations
        * Quasi-steady flight
        * No wind effects

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    RCAIDE.Library.Mission.Common.Update.atmosphere
    """
    # the altitude is that of the segment before when not set
    altitude = start_altitude(segment, segment.altitude)

    # the speed is the set Mach number in the atmosphere there, or the end speed of the segment before
    a = freestream_at(segment, altitude).speed_of_sound
    if segment.mach_number is None:
        air_speed = start_speed(segment, None)
    else:
        air_speed = segment.mach_number * a

    # level flight for the set time
    v_x, v_y, v_z = velocity_components(air_speed, segment.sideslip_angle, climb_angle=0.)
    time          = time_profile(segment, segment.time)
    write_flight_path(segment, altitude=altitude, velocity=(v_x, v_y, None), time=time)
    return

