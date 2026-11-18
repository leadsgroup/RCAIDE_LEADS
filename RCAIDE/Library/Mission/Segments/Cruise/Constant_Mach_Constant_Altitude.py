# RCAIDE/Library/Missions/Segments/Cruise/Constant_Mach_Constant_Altitude.py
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
    Initializes conditions for constant Mach cruise at fixed altitude

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed        
            - altitude : float
                Cruise altitude [m]
            - distance : float
                Ground distance to cover [m]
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

    Notes
    -----
    This function sets up the initial conditions for a cruise segment with constant
    Mach number and constant altitude. The true airspeed is determined from the
    Mach number and local speed of sound.

    **Calculation Process**
        1. Get atmospheric properties at altitude
        2. Calculate true airspeed from Mach number:
            V = M * a where:
                - M is Mach number
                - a is speed of sound
        3. Calculate time required based on distance and speed
        4. Discretize time points
        5. Decompose velocity into components using sideslip angle

    **Major Assumptions**
        * Constant Mach number
        * Constant altitude
        * Standard atmosphere model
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
    RCAIDE.Library.Mission.Common.Update.atmosphere
    """
    # the altitude is that of the segment before when not set
    altitude = start_altitude(segment, segment.altitude)

    # the speed is the set Mach number in the atmosphere there, or the Mach number the segment before ended at
    mach = segment.mach_number
    if mach is None:
        if not segment.state.initials: raise AttributeError('airspeed not set')
        mach = segment.state.initials.conditions.freestream.mach_number[-1]
    air_speed = mach * freestream_at(segment, altitude).speed_of_sound

    # level flight: the time follows from the distance
    v_x, v_y, v_z = velocity_components(air_speed, segment.sideslip_angle, climb_angle=0.)
    time          = time_profile(segment, segment.distance / air_speed)
    write_flight_path(segment, altitude=altitude, velocity=(v_x, v_y, None), time=time)
    return

