# RCAIDE/Library/Missions/Segments/Climb/Constant_Mach_Linear_Altitude.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE  
from RCAIDE.Library.Mission.Common.Update.atmosphere import atmosphere

# Package imports  
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for constant Mach climb with linear altitude change

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function sets up the initial conditions for a climb segment with constant
    Mach number and linear altitude variation. The climb angle is determined by
    the distance and altitude change.

    **Required Segment Components**

    segment:
        - mach_number : float
            Mach number to maintain [-]
        - altitude_start : float
            Initial altitude [m]
        - altitude_end : float
            Final altitude [m]
        - distance : float
            Ground distance to cover [m]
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

    **Calculation Process**
        1. Calculate climb angle from altitude change and distance
        2. Get atmospheric properties for speed of sound
        3. Calculate true airspeed from Mach number
        4. Decompose velocity into components using:
            - Computed climb angle
            - Sideslip angle
            - Constant Mach requirement

    **Major Assumptions**
        * Constant Mach number
        * Linear altitude change
        * Standard atmosphere model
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
    RCAIDE.Library.Mission.Common.Update.atmosphere
    """
    # the start altitude is that of the segment before when not set
    alt0 = start_altitude(segment, segment.altitude_start)
    altf = segment.altitude_end

    # altitude linear over the segment; the speed is the set Mach number in the atmosphere there, or the end speed of
    # the segment before
    altitude = altitude_profile(segment, alt0, altf)
    if segment.mach_number is None:
        air_speed = start_speed(segment, None)
    else:
        air_speed = segment.mach_number * freestream_at(segment, altitude).speed_of_sound

    # a straight path from the start to the end altitude over the set distance
    xp          = array_namespace(air_speed, alt0, altf, segment.distance)
    climb_angle = xp.arctan((altf - alt0) / segment.distance)
    velocity    = velocity_components(air_speed, segment.sideslip_angle, climb_angle=climb_angle)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

