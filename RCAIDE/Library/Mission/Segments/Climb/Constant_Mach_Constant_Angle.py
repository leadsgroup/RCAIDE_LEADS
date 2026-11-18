# RCAIDE/Library/Missions/Segments/Climb/Constant_Mach_Constant_Angle.py
# 
# 
# Created:  Jul 2023, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------  
#  IMPORT 
# ----------------------------------------------------------------------------------------------------------------------  
# import RCAIDE 

# package imports 
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_speed, freestream_at, velocity_components, write_flight_path

# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------  
def initialize_conditions(segment):
    """
    Initializes conditions for constant Mach climb with fixed angle

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function sets up the initial conditions for a climb segment with constant
    Mach number and constant climb angle.

    **Required Segment Components**

    segment:
        - climb_angle : float
            Fixed climb angle [rad]
        - mach_number : float
            Mach number to maintain [-]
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
        - analyses:
            atmosphere : Model
                Atmospheric model for property calculations

    **Calculation Process**
        1. Get atmospheric properties for speed of sound
        2. Calculate true airspeed from Mach number
        3. Decompose velocity into components using:
            - Fixed climb angle
            - Sideslip angle
            - Constant Mach requirement

    **Major Assumptions**
        * Constant Mach number
        * Fixed climb angle
        * Standard atmosphere model
        * Small angle approximations
        * Quasi-steady flight

    Returns
    -------
    None
        Updates segment conditions directly:

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    RCAIDE.Library.Mission.Common.Update.atmosphere
    """
    # the altitudes are those of the segment's position: the starting guess, then the path of the altitude unknowns
    altitude = -segment.state.conditions.frames.inertial.position_vector[:,2]

    # the speed is the set Mach number in the atmosphere at those altitudes, or the end speed of the segment before
    if segment.mach_number is None:
        write_flight_path(segment, altitude=altitude)
        speed = start_speed(segment, None) * segment.state.ones_row(1)
    else:
        speed = segment.mach_number * freestream_at(segment, altitude).speed_of_sound
    velocity = velocity_components(speed, segment.sideslip_angle, climb_angle=segment.climb_angle)
    write_flight_path(segment, velocity=velocity)
    return
