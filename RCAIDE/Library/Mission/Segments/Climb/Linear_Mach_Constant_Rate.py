# RCAIDE/Library/Missions/Segments/Climb/Linear_Mach_Constant_Rate.py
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
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    
    """
    Initializes conditions for linear Mach number climb segment

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function sets up the initial conditions for a climb segment with linearly
    varying Mach number and constant rate of climb. The Mach number varies linearly
    between the start and end values.

    **Required Segment Components**

    segment:
        - climb_rate : float
            Rate of climb [m/s]
        - mach_number_start : float
            Initial Mach number [-]
        - mach_number_end : float
            Final Mach number [-]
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
        1. Discretize altitude profile
        2. Get atmospheric properties for speed of sound
        3. Calculate velocity from Mach number variation
        4. Decompose velocity into components using:
            - Climb rate constraint
            - Sideslip angle
            - Linear Mach profile

    **Major Assumptions**
        * Linear Mach number variation
        * Constant rate of climb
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

    # altitude linear over the segment; the Mach number linear from the start, which is the end speed of the segment
    # before when not set, to the end
    altitude = altitude_profile(segment, alt0, segment.altitude_end)
    a        = freestream_at(segment, altitude).speed_of_sound
    M0       = segment.mach_number_start
    if M0 is None:
        M0 = start_speed(segment, None) / a
    t_nondim = segment.state.numerics.dimensionless.control_points
    speed    = ((segment.mach_number_end - M0) * t_nondim + M0) * a
    velocity = velocity_components(speed, segment.sideslip_angle, climb_rate=segment.climb_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

