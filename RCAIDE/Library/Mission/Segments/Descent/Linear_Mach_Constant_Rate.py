 # RCAIDE/Library/Missions/Segments/Descent/Linear_Mach_Constant_Rate.py
# 
# 
# Created:  Jul 2023, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------  
#  IMPORT 
# ----------------------------------------------------------------------------------------------------------------------  
# RCAIDE imports  
from RCAIDE.Library.Mission.Common.Update.atmosphere import atmosphere

# pacakge imports 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path

# ---------------------------------------------------------------------------------------------------------------------- 
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------  
def initialize_conditions(segment):
    """
    Initializes conditions for linear Mach descent at fixed rate

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - descent_rate : float
                Rate of descent [m/s]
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
                initials : Data, optional
                    Initial conditions from previous segment

    Returns
    -------
    None

    Notes
    -----
    This function sets up the initial conditions for a descent segment with linearly
    varying Mach number and constant descent rate. The true airspeed varies with both
    Mach number and local speed of sound. Updates segment with velocity vector, position
    vector, and altitude.

    **Calculation Process**
        1. Get atmospheric properties for speed of sound
        2. Discretize altitude profile
        3. Calculate Mach number variation:
        M = M0 + (Mf - M0)*t where:
            - M0 is initial Mach number
            - Mf is final Mach number
            - t is normalized time/distance
        4. Calculate true airspeed:
            V = M * a where:
                - M is local Mach number
                - a is local speed of sound
        5. Decompose velocity using:
            - Fixed descent rate
            - Sideslip angle
            - Computed true airspeed

    **Major Assumptions**
        * Linear Mach number variation
        * Constant descent rate
        * Standard atmosphere model
        * Small angle approximations
        * Quasi-steady flight

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    RCAIDE.Library.Mission.Common.Update.atmosphere
    """
    # the start altitude is that of the segment before when not set
    alt0 = start_altitude(segment, segment.altitude_start)

    # altitude linear over the segment; the Mach number linear from the start, which is the end speed of the segment
    # before over the speed of sound at the first point when not set, to the end
    altitude = altitude_profile(segment, alt0, segment.altitude_end)
    a        = freestream_at(segment, altitude).speed_of_sound
    M0       = segment.mach_number_start
    if M0 is None:
        M0 = start_speed(segment, None) / a[0,:]
    t_nondim = segment.state.numerics.dimensionless.control_points
    speed    = ((segment.mach_number_end - M0) * t_nondim + M0) * a
    velocity = velocity_components(speed, segment.sideslip_angle, climb_rate=-segment.descent_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

