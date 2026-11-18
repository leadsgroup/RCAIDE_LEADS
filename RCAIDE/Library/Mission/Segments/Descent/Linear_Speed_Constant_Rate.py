# RCAIDE/Library/Missions/Segments/Descent/Linear_Speed_Constant_Rate.py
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
    Initializes conditions for linear speed descent at fixed rate

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - descent_rate : float
                Rate of descent [m/s]
            - air_speed_start : float
                Initial true airspeed [m/s]
            - air_speed_end : float
                Final true airspeed [m/s]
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
    varying true airspeed and constant descent rate. The horizontal velocity 
    components vary with the changing airspeed. Updates segment with velocity
    vector, altitude, and position vector.

    **Calculation Process**
        1. Discretize altitude profile
        2. Calculate true airspeed variation:
        V = V0 + (Vf - V0)*t where:
            - V0 is initial airspeed
            - Vf is final airspeed
            - t is normalized time/distance
        3. Calculate horizontal velocity magnitude:
        v_xy = sqrt(V^2 - v_z^2) where:
            - V is local true airspeed
            - v_z is descent rate
        4. Decompose horizontal velocity using sideslip angle:
            - v_x = v_xy * cos(β)
            - v_y = v_xy * sin(β)
            where β is sideslip angle

    **Major Assumptions**
        * Linear true airspeed variation
        * Constant descent rate
        * Small angle approximations
        * Quasi-steady flight
        * No wind effects


    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """

    # the start altitude and speed are those of the segment before when not set
    v0   = start_speed(segment, segment.air_speed_start)
    alt0 = start_altitude(segment, segment.altitude_start)

    # altitude and speed linear over the segment, descending at the set rate
    t_nondim = segment.state.numerics.dimensionless.control_points
    altitude = altitude_profile(segment, alt0, segment.altitude_end)
    speed    = (segment.air_speed_end - v0) * t_nondim + v0
    velocity = velocity_components(speed, segment.sideslip_angle, climb_rate=-segment.descent_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

