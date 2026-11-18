# RCAIDE/Library/Missions/Segments/Cruise/Constant_Acceleration_Constant_Pitchrate_Constant_Altitude.py
# 
# 
# Created:  Jul 2023, M. Clarke 
  
# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------   
# Package imports 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, time_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace, set_at

def initialize_conditions(segment):
    """
    Initializes conditions for transition segment with constant acceleration and pitch rate

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude : float
                Fixed flight altitude [m]
            - air_speed_start : float
                Initial true airspeed [m/s]
            - air_speed_end : float
                Final true airspeed [m/s]
            - acceleration : float
                Constant acceleration [m/s^2]
            - sideslip_angle : float
                Aircraft sideslip angle [rad]
            - pitch_initial : float
                Initial pitch angle [rad]
            - pitch_final : float
                Final pitch angle [rad]
            - state:
                numerics:
                    dimensionless:
                        control_points : array
                            Discretization points [-]
                conditions : Data
                    State conditions container
                initials : Data, optional
                    Initial conditions from previous segment

    
    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.freestream.altitude [m]
            - conditions.frames.inertial.position_vector [m]
            - conditions.frames.inertial.velocity_vector [m/s]
            - conditions.frames.body.inertial_rotations [rad]
            - conditions.frames.inertial.time [s]
    
    Notes
    -----
    This function sets up the initial conditions for a transition segment with constant
    acceleration and pitch rate at fixed altitude. The segment handles transitions
    between different flight phases while maintaining altitude.

    **Calculation Process**
        1. Check initial conditions
        2. Calculate time required based on acceleration:
            t = (Vf - V0)/ax where:
                - V0 is initial airspeed
                - Vf is final airspeed
                - ax is acceleration
        3. Calculate velocity magnitude profile:
        V = V0 + ax*t
        4. Decompose velocity using sideslip:
            - v_x = V*cos(β)
            - v_y = V*sin(β)
        where β is sideslip angle
        5. Linear pitch transition:
            θ = θ0 + (θf - θ0)*t/tf for θf > θ0
            θ = θ0 - (θ0 - θf)*t/tf for θf < θ0

    **Major Assumptions**
        * Constant acceleration
        * Constant pitch rate
        * Fixed altitude
        * Linear pitch variation
        * Coordinated flight
        * Small angle approximations

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """
    # the altitude and start pitch are those of the segment before when not set (stored on the segment, as before:
    # logged, since a later setup then keeps them)
    alt = segment.altitude
    if alt is None:
        alt = start_altitude(segment, None)
        segment.altitude = alt
    T0 = segment.pitch_initial
    if T0 is None:
        T0 = segment.state.initials.conditions.frames.body.inertial_rotations[-1,1]
        segment.pitch_initial = T0

    # the start speed is the x velocity of the segment before when not set
    v0 = segment.air_speed_start
    if v0 is None:
        if not segment.state.initials: raise AttributeError('initial airspeed not set')
        v0 = segment.state.initials.conditions.frames.inertial.velocity_vector[-1,0]

    # level flight accelerating from the start to the end speed, the pitch changing linearly in time
    Tf            = segment.pitch_final
    t_initial     = segment.state.conditions.frames.inertial.time[0,0]
    t_final       = (segment.air_speed_end - v0) / segment.acceleration + t_initial
    time          = time_profile(segment, (segment.air_speed_end - v0) / segment.acceleration)
    speed         = v0 + (time - t_initial) * segment.acceleration
    v_x, v_y, v_z = velocity_components(speed, segment.sideslip_angle, climb_angle=0.)
    xp            = array_namespace(time, T0, Tf)
    pitch_angle   = xp.where(Tf > T0, T0 + time*(Tf-T0)/(t_final-t_initial), T0 - time*(T0-Tf)/(t_final-t_initial))
    body          = segment.state.conditions.frames.body
    body.inertial_rotations = set_at(body.inertial_rotations, (slice(None), 1), pitch_angle[:,0])
    write_flight_path(segment, altitude=alt, velocity=(v_x, v_y, None), time=time)
    return

