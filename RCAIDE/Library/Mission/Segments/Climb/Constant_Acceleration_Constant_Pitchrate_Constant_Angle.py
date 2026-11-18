# RCAIDE/Library/Missions/Segments/Climb/Constant_Acceleration_Constant_Pitchrate_Constant_Angle.py
# 
# 
# Created:  Jul 2023, M. Clarke 
 
# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------  

import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace, set_at

# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------   
def initialize_conditions(segment):
    """
    Initializes conditions for transition segment with constant acceleration and climb angle

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude_start : float
                Initial altitude [m]
            - altitude_end : float
                Final altitude [m]
            - climb_angle : float
                Fixed climb angle [rad]
            - air_speed_start : float
                Initial true airspeed [m/s]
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
    acceleration, constant climb angle, and linear pitch variation. The segment handles
    the transition between different flight phases while climbing.

    **Calculation Process**
        1. Check required inputs
        2. Calculate trajectory geometry:
                - Ground distance = (alt_f - alt_0)/tan(γ)
                - True distance = sqrt((alt_f - alt_0)^2 + ground_distance^2)
        where γ is climb angle
        3. Calculate time required:
                t = (-V0 + sqrt(V0^2 + 2ax))/ax
            where:
                - V0 is initial velocity
                - ax is acceleration
        4. Compute velocity components:
            - vx = V*cos(β)*cos(γ)
            - vy = V*sin(β)*cos(γ)
            - vz = V*sin(γ)
        5. Linear pitch transition

    **Major Assumptions**
        * Constant acceleration
        * Constant climb angle
        * Linear pitch variation
        * Coordinated flight
        * Small angle approximations

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """
    alt0        = start_altitude(segment, segment.altitude_start)
    altf        = segment.altitude_end
    climb_angle = segment.climb_angle
    v0          = segment.air_speed_start
    beta        = segment.sideslip_angle
    ax          = segment.acceleration
    T0          = segment.pitch_initial
    Tf          = segment.pitch_final
    t_nondim    = segment.state.numerics.dimensionless.control_points
    conditions  = segment.state.conditions

    if climb_angle is None:
        raise AttributeError('set climb')
    if ax is None:
        raise AttributeError('set acceleration')
    if altf is None:
        raise AttributeError('final altitude not set')

    # the start pitch and velocity are those of the segment before when not set
    if T0 is None:
        T0 = segment.state.initials.conditions.frames.body.inertial_rotations[-1,1]
    if v0 is None:
        if not segment.state.initials: raise AttributeError('initial airspeed not set')
        v0 = segment.state.initials.conditions.frames.inertial.velocity_vector[-1,:]
        segment.velocity_vector = v0
    xp = array_namespace(v0, alt0, altf, climb_angle, ax, T0, Tf, beta)
    if len(np.shape(v0)) == 0:
        v0 = xp.stack([v0 * 1., 0. * v0, 0. * v0])

    # a constant acceleration over the straight path from the start to the end altitude
    v0_mag          = xp.linalg.norm(v0)
    alt             = altitude_profile(segment, alt0, altf)
    ground_distance = (altf-alt0)/xp.tan(climb_angle)
    true_distance   = xp.sqrt((altf-alt0)**2 + ground_distance**2)
    t_initial       = conditions.frames.inertial.time[0,0]
    elapsed_time    = (-v0_mag + xp.sqrt(v0_mag**2 + 2*ax*true_distance))/(ax)
    vf_mag          = v0_mag + ax*(elapsed_time)
    t_final         = t_initial + elapsed_time
    time            = t_nondim * (t_final-t_initial)
    V  = (vf_mag-v0_mag)
    vx = t_nondim *  V  * xp.cos(beta) * xp.cos(climb_angle) + v0[0] * xp.cos(climb_angle)
    vy = t_nondim *  V  * xp.sin(beta) * xp.cos(climb_angle) + v0[1] * xp.cos(climb_angle)
    vz = t_nondim *  V  * xp.sin(climb_angle) + v0[2] * xp.sin(climb_angle)

    # the pitch varies linearly in time from its start to its end
    pitch_angle = time*(Tf-T0)/(t_final-t_initial) + T0
    body        = conditions.frames.body
    body.inertial_rotations = set_at(body.inertial_rotations, (slice(None), 1), pitch_angle[:,0])
    write_flight_path(segment, altitude=alt, velocity=(vx, vy, -vz), time=time)
    return

