# RCAIDE/Library/Missions/Segments/Cruise/Curved_Constant_Radius_Constant_Speed_Constant_Altitude/initialize_conditions.py
# 
# 
# Created:  September 2024, A. Molloy + M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 
# Package imports 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, time_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import set_at
from RCAIDE.Framework.Core import array_namespace
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for constant radius curved flight at fixed altitude and speed.

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude : float
                Cruise altitude [m]
            - air_speed : float
                True airspeed to maintain [m/s]
            - true_course : float
                Initial true course angle [deg]
            - turn_angle : float
                Total turn angle to execute [deg]
                Positive for right turn, negative for left turn
            - turn_radius : float
                Radius of the turn [m]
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
            - conditions.frames.body.velocity_vector [m/s]
            - conditions.freestream.altitude [m]
            - conditions.frames.inertial.time [s]
            - conditions.frames.planet.true_heading [rad]
    
    Notes
    -----
    This function sets up the initial conditions for a coordinated turn segment with 
    constant radius, constant speed, and constant altitude. The turn direction and 
    magnitude are specified by the turn angle.

    **Calculation Process**
    1. Check initial conditions
    2. Calculate turn rate from speed and radius:
        ω = V/R where:
            - V is true airspeed
            - R is turn radius
    3. Calculate time required for turn:
        t = |θ|/ω where:
            - θ is turn angle
            - ω is turn rate
    4. Discretize time points
    5. Calculate true course progression
    6. Decompose velocity into inertial and body components

    **Major Assumptions**
        * Coordinated turn (true course aligned with true heading)
        * Constant true airspeed
        * Constant altitude
        * Constant turn radius
        * Small angle approximations
        * Quasi-steady flight

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """
    # the altitude and speed are those of the segment before when not set
    air_speed = start_speed(segment, segment.air_speed)
    altitude  = start_altitude(segment, segment.altitude)

    # without a radius the turn is near instantaneous (this will likely break the dynamics); without a turn angle the
    # aircraft does not turn
    radius     = segment.turn_radius
    arc_sector = segment.turn_angle
    if radius is None:
        if not segment.state.initials: raise AttributeError('radius not set')
        radius = 0.1
    if arc_sector is None:
        if not segment.state.initials: raise AttributeError('turn angle not set')
        arc_sector = 0.0

    # body velocity from the sideslip; the turn takes the arc over the turn rate of the body speed
    xp          = array_namespace(air_speed, radius, arc_sector, segment.sideslip_angle, segment.true_course)
    v_body_x    = xp.cos(segment.sideslip_angle)*air_speed
    v_body_y    = xp.sin(segment.sideslip_angle)*air_speed
    omega       = v_body_x / radius
    time        = time_profile(segment, xp.abs(arc_sector) / omega)
    t_nondim    = segment.state.numerics.dimensionless.control_points
    true_course = segment.true_course + t_nondim * arc_sector

    # the inertial velocity follows the course along the turn
    conditions = segment.state.conditions
    write_flight_path(segment, altitude=altitude, velocity=(air_speed * xp.cos(true_course), air_speed * xp.sin(true_course), None), time=time)
    body                         = conditions.frames.body
    body.velocity_vector         = set_at(body.velocity_vector, (slice(None), 0), v_body_x)
    body.velocity_vector         = set_at(body.velocity_vector, (slice(None), 1), v_body_y)
    conditions.frames.planet.true_heading = set_at(conditions.frames.planet.true_heading, (slice(None), 0), true_course[:,0])
    return

