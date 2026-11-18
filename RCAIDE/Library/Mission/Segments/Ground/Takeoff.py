# RCAIDE/Library/Missions/Segments/Ground/Takeoff.py
# 
# 
# Created:  Jul 2023, M. Clarke  

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE Imports  
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace, set_at 

# ----------------------------------------------------------------------------------------------------------------------
# unpack unknowns
# ---------------------------------------------------------------------------------------------------------------------- 
def initialize_conditions(segment):
    """
    Initializes conditions for aircraft takeoff ground roll

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude : float
                Ground altitude [m]
            - velocity_start : float
                Initial ground speed [m/s]
            - velocity_end : float
                Rotation speed [m/s]
            - ground_incline : float
                Runway incline angle [rad]
            - friction_coefficient : float
                Ground friction coefficient [-]
            - state:
                numerics:
                    dimensionless:
                        control_points : array
                            Discretization points [-]
                conditions : Data
                    State conditions container
                unknowns:
                    ground_velocity : array
                        Ground velocity profile [m/s]
                initials : Data, optional
                    Initial conditions from previous segment
            - analyses:
                weights:
                    vehicle:
                        mass_properties:
                            takeoff : float
                                Aircraft takeoff mass [kg]

    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.frames.inertial.velocity_vector [m/s]
            - conditions.ground.incline [rad]
            - conditions.ground.friction_coefficient [-]
            - conditions.freestream.altitude [m]
            - conditions.frames.inertial.position_vector [m]
    
    Notes
    -----
    This function sets up the initial conditions for a ground takeoff segment with
    acceleration from initial speed to rotation speed. The segment handles ground
    effects, friction, and incline during the takeoff roll.

    **Calculation Process**
        1. Check initial conditions
        2. Initialize velocity profile:
            v = v0 + (vf - v0)*t where:
                - v0 is initial speed
                - vf is rotation speed
                - t is normalized time/distance
        3. Set ground conditions:
            - Friction coefficient
            - Ground incline
        4. Set position and altitude
        5. Set aircraft mass

    **Major Assumptions**
        * Constant friction coefficient
        * Constant ground incline
        * Linear velocity increase
        * Quasi-steady acceleration
        * Small minimum velocity for numerical stability

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """

    # the altitude and start speed are those of the segment before when not set
    alt = start_altitude(segment, segment.altitude)
    v0  = start_speed(segment, segment.velocity_start)
    vf  = segment.velocity_end

    # avoid having zero velocity since aero and propulsion models need non-zero Reynolds number, and the initial and
    # final speeds cannot be the same; with where, not branches, so that the speeds can be traced values
    xp = array_namespace(v0, vf, alt, segment.state.conditions.frames.inertial.velocity_vector)
    v0 = xp.where(v0 == 0.0, 0.01, v0)
    vf = xp.where(vf == 0.0, 0.01, vf)
    vf = xp.where(v0 == vf, vf + 0.01, vf)
    # NumPy keeps plain floats (the type of a value is structure for the compiled residual)
    if xp is np:
        v0, vf = float(v0), float(vf)

    # repack
    segment.air_speed_start = v0
    segment.air_speed_end   = vf

    # the speed linear over the ground roll, along the runway at the airport's altitude
    speed      = (vf - v0)*segment.state.numerics.dimensionless.control_points + v0
    write_flight_path(segment, altitude=alt, velocity=(speed, None, None))
    conditions = segment.state.conditions
    conditions.ground.incline              = set_at(conditions.ground.incline, (slice(None), 0), segment.ground_incline)
    conditions.ground.friction_coefficient = set_at(conditions.ground.friction_coefficient, (slice(None), 0), segment.friction_coefficient)
    conditions.weights.vehicle.mass        = set_at(conditions.weights.vehicle.mass, (slice(None), 0), segment.analyses.vehicle.mass_properties.takeoff)
    inertial                               = conditions.frames.inertial
    inertial.position_vector               = set_at(inertial.position_vector, (slice(None), slice(None)), inertial.position_vector[0,:][None,:])
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Unknowns
# ----------------------------------------------------------------------------------------------------------------------
def initialize_unknowns(segment):
    """
    Starting guess of the ground velocity unknowns: the speed profile the conditions were set up with. Run once
    before the solve, after initialize_conditions; never part of a compiled residual.
    """
    velocity = segment.state.conditions.frames.inertial.velocity_vector
    segment.state.unknowns.mission.ground_velocity = array_namespace(velocity).array(velocity[1:, 0:1])
    return
