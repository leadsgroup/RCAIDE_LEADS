# RCAIDE/Library/Missions/Segments/Ground/Landing.py
# (c) Copyright 2023 Aerospace Research Community LLC
# 
# Created:  Jun 2024, M. Clarke  

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE Imports  
import numpy as np
from RCAIDE.Framework.Core import array_namespace, set_at 

# ----------------------------------------------------------------------------------------------------------------------
# unpack unknowns
# ---------------------------------------------------------------------------------------------------------------------- 
def initialize_conditions(segment):
    """
    Initializes conditions for aircraft landing segment

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude : float
                Ground altitude [m]
            - velocity_start : float
                Initial velocity at touchdown [m/s]
            - velocity_end : float
                Final velocity after landing roll [m/s]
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

    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.frames.inertial.velocity_vector [m/s]
            - conditions.ground.friction_coefficient [-]
            - conditions.freestream.altitude [m]
            - conditions.frames.inertial.position_vector [m]
    
    Notes
    -----
    This function sets up the initial conditions for a ground landing segment with
    deceleration from touchdown to final speed. The segment handles ground effects
    and friction during the landing roll.

    **Calculation Process**
        1. Check initial conditions
        2. Initialize velocity profile:
            v = v0 + (vf - v0)*t where:
                - v0 is touchdown speed
                - vf is final speed
                - t is normalized time/distance
        3. Set ground friction coefficient
        4. Set position and altitude

    **Major Assumptions**
        * Constant friction coefficient
        * Linear velocity decrease
        * No bouncing or porpoising
        * Quasi-steady deceleration
        * Small minimum velocity for numerical stability

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """      
     
    # unpack inputs
    alt      = segment.altitude 
    v0       = segment.velocity_start
    vf       = segment.velocity_end 
    
    # check for initial altitude
    if alt is None:
        if not segment.state.initials: raise AttributeError('altitude not set')
        alt = -1.0 *segment.state.initials.conditions.frames.inertial.position_vector[-1,2]   

    if v0  is None: 
        v0 = array_namespace(segment.state.initials.conditions.frames.inertial.velocity_vector).linalg.norm(segment.state.initials.conditions.frames.inertial.velocity_vector[-1])
        
    # avoid having zero velocity since aero and propulsion models need non-zero Reynolds number 
    # with where, not branches, so that the speeds can be traced values
    xp = array_namespace(v0, vf, alt, segment.state.conditions.frames.inertial.velocity_vector)
    vf = xp.where(vf == 0.0, 0.01, vf)
    
    # intial and final speed cannot be the same
    vf = xp.where(v0 == vf, vf + 0.01, vf)
    # NumPy keeps plain floats (the type of a value is structure for the compiled residual)
    if xp is np:
        v0, vf = float(v0), float(vf)
        
    # repack
    segment.air_speed_start = v0
    segment.air_speed_end   = vf
    
    initialized_velocity = (vf - v0)*segment.state.numerics.dimensionless.control_points + v0
    

    # pack conditions 
    conditions = segment.state.conditions    
    # set_at writes in place on NumPy and makes new arrays on JAX
    inertial                               = conditions.frames.inertial
    inertial.velocity_vector               = set_at(inertial.velocity_vector, (slice(None), 0), initialized_velocity[:,0])
    conditions.ground.friction_coefficient = set_at(conditions.ground.friction_coefficient, (slice(None), 0), segment.friction_coefficient)
    conditions.freestream.altitude         = set_at(conditions.freestream.altitude, (slice(None), 0), alt)
    inertial.position_vector               = set_at(inertial.position_vector, (slice(None), 2), -alt)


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
