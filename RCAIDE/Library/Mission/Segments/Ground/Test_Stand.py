# RCAIDE/Library/Missions/Segments/Ground/Takeoff.py
# 
# 
# Created:  Jul 2023, M. Clarke  

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE Imports  
import RCAIDE 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import write_flight_path
from RCAIDE.Framework.Core import array_namespace, set_at

# ----------------------------------------------------------------------------------------------------------------------
# unpack unknowns
# ---------------------------------------------------------------------------------------------------------------------- 
def initialize_conditions(segment):
    """Sets the specified conditions which are given for the segment type.

    Assumptions:
    Builds on the initialize conditions for common

    Source:
    N/A

    Inputs:
    segment.throttle                           [unitless]
    conditions.frames.inertial.position_vector [meters]
    conditions.weights.vehicle.mass              [kilogram]

    Outputs:
    conditions.weights.vehicle.mass              [kilogram]
    conditions.frames.inertial.position_vector [unitless]
    conditions.propulsion.throttle             [meters]
    
    Properties Used:
    N/A
    """
    # at rest on the stand at the set altitude, for the set time, with the set velocity through the engine
    xp       = array_namespace(segment.time, segment.velocity, segment.altitude)
    t_nondim = segment.state.numerics.dimensionless.control_points
    time     = t_nondim * xp.max(segment.time) + segment.state.conditions.frames.inertial.time[0,0]
    write_flight_path(segment, altitude=segment.altitude, velocity=(segment.velocity, None, None), time=time)
    conditions = segment.state.conditions
    conditions.weights.vehicle.mass = set_at(conditions.weights.vehicle.mass, (slice(None), 0), segment.analyses.vehicle.mass_properties.takeoff)
    inertial                        = conditions.frames.inertial
    inertial.position_vector        = set_at(inertial.position_vector, (slice(None), slice(None)), inertial.position_vector[0,:][None,:])
    return

