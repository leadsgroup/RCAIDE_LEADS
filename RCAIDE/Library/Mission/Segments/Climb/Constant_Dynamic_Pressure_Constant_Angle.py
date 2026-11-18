# RCAIDE/Library/Missions/Segments/Climb/Constant_Dynamic_Pressure_Constant_Angle.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE 
import RCAIDE 

# Package imports  
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace, set_at
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """Sets the specified conditions which are given for the segment type.

    Assumptions:
    Constrant dynamic pressure and constant rate of climb

    Source:
    N/A

    Inputs:
    segment.climb_angle                                 [radians]
    segment.dynamic_pressure                            [pascals]
    segment.altitude_start                              [meters]
    segment.altitude_end                                [meters]
    segment.state.numerics.dimensionless.control_points [unitless]
    conditions.freestream.density                       [kilograms/meter^3]  

    Outputs:
    conditions.frames.inertial.velocity_vector  [meters/second]
    conditions.frames.inertial.position_vector  [meters] 
    conditions.frames.body.inertial_rotations   [radians]

    Properties Used:
    N/A
    """
    # the altitudes are those of the segment's position: the starting guess, then the path of the altitude unknowns
    altitude = -segment.state.conditions.frames.inertial.position_vector[:,2]

    # the speed from the set dynamic pressure and the density at those altitudes, or the end speed of the segment before
    if segment.dynamic_pressure is None:
        write_flight_path(segment, altitude=altitude)
        speed = start_speed(segment, None)
    else:
        rho   = freestream_at(segment, altitude).density[:,0]
        speed = array_namespace(rho, segment.dynamic_pressure).sqrt(2*segment.dynamic_pressure/rho)
    velocity = velocity_components(speed, segment.sideslip_angle, climb_angle=segment.climb_angle)
    write_flight_path(segment, velocity=velocity)
    return


# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Unknowns
# ----------------------------------------------------------------------------------------------------------------------
def initialize_unknowns(segment):
    """
    Starting guess of the altitude unknowns, and the position they start from: linear from the start to the end
    altitude. Run once before the solve, before initialize_conditions; never part of a compiled residual.
    """
    alt0     = start_altitude(segment, segment.altitude_start)
    t        = segment.state.numerics.dimensionless.control_points[:,0]
    init_alt = alt0 + (segment.altitude_end - alt0) * t
    unknowns = segment.state.unknowns.mission
    unknowns.altitude = set_at(unknowns.altitude, (slice(None), 0), init_alt)
    inertial = segment.state.conditions.frames.inertial
    inertial.position_vector = set_at(inertial.position_vector, (slice(None), 2), -init_alt)
    return
