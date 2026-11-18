# RCAIDE/Library/Missions/Segments/Ground/Taxi.py
#
#
# Created: Aug 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, time_profile, write_flight_path
from RCAIDE.Framework.Core import set_at

# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for a constant-speed ground taxi segment.

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude : float
                Ground altitude [m]
            - air_speed : float
                Ground speed to hold [m/s]
            - distance : float
                Ground distance to cover [m]
            - ground_incline : float
                Runway incline angle [rad]
            - friction_coefficient : float
                Ground friction coefficient [-]

    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.frames.inertial.velocity_vector [m/s]
            - conditions.frames.inertial.position_vector [m]
            - conditions.frames.inertial.time [s]
            - conditions.freestream.altitude [m]
            - conditions.ground.incline [rad]
            - conditions.ground.friction_coefficient [-]

    Notes
    -----
    Same distance/speed -> time relation as Constant_Speed_Constant_Altitude
    (t = x/V), plus the rolling-friction ground conditions consumed by
    RCAIDE.Library.Mission.Common.Update.ground_forces.
    """
    # the altitude and speed are those of the segment before when not set
    air_speed = start_speed(segment, segment.air_speed)
    altitude  = start_altitude(segment, segment.altitude)

    # along the ground at a constant speed: the time follows from the distance
    time       = time_profile(segment, segment.distance / air_speed)
    write_flight_path(segment, altitude=altitude, velocity=(air_speed, None, None), time=time)
    conditions = segment.state.conditions
    conditions.ground.incline              = set_at(conditions.ground.incline, (slice(None), 0), segment.ground_incline)
    conditions.ground.friction_coefficient = set_at(conditions.ground.friction_coefficient, (slice(None), 0), segment.friction_coefficient)
    return

