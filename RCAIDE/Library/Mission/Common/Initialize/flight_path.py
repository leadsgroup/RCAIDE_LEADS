# RCAIDE/Library/Mission/Common/Initialize/flight_path.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import array_namespace, set_at

# ----------------------------------------------------------------------------------------------------------------------
#  Shared steps of the segment setups: the flight path a segment prescribes, written once for every segment type, on
#  NumPy and JAX
# ----------------------------------------------------------------------------------------------------------------------
def start_altitude(segment, altitude):
    """The segment's start altitude: the setting, or the end altitude of the segment before it when it is None."""
    if altitude is not None:
        return altitude
    if not segment.state.initials:
        raise AttributeError(f"{segment.tag}: initial altitude not set")
    return -1.0 * segment.state.initials.conditions.frames.inertial.position_vector[-1, 2]


def start_speed(segment, speed):
    """The segment's start speed: the setting, or the end speed of the segment before it when it is None."""
    if speed is not None:
        return speed
    if not segment.state.initials:
        raise AttributeError(f"{segment.tag}: initial speed not set")
    velocity = segment.state.initials.conditions.frames.inertial.velocity_vector
    return array_namespace(velocity).linalg.norm(velocity[-1])


def altitude_profile(segment, altitude_start, altitude_end):
    """Altitude varying linearly between its start and end over the segment's control points, a column."""
    t_nondim = segment.state.numerics.dimensionless.control_points
    return t_nondim * (altitude_end - altitude_start) + altitude_start


def time_profile(segment, duration):
    """The time at the segment's control points over a duration from its start time, a column."""
    t_initial = segment.state.conditions.frames.inertial.time[0,0]
    t_final   = duration + t_initial
    t_nondim  = segment.state.numerics.dimensionless.control_points
    return t_nondim * (t_final - t_initial) + t_initial


def freestream_at(segment, altitude):
    """Writes the altitude (and the inertial z position) and computes the atmosphere there; the freestream conditions."""
    from RCAIDE.Library.Mission.Common.Update.atmosphere import atmosphere
    write_flight_path(segment, altitude=altitude)
    atmosphere(segment)
    return segment.state.conditions.freestream


def velocity_components(speed, sideslip, climb_rate=None, climb_angle=None):
    """
    The inertial velocity (x, y, z) of a flight path at a speed, with either a climb rate (z points down, so a descent
    is a negative climb rate) or a climb angle, and a sideslip angle splitting the horizontal part.
    """
    xp = array_namespace(speed, sideslip, climb_rate, climb_angle)
    if climb_angle is None:
        v_z  = -climb_rate
        v_xy = xp.sqrt(speed**2 - v_z**2)
    else:
        v_xy = speed * xp.cos(climb_angle)
        v_z  = -speed * xp.sin(climb_angle)
    return xp.cos(sideslip) * v_xy, xp.sin(sideslip) * v_xy, v_z


def single_point_conditions(segment, acceleration_x):
    """
    The conditions of a single-point segment: its altitude (that of the segment before when not set), its speed split
    by the sideslip, its linear acceleration (x given, y and z set) and its body rates.
    """
    xp        = array_namespace(segment.air_speed, segment.sideslip_angle, acceleration_x)
    altitude  = start_altitude(segment, segment.altitude)
    v_x, v_y, v_z = velocity_components(segment.air_speed, segment.sideslip_angle, climb_angle=0.)
    write_flight_path(segment, altitude=altitude, velocity=(v_x, v_y, None))
    conditions = segment.state.conditions
    acceleration_y = segment.linear_acceleration_y if 'linear_acceleration_y' in segment.keys() else 0.0
    conditions.frames.inertial.acceleration_vector = xp.array([[acceleration_x, acceleration_y, segment.linear_acceleration_z]]) * 1.
    stability = conditions.static_stability
    stability.roll_rate  = set_at(stability.roll_rate,  (slice(None), 0), segment.roll_rate)
    stability.pitch_rate = set_at(stability.pitch_rate, (slice(None), 0), segment.pitch_rate)
    stability.yaw_rate   = set_at(stability.yaw_rate,   (slice(None), 0), segment.yaw_rate)
    return


def write_flight_path(segment, altitude=None, velocity=None, time=None):
    """
    Writes the flight path a segment prescribes into its conditions: the altitude (also the inertial z position, which
    points down), the inertial velocity components (x, y, z) and the time. Each is a column, a row of values or a
    number; a component given as None is left as it is. set_at writes in place on NumPy and makes new arrays on JAX.
    """
    conditions = segment.state.conditions
    inertial   = conditions.frames.inertial
    if altitude is not None:
        altitude = column_values(altitude)
        inertial.position_vector       = set_at(inertial.position_vector, (slice(None), 2), -altitude)
        conditions.freestream.altitude = set_at(conditions.freestream.altitude, (slice(None), 0), altitude)
    if velocity is not None:
        for axis, component in enumerate(velocity):
            if component is not None:
                inertial.velocity_vector = set_at(inertial.velocity_vector, (slice(None), axis), column_values(component))
    if time is not None:
        inertial.time = set_at(inertial.time, (slice(None), 0), column_values(time))
    return


def column_values(value):
    """The values of a column (n, 1) as a row (n,); anything else as it is."""
    shape = getattr(value, 'shape', ())
    if len(shape) == 2 and shape[1] == 1:
        return value[:, 0]
    return value
