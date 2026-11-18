# RCAIDE/Library/Mission/Common/Update/time_and_altitude_from_vertical_speed.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
from RCAIDE.Framework.Core import array_namespace, set_at
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude

# ----------------------------------------------------------------------------------------------------------------------
#  time_and_altitude_from_vertical_speed
# ----------------------------------------------------------------------------------------------------------------------
def time_and_altitude_from_vertical_speed(segment):
    """
    The duration of a segment that climbs from its start to its end altitude at the vertical speed of its conditions,
    and the time and altitude at its control points, integrated from that vertical speed.

    Notes
    -----
    Sets numerics.time (control points, differentiation and integration operators scaled to the duration) and writes
    the time, the inertial z position and the altitude. Each iteration of segments whose speed follows from the
    atmosphere along a set climb angle (Climb.Constant_Mach_Constant_Angle, Constant_Dynamic_Pressure_Constant_Angle).
    """
    numerics   = segment.state.numerics
    conditions = segment.state.conditions
    x          = numerics.dimensionless.control_points
    D          = numerics.dimensionless.differentiate
    I          = numerics.dimensionless.integrate
    v          = conditions.frames.inertial.velocity_vector
    alt0       = start_altitude(segment, segment.altitude_start)
    xp         = array_namespace(v, alt0, segment.altitude_end)

    # the duration that reaches the end altitude at the integrated vertical speed
    dz = segment.altitude_end - alt0
    vz = -v[:,2,None] # maintain column array
    # the last point's integral taken before dividing: the first is zero, and dividing it gives inf, whose zero
    # weight in a reverse derivative makes NaN
    dt = dz/xp.dot(I,vz)[-1]
    x  = x * dt
    D  = D / dt
    I  = I * dt
    alt = xp.dot(I,vz) + alt0

    # pack
    t_initial                    = conditions.frames.inertial.time[0,0]
    numerics.time.control_points = x
    numerics.time.differentiate  = D
    numerics.time.integrate      = I
    inertial                     = conditions.frames.inertial
    inertial.time                = set_at(inertial.time, (slice(1, None), 0), t_initial + x[1:,0])
    inertial.position_vector     = set_at(inertial.position_vector, np.s_[:,2], -alt[:,0])
    conditions.freestream.altitude = set_at(conditions.freestream.altitude, np.s_[:,0], alt[:,0])
    return
