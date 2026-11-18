# RCAIDE/Library/Missions/Segments/Climb/Constant_Dynamic_Pressure_Constant_Rate.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE 
from RCAIDE.Library.Mission.Common.Update.atmosphere import atmosphere

# Package imports  
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for constant dynamic pressure climb segment

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function sets up the initial conditions for a climb segment with constant
    dynamic pressure and constant rate of climb. It computes true airspeed based
    on the dynamic pressure constraint as altitude changes.

    **Required Segment Components**

    segment:
        - climb_rate : float
            Rate of climb [m/s]
        - dynamic_pressure : float
            Dynamic pressure to maintain [Pa]
        - altitude_start : float
            Initial altitude [m]
        - altitude_end : float
            Final altitude [m]
        - sideslip_angle : float
            Aircraft sideslip angle [rad]
        - state:
            numerics.dimensionless.control_points : array
                Discretization points [-]
            conditions : Data
                State conditions container
        - analyses:
            atmosphere : Model
                Atmospheric model for property calculations

    **Calculation Process**
    1. Compute atmospheric properties at altitude
    2. Calculate true airspeed from dynamic pressure:
       V = sqrt(2q/ρ) where:
       - q is dynamic pressure
       - ρ is air density
    3. Decompose velocity into components

    **Major Assumptions**
        * Constant dynamic pressure
        * Constant rate of climb
        * Standard atmosphere model
        * Small angle approximations
        * Quasi-steady flight

    Returns
    -------
    None
        Updates segment conditions directly:
        - conditions.frames.inertial.velocity_vector [m/s]
        - conditions.frames.inertial.position_vector [m]
        - conditions.freestream.altitude [m]

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    RCAIDE.Library.Mission.Common.Update.atmosphere
    """
    # the density is taken before the altitudes of this segment are written, at the altitudes the conditions held
    # (kept as it was: logged to be fixed, since it changes this segment type's results)
    atmosphere(segment)
    rho = segment.state.conditions.freestream.density[:,0]

    # the start altitude is that of the segment before when not set
    alt0     = start_altitude(segment, segment.altitude_start)
    altitude = altitude_profile(segment, alt0, segment.altitude_end)

    # the speed from the set dynamic pressure, or the end speed of the segment before
    if segment.dynamic_pressure is None:
        speed = start_speed(segment, None)
    else:
        speed = array_namespace(rho, segment.dynamic_pressure).sqrt(2*segment.dynamic_pressure/rho)
    velocity = velocity_components(speed, segment.sideslip_angle, climb_rate=segment.climb_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

