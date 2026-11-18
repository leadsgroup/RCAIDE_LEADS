# RCAIDE/Library/Missions/Segments/Climb/Constant_EAS_Constant_Rate.py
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
    Initializes conditions for constant equivalent airspeed climb segment

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function sets up the initial conditions for a climb segment with constant
    equivalent airspeed (EAS) and constant rate of climb. It handles the conversion
    between EAS and true airspeed accounting for density variations with altitude.

    **Required Segment Components**

    segment:
        - climb_rate : float
            Rate of climb [m/s]
        - equivalent_air_speed : float
            Equivalent airspeed [m/s]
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

    **Conversion Process**
        1. Compute atmospheric properties at altitude
        2. Convert EAS to true airspeed (TAS) using density ratio
        3. Decompose TAS into velocity components

    **Major Assumptions**
        * Constant equivalent airspeed
        * Constant rate of climb
        * Standard atmosphere model
        * Small angle approximations
        * Incompressible flow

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
    # the start altitude is that of the segment before when not set
    alt0 = start_altitude(segment, segment.altitude_start)

    # altitude linear over the segment; the true airspeed from the set equivalent airspeed and the density there, or
    # the end speed of the segment before
    altitude = altitude_profile(segment, alt0, segment.altitude_end)
    if segment.equivalent_air_speed is None:
        speed = start_speed(segment, None)
    else:
        xp       = array_namespace(segment.equivalent_air_speed, altitude)
        density  = freestream_at(segment, altitude).density[:,0]
        MSL_data = segment.analyses.atmosphere.compute_values(0.0, 0.0)
        speed    = segment.equivalent_air_speed / xp.sqrt(density / MSL_data.density[0])
    velocity = velocity_components(speed, segment.sideslip_angle, climb_rate=segment.climb_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

