# RCAIDE/Library/Missions/Segments/Cruise/Constant_Dynamic_Pressure_Constant_Altitude.py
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
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, time_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for constant dynamic pressure cruise at fixed altitude

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

        - altitude : float
            Cruise altitude [m]. If not specified, the altitude from the previous segment is used.
        - distance : float
            Ground distance to cover [m]
        - dynamic_pressure : float
            Dynamic pressure to maintain [Pa]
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

    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.frames.inertial.velocity_vector [m/s]
            - conditions.frames.inertial.position_vector [m]
            - conditions.freestream.altitude [m]
            - conditions.frames.inertial.time [s]
    
    Notes
    -----
    This function sets up the initial conditions for a cruise segment with constant
    dynamic pressure and constant altitude. The airspeed is determined from the
    dynamic pressure constraint.

    **Calculation Process**
        1. Get atmospheric properties at altitude
        2. Calculate true airspeed from dynamic pressure:
            V = sqrt(2q/ρ) where:
                - q is dynamic pressure
                - ρ is air density
        3. Calculate time required based on distance and speed
        4. Discretize time points
        5. Decompose velocity into components using sideslip angle

    **Major Assumptions**
        * Constant dynamic pressure
        * Constant altitude
        * Standard atmosphere model
        * Small angle approximations
        * Quasi-steady flight
        * No wind effects

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    RCAIDE.Library.Mission.Common.Update.atmosphere
    """
    # the altitude is that of the segment before when not set
    altitude = start_altitude(segment, segment.altitude)

    # the speed from the set dynamic pressure and the density at the segment's altitude, or the end speed of the
    # segment before
    if segment.dynamic_pressure is None:
        air_speed = start_speed(segment, None) * segment.state.ones_row(1)[:,0]
    else:
        rho       = freestream_at(segment, altitude).density[:,0]
        air_speed = array_namespace(rho, segment.dynamic_pressure).sqrt(segment.dynamic_pressure/(rho*0.5))

    # level flight (the density, so the speed, is the same at every point)
    v_x, v_y, v_z = velocity_components(air_speed, segment.sideslip_angle, climb_angle=0.)
    time          = time_profile(segment, segment.distance / air_speed[0])
    write_flight_path(segment, altitude=altitude, velocity=(v_x, v_y, None), time=time)
    return

