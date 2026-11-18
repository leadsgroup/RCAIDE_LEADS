# RCAIDE/Library/Missions/Segments/Cruise/Constant_Pitch_Rate_Constant_Altitude.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 
# Package imports 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, time_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace, set_at
 
# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for constant pitch rate maneuver at fixed altitude

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude : float
                Cruise altitude [m]
            - pitch_initial : float
                Initial pitch angle [rad]
            - pitch_final : float
                Final pitch angle [rad]
            - pitch_rate : float
                Constant pitch rate [rad/s]
            - state:
                numerics.dimensionless.control_points : array
                    Discretization points [-]
                conditions : Data
                    State conditions container
                initials : Data, optional
                    Initial conditions from previous segment

    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.frames.body.inertial_rotations [rad]
            - conditions.frames.inertial.position_vector [m]
            - conditions.freestream.altitude [m]
            - conditions.frames.inertial.time [s]
    
    Notes
    -----
    This function sets up the initial conditions for a cruise segment with constant
    pitch rate and constant altitude. The pitch angle varies linearly with time
    between initial and final values.
        
    **Calculation Process**
        1. Calculate time required for pitch change:
            t = (θf - θ0)/θ_dot where:
                - θf is final pitch angle
                - θ0 is initial pitch angle
                - θ_dot is pitch rate
        2. Discretize time points
        3. Calculate pitch angle profile:
            θ(t) = θ_dot * t + θ0

    **Major Assumptions**
        * Constant pitch rate
        * Constant altitude
        * Linear pitch angle variation
        * No coupling with other rotational axes
        * Quasi-steady flight

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """
    # the altitude is that of the segment before when not set
    altitude = start_altitude(segment, segment.altitude)

    # the start pitch is that of the segment before when not set (stored on the segment, as before: logged, since
    # a later setup then keeps it)
    T0 = segment.pitch_initial
    if T0 is None:
        T0 = segment.state.initials.conditions.frames.body.inertial_rotations[-1,1]
        segment.pitch_initial = T0

    # the pitch changes at the set rate from its start to its end
    time        = time_profile(segment, (segment.pitch_final - T0) / segment.pitch_rate)
    pitch_angle = segment.pitch_rate * time + T0
    body        = segment.state.conditions.frames.body
    body.inertial_rotations = set_at(body.inertial_rotations, (slice(None), 1), pitch_angle[:,0])
    write_flight_path(segment, altitude=altitude, time=time)
    return

