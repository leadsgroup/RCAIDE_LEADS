# RCAIDE/Library/Missions/Segments/Descent/Constant_EAS_Constant_Rate.py
# 
# 
# Created:  Jul 2023, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------  
#  IMPORT 
# ----------------------------------------------------------------------------------------------------------------------  
# RCAIDE imports 
import RCAIDE

# pacakge imports 
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path
from RCAIDE.Framework.Core import array_namespace

# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------  
def initialize_conditions(segment):
    """
    Initializes conditions for constant equivalent airspeed descent at fixed rate

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - descent_rate : float
                Rate of descent [m/s]
            - equivalent_air_speed : float
                Equivalent airspeed to maintain [m/s]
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
    
    Returns
    -------
    None

    Notes
    -----
    This function sets up the initial conditions for a descent segment with constant
    equivalent airspeed (EAS) and constant descent rate. It handles the conversion
    between EAS and true airspeed accounting for density variations with altitude.
    Updates segment conditions directly with velocity_vector [m/s], altitude [m],
    and position_vector [m].

    **Calculation Process**
        1. Discretize altitude profile
        2. Get atmospheric properties at each altitude
        3. Convert EAS to true airspeed:
            V = EAS/sqrt(ρ/ρ0) where:
                - ρ is local density
                - ρ0 is sea level density
        4. Decompose velocity into components using:
            - Fixed descent rate
            - Sideslip angle
            - Computed true airspeed

    **Major Assumptions**
        * Constant equivalent airspeed
        * Constant descent rate
        * Standard atmosphere model
        * Small angle approximations
        * Quasi-steady flight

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
    density  = freestream_at(segment, altitude).density[:,0]
    if segment.equivalent_air_speed is None:
        speed = start_speed(segment, None)
    else:
        MSL_data = segment.analyses.atmosphere.compute_values(0.0, 0.0)
        speed    = segment.equivalent_air_speed / array_namespace(density).sqrt(density / MSL_data.density[0])
    velocity = velocity_components(speed, segment.sideslip_angle, climb_rate=-segment.descent_rate)
    write_flight_path(segment, altitude=altitude, velocity=velocity)
    return

