# RCAIDE/Library/Missions/Segments/Climb/Constant_Speed_Constant_Angle_Noise.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 

# Package imports  
import numpy as np
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, start_speed, altitude_profile, freestream_at, velocity_components, write_flight_path

# ----------------------------------------------------------------------
#  Initialize Conditions
# ---------------------------------------------------------------------- 
def initialize_conditions(segment):
    """
    Expands state array for noise certification analysis

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed

    Notes
    -----
    This function determines the minimum number of points needed for noise
    certification analysis and expands the state arrays accordingly.

    **Required Segment Components**

    segment:
        state:
            numerics:
                number_of_control_points : int
                    Number of discretization points

    **Major Assumptions**
    * Half-second time intervals required for certification
    * Fixed microphone position at 6500m
    * Continuous noise characteristics

    Returns
    -------
    None
        Updates segment state arrays directly
    """
    # time step of the noise calculation [s]
    dt = 0.5

    # the speed is that of the segment before when not set, along a path climbing at the set angle
    air_speed     = start_speed(segment, segment.air_speed)
    v_x, v_y, v_z = velocity_components(air_speed, segment.sideslip_angle, climb_angle=segment.climb_angle)

    # the climb starts at 35 ft and lasts the time the noise calculation covers
    t_nondim = segment.state.numerics.dimensionless.control_points
    alt0     = 10.668
    altf     = alt0 + (-v_z)*dt*len(t_nondim)
    altitude = altitude_profile(segment, alt0, altf)
    write_flight_path(segment, altitude=altitude, velocity=(v_x, v_y, v_z))
    return

def expand_state(segment):
    
    """Makes all vectors in the state the same size. Determines the minimum amount of points needed to get data for noise certification.

    Assumptions:
    Half second intervals for certification requirements. Fixed microphone position

    Source:
    N/A

    Inputs:
    state.numerics.number_of_control_points  [Unitless]

    Outputs:
    N/A

    Properties Used:
    Position of the flyover microphone is 6500 meters
    """          
    
    # unpack
    climb_angle  = segment.climb_angle
    air_speed    = segment.air_speed    
    
    #Necessary input for determination of noise trajectory    
    dt = 0.5  #time step in seconds for noise calculation - Certification requirement    
    x0 = 6500 #Position of the Flyover microphone relatively to the break-release point
    
    # process velocity vector
    v_x=air_speed*np.cos(climb_angle)
    
    #number of time steps (space discretization)
    total_time=(x0+500)/v_x    
    n_points   = int(np.ceil(total_time/dt +1))       
    
    segment.state.numerics.number_of_control_points = n_points
    
    segment.state.expand_rows(n_points,override=True)      
    
    return
