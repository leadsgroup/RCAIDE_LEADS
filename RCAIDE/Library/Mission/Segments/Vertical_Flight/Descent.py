# RCAIDE/Library/Missions/Segments/Hover/Descent.py
# 
# 
# Created:  Jul 2023, M. Clarke 
 
# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Library.Mission.Common.Initialize.flight_path import start_altitude, altitude_profile, time_profile, write_flight_path

# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------   
def initialize_conditions(segment):
    """
    Initializes conditions for vertical descent segment

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - altitude_start : float
                Initial altitude [m]
            - altitude_end : float
                Final altitude [m]
            - descent_rate : float
                Vertical descent rate [m/s]
            - state:
                numerics:
                    dimensionless:
                        control_points : array
                            Discretization points [-]
                conditions:
                    frames:
                        inertial:
                            time : array
                                Time points [s]
                initials : Data, optional
                    Initial conditions from previous segment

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
    This function sets up the initial conditions for a vertical descent segment with
    constant descent rate. The segment handles pure vertical motion with no horizontal
    velocity components.

    **Calculation Process**
        1. Check initial conditions
        2. Discretize altitude profile:
            alt = alt0 + (altf - alt0)*t_norm
        3. Calculate time required:
            dt = (alt0 - altf)/descent_rate
        4. Set velocity components:
            - v_x = 0
            - v_z = descent_rate (z points down)
        5. Scale time points:
            t = t_norm * dt

    **Major Assumptions**
        * Constant descent rate
        * Pure vertical motion
        * No horizontal velocity
        * No atmospheric variations
        * Quasi-steady descent

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """
    # the start altitude is that of the segment before when not set; straight down at the set rate
    alt0     = start_altitude(segment, segment.altitude_start)
    altf     = segment.altitude_end
    altitude = altitude_profile(segment, alt0, altf)
    time     = time_profile(segment, (alt0 - altf)/segment.descent_rate)
    write_flight_path(segment, altitude=altitude, velocity=(0., None, segment.descent_rate), time=time)
    return

