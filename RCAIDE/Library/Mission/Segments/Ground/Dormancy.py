# RCAIDE/Library/Mission/Segments/Ground/Dormancy.py
#
#
# Created: Aug 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Library.Mission.Common.Initialize.flight_path import time_profile, write_flight_path

# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes conditions for a stationary ground-hold segment (pre-flight or
    post-flight gate dormancy, turnaround, overnight parking) of prescribed
    duration.

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - time : float
                Duration to hold [s]

    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.frames.inertial.time [s]

    Notes
    -----
    No flight dynamics are solved here -- the aircraft is not moving. The
    vehicle's own energy-network sources (fuel tanks, batteries, ...) still
    evolve over the held duration via the segment's normal network/energy
    update, the same as every other segment type.
    """
    # the set time from the segment's start time
    write_flight_path(segment, time=time_profile(segment, segment.time))
    return

