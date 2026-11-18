# RCAIDE/Library/Mission/Common/Initialize/altitude_unknowns.py
#
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
from RCAIDE.Framework.Core import set_at
from .flight_path          import start_altitude, altitude_profile

# ----------------------------------------------------------------------------------------------------------------------
#  altitude_unknowns
# ----------------------------------------------------------------------------------------------------------------------
def altitude_unknowns(segment):
    """
    Starting guess of the altitude unknowns, and the position they start from: linear from the start to the end
    altitude. Run once before the solve, before initialize_conditions; never part of a compiled residual.
    """
    alt0     = start_altitude(segment, segment.altitude_start)
    init_alt = altitude_profile(segment, alt0, segment.altitude_end)[:,0]
    unknowns = segment.state.unknowns.mission
    unknowns.altitude = set_at(unknowns.altitude, np.s_[:,0], init_alt)
    inertial = segment.state.conditions.frames.inertial
    inertial.position_vector = set_at(inertial.position_vector, np.s_[:,2], -init_alt)
    return
