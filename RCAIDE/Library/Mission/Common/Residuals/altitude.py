# RCAIDE/Library/Mission/Common/Residuals/altitude.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
from RCAIDE.Framework.Core import set_at

# ----------------------------------------------------------------------------------------------------------------------
#  altitude
# ----------------------------------------------------------------------------------------------------------------------
def altitude(segment):
    """
    Residual of segments whose altitudes are unknowns: the altitude unknowns against the altitudes the segment
    computes, relative to the end altitude.
    """
    alt_in    = segment.state.unknowns.mission.altitude[:,0]
    alt_out   = segment.state.conditions.freestream.altitude[:,0]
    residuals = segment.state.residuals.mission
    residuals.altitude = set_at(residuals.altitude, np.s_[:,0], (alt_in - alt_out)/alt_out[-1])
    return
