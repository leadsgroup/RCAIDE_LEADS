# RCAIDE/Library/Mission/Common/Initialize/ground_velocity_unknowns.py
#
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import array_namespace

# ----------------------------------------------------------------------------------------------------------------------
#  ground_velocity_unknowns
# ----------------------------------------------------------------------------------------------------------------------
def ground_velocity_unknowns(segment):
    """
    Starting guess of the ground velocity unknowns: the speed profile the conditions were set up with. Run once
    before the solve, after initialize_conditions; never part of a compiled residual.
    """
    velocity = segment.state.conditions.frames.inertial.velocity_vector
    segment.state.unknowns.mission.ground_velocity = array_namespace(velocity).array(velocity[1:, 0:1])
    return
