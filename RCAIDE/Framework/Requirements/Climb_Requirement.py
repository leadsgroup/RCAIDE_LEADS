# RCAIDE/Framework/Requirements/Climb_Requirement.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Data

# ----------------------------------------------------------------------------------------------------------------------
#  Climb Requirement
# ----------------------------------------------------------------------------------------------------------------------
class Climb_Requirement(Data):
    """
    One steady climb requirement, given as a rate of climb or a climb gradient.

    Attributes
    ----------
    rate_of_climb : float
        Required rate of climb [m/s].
    climb_gradient : float
        Required climb gradient, climb rate divided by flight speed [-].
    altitude : float
        Altitude of the requirement [m].
    configuration : str
        'clean', 'takeoff' or 'landing'.
    engines_inoperative : int
        Number of inoperative engines.
    """

    def __defaults__(self):
        self.tag                 = 'climb_requirement'
        self.rate_of_climb       = 0.0
        self.climb_gradient      = 0.0
        self.altitude            = 0.0
        self.configuration       = 'clean'
        self.engines_inoperative = 0
