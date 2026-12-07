# RCAIDE/Framework/Requirements/Requirements.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Data, Container

# ----------------------------------------------------------------------------------------------------------------------
#  Requirements
# ----------------------------------------------------------------------------------------------------------------------
class Requirements(Data):
    """
    Top level aircraft requirements of a design problem.

    The same requirements size a vehicle (constraint diagram, takeoff mass), are checked against a
    built vehicle (performance estimates, missions) and become constraints of an optimization.
    They belong to the design problem, not to the aircraft. A requirement left as None is not used.

    Attributes
    ----------
    certification_basis : str
        'FAR_23' or 'FAR_25'.
    payload : float
        Design payload mass [kg].
    design_range : float
        Range at design payload [m].
    reserve_range, reserve_time : float
        Reserve distance [m] and reserve endurance [s].
    cruise_speed, cruise_altitude : float
        Design cruise speed [m/s] and altitude [m].
    maximum_speed, maximum_speed_altitude : float
        Required maximum level speed [m/s] and its altitude [m].
    stall_speed, stall_altitude : float
        Required stall speed in landing configuration [m/s] and its altitude [m].
    takeoff_field_length, takeoff_altitude : float
        Required takeoff distance over a 50 ft obstacle [m] and airport altitude [m].
    landing_field_length, landing_altitude : float
        Required landing field length [m] and airport altitude [m].
    climb : Container
        Climb requirements (Climb_Requirement), for example FAR 23.65, 23.67, 23.77 and service ceiling.
    """

    def __defaults__(self):
        self.tag                    = 'requirements'
        self.certification_basis    = None
        self.payload                = None
        self.design_range           = None
        self.reserve_range          = None
        self.reserve_time           = None
        self.cruise_speed           = None
        self.cruise_altitude        = None
        self.maximum_speed          = None
        self.maximum_speed_altitude = None
        self.stall_speed            = None
        self.stall_altitude         = 0.0
        self.takeoff_field_length   = None
        self.takeoff_altitude       = 0.0
        self.landing_field_length   = None
        self.landing_altitude       = 0.0
        self.climb                  = Container()

    def append_climb_requirement(self, climb_requirement):
        """Add a Climb_Requirement under its tag."""
        self.climb[climb_requirement.tag] = climb_requirement
        return
