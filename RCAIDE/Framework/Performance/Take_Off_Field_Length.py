# RCAIDE/Framework/Performance/Take_Off_Field_Length.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Mission.Common import Results
from .Evaluation import Evaluation
from RCAIDE.Library.Mission.Common.Pre_Process import apply_configuration
from RCAIDE.Library.Methods.Performance.estimate_take_off_field_length import estimate_take_off_field_length

# ----------------------------------------------------------------------------------------------------------------------
#  Take_Off_Field_Length
# ----------------------------------------------------------------------------------------------------------------------
class Take_Off_Field_Length(Evaluation):
    """
    The takeoff field length of the aircraft and its second segment climb gradient with one engine out
    (estimate_take_off_field_length), at an airport altitude and a temperature offset.

    Attributes
    ----------
    analyses : Analyses.Vehicle
        Analyses of the takeoff configuration, with the atmosphere and the aerodynamics.
    configuration : Data, optional
        The takeoff configuration (flaps and slats), as the takeoff segment of a mission holds it.
    altitude : float
        Airport altitude [m].
    delta_ISA : float
        Temperature offset from the standard atmosphere [K].

    Results, one row
    ----------------
    freestream                                   the airport, and the takeoff safety speed V2 as the velocity
    weights.vehicle.mass                         takeoff mass [kg]
    performance.field_length                     takeoff field length [m]
    performance.second_segment_climb_gradient    climb gradient with one engine out [-]
    performance.stall_speed                      stall speed of the configuration [m/s]
    performance.maximum_lift_coefficient         maximum lift coefficient of the configuration [-]
    """
    def __defaults__(self):
        self.tag           = 'take_off_field_length'
        self.analyses      = None
        self.configuration = None
        self.altitude      = 0.0
        self.delta_ISA     = 0.0
        self.results       = Results()

    def evaluate(self):
        """Estimates the field length and the climb gradient; see Results in the class."""
        apply_configuration(self.analyses.vehicle, self.configuration)
        self.results = estimate_take_off_field_length(analyses=self.analyses, altitude=self.altitude, delta_ISA=self.delta_ISA)
        return self
