# RCAIDE/Framework/Performance/Evaluation.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Data
from RCAIDE.Framework.Mission.Common import Conditions
from RCAIDE.Library.Mission.Common.Pre_Process import apply_configuration

# ----------------------------------------------------------------------------------------------------------------------
#  Evaluation
# ----------------------------------------------------------------------------------------------------------------------
class Evaluation(Data):
    """
    One performance method run on one configuration of the aircraft, outside a mission.

    Attributes
    ----------
    tag : str
        Name of the evaluation; a set of evaluations (Performance) holds it under this name.
    method : function
        The performance method to run, such as compute_take_off_field_length. It is called as
        method(analyses, **inputs) and returns its results.
    analyses : Analyses.Vehicle
        Analyses of the configuration. analyses.vehicle is the aircraft.
    configuration : Data, optional
        The configuration the aircraft is evaluated in, as a mission segment holds it (segment.configuration), such
        as the flaps and slats of the takeoff. None leaves the vehicle as it is.
    inputs : Data
        Arguments of the method by name, such as altitude, delta_ISA or weight. Empty leaves the method's defaults.
    results : Conditions
        What the method returned at the last evaluate(): its answers by name (results.field_length), and the flight
        condition in branches named as in a mission segment's conditions.
    """
    def __defaults__(self):
        self.tag           = 'evaluation'
        self.method        = None
        self.analyses      = None
        self.configuration = None
        self.inputs        = Data()
        self.results       = Conditions()

    def evaluate(self):
        """Applies the configuration, runs the method, stores what it returns in self.results and returns the evaluation."""
        apply_configuration(self.analyses.vehicle, self.configuration)
        self.results = self.method(self.analyses, **self.inputs)
        return self
