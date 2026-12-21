# RCAIDE/Framework/Performance/Evaluation.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Data

# ----------------------------------------------------------------------------------------------------------------------
#  Evaluation
# ----------------------------------------------------------------------------------------------------------------------
class Evaluation(Data):
    """
    A question about the whole aircraft at stated conditions, answered with the analyses of one configuration and
    outside a mission: the base class of the performance evaluations.

    Attributes
    ----------
    tag : str
        Name of the evaluation; its results are stored under it.
    analyses : Analyses.Vehicle
        Analyses of the vehicle the evaluation uses. analyses.vehicle is the aircraft.
    configuration : Data, optional
        The configuration the aircraft is evaluated in, as a mission segment holds it (segment.configuration).
        None leaves the vehicle as it is.
    results : Data
        What the last evaluate() found, with the fields the class of the evaluation documents.
    """
    def __defaults__(self):
        self.tag           = 'evaluation'
        self.analyses      = None
        self.configuration = None
        self.results       = Data()

    def evaluate(self):
        """Answers the question, stores the answer in self.results and returns the evaluation."""
        raise NotImplementedError
