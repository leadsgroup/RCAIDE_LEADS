# RCAIDE/Framework/Performance/Evaluation.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Data
from RCAIDE.Framework.Mission.Common import Conditions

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
    results : Conditions
        What the last evaluate() found, with one row for each case of the evaluation: its answers by name, and the
        flight condition of the case in branches named as in a mission segment's conditions. It holds only what the
        evaluation computed.
    """
    def __defaults__(self):
        self.tag           = 'evaluation'
        self.analyses      = None
        self.configuration = None
        self.results       = Conditions()

    def evaluate(self):
        """Answers the question, stores the answer in self.results and returns the evaluation."""
        raise NotImplementedError

    def evaluate_moved(self, plus, minus, step, solve):
        """
        The results at a design moved up and down by step in one variable, for the derivatives of a design problem.

        Parameters
        ----------
        plus, minus : Evaluation
            The copies of this evaluation on the two moved copies of the aircraft.
        step : float
            The move of the variable.
        solve : bool
            True when the design problem solves the moved designs again (its finite difference method).

        Returns
        -------
        None
            plus.results and minus.results are set. Here the two copies are evaluated again; an evaluation with its
            own derivatives moves its results along them instead.
        """
        plus.evaluate()
        minus.evaluate()
        return
