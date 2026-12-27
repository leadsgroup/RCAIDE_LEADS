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

    def design_numbers(self):
        """
        What the last evaluate() found that a pass on JAX values takes as given, as a tuple of arrays: nothing here.
        An evaluation with its own derivatives returns its results and their gradients at the design.
        """
        return ()

    def evaluate_traced(self, traced, design_numbers):
        """
        The results as a function of a copy of the aircraft that holds JAX values, for the derivatives of a design
        problem.

        Parameters
        ----------
        traced : Evaluation
            The copy of this evaluation on a copy of the aircraft whose values depend on the design variables.
        design_numbers : tuple
            Of design_numbers(), as arrays or as the traced arguments of a compiled program.

        Returns
        -------
        None
            traced.results is set. Here the copy is evaluated, so the method must run on JAX values; an evaluation
            with its own derivatives moves its results along them instead.
        """
        traced.evaluate()
        return
