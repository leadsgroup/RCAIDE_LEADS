# RCAIDE/Framework/Performance/Performance.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Container

# ----------------------------------------------------------------------------------------------------------------------
#  Performance
# ----------------------------------------------------------------------------------------------------------------------
class Performance(Container):
    """
    The performance evaluations of an aircraft, by their tags. evaluate() runs each, as mission.evaluate() runs the
    segments of a mission, and each evaluation keeps its answer in its results.
    """
    def evaluate(self):
        """Runs every evaluation and returns the set, so that results.takeoff.results holds those of 'takeoff'."""
        for evaluation in self.values():
            evaluation.evaluate()
        return self
