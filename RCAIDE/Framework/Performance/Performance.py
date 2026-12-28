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
    A set of performance evaluations of an aircraft, appended by tag as segments are appended to a mission.
    evaluate() runs them in order and each keeps what its method returned in its results, so that
    performance.takeoff.results holds those of the evaluation tagged 'takeoff'. A design problem runs its set after
    it solves its missions.
    """
    def evaluate(self):
        """Runs every evaluation in the order appended and returns the set."""
        for evaluation in self.values():
            evaluation.evaluate()
        return self
