# RCAIDE/Framework/Performance/Limit_Loads.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Mission.Common import Conditions
from .Evaluation import Evaluation
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.evaluate_limit_loads import evaluate_limit_loads, evaluate_moved_limit_loads, evaluate_traced_limit_loads, limit_load_design_numbers

# ----------------------------------------------------------------------------------------------------------------------
#  Limit_Loads
# ----------------------------------------------------------------------------------------------------------------------
class Limit_Loads(Evaluation):
    """
    The wing structure at limit loads: at each load case the exact flexible wing is solved at the angle of attack at
    which the wing carries the lift of the case.

    Attributes
    ----------
    analyses : Analyses.Vehicle
        Analyses of the problem's vehicle with geometry, aerodynamics (vortex lattice) and aerostructures (beams).
        They are not those of the missions, which may fly the rigid wing.
    load_cases : function
        load_cases(vehicle) gives the list of load cases (see compute_maneuver_load_cases) of a vehicle. The number
        of cases and their tanks may not change with the design; their numbers (mass, speed) may.
    configuration : Data, optional
        The configuration the cases are flown in, as a mission segment holds it (segment.configuration), such as that
        of the cruise segment for the clean wing. The missions leave the vehicle in the configuration last applied,
        so a problem with configurations gives one here. None leaves the vehicle as it is.
    wing_tag : str
        Tag of the wing that carries the lift and whose response is given.
    tolerance : float
        Largest change of deflection over span in one pass at which a case is converged.
    maximum_iterations : int
        Pass limit of a case.
    compiled : Data
        The compiled cases and their gradients, made by the first evaluation.
    design : Data
        The numbers of the design last evaluated, and its gradients once a derivative asked for them.

    Results, one row for each load case
    -----------------------------------
    load_factor                                                  load factor of the case
    freestream.mach_number, dynamic_pressure, density, gravity   the flight condition of the case
    weights.vehicle.mass                                         mass of the aircraft in the case [kg]
    aerostructures[wing_tag].utilization      smooth aggregate of load over allowable in strength and buckling
    aerostructures[wing_tag].tip_deflection   vertical deflection of the wing tip [m]
    aerostructures.convergence.converged      True where the coupled solve of the case converged
    """
    def __defaults__(self):
        self.tag                = 'limit_loads'
        self.analyses           = None
        self.results            = Conditions()
        self.load_cases         = None
        self.configuration      = None
        self.wing_tag           = 'main_wing'
        self.tolerance          = 1e-8
        self.maximum_iterations = 200
        self.compiled           = None
        self.design             = None

    def evaluate(self):
        """Solves the wing at each load case; see Results in the class."""
        self.results = evaluate_limit_loads(self)
        return self

    def evaluate_moved(self, plus, minus, step, solve):
        """The results at the two moved designs: those of the design moved along the adjoint gradients of the cases,
        or with solve the cases solved at the two moved aircraft."""
        plus.results, minus.results = evaluate_moved_limit_loads(self, plus.analyses.vehicle, minus.analyses.vehicle, step, solve)
        return

    def design_numbers(self):
        """The numbers of the cases, the results and the adjoint gradients of the cases at the design last evaluated."""
        return limit_load_design_numbers(self)

    def evaluate_traced(self, traced, design_numbers):
        """The results as a function of the copy's vehicle, which holds JAX values: those of the design moved along
        the adjoint gradients of the cases."""
        traced.results = evaluate_traced_limit_loads(self, traced.analyses.vehicle, design_numbers)
        return
