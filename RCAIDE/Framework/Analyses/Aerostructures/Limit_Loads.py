# RCAIDE/Framework/Analyses/Aerostructures/Limit_Loads.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Analyses import Analysis
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.evaluate_limit_loads import evaluate_limit_loads, limit_load_derivatives

# ----------------------------------------------------------------------------------------------------------------------
#  Limit_Loads
# ----------------------------------------------------------------------------------------------------------------------
class Limit_Loads(Analysis):
    """
    The wing structure at limit loads: at each load case the exact flexible wing is solved at the angle of attack at
    which the wing carries the lift of the case. It is one of the vehicle analyses of a design problem
    (Design_Problem.vehicle_analyses), which run outside the missions.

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

    Notes
    -----
    Outputs of evaluate, with c the number of the case in the list, from 0:
        limit_load_utilization_c      smooth aggregate of load over allowable in strength and buckling
        limit_load_tip_deflection_c   vertical deflection of the wing tip [m]
    """
    def __defaults__(self):
        self.tag                = 'limit_loads'
        self.analyses           = None
        self.load_cases         = None
        self.configuration      = None
        self.wing_tag           = 'main_wing'
        self.tolerance          = 1e-8
        self.maximum_iterations = 200
        self.compiled           = None
        self.design             = None

    def evaluate(self, vehicle):
        """The utilization and the tip deflection of the wing at each load case, {output name: value}."""
        return evaluate_limit_loads(self, vehicle)

    def derivatives(self, plus_vehicle, minus_vehicle, step, finite_difference=False):
        """The derivative of every output of evaluate with respect to one variable, {output name: derivative}, from
        the two copies of the vehicle moved up and down by step in that variable."""
        return limit_load_derivatives(self, plus_vehicle, minus_vehicle, step, finite_difference)
