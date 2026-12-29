# RCAIDE/Framework/Analyses/Aerostructures/Aerostructures.py
# 
# 
# Created:  Mar 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE imports   
from RCAIDE.Framework.Core     import Data
from RCAIDE.Framework.Analyses import Analysis  


# ----------------------------------------------------------------------------------------------------------------------
#  Aerostructures
# ---------------------------------------------------------------------------------------------------------------------- 
class Aerostructures(Analysis):
    """This is the base class for aerostructures analyses. It contains functions
    that are built into the default class.

    Settings:
    discretization                  number of beam elements along the semispan
    discretization_by_segment       {wing tag: number of beam elements of each wing segment, root to tip}, summing to
                                    discretization. None divides the elements in proportion to the span of each segment at
                                    every setup; give it in an optimization so the beam keeps its structure
    load_factor                     load factor of the inertial loads
    verification_pressure           uniform pressure [Pa] replacing the aerodynamic loads, for verifying the beam; None in use
    aeroelastic_coupling            'decoupled': rigid-wing loads; 'coupled': VLM and FEA iterated to convergence
    use_flexible_wing_aerodynamics  with 'coupled', True: the mission flies the lift, drag and moments of the deformed
                                    wing; False: the mission flies the rigid wing and only the structure is coupled.
                                    Without the reduced-order model the mission then evaluates the vortex lattice
                                    and the beams directly: use_surrogate of both analyses is set to False
    spar_cutouts                    True applies each wing's structural.spar_cutouts to its section properties
    factor_of_safety                ultimate over limit load, 14 CFR 25.303; margins of safety are taken at ultimate load
    stiffened_panel_efficiency      efficiency of the stiffened compression skin, Torenbeek, TU Delft LR-693
                                    (0.8 Z-stringers, 0.9 hat-stringers)
    web_shear_buckling_coefficient  shear buckling coefficient of the spar webs between ribs, NACA TN 3781, Table 7
                                    (5.35 simply supported edges, 8.98 clamped)
    minimum_gauge_thickness         thinnest skin the sizing allows [m]: 0.02 in, Ardema et al., NASA TM-110392, Table 8
    utilization_aggregation_sharpness  sharpness of the smooth aggregate of the strength and buckling utilizations
                                    (compute_structural_utilization): 100, the default of OpenMDAO and GEMSEO, a convention

    Assumptions:
    None

    Source:
    N/A
    """
    def __defaults__(self):
        """This sets the default values and methods for the analysis.

        Assumptions:
        None

        Source:
        N/A

        Inputs:
        None

        Outputs:
        None

        Properties Used:
        N/A
        """           
        self.tag                                     = 'aerostructures'
        self.settings                                = Data()
        self.settings.discretization                 = 400
        self.settings.discretization_by_segment      = None
        self.settings.load_factor                    = 1.0
        self.settings.verification_pressure          = None
        self.settings.aeroelastic_coupling           = 'decoupled'
        self.settings.use_flexible_wing_aerodynamics = True
        self.settings.spar_cutouts                   = False
        self.settings.factor_of_safety               = 1.5
        self.settings.stiffened_panel_efficiency     = 0.8
        self.settings.web_shear_buckling_coefficient = 5.35
        self.settings.minimum_gauge_thickness        = 0.000508
        self.settings.utilization_aggregation_sharpness = 100.
        
    def evaluate(self,state, vehicle):
        """The default evaluate function.

        Assumptions:
        None

        Source:
        N/A

        Inputs:
        None

        Outputs:
        results   <Results class> (empty)

        Properties Used:
        N/A
        """           
        
        results = Data()
        
        return results
    
    def post_process(self):
        """The default post processing function.

        Assumptions:
        None

        Source:
        N/A

        Inputs:
        None

        Outputs:
        None

        Properties Used:
        N/A
        """         
        
        return     