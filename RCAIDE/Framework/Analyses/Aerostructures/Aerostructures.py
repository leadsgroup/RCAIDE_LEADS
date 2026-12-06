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

# package imports 
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Aerostructures
# ---------------------------------------------------------------------------------------------------------------------- 
class Aerostructures(Analysis):
    """This is the base class for aerostructures analyses. It contains functions
    that are built into the default class.
    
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
        self.tag                    = 'aerostructures'   
        self.settings               = Data() 
        self.settings.discretization         = 400
        self.settings.load_factor           = 1.0
        # Uniform pressure [Pa] override for beam-solver verification; None in production.
        self.settings.verification_pressure = None
        # 'decoupled' (default): rigid-wing loads only, today's behavior unchanged.
        # 'coupled': iterate VLM<->FEA to convergence at every training sample.
        self.settings.aeroelastic_coupling  = 'decoupled'
        # True: apply each wing's structural.spar_cutouts (circular spar web holes) to its section properties.
        self.settings.spar_cutouts          = False
        # Ultimate load over limit load, 14 CFR 25.303. The margins of safety are taken at ultimate load.
        self.settings.factor_of_safety      = 1.5
        # Efficiency of the stiffened compression skin (Torenbeek, TU Delft LR-693: 0.8 Z-stringers, 0.9 hat-stringers).
        self.settings.stiffened_panel_efficiency = 0.8
        # Shear buckling coefficient of the spar webs between ribs (NACA TN 3781, Table 7: 5.35 simply supported edges, 8.98 clamped).
        self.settings.web_shear_buckling_coefficient = 5.35
        # Thinnest skin the wing box sizing allows [m]: 0.02 in, the wing minimum gage of Ardema et al., NASA TM-110392, Table 8.
        self.settings.minimum_gauge_thickness = 0.000508
        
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