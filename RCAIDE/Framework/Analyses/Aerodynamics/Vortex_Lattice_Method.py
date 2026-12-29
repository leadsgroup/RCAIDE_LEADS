# RCAIDE/Framework/Analyses/Aerodynamics/Vortex_Lattice_Method.py
#  
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE imports   
from RCAIDE.Framework.Core                                     import Data, Units
from RCAIDE.Framework.Analyses                                 import Process 
from RCAIDE.Library.Methods.Aerodynamics                       import Common
from .Aerodynamics                                             import Aerodynamics 
from RCAIDE.Framework.Analyses.Common.Process_Geometry         import Process_Geometry 
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method import *   
from RCAIDE.Framework.Mission.Common                           import Results
from RCAIDE.Library.Methods.Stability.Common.compute_longitudinal_derivatives import compute_longitudinal_derivatives
from RCAIDE.Library.Methods.Stability.Common.compute_lateral_derivatives import compute_lateral_derivatives

# package imports 
import numpy as np 
import pickle
from copy import deepcopy

# the last training made in this process with settings.reuse_training_in_process, and the surrogate inputs it was made
# from: another analysis with equal inputs (another vehicle build of the same design) takes it instead of training again
LAST_TRAINING = {}

# ----------------------------------------------------------------------------------------------------------------------
#  Vortex_Lattice_Method
# ---------------------------------------------------------------------------------------------------------------------- 
class Vortex_Lattice_Method(Aerodynamics):
    """This is a subsonic aerodynamic buildup analysis based on the vortex lattice method

     Assumptions:
     Stall effects are negligible 

     Settings:
     number_of_spanwise_vortices_by_segment   {wing tag: number of spanwise panels of each wing segment, root to tip},
                                              summing to number_of_spanwise_vortices. None spreads the stations over
                                              the semispan. Given, the stations of a segment are evenly spaced between
                                              its breaks and move with them: a panel edge lies on every break and the
                                              lattice keeps its structure over the designs of an optimization
 
     Source:
     N/A
 
     Inputs:
     None
 
     Outputs:
     None
 
     Properties Used:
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
        self.tag                                                    = 'Vortex_Lattice_Method'  
        self.vehicle                                                = Data()
        self.process                                                = Process()
        self.process.initialize                                     = Process()  
                    
        # settings              
        self.settings.number_of_spanwise_vortices                   = 30
        self.settings.number_of_spanwise_vortices_by_segment        = None
        self.settings.number_of_chordwise_vortices                  = 15  
        self.settings.number_of_fuselage_spanwise_vortices          = 4
        self.settings.number_of_fuselage_chordwise_vortices         = 10 
        self.settings.model_fuselage                                = False 
        self.settings.spanwise_cosine_spacing                       = True
        self.settings.leading_edge_suction_multiplier               = 1.0  
        self.settings.horizontal_tail_dynamic_pressure_ratio        = 1.0  # q_h/q at the horizontal tail (Raymer Eq. 16.6)
        self.settings.use_VORLAX_matrix_calculation                 = False
        self.settings.train_surrogates                              = True
        self.settings.reuse_training_in_process                     = False

        # conditions table, used for surrogate model training
        self.training                                               = Data() 
        self.training_vehicle                                       = None  # vehicle the surrogates were trained on
        self.surrogate_inputs                                       = None  # values the surrogates were built from
        self.structure_trained                                      = False
        self.lattice_layouts                                        = None  # lattice layout of each wing, of the direct path
        self.clean_lattice_layouts                                  = None  # lattice layout of each wing without its control surfaces
        self.surrogate_owner                                        = None  # analysis owning shared surrogates, set by the aerodynamics pre-process
        self.training.angle_of_attack                               = np.array([ -2. , 1E-20 , 2.0, 5.0, 8.0, 12., 45.]) * Units.deg   
        self.training.Mach                                          = np.array([0.1  , 0.3,  0.5,  0.65 , 0.85 , 0.9, 1.3, 1.5 , 2.0  , 2.5  , 3.5])             
                                
                      
        self.training.subsonic                                      = None
        self.training.supersonic                                    = None
        self.training.transonic                                     = None

        self.training.altitude                                      = 0
        self.training.speed_of_sound                                = 343 
        self.training.angle_purtubation                             = 10 * Units.deg          
        self.training.reference_angle_perturbation                  = 2 * Units.deg
        self.training.speed_purtubation                             = 5  
        self.training.rate_purtubation                              = 0.05 * Units.deg / Units.sec   # 0.05 * Units.deg / Units.sec   
        self.training.control_surface_purtubation                   = 10 * Units.deg          
        self.training.sideslip_angle                                = np.array([10  , 5.0 ]) * Units.deg
        self.training.aileron_deflection                            = np.array([10  , 5.0 ]) * Units.deg
        self.training.elevator_deflection                           = np.array([10  , 5.0 ]) * Units.deg   
        self.training.rudder_deflection                             = np.array([10  , 1E-3 ]) * Units.deg
        self.training.flap_deflection                               = np.array([10  , 1E-3 ]) * Units.deg 
        self.training.slat_deflection                               = np.array([10  , 1E-3 ]) * Units.deg                      
        self.training.v                                             = np.array([10 , 5 ])  * Units.m / Units.sec 
        self.training.w                                             = np.array([10 , 5 ])  * Units.m / Units.sec   
        self.training.pitch_rate                                    = np.array([0.05 ,1E-20 ])  * Units.deg / Units.sec
        self.training.roll_rate                                     = np.array([0.05 ,1E-20 ])  * Units.deg / Units.sec
        self.training.yaw_rate                                      = np.array([0.05 ,1E-20 ])  * Units.deg / Units.sec 
        
        # control surface flags                  
        self.aileron_flag                                           = False
        self.flap_flag                                              = False
        self.rudder_flag                                            = False
        self.elevator_flag                                          = False
        self.slat_flag                                              = False
        self.flaperon_flag                                          = False
        self.elevon_flag                                            = False
        self.ruddervator_flag                                       = False
                                      
        # surrogoate models                                  
        self.surrogates                                             = Data() 
                         
        # blending function                  
        self.surrogates.subsonic_smoothing_min                      = 0.85
        self.surrogates.subsonic_smoothing_max                      = 0.95
        self.surrogates.supersonic_smoothing_min                    = 1.05
        self.surrogates.supersonic_smoothing_max                    = 1.15  
                 
        # build the evaluation process                 
        compute                                                     = Process() 
        compute.lift                                                = Process() 
        compute.lift.inviscid_wings                                 = None 
        compute.lift.fuselage                                       = Common.Lift.fuselage_correction
        compute.drag                                                = Process()
        compute.drag.parasite                                       = Process()
        compute.drag.parasite.wings                                 = Process_Geometry('wings')
        compute.drag.parasite.wings.wing                            = Common.Drag.parasite_drag_wing 
        compute.drag.parasite.fuselages                             = Process_Geometry('fuselages')
        compute.drag.parasite.fuselages.fuselage                    = Common.Drag.parasite_drag_fuselage
        compute.drag.parasite.booms                                 = Process_Geometry('booms')
        compute.drag.parasite.booms.boom                            = Common.Drag.parasite_drag_fuselage 
        compute.drag.parasite.nacelles                              = Common.Drag.parasite_drag_nacelle
        compute.drag.parasite.pylons                                = Common.Drag.parasite_drag_pylon
        compute.drag.parasite.total                                 = Common.Drag.parasite_total
        compute.drag.induced                                        = Common.Drag.induced_drag 
        compute.drag.cooling                                        = Common.Drag.cooling_drag        
        compute.drag.compressibility                                = Common.Drag.compressibility_drag 
        compute.drag.miscellaneous                                  = Common.Drag.miscellaneous_drag 
        compute.drag.form                                           = Common.Drag.form_drag   
        compute.drag.trim                                           = Common.Drag.trim_drag 
        compute.drag.total                                          = Common.Drag.total_drag
        self.process.compute                                        = compute

        # the steps taken once on the converged segment, set by initialize
        self.process.post_process                                   = Process()
        

    def initialize(self, vehicle, aerostructural_analyses = None): 

        # the surrogates are kept when nothing they were built from has changed
        self.structure_trained = aerostructural_analyses is not None
        inputs = surrogate_inputs(self, vehicle, self.structure_trained)
        if self.settings.use_surrogate and self.settings.train_surrogates and same_surrogate_inputs(inputs, self.surrogate_inputs):
            return
        # surrogates built from a training held for another vehicle are not those of these inputs
        self.surrogate_inputs = deepcopy(inputs) if self.settings.train_surrogates else None

        # clean-wing mesh, one case: the geometry the surrogates are trained on and the wing-on-rotor coupling uses
        clean_wing_vehicle = deepcopy(vehicle)
        for wing in clean_wing_vehicle.wings:
            wing.control_surfaces = []
        # what fixes the structure of the lattice is found from NumPy values and held, so that a pass with JAX values
        # and a compiled segment generate the lattice from the vehicle
        self.clean_lattice_layouts = lattice_layouts_or_held(clean_wing_vehicle, self.settings, self.clean_lattice_layouts)
        self.lattice_layouts       = lattice_layouts_or_held(vehicle, self.settings, self.lattice_layouts)
        self.vortex_distribution = generate_vortex_distribution(Results(), self.settings, clean_wing_vehicle, self.clean_lattice_layouts)

        use_surrogate        = self.settings.use_surrogate 
        reuse_training_data  = self.settings.reuse_training_data   

        # If we are using the surrogate
        if use_surrogate == True:
            #  training data
            if not self.settings.train_surrogates:
                if self.training.subsonic is None:
                    raise ValueError(f"{self.tag}: train_surrogates is False but the analysis holds no training")
            elif reuse_training_data:
                with open(self.filename, 'rb') as file:
                    self.training = pickle.load(file) 
                print("\n Aerodynamic training data loaded. Delete the file and rerun to regenerate.")
            elif self.settings.reuse_training_in_process and same_surrogate_inputs(inputs, LAST_TRAINING.get('inputs')):
                # the surrogates of equal inputs are equal: the training of another build of this design is taken
                self.training = LAST_TRAINING['training']
            else:
                if aerostructural_analyses is not None:
                    print("\n Creating aerodynamic and aerostructural surrogates ...")
                else:
                    print("\n Creating aerodynamic surrogate ...")
                train_VLM_surrogates(self, vehicle,aerostructural_analyses)
                if self.settings.reuse_training_in_process:
                    LAST_TRAINING['inputs']   = deepcopy(inputs)
                    LAST_TRAINING['training'] = self.training
    
                if self.settings.store_training_data:
                    with open(self.filename, 'wb') as file:
                        pickle.dump(self.training, file) 

            build_VLM_surrogates(self, vehicle,aerostructural_analyses)
            self.training_vehicle = vehicle
            # False holds for one initialize only, so the analysis it leaves has the settings of a trained one
            self.settings.train_surrogates = True
    
        # build the evaluation process
        compute   =  self.process.compute                  
        # the stability derivatives are completed once on the converged segment: no residual reads them
        post_process = Process()
        if use_surrogate == True: 
            compute.lift.inviscid_wings        = evaluate_surrogate
        else:
            compute.lift.inviscid_wings        = evaluate_no_surrogate
            post_process.stability_derivatives = compute_stability_derivatives_by_perturbation
        post_process.longitudinal_derivatives  = compute_longitudinal_derivatives
        post_process.lateral_derivatives       = compute_lateral_derivatives
        self.process.post_process              = post_process
        return 
    
         
    def append_operating_conditions(self, segment):
        """Allocates the aerodynamic outputs, including the spanwise lift sized by the mesh and, for the wing-on-rotor
        interaction, the vortex strengths; NaN until computed."""
        Aerodynamics.append_operating_conditions(self, segment)
        rows         = segment.state.ones_row(1).shape[0]
        aerodynamics = segment.state.conditions.aerodynamics
        aerodynamics.coefficients.lift.spanwise = np.full((rows, self.vortex_distribution.Y_SW.shape[1]), np.nan)   # per strip
        if any(network.wing_on_rotor_coupling for network in segment.analyses.vehicle.networks):
            aerodynamics.gamma                  = np.full((rows, self.vortex_distribution.XC.shape[1]), np.nan)     # per panel
        return

    def train_supersonic_surrogates(self):
        """Trains and builds the supersonic and transonic surrogates on first need (see evaluate_surrogate)."""
        train_VLM_supersonic_surrogates(self, self.training_vehicle)
        build_VLM_surrogates(self, self.training_vehicle)
        if self.settings.store_training_data:
            with open(self.filename, 'wb') as file:
                pickle.dump(self.training, file)
        return

    def evaluate(self,state, vehicle):
        """The default evaluate function.

        Assumptions:
        None

        Source:
        N/A

        Inputs:
        None

        Outputs:
        results   <RCAIDE data class>

        Properties Used:
        self.settings
        self.vehicle
        """          
        settings = self.settings 
        results  = self.process.compute(state,settings,vehicle)
        
        return results