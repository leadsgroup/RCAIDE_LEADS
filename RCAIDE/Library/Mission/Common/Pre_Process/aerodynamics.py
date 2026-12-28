# RCAIDE/Library/Missions/Common/Pre_Process/aerodynamics.py
# 
# 
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 
import  RCAIDE  
from RCAIDE.Library.Mission.Common.Pre_Process.configurations import apply_configuration
from RCAIDE.Library.Mission.Common.Update.aerostructures      import exact_flexible_wing_is_selected
import os, sys

# ----------------------------------------------------------------------------------------------------------------------
#  aerodynamics
# ----------------------------------------------------------------------------------------------------------------------  
def aerodynamics(mission):
    """
    Initializes and processes aerodynamic models for mission segments

    Parameters
    ----------
    mission : Mission
        The mission containing segments to be analyzed
            - analyses.aerodynamics : Analysis
                Aerodynamic analysis module
                - vehicle : Vehicle
                    Aircraft geometry definition
                    - wings : list
                        Wing geometry definitions
                - process.compute.lift.inviscid_wings : Process
                    Lift computation process
                - surrogates : Data
                    Aerodynamic surrogate models 

    Notes
    -----
    This function prepares the aerodynamic analysis for each mission segment.
    It ensures proper wing geometry computation and manages aerodynamic
    surrogate models across segments for computational efficiency.

    The function performs the following steps:
        1. Computes wing planform properties
        2. Reuses previous segment's aerodynamic data when possible
        3. Initializes new aerodynamic analyses when needed

    **Wing Processing**
    
    For each wing:
        - Uses wing_planform

    **Major Assumptions**
        * Valid wing geometry definitions
        * Compatible aerodynamic models between segments
        * Proper initialization of first segment
        * Continuous aerodynamic characteristics

    Returns
    -------
    None
        Updates mission segment analyses directly

    See Also
    --------
    RCAIDE.Library.Methods.Geometry.Planform
    """                    
    initialized = {}
    for tag,segment in mission.segments.items(): 
        apply_configuration(segment.analyses.vehicle, segment.configuration)

        # the exact flexible wing re-solves the vortex lattice and the beams at every control point, so neither
        # analysis uses its surrogate
        if exact_flexible_wing_is_selected(segment.analyses):
            segment.analyses.aerodynamics.settings.use_surrogate   = False
            segment.analyses.aerostructures.settings.use_surrogate = False

        if type(segment) ==  RCAIDE.Framework.Mission.Segments.Vertical_Flight.Climb or  \
           type(segment) ==  RCAIDE.Framework.Mission.Segments.Vertical_Flight.Hover or \
           type(segment) ==  RCAIDE.Framework.Mission.Segments.Vertical_Flight.Descent:
            pass
        else:        
            if segment.analyses.aerodynamics != None:
                # segments share the analysis initialized by the first one that makes the same surrogate choice
                choice   = bool(segment.analyses.aerodynamics.settings.get('use_surrogate', True))
                last_tag = initialized.get(choice, None)
                if last_tag!=  None and 'compute' in mission.segments[last_tag].analyses.aerodynamics.process.keys(): 
                    segment.analyses.aerodynamics.process.compute.lift.inviscid_wings = mission.segments[last_tag].analyses.aerodynamics.process.compute.lift.inviscid_wings
                    # the steps of the converged segment (the slopes of the direct path) go with the evaluation
                    segment.analyses.aerodynamics.process.post_process                = mission.segments[last_tag].analyses.aerodynamics.process.post_process
                    # the lattice layouts are those of this segment's vehicle, with its configuration applied
                    segment.analyses.aerodynamics.lattice_layouts                     = RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.lattice_layouts_or_held(segment.analyses.vehicle, segment.analyses.aerodynamics.settings, segment.analyses.aerodynamics.lattice_layouts)
                    segment.analyses.aerodynamics.surrogates                          = mission.segments[last_tag].analyses.aerodynamics.surrogates  
                    segment.analyses.aerodynamics.vortex_distribution                 = mission.segments[last_tag].analyses.aerodynamics.vortex_distribution
                    if segment.analyses.aerodynamics is not mission.segments[last_tag].analyses.aerodynamics:
                        segment.analyses.aerodynamics.surrogate_owner                 = mission.segments[last_tag].analyses.aerodynamics
                    segment.analyses.aerodynamics.aileron_flag                        = mission.segments[last_tag].analyses.aerodynamics.aileron_flag 
                    segment.analyses.aerodynamics.flap_flag                           = mission.segments[last_tag].analyses.aerodynamics.flap_flag    
                    segment.analyses.aerodynamics.rudder_flag                         = mission.segments[last_tag].analyses.aerodynamics.rudder_flag  
                    segment.analyses.aerodynamics.elevator_flag                       = mission.segments[last_tag].analyses.aerodynamics.elevator_flag
                    segment.analyses.aerodynamics.slat_flag                           = mission.segments[last_tag].analyses.aerodynamics.slat_flag  
                else:  
                    segment.analyses.aerodynamics.filename =  os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), segment.analyses.vehicle.tag +"_" + segment.analyses.aerodynamics.tag +"_aero_training_data.pkl")
                    # the vortex lattice trains the structural surrogate along with its own; the other methods do not need it
                    aerostructures = segment.analyses.aerostructures
                    if aerostructures != None and aerostructures.settings.use_surrogate and not aerostructures.settings.use_reduced_order_model:
                        segment.analyses.aerodynamics.initialize(segment.analyses.vehicle, aerostructural_analyses = aerostructures)
                    else:
                        segment.analyses.aerodynamics.initialize(segment.analyses.vehicle)
                    initialized[choice] = tag
                segment.analyses.aerodynamics.append_operating_conditions(segment)
    return 