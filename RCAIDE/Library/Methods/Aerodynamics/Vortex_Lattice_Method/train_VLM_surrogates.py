# RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/train_VLM_surrogates.py
#
# Created: Aug 2025, M. Clarke
# Modified: Oct 2026, H. Hussien
# Modified: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE imports
import RCAIDE
from RCAIDE.Framework.Core import  Data, Units, array_namespace
from RCAIDE.Library.Plots import *
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM   import VLM
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution import generate_vortex_distribution, repeat_vortex_distribution
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.compute_zero_lift_moment import compute_zero_lift_moment
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA   import FEA
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.converge_aeroelastic import converge_aeroelastic
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.control_surface_registry import lookup as cs_lookup, CONTROL_SURFACE_TYPES, HIGH_LIFT_LETTERS, HIGH_LIFT_DRAG_TERMS

# package imports
import numpy  as np
from copy import deepcopy

# ----------------------------------------------------------------------------------------------------------------------
#  Vortex_Lattice
# ---------------------------------------------------------------------------------------------------------------------- 
# angle of attack of the second set of high-lift induced drag cases
HIGH_LIFT_TRAINING_ANGLE = 5.0 * Units.deg

SIDESLIP_AND_RATE_DERIVATIVES = ["dCY_dbeta", "dCL_dbeta", "dCN_dbeta", "dCZ_dq", "dCM_dq", "dCY_dp", "dCL_dp", "dCN_dp", "dCY_dr", "dCL_dr", "dCN_dr"]

def train_VLM_surrogates(aerodynamics, vehicle,aerostructural_analyses=None):
    """Call methods to run VLM for sample point evaluation. 
    
    Assumptions:
        CY_beta multiplied by -1,  
        CN Rudder derivatives multiplied by -1, verified against literature (this is not multiplied here but is in the VLM.py)
        
    Source:
        None

    Args:
        aerodynamics       : VLM analysis          [unitless] 
        
    Returns: 
        None    
    """
 
    Mach          = aerodynamics.training.Mach
    training      = aerodynamics.training
    sub_len       = int(sum(Mach<1.))
    sub_Mach      = Mach[:sub_len]
    sup_Mach      = Mach[sub_len:]

    training.subsonic    =  train_model(aerodynamics, sub_Mach, vehicle, aerostructural_analyses=aerostructural_analyses)

    # supersonic/transonic surrogates are trained on first need (see train_VLM_supersonic_surrogates)
    training.supersonic  = None
    training.transonic   = None
    return 

def train_VLM_supersonic_surrogates(aerodynamics, vehicle):
    """Trains the supersonic and transonic surrogates; called the first time a flight condition reaches
    the subsonic smoothing limit, so subsonic-only missions never pay for them.

    Args:
        aerodynamics       : VLM analysis, already trained subsonic
        vehicle            : vehicle the subsonic surrogates were trained on

    Returns:
        None
    """
    Mach          = aerodynamics.training.Mach
    training      = aerodynamics.training
    sub_len       = int(sum(Mach<1.))
    sub_Mach      = Mach[:sub_len]
    sup_Mach      = Mach[sub_len:]
    if len(sup_Mach) > 2:
        training.supersonic  =  train_model(aerodynamics, sup_Mach, vehicle)
        training.transonic   =  train_transonic_model(aerodynamics, training.subsonic,training.supersonic,sub_Mach, sup_Mach, vehicle)
    return
    
def train_model(aerodynamics,Mach, vehicle, layouts=None, compiled=None, aerostructural_analyses=None):
    """Sub function that call methods to run VLM for sample point evaluation.

    Assumptions:
        None

    Source:
        None

    Args:
        aerodynamics       : VLM analysis          [unitless]
        Mach               : training Mach numbers [unitless]
        vehicle            : vehicle; its numbers can be JAX values, and the tables are then JAX arrays
        layouts            : lattice layout of each wing by its tag (wing_lattice_layout), needed on JAX
        compiled           : Compiled_Lattice_Cases of the vehicle; the flow cases are then evaluated by its
                             compiled functions instead of calls of the vortex lattice
        aerostructural_analyses : aerostructures analysis; the structure is then solved at every training case (NumPy)

    Returns:
        training           : tables of the coefficients and their derivatives
    """
    settings       = aerodynamics.settings
    settings_str   = aerostructural_analyses.settings if aerostructural_analyses is not None else None
    AoA            = aerodynamics.training.angle_of_attack                  
    training       = Data()
    training.Mach  = Mach 
    
    # loop through wings to determine what control surfaces are present; each surface's deflections are stored and
    # set to zero for the training
    stored_deflections = []
    delta_train        = {}
    for wing in vehicle.wings:
        for control_surface in wing.control_surfaces:
            stored_deflections.append((control_surface, control_surface.deflection, control_surface.secondary_deflection))
            for letter, name, channel, flag, deflection_attr in cs_lookup(control_surface):
                delta_train[letter] = getattr(aerodynamics.training, channel + '_deflection')
                setattr(aerodynamics, flag, True)
            control_surface.deflection           = 0.
            control_surface.secondary_deflection = 0.
             
    len_Mach       = len(Mach)        
    len_AoA        = len(AoA)  
    
    # Every control surface is undeflected here, so the lattice is that of the clean wing. It is generated once, and
    # all the cases on it go through one call, so that each Mach number builds its influence matrix once.
    has_control_surfaces = any(len(wing.control_surfaces) > 0 for wing in vehicle.wings)
    if compiled is None:
        clean_cases      = [angle_of_attack_conditions(aerodynamics, Mach), reference_conditions(aerodynamics, Mach), sideslip_and_rate_conditions(aerodynamics, Mach)]
        if has_control_surfaces:
            clean_cases += [control_surface_conditions(Mach), high_lift_angle_conditions(Mach)]
        clean_lattice    = generate_vortex_distribution(control_surface_conditions(Mach[:1]),settings,vehicle,layouts)
        clean_results    = split_results(call_VLM(stack_conditions(clean_cases),settings,vehicle,clean_lattice), clean_cases)
    else:
        clean_results    = compiled.cases('clean', vehicle, Mach)
    xp               = array_namespace(clean_results[0].CLift)
    VLM_results      = clean_results[0]

    # the flexible wing: the structure solved at every angle of attack case; in the coupled mode the aerodynamic
    # tables come from the converged deformed wing
    if aerostructural_analyses is not None:
        VLM_results, a0, rho0 = train_structural_model(aerodynamics, Mach, vehicle, aerostructural_analyses, training)
    Clift_res        = VLM_results.CLift
    Cdrag_res        = VLM_results.CDrag_induced
    CX_res           = VLM_results.CX
    CY_res           = VLM_results.CY
    CZ_res           = VLM_results.CZ
    CL_res           = VLM_results.CL
    CM_res           = VLM_results.CM
    CN_res           = VLM_results.CN   

    training.Clift_spanwise  = VLM_results.sectional_CLift.reshape(len_Mach, len_AoA, np.shape(VLM_results.sectional_CLift)[1]).transpose(1, 0, 2)
    training.gamma_alpha     = VLM_results.gamma.reshape(len_Mach, len_AoA, np.shape(VLM_results.gamma)[1]).transpose(1, 0, 2)
    Clift_alpha              = xp.reshape(Clift_res,(len_Mach,len_AoA)).T
    Cdrag_induced_alpha      = xp.reshape(Cdrag_res,(len_Mach,len_AoA)).T
    CX_alpha                 = xp.reshape(CX_res,(len_Mach,len_AoA)).T
    CY_alpha                 = xp.reshape(CY_res,(len_Mach,len_AoA)).T
    CZ_alpha                 = xp.reshape(CZ_res,(len_Mach,len_AoA)).T
    CL_alpha                 = xp.reshape(CL_res,(len_Mach,len_AoA)).T
    CM_alpha                 = xp.reshape(CM_res,(len_Mach,len_AoA)).T
    CN_alpha                 = xp.reshape(CN_res,(len_Mach,len_AoA)).T
    
    # zero-lift moment from cases at +/- the reference perturbation (a VLM case at exactly zero incidence is noisy
    # for untwisted wings)
    reference     = reference_coefficients(clean_results[1], Mach)
    # STABILITY COEFFICIENTS  
    training.Clift_alpha               = Clift_alpha  
    training.Cdrag_induced_alpha       = Cdrag_induced_alpha   
    training.CX_alpha                  = CX_alpha
    training.CY_alpha                  = CY_alpha 
    training.CZ_alpha                  = CZ_alpha  
    training.CL_alpha                  = CL_alpha   
    training.CM_alpha                  = CM_alpha 
    training.CN_alpha                  = CN_alpha    
    training.CM_zero_lift              = reference.CM_zero_lift
            
    # derivatives at each training angle of attack
    training.update(sideslip_and_rate_derivatives(aerodynamics, Mach, vehicle, clean_results[2]))

    # control surface derivatives: one deflected run per channel against a single undeflected reference
    # shared by all channels; see control_surface_registry.py for why every type is treated identically here.
    if has_control_surfaces:
        VLM_ref = clean_results[3]  # all deflections are 0 here
        if aerostructural_analyses is not None:
            lattice_ref    = call_VLM_by_row(control_surface_conditions(Mach), settings, vehicle)
            structural_ref = Data(FEA(control_surface_structural_conditions(Mach, a0, rho0, vehicle), lattice_ref, lattice_ref.VD, settings_str, vehicle))
            q_dyn_cs       = 0.5 * rho0 * (np.atleast_2d(Mach).T * a0)**2
    for wing in vehicle.wings:
        for control_surface in wing.control_surfaces:
            for letter, name, channel, flag, deflection_attr in cs_lookup(control_surface):
                delta = delta_train[letter][0]
                setattr(control_surface, deflection_attr, delta)
                if compiled is None:
                    VLM_results = call_VLM(control_surface_conditions(Mach),settings,vehicle,layouts=layouts)
                else:
                    VLM_results = compiled.cases('deflected', vehicle, Mach)[0]
                training['dClift_ddelta_' + letter] = (VLM_results.CLift[:,0]         - VLM_ref.CLift[:,0]        ) / delta
                training['dCdrag_ddelta_' + letter] = (VLM_results.CDrag_induced[:,0] - VLM_ref.CDrag_induced[:,0]) / delta
                training['dCX_ddelta_'    + letter] = (VLM_results.CX[:,0]            - VLM_ref.CX[:,0]           ) / delta
                training['dCY_ddelta_'    + letter] = (VLM_results.CY[:,0]            - VLM_ref.CY[:,0]           ) / delta
                training['dCZ_ddelta_'    + letter] = (VLM_results.CZ[:,0]            - VLM_ref.CZ[:,0]           ) / delta
                training['dCL_ddelta_'    + letter] = (VLM_results.CL[:,0]            - VLM_ref.CL[:,0]           ) / delta
                training['dCM_ddelta_'    + letter] = (VLM_results.CM[:,0]            - VLM_ref.CM[:,0]           ) / delta
                training['dCN_ddelta_'    + letter] = (VLM_results.CN[:,0]            - VLM_ref.CN[:,0]           ) / delta

                # structural derivatives per unit dynamic pressure; gravity loads cancel in the difference
                if aerostructural_analyses is not None:
                    lattice_d    = call_VLM_by_row(control_surface_conditions(Mach), settings, vehicle)
                    structural_d = FEA(control_surface_structural_conditions(Mach, a0, rho0, vehicle), lattice_d, lattice_d.VD, settings_str, vehicle)
                    for field in ('ddeflection_u_ddelta_', 'ddeflection_v_ddelta_', 'ddeflection_w_ddelta_', 'delastic_twist_ddelta_',
                                  'drotation_x_ddelta_', 'drotation_y_ddelta_', 'drotation_z_ddelta_'):
                        training[field + letter] = Data()
                    for wing2 in vehicle.wings:
                        if wing2.tag not in structural_d:
                            continue
                        d_deflection = (structural_d[wing2.tag].deflection    - structural_ref[wing2.tag].deflection   ) / q_dyn_cs[:, :, None]
                        d_twist      = (structural_d[wing2.tag].elastic_twist - structural_ref[wing2.tag].elastic_twist) / q_dyn_cs[:, :, None]
                        training['ddeflection_u_ddelta_'  + letter][wing2.tag] = d_deflection[:, :, 0] / delta
                        training['ddeflection_v_ddelta_'  + letter][wing2.tag] = d_deflection[:, :, 1] / delta
                        training['ddeflection_w_ddelta_'  + letter][wing2.tag] = d_deflection[:, :, 2] / delta
                        training['delastic_twist_ddelta_' + letter][wing2.tag] = d_twist[:, :, 0]      / delta
                        d_rotation   = (structural_d[wing2.tag].rotation      - structural_ref[wing2.tag].rotation     ) / q_dyn_cs[:, :, None]
                        training['drotation_x_ddelta_'    + letter][wing2.tag] = d_rotation[:, :, 0]   / delta
                        training['drotation_y_ddelta_'    + letter][wing2.tag] = d_rotation[:, :, 1]   / delta
                        training['drotation_z_ddelta_'    + letter][wing2.tag] = d_rotation[:, :, 2]   / delta
                # reset to 0, not the real deflection, so later surfaces train in isolation
                setattr(control_surface, deflection_attr, 0.)

    # high-lift induced drag at two deflections and two angles of attack (see train_high_lift_induced_drag)
    if has_control_surfaces:
        training.update(train_high_lift_induced_drag(settings, vehicle, Mach, VLM_ref.CDrag_induced[:,0], clean_results[4].CDrag_induced[:,0], layouts, compiled))

    # restore each surface's deflections now that training is done
    for control_surface, deflection, secondary_deflection in stored_deflections:
        control_surface.deflection           = deflection
        control_surface.secondary_deflection = secondary_deflection

    return training

def train_structural_model(aerodynamics, Mach, vehicle, aerostructural_analyses, training):
    """The structure at every training angle of attack and Mach number, stored per unit dynamic pressure.

    Args:
        aerodynamics            : VLM analysis
        Mach                    : training Mach numbers
        vehicle                 : vehicle
        aerostructural_analyses : aerostructures analysis
        training                : training tables; deflections, elastic twist and rotations of each wing are added

    Returns:
        VLM_results : lattice results of the cases (of the converged deformed wing in the coupled mode)
        a0          : speed of sound at the training altitude [m/s]
        rho0        : density at the training altitude        [kg/m^3]
    """
    settings     = aerodynamics.settings
    settings_str = aerostructural_analyses.settings
    AoA          = aerodynamics.training.angle_of_attack
    len_Mach     = len(Mach)
    len_AoA      = len(AoA)
    AoAs         = np.atleast_2d(np.tile(AoA,len_Mach).T.flatten()).T
    Machs        = np.atleast_2d(np.repeat(Mach,len_AoA)).T

    # the lattice needs only the Mach number; the structure needs the dynamic pressure
    atmosphere  = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    atmo        = atmosphere.compute_values(aerodynamics.training.altitude)
    a0          = atmo.speed_of_sound[0][0]
    rho0        = atmo.density[0][0]
    V           = Machs * a0

    conditions                                      = RCAIDE.Framework.Mission.Common.Results()
    conditions.freestream.mach_number               = Machs
    conditions.freestream.velocity                  = V
    conditions.freestream.density                   = rho0 * np.ones_like(Machs)
    conditions.freestream.dynamic_viscosity         = atmo.dynamic_viscosity[0][0] * np.ones_like(Machs)
    conditions.freestream.temperature               = atmo.temperature[0][0]       * np.ones_like(Machs)
    conditions.freestream.pressure                  = atmo.pressure[0][0]          * np.ones_like(Machs)
    conditions.freestream.dynamic_pressure          = 0.5 * rho0 * V**2
    conditions.freestream.gravity                   = 9.81 * np.ones_like(Machs)
    conditions.aerodynamics.angles.alpha            = np.ones_like(Machs)*AoAs
    conditions.aerodynamics.angles.beta             = np.zeros_like(Machs)*AoAs
    conditions.static_stability.pitch_rate          = np.zeros_like(Machs)*AoAs
    conditions.static_stability.roll_rate           = np.zeros_like(Machs)*AoAs
    conditions.static_stability.yaw_rate            = np.zeros_like(Machs)*AoAs
    conditions.aerostructures                       = Data()
    conditions.control_surfaces                     = Data()
    conditions.weights                              = Data()
    conditions.weights.components                   = Data()
    conditions.weights.components.mass              = full_fuel_masses(vehicle, int(AoAs.shape[0]))

    clean_wing_vehicle = deepcopy(vehicle)
    for wing in clean_wing_vehicle.wings:
        wing.control_surfaces = []

    coupled     = settings_str.aeroelastic_coupling == 'coupled'
    VLM_results = call_VLM_by_row(conditions, settings, clean_wing_vehicle, aerostructural_analyses, coupled)
    if coupled:
        # each row is already converged on its own deformed mesh
        FEA_results = VLM_results.structural
    else:
        FEA_results = FEA(conditions, VLM_results, VLM_results.VD, settings_str, clean_wing_vehicle)

    # stored per unit dynamic pressure, so the surrogate gives the deflection at any altitude
    q_dyn_train = 0.5 * rho0 * V**2
    for name in ('deflection_u', 'deflection_v', 'deflection_w', 'elastic_twist', 'rotation_x', 'rotation_y', 'rotation_z'):
        training[name] = Data()
    for wing in clean_wing_vehicle.wings:
        if wing.tag not in FEA_results:
            continue
        n_nodes = FEA_results[wing.tag].deflection.shape[1]
        training.deflection_u[wing.tag]  = (FEA_results[wing.tag].deflection[:, :, 0] / q_dyn_train).reshape(len_Mach, len_AoA, n_nodes).transpose(1, 0, 2)
        training.deflection_v[wing.tag]  = (FEA_results[wing.tag].deflection[:, :, 1] / q_dyn_train).reshape(len_Mach, len_AoA, n_nodes).transpose(1, 0, 2)
        training.deflection_w[wing.tag]  = (FEA_results[wing.tag].deflection[:, :, 2] / q_dyn_train).reshape(len_Mach, len_AoA, n_nodes).transpose(1, 0, 2)
        training.elastic_twist[wing.tag] = (FEA_results[wing.tag].elastic_twist[:, :, 0] / q_dyn_train).reshape(len_Mach, len_AoA, n_nodes).transpose(1, 0, 2)
        # nodal rotations about the global axes; rotation about y is the streamwise twist
        training.rotation_x[wing.tag]    = (FEA_results[wing.tag].rotation[:, :, 0] / q_dyn_train).reshape(len_Mach, len_AoA, n_nodes).transpose(1, 0, 2)
        training.rotation_y[wing.tag]    = (FEA_results[wing.tag].rotation[:, :, 1] / q_dyn_train).reshape(len_Mach, len_AoA, n_nodes).transpose(1, 0, 2)
        training.rotation_z[wing.tag]    = (FEA_results[wing.tag].rotation[:, :, 2] / q_dyn_train).reshape(len_Mach, len_AoA, n_nodes).transpose(1, 0, 2)
    return VLM_results, a0, rho0


def call_VLM_by_row(full_conditions, settings, vehicle, aerostructural_analyses=None, coupled=False, tol=1e-6, max_iter=50):
    """The vortex lattice one flow case at a time, keeping the pressures and the mesh the structure reads (NumPy).

    Args:
        full_conditions         : flow cases, one per row
        settings                : vortex lattice settings
        vehicle                 : vehicle
        aerostructural_analyses : aerostructures analysis, needed in the coupled mode
        coupled                 : True converges the lattice and the structure at each row on its deformed mesh
        tol, max_iter           : tolerance and iteration limit of the coupled iteration

    Returns:
        RES : coefficients, pressures and vortex strengths, one row per case; the undeformed mesh; in the coupled
              mode the structure of each wing and the convergence history of each row
    """
    jig_vd    = None
    num_cases = len(full_conditions.aerodynamics.angles.alpha)
    for i in range(num_cases):
        conditions                                      = RCAIDE.Framework.Mission.Common.Results()
        conditions.freestream.mach_number               = np.atleast_2d(full_conditions.freestream.mach_number[i,:])
        conditions.aerodynamics.angles.alpha            = np.atleast_2d(full_conditions.aerodynamics.angles.alpha[i,:])
        conditions.aerodynamics.angles.beta             = np.atleast_2d(full_conditions.aerodynamics.angles.beta[i,:])
        conditions.freestream.velocity                  = np.atleast_2d(full_conditions.freestream.velocity[i,:])
        conditions.static_stability.pitch_rate          = np.atleast_2d(full_conditions.static_stability.pitch_rate[i,:])
        conditions.static_stability.roll_rate           = np.atleast_2d(full_conditions.static_stability.roll_rate[i,:])
        conditions.static_stability.yaw_rate            = np.atleast_2d(full_conditions.static_stability.yaw_rate[i,:])

        if coupled:
            # the structure also needs the freestream and the point loads
            conditions.freestream.density               = np.atleast_2d(full_conditions.freestream.density[i,:])
            conditions.freestream.dynamic_pressure      = np.atleast_2d(full_conditions.freestream.dynamic_pressure[i,:])
            conditions.freestream.gravity               = np.atleast_2d(full_conditions.freestream.gravity[i,:])
            conditions.aerostructures                   = Data()
            if 'weights' in full_conditions:
                conditions.weights                      = Data()
                conditions.weights.components           = Data()
                conditions.weights.components.mass      = Data()
                for tag in full_conditions.weights.components.mass.keys():
                    conditions.weights.components.mass[tag] = np.atleast_2d(full_conditions.weights.components.mass[tag][i,:])
            # the jig mesh is geometry only, so it is built on the first row and reused
            if jig_vd is None:
                jig_vd = generate_vortex_distribution(conditions, settings, vehicle)
            VLM_results, structural_results, history = converge_aeroelastic(conditions, settings, vehicle, aerostructural_analyses, jig_vd, tol, max_iter)
            row_convergence                = np.full(max_iter, np.nan)
            row_convergence[:len(history)] = history
        else:
            VLM_results        = VLM(conditions,settings,vehicle)
            structural_results = None

        keys = ('CLift', 'CDrag_induced', 'CP', 'CX', 'CY', 'CZ', 'CL', 'CM', 'CN', 'sectional_CLift', 'gamma')
        if i == 0:
            RES    = Data()
            for key in keys:
                RES[key] = VLM_results[key]
            RES.VD = jig_vd if coupled else VLM_results.VD   # undeformed mesh shared by every case
            if structural_results is not None:
                RES.structural = Data()
                for wing_tag in structural_results.keys():
                    RES.structural[wing_tag] = Data(
                        structural_node_data = structural_results[wing_tag].structural_node_data,
                        load                  = structural_results[wing_tag].load,
                        deflection            = structural_results[wing_tag].deflection,
                        elastic_twist         = structural_results[wing_tag].elastic_twist,
                        normal_stress         = structural_results[wing_tag].normal_stress,
                        shear_stress          = structural_results[wing_tag].shear_stress,
                        margin_of_safety      = structural_results[wing_tag].margin_of_safety)
                # convergence.delta[row, iteration], NaN past the row's own convergence
                RES.convergence       = Data()
                RES.convergence.delta = row_convergence[None, :]
        else:
            for key in keys:
                RES[key] = np.vstack((RES[key], VLM_results[key]))
            if structural_results is not None:
                for wing_tag in structural_results.keys():
                    s = RES.structural[wing_tag]
                    for field in ('load', 'deflection', 'elastic_twist', 'normal_stress', 'shear_stress', 'margin_of_safety'):
                        s[field] = np.vstack((s[field], structural_results[wing_tag][field]))
                RES.convergence.delta = np.vstack((RES.convergence.delta, row_convergence[None, :]))
    return RES


def train_transonic_model(aerodynamics, training_subsonic,training_supersonic,sub_Mach, sup_Mach, vehicle): 
    """Sub function that call methods to run VLM for sample point evaluation. 
    
    Assumptions:
        None
        
    Source:
        None

    Args:
        aerodynamics       : VLM analysis          [unitless] 
        
    Returns: 
        None    
    """     
    training       = Data() 
    training.Mach  = np.array([sub_Mach[-1], sup_Mach[0]])
    
    # --------------------------------------------------------------------------------------------------------------
    # Alpha
    # --------------------------------------------------------------------------------------------------------------  
    Clift_alpha           =  np.concatenate((training_subsonic.Clift_alpha[:,-1][:,None] , training_supersonic.Clift_alpha[:,0][:,None] ), axis = 1)
    Clift_spanwise        =np.concatenate((training_subsonic.Clift_spanwise[:,-1][:,None] , training_supersonic.Clift_spanwise[:,0][:,None] ), axis = 1)
    if 'gamma_alpha' in training_subsonic and 'gamma_alpha' in training_supersonic:
        training.gamma_alpha = np.concatenate((training_subsonic.gamma_alpha[:,-1][:,None], training_supersonic.gamma_alpha[:,0][:,None]), axis = 1)
    Cdrag_induced_alpha   =  np.concatenate((training_subsonic.Cdrag_induced_alpha[:,-1][:,None]  , training_supersonic.Cdrag_induced_alpha[:,0][:,None] ), axis = 1) 
    CX_alpha              =  np.concatenate((training_subsonic.CX_alpha[:,-1][:,None]    , training_supersonic.CX_alpha[:,0][:,None] ), axis = 1)   
    CY_alpha              =  np.concatenate((training_subsonic.CY_alpha[:,-1][:,None]    , training_supersonic.CY_alpha[:,0][:,None] ), axis = 1)   
    CZ_alpha              =  np.concatenate((training_subsonic.CZ_alpha[:,-1][:,None]    , training_supersonic.CZ_alpha[:,0][:,None] ), axis = 1)   
    CL_alpha              =  np.concatenate((training_subsonic.CL_alpha[:,-1][:,None]    , training_supersonic.CL_alpha[:,0][:,None] ), axis = 1)   
    CM_alpha              =  np.concatenate((training_subsonic.CM_alpha[:,-1][:,None]    , training_supersonic.CM_alpha[:,0][:,None] ), axis = 1)   
    CN_alpha              =  np.concatenate((training_subsonic.CN_alpha[:,-1][:,None]    , training_supersonic.CN_alpha[:,0][:,None] ), axis = 1) 
    CM_zero_lift          =  np.concatenate((training_subsonic.CM_zero_lift[-1,None], training_supersonic.CM_zero_lift[0,None]))
 
    # STABILITY COEFFICIENTS 
    training.Clift_alpha               = Clift_alpha 
    training.Cdrag_induced_alpha       = Cdrag_induced_alpha   
    training.CX_alpha                  = CX_alpha   
    training.CY_alpha                  = CY_alpha
    training.CZ_alpha                  = CZ_alpha  
    training.CL_alpha                  = CL_alpha
    training.CM_alpha                  = CM_alpha  
    training.CN_alpha                  = CN_alpha
    training.CM_zero_lift              = CM_zero_lift
    training.Clift_spanwise            = Clift_spanwise
    
    
    # sideslip and rate derivatives carried from the bounding subsonic and supersonic Mach, like the tables above
    for key in SIDESLIP_AND_RATE_DERIVATIVES:
        training[key] = np.concatenate((training_subsonic[key][:,-1:], training_supersonic[key][:,:1]), axis=1)

    # for control surfaces, subtract influence WITHOUT control surface deflected from coefficients WITH control
    # surface deflected; see control_surface_registry.py for why every type is treated identically here.
    for cls, letter, name, channel, flag, deflection_attr in CONTROL_SURFACE_TYPES:
        if getattr(aerodynamics, flag):
            for coeff in ('Clift', 'Cdrag', 'CX', 'CY', 'CZ', 'CL', 'CM', 'CN'):
                key = 'd' + coeff + '_ddelta_' + letter
                training[key] = np.array([training_subsonic[key][-1], training_supersonic[key][0]])
    for letter in HIGH_LIFT_LETTERS:
        for term in HIGH_LIFT_DRAG_TERMS:
            key = 'high_lift_Cdrag_' + term + '_' + letter
            if key in training_subsonic and key in training_supersonic:
                training[key] = np.array([training_subsonic[key][-1], training_supersonic[key][0]])

    return training


def train_high_lift_induced_drag(settings, vehicle, Mach, CDi_reference, CDi_alpha=None, layouts=None, compiled=None):
    """
    Trains the induced-drag increment of each flap and slat as
    dCDi = p*delta + q*delta^2 + (r0 + r1*delta)*alpha*delta, from VLM runs at two deflections (15, 30 deg)
    and two angles of attack (0, 5 deg). Trefftz-plane induced drag is a quadratic form in the circulation,
    which the VLM solves linearly in alpha and delta; the alpha*delta cross term with the wing's own lift
    dominates at landing incidence and is missed by a zero-incidence derivative. r1 absorbs the departure from
    a pure quadratic at large deflection. All control surfaces must be undeflected on entry.

    Consistent with Roskam, Airplane Design Part VI (DARcorporation, 2004 printing), Sec. 4.6.2, where induced drag is computed from the
    total flaps-down lift coefficient and Eq. 4.74 adds only the span-loading term K^2 dCL_flap^2 cos(sweep):
    on an E175-like wing (flap 0.2-0.7 span, A 8.5, Fig. 4.53 K = 0.20) that build-up is within 7-12% of the
    VLM induced drag this model reproduces.

    Parameters
    ----------
    settings : Data
        Vortex lattice settings.
    vehicle : RCAIDE.Vehicle
        Vehicle with its control surfaces undeflected.
    Mach : numpy.ndarray
        Training Mach numbers [-].
    CDi_reference : numpy.ndarray
        Undeflected induced drag at zero incidence for each Mach number [-].
    CDi_alpha : numpy.ndarray
        Undeflected induced drag at the training angle of attack for each Mach number [-], computed here when not given.
    layouts : dict
        Lattice layout of each wing by its tag (wing_lattice_layout), needed on JAX.
    compiled : Compiled_Lattice_Cases
        Compiled flow cases of the vehicle, used instead of calls of the vortex lattice when given.

    Returns
    -------
    training : Data
        high_lift_Cdrag_<term>_<letter> for each term in HIGH_LIFT_DRAG_TERMS and each flap or slat letter.
    """
    training  = Data()
    high_lift = [(control_surface, letter, deflection_attr) for wing in vehicle.wings for control_surface in wing.control_surfaces
                 for letter, name, channel, flag, deflection_attr in cs_lookup(control_surface) if letter in HIGH_LIFT_LETTERS]
    if len(high_lift) == 0:
        return training
    alpha_training         = HIGH_LIFT_TRAINING_ANGLE
    delta_a, delta_b       = 15.0 * Units.deg, 30.0 * Units.deg
    conditions_alpha       = high_lift_angle_conditions(Mach)
    if CDi_alpha is None:
        CDi_alpha          = call_VLM(conditions_alpha,settings,vehicle,layouts=layouts).CDrag_induced[:,0]
    for control_surface, letter, deflection_attr in high_lift:
        increment = {}
        for delta in (delta_a, delta_b):
            setattr(control_surface, deflection_attr, delta)
            # the two angles of attack at this deflection go through one call, on one lattice
            if compiled is None:
                cases          = [control_surface_conditions(Mach), conditions_alpha]
                zero, at_alpha = split_results(call_VLM(stack_conditions(cases),settings,vehicle,layouts=layouts), cases)
            else:
                zero, at_alpha = compiled.cases('deflected', vehicle, Mach)
            increment[delta] = (zero.CDrag_induced[:,0] - CDi_reference, at_alpha.CDrag_induced[:,0] - CDi_alpha)
            setattr(control_surface, deflection_attr, 0.)
        q   = (increment[delta_b][0] / delta_b - increment[delta_a][0] / delta_a) / (delta_b - delta_a)
        p   = increment[delta_a][0] / delta_a - q * delta_a
        r_a = (increment[delta_a][1] - increment[delta_a][0]) / (alpha_training * delta_a)
        r_b = (increment[delta_b][1] - increment[delta_b][0]) / (alpha_training * delta_b)
        r1  = (r_b - r_a) / (delta_b - delta_a)
        r0  = r_a - r1 * delta_a
        for term, value in zip(HIGH_LIFT_DRAG_TERMS, (p, q, r0, r1)):
            training['high_lift_Cdrag_' + term + '_' + letter] = value
    return training


def angle_of_attack_conditions(aerodynamics, Mach):
    """Every training angle of attack at each Mach, without sideslip or rates."""
    AoA        = aerodynamics.training.angle_of_attack
    AoAs       = np.atleast_2d(np.tile(AoA,len(Mach)).T.flatten()).T
    Machs      = np.atleast_2d(np.repeat(Mach,len(AoA))).T
    conditions                                      = RCAIDE.Framework.Mission.Common.Results()
    conditions.freestream.mach_number               = Machs
    conditions.aerodynamics.angles.alpha            = np.ones_like(Machs)*AoAs
    conditions.aerodynamics.angles.beta             = np.zeros_like(Machs)*AoAs
    conditions.freestream.velocity                  = np.zeros_like(Machs)*AoAs
    conditions.static_stability.pitch_rate          = np.zeros_like(Machs)*AoAs
    conditions.static_stability.roll_rate           = np.zeros_like(Machs)*AoAs
    conditions.static_stability.yaw_rate            = np.zeros_like(Machs)*AoAs
    return conditions


def high_lift_angle_conditions(Mach):
    """One case per Mach at the angle of attack of the second set of high-lift induced drag cases."""
    conditions = control_surface_conditions(Mach)
    conditions.aerodynamics.angles.alpha[:] = HIGH_LIFT_TRAINING_ANGLE
    return conditions


def reference_conditions(aerodynamics, Mach):
    """Cases at +/- training.reference_angle_perturbation for each Mach, which the reference coefficients are taken from."""
    delta                                  = aerodynamics.training.reference_angle_perturbation
    AoAs                                   = np.atleast_2d(np.tile([delta, -delta], len(Mach))).T
    Machs                                  = np.atleast_2d(np.repeat(Mach, 2)).T
    conditions                             = RCAIDE.Framework.Mission.Common.Results()
    conditions.expand_rows(len(Machs),override=False)
    conditions.aerodynamics.angles.alpha   = AoAs
    conditions.aerodynamics.angles.beta    = np.zeros_like(Machs)
    conditions.freestream.mach_number      = Machs
    conditions.freestream.velocity         = np.zeros_like(Machs)
    conditions.static_stability.pitch_rate = np.zeros_like(Machs)
    conditions.static_stability.roll_rate  = np.zeros_like(Machs)
    conditions.static_stability.yaw_rate   = np.zeros_like(Machs)
    return conditions


def reference_coefficients(VLM_results, Mach):
    """Coefficients at zero incidence per Mach, the mean of the cases of reference_conditions, and the pitching moment
    at zero lift from the same cases."""
    xp          = array_namespace(VLM_results.CLift)
    reference   = Data()
    for key in ['CLift', 'CDrag_induced', 'CX', 'CY', 'CZ', 'CL', 'CM', 'CN']:
        reference[key] = xp.reshape(VLM_results[key], (len(Mach), 2)).mean(axis=1)
    CLift, CM   = xp.reshape(VLM_results.CLift, (len(Mach), 2)), xp.reshape(VLM_results.CM, (len(Mach), 2))
    reference.CM_zero_lift = compute_zero_lift_moment(CLift[:, 0], CLift[:, 1], CM[:, 0], CM[:, 1])
    return reference


def sideslip_and_rate_cases(training):
    """Two cases each of sideslip, pitch rate, roll rate and yaw rate; columns beta, q, p, r."""
    Beta, q, p, r = training.sideslip_angle, training.pitch_rate, training.roll_rate, training.yaw_rate
    return np.array([[Beta[0], 0, 0, 0], [Beta[1], 0, 0, 0], [0, q[0], 0, 0], [0, q[1], 0, 0],
                     [0, 0, p[0], 0], [0, 0, p[1], 0], [0, 0, 0, r[0]], [0, 0, 0, r[1]]])


def lattice_result_keys():
    """The results of the vortex lattice that the surrogate training reads."""
    return ('CLift', 'CDrag_induced', 'CX', 'CY', 'CZ', 'CL', 'CM', 'CN', 'sectional_CLift', 'gamma')


def sideslip_and_rate_conditions(aerodynamics, Mach, speed_of_sound=343.):
    """The cases of sideslip_and_rate_cases at each training angle of attack and Mach, at a speed of sound."""
    AoA      = aerodynamics.training.angle_of_attack
    cases    = sideslip_and_rate_cases(aerodynamics.training)
    n_alpha, n_Mach, n_cases = len(AoA), len(Mach), len(cases)
    per_Mach = np.hstack((np.repeat(AoA, n_cases)[:, None], np.tile(cases, (n_alpha, 1))))
    table    = np.tile(per_Mach, (n_Mach, 1))
    Machs    = np.atleast_2d(np.repeat(Mach, n_alpha * n_cases)).T

    conditions                             = RCAIDE.Framework.Mission.Common.Results()
    conditions.expand_rows(len(Machs),override=False)
    conditions.freestream.mach_number      = Machs
    conditions.freestream.velocity         = Machs * speed_of_sound
    conditions.aerodynamics.angles.alpha   = table[:, 0:1]
    conditions.aerodynamics.angles.beta    = table[:, 1:2]
    conditions.static_stability.pitch_rate = table[:, 2:3]
    conditions.static_stability.roll_rate  = table[:, 3:4]
    conditions.static_stability.yaw_rate   = table[:, 4:5]
    return conditions


def sideslip_and_rate_derivatives(aerodynamics, Mach, vehicle, VLM_results, speed_of_sound=343.):
    """Sideslip and rate derivatives at each training angle of attack and Mach, shape (len(AoA), len(Mach)), from the
    cases of sideslip_and_rate_conditions; rates are about body axes (see compute_lateral_derivatives)."""
    training = aerodynamics.training
    AoA, Beta, q, p, r = training.angle_of_attack, training.sideslip_angle, training.pitch_rate, training.roll_rate, training.yaw_rate
    b, MAC   = vehicle.reference_span, vehicle.reference_chord
    n_alpha, n_Mach, n_cases = len(AoA), len(Mach), len(sideslip_and_rate_cases(training))
    xp       = array_namespace(VLM_results.CY)

    def difference(key, case):
        values = xp.reshape(VLM_results[key], (n_Mach, n_alpha, n_cases)).transpose(1, 0, 2)
        return values[:, :, case] - values[:, :, case + 1]

    V       = Mach * speed_of_sound
    d_beta  = Beta[0] - Beta[1]
    d_q_hat = (q[0] - q[1]) * MAC / (2 * V)
    d_p_hat = (p[0] - p[1]) * b / (2 * V)
    d_r_hat = (r[0] - r[1]) * b / (2 * V)

    derivatives           = Data()
    derivatives.dCY_dbeta = difference('CY', 0) / d_beta
    derivatives.dCL_dbeta = difference('CL', 0) / d_beta
    derivatives.dCN_dbeta = difference('CN', 0) / d_beta
    derivatives.dCZ_dq    = difference('CZ', 2) / d_q_hat
    derivatives.dCM_dq    = difference('CM', 2) / d_q_hat
    derivatives.dCY_dp    = difference('CY', 4) / d_p_hat
    derivatives.dCL_dp    = difference('CL', 4) / d_p_hat
    derivatives.dCN_dp    = difference('CN', 4) / d_p_hat
    derivatives.dCY_dr    = difference('CY', 6) / d_r_hat
    derivatives.dCL_dr    = difference('CL', 6) / d_r_hat
    derivatives.dCN_dr    = difference('CN', 6) / d_r_hat
    return derivatives


def control_surface_conditions(Mach):
    """Zero-incidence conditions, one case per Mach, for control-surface training."""
    Machs                                  = np.atleast_2d(Mach).T
    conditions                             = RCAIDE.Framework.Mission.Common.Results()
    conditions.expand_rows(len(Mach),override=False)
    conditions.aerodynamics.angles.alpha   = np.ones_like(Machs) *1E-12
    conditions.aerodynamics.angles.beta    = np.zeros_like(Machs)
    conditions.freestream.mach_number      = Machs
    conditions.freestream.velocity         = np.zeros_like(Machs)
    conditions.static_stability.pitch_rate = np.zeros_like(Machs)
    conditions.static_stability.roll_rate  = np.zeros_like(Machs)
    conditions.static_stability.yaw_rate   = np.zeros_like(Machs)
    return conditions


def control_surface_structural_conditions(Mach, a0, rho0, vehicle):
    """Zero-incidence conditions with the sea-level freestream and full tank masses FEA needs, one case per Mach."""
    Machs                                            = np.atleast_2d(Mach).T
    conditions                                       = control_surface_conditions(Mach)
    conditions.freestream.velocity                   = Machs * a0
    conditions.freestream.density                    = rho0 * np.ones_like(Machs)
    conditions.freestream.dynamic_pressure           = 0.5 * rho0 * (Machs * a0)**2
    conditions.freestream.gravity = 9.81 * np.ones_like(Machs)
    conditions.aerostructures                        = Data()
    conditions.weights                               = Data()
    conditions.weights.components                    = Data()
    conditions.weights.components.mass               = full_fuel_masses(vehicle, len(Mach))
    return conditions


def full_fuel_masses(vehicle, n_rows):
    """Fuel mass in each tank, keyed by fuel tag as the mission stores it, at its loaded value for n_rows cases.
    FEA adds the empty tank mass (source.mass_properties.mass) itself, so only the fuel goes here."""
    fuel_masses = Data()
    for network in vehicle.networks:
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank):
                fuel_masses[source.fuel.tag] = source.fuel.mass_properties.mass * np.ones((n_rows, 1))
    return fuel_masses


def neutral_point_objective(cg_location,conditions,settings,clean_wing_vehicle_np,Mach,AoA):

    len_Mach       = len(Mach)        
    len_AoA        = len(AoA)
    
    # update neutral point
    clean_wing_vehicle_np.mass_properties.center_of_gravity[0][0] =  cg_location[0]
    
    # run VLM 
    VLM_results = VLM(conditions,settings,clean_wing_vehicle_np)    
    
    AoA       = conditions.aerodynamics.angles.alpha
    CM_res    = VLM_results.CM
    CM        = np.reshape(CM_res,(len_Mach,len_AoA)).T 
    
    # compute dCM_dalpha 
    dCM_dalpha = ( CM[2, 0] - CM[1, 0]) /( AoA[2] - AoA[1])
     
    # find abs 
    return  abs(dCM_dalpha)


def stack_conditions(blocks):
    """The flow cases of several sets of conditions as one set, in the order given."""
    conditions = RCAIDE.Framework.Mission.Common.Results()
    conditions.freestream.mach_number      = np.vstack([block.freestream.mach_number      for block in blocks])
    conditions.freestream.velocity         = np.vstack([block.freestream.velocity         for block in blocks])
    conditions.aerodynamics.angles.alpha   = np.vstack([block.aerodynamics.angles.alpha   for block in blocks])
    conditions.aerodynamics.angles.beta    = np.vstack([block.aerodynamics.angles.beta    for block in blocks])
    conditions.static_stability.pitch_rate = np.vstack([block.static_stability.pitch_rate for block in blocks])
    conditions.static_stability.roll_rate  = np.vstack([block.static_stability.roll_rate  for block in blocks])
    conditions.static_stability.yaw_rate   = np.vstack([block.static_stability.yaw_rate   for block in blocks])
    return conditions


def split_results(RES, blocks):
    """The results of one call for stack_conditions(blocks), one set of results per block."""
    results = []
    start   = 0
    for block in blocks:
        end  = start + len(block.freestream.mach_number)
        part = Data()
        for key in RES.keys():
            part[key] = RES[key][start:end]
        results.append(part)
        start = end
    return results


def call_VLM(full_conditions,settings,vehicle,lattice=None,layouts=None):
    """The vortex lattice at each flow case in turn, on one lattice of the vehicle as it is now.

    Args:
        full_conditions : flow cases, one per row
        settings        : vortex lattice settings
        vehicle         : vehicle
        lattice         : its vortex distribution for one case, generated here when not given
        layouts         : lattice layout of each wing by its tag (wing_lattice_layout), needed on JAX

    Returns:
        RES             : coefficients, sectional lift and vortex strengths, one row per case
    """
    if lattice is None:
        lattice = generate_vortex_distribution(control_surface_conditions(np.zeros(1)),settings,vehicle,layouts)
    xp = array_namespace(lattice.XC)

    # The geometry is fixed within this call, so the cases at one Mach number share an influence matrix: they are
    # solved together, one Mach number after another, and put back in the order they were given.
    mach   = np.asarray(full_conditions.freestream.mach_number)[:,0]
    keys   = lattice_result_keys()
    parts  = {key: [] for key in keys}
    solved = []
    for value in np.unique(mach):
        cases                                  = np.flatnonzero(mach == value)
        conditions                             = RCAIDE.Framework.Mission.Common.Results()
        conditions.freestream.mach_number      = full_conditions.freestream.mach_number[cases]
        conditions.freestream.velocity         = full_conditions.freestream.velocity[cases]
        conditions.aerodynamics.angles.alpha   = full_conditions.aerodynamics.angles.alpha[cases]
        conditions.aerodynamics.angles.beta    = full_conditions.aerodynamics.angles.beta[cases]
        conditions.static_stability.pitch_rate = full_conditions.static_stability.pitch_rate[cases]
        conditions.static_stability.roll_rate  = full_conditions.static_stability.roll_rate[cases]
        conditions.static_stability.yaw_rate   = full_conditions.static_stability.yaw_rate[cases]

        VLM_results = VLM(conditions,settings,vehicle,VD=repeat_vortex_distribution(lattice,len(cases)))
        for key in keys:
            parts[key].append(VLM_results[key])
        solved.append(cases)

    # the place of each given case among the solved ones
    place = np.argsort(np.concatenate(solved))
    RES   = Data()
    for key in keys:
        RES[key] = xp.concatenate(parts[key], axis=0)[place]
    return RES
