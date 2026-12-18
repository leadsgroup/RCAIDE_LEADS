# RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/evaluate_VLM.py
#
# Created: Aug 2025, M. Clarke
# Modified: Oct 2026, H. Hussien

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE imports  
import RCAIDE 
from RCAIDE.Framework.Core                                               import Data, orientation_product, array_namespace
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM       import VLM
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.compute_zero_lift_moment import compute_zero_lift_moment
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.converge_aeroelastic import converge_aeroelastic_at_control_points
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.evaluate_FEA         import evaluate_reduced_order_model
from RCAIDE.Library.Mission.Common.Update.aerostructures                  import exact_flexible_wing_is_flown, reduced_order_flexible_wing_is_flown
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.control_surface_registry import lookup as cs_lookup, CONTROL_SURFACE_TYPES, HIGH_LIFT_LETTERS, HIGH_LIFT_DRAG_TERMS
from RCAIDE.Library.Methods.Utilities                                    import Cubic_Spline_Blender
from RCAIDE.Library.Mission.Common.Update                                import orientations
from RCAIDE.Library.Mission.Common.Unpack_Unknowns                       import orientation

# package imports
import numpy   as np
from copy      import  deepcopy 

# ----------------------------------------------------------------------------------------------------------------------
#  Vortex_Lattice
# ---------------------------------------------------------------------------------------------------------------------- 
def evaluate_surrogate(state,settings,vehicle):
    """Evaluates forces and moments using built surrogates 
    
    Assumptions:
        - Drag due to angle of attack is the dominant drag component and the only one calculated
        - Aircraft is symmetric such that CY_L_0 = 0 and CN_L_0 = 0
        
    Source:
        None

    Args:
        aerodynamics : VLM analysis          [unitless]
        state        : flight conditions     [unitless]
        settings     : VLM analysis settings [unitless]
        vehicle      : vehicle configuration [unitless] 
        
    Returns: 
        None  
    """          
    conditions       = state.conditions
    aerodynamics     = state.analyses.aerodynamics  

    # train the supersonic/transonic surrogates the first time a condition reaches the transonic blend; that check
    # needs concrete values, so a JAX evaluation uses the surrogates as they are, prepared by a NumPy evaluation first
    xp = array_namespace(conditions.aerodynamics.angles.alpha, conditions.freestream.mach_number)
    if (xp is np and aerodynamics.surrogates.get('supersonic_pending', False)
            and np.max(conditions.freestream.mach_number) >= aerodynamics.surrogates.subsonic_smoothing_min):
        owner = aerodynamics.surrogate_owner if aerodynamics.surrogate_owner is not None else aerodynamics
        owner.train_supersonic_surrogates()

    sub_sur          = aerodynamics.surrogates.subsonic
    sup_sur          = aerodynamics.surrogates.supersonic
    trans_sur        = aerodynamics.surrogates.transonic  
    AoA              = xp.atleast_2d(conditions.aerodynamics.angles.alpha)  
    Beta             = xp.atleast_2d(conditions.aerodynamics.angles.beta)    
    Mach             = xp.atleast_2d(conditions.freestream.mach_number)  
    ones_row         = xp.ones_like(AoA)  
    hsub_min         = aerodynamics.surrogates.subsonic_smoothing_min   
    hsub_max         = aerodynamics.surrogates.subsonic_smoothing_max   
    hsup_min         = aerodynamics.surrogates.supersonic_smoothing_min 
    hsup_max         = aerodynamics.surrogates.supersonic_smoothing_max 

    # Spline for Subsonic-to-Transonic-to-Supersonic Regimes
    sub_trans_spline = Cubic_Spline_Blender(hsub_min,hsub_max)
    h_sub            = lambda M:sub_trans_spline.compute(M)          
    sup_trans_spline = Cubic_Spline_Blender(hsup_max, hsup_min) 
    h_sup            = lambda M:sup_trans_spline.compute(M)            
    
    #Alpha 
    pts_alpha   = xp.hstack((AoA,Mach))
    results_alpha = compute_coefficients(sub_sur.Clift_alpha,  sub_sur.Cdrag_induced_alpha,  sub_sur.CX_alpha,  sub_sur.CY_alpha,  sub_sur.CZ_alpha,  sub_sur.CL_alpha,  sub_sur.CM_alpha,   sub_sur.CN_alpha,
                                         trans_sur.Clift_alpha,trans_sur.Cdrag_induced_alpha,trans_sur.CX_alpha,trans_sur.CY_alpha,trans_sur.CZ_alpha,trans_sur.CL_alpha,trans_sur.CM_alpha, trans_sur.CN_alpha,
                                         sup_sur.Clift_alpha,  sup_sur.Cdrag_induced_alpha,  sup_sur.CX_alpha,  sup_sur.CY_alpha,  sup_sur.CZ_alpha,  sup_sur.CL_alpha,  sup_sur.CM_alpha,   sup_sur.CN_alpha,
                                         sub_sur.Clift_spanwise, trans_sur.Clift_spanwise, sup_sur.Clift_spanwise,
                                         h_sub,h_sup,Mach, pts_alpha)   
      
    conditions.aerodynamics.coefficients.lift.inviscid.total    = results_alpha.Clift
    conditions.aerodynamics.coefficients.drag.induced.inviscid  = results_alpha.Cdrag
    conditions.static_stability.coefficients.M                  = results_alpha.CM
    
    conditions.static_stability.coefficients.M_zero_lift = compute_stability_derivative(sub_sur.CM_zero_lift, trans_sur.CM_zero_lift, sup_sur.CM_zero_lift, h_sub, h_sup, Mach)
    conditions.aerodynamics.coefficients.lift.spanwise =  results_alpha.Clift_spanwise     

    # vortex strengths used by the wing-to-rotor interaction
    if sub_sur.gamma_alpha is not None:
        if trans_sur.gamma_alpha is None or sup_sur.gamma_alpha is None:
            gamma = h_sub(Mach)*sub_sur.gamma_alpha(pts_alpha)
        else:
            gamma = h_sub(Mach)*sub_sur.gamma_alpha(pts_alpha) + (1 - (h_sup(Mach) + h_sub(Mach)))*trans_sur.gamma_alpha(pts_alpha) + h_sup(Mach)*sup_sur.gamma_alpha(pts_alpha)
        conditions.aerodynamics.gamma = gamma
    
    # -----------------------------------------------------------------------------------------------------------------------
    # Query control surface surrogates if derivatives are not user defined
    # ----------------------------------------------------------------------------------------------------------------------- 
    # slopes at the flight condition, from the alpha tables; compute_longitudinal_derivatives completes the set
    delta_alpha, delta_Mach = aerodynamics.training.reference_angle_perturbation, 0.01   # delta_Mach: finite-difference step
    Mach_low                = xp.maximum(Mach - delta_Mach, 0.)
    derivatives             = conditions.static_stability.derivatives
    overrides               = aerodynamics.stability_derivatives
    def table(key, angle, M):
        points = xp.hstack((angle, M))
        value  = h_sub(M) * xp.atleast_2d(getattr(sub_sur, key)(points)).T
        if getattr(trans_sur, key) is None and getattr(sup_sur, key) is None:
            return value
        return value + (1 - (h_sup(M) + h_sub(M))) * xp.atleast_2d(getattr(trans_sur, key)(points)).T + h_sup(M) * xp.atleast_2d(getattr(sup_sur, key)(points)).T
    for coefficient, key in (('Clift', 'Clift_alpha'), ('Cdrag', 'Cdrag_induced_alpha'), ('CM', 'CM_alpha')):
        slope_alpha = (table(key, AoA + delta_alpha, Mach) - table(key, AoA - delta_alpha, Mach)) / (2 * delta_alpha)
        slope_u     = Mach * (table(key, AoA, Mach + delta_Mach) - table(key, AoA, Mach_low)) / (Mach + delta_Mach - Mach_low)   # Etkin & Reid (5.3,2)
        for suffix, value in (('_alpha', slope_alpha), ('_u', slope_u)):
            override = getattr(overrides, coefficient + suffix, None)
            derivatives[coefficient + suffix] = value if override is None else override * ones_row

    # sideslip and rate derivatives at the flight angle of attack; compute_lateral_derivatives rotates the rates and applies overrides
    for name in ('CY_beta','CL_beta','CN_beta','CZ_q','CM_q','CY_p','CL_p','CN_p','CY_r','CL_r','CN_r'):
        coeff, deriv = name.rsplit('_', 1)
        value        = table(f'd{coeff}_d{deriv}', AoA, Mach)
        override     = getattr(overrides, name, None) if deriv in ('beta', 'q') else None
        derivatives[name] = value if override is None else override * ones_row

    conditions.static_stability.coefficients.Y      = conditions.static_stability.derivatives.CY_beta * Beta
    conditions.static_stability.coefficients.L      = conditions.static_stability.derivatives.CL_beta * Beta 
    conditions.static_stability.coefficients.N      = conditions.static_stability.derivatives.CN_beta * Beta
 
    # -----------------------------------------------------------------------------------------------------------------------
    # Addition of Control Surface Effect
    # ----------------------------------------------------------------------------------------------------------------------- 
    touched_names = set()
    for cls, letter, name, channel, flag, deflection_attr in CONTROL_SURFACE_TYPES:
        if not getattr(aerodynamics, flag):
            continue

        cs_conditions = getattr(conditions.control_surfaces, name)
        deflection    = getattr(cs_conditions, deflection_attr)

        if name not in touched_names:
            cs_conditions.static_stability.coefficients.Y = 0 * ones_row
            cs_conditions.static_stability.coefficients.L = 0 * ones_row
            cs_conditions.static_stability.coefficients.N = 0 * ones_row
            cs_conditions.static_stability.coefficients.M = 0 * ones_row
            touched_names.add(name)

        derivative = {}
        for coeff in ('CY', 'CL', 'CN', 'CM', 'Clift', 'Cdrag'):
            key      = coeff + '_delta_' + letter
            override = getattr(aerodynamics.stability_derivatives, key)
            if override is None:
                surrogate_key     = 'd' + coeff + '_ddelta_' + letter
                derivative[coeff] = compute_stability_derivative(getattr(sub_sur, surrogate_key), getattr(trans_sur, surrogate_key),
                                                                   getattr(sup_sur, surrogate_key), h_sub, h_sup, Mach)
            else:
                derivative[coeff] = override * ones_row
            # Cdrag_delta is always non-negative, same convention as trim_drag.py
            if coeff == 'Cdrag':
                derivative[coeff] = xp.abs(derivative[coeff])
            setattr(conditions.static_stability.derivatives, key, derivative[coeff])

        conditions.static_stability.coefficients.Y                 += derivative['CY']    * deflection
        conditions.static_stability.coefficients.L                 += derivative['CL']    * deflection
        conditions.static_stability.coefficients.N                 += derivative['CN']    * deflection
        conditions.static_stability.coefficients.M                 += derivative['CM']    * deflection
        conditions.aerodynamics.coefficients.lift.inviscid.total   += derivative['Clift'] * deflection
        high_lift_keys = ['high_lift_Cdrag_' + term + '_' + letter for term in HIGH_LIFT_DRAG_TERMS]
        if letter in HIGH_LIFT_LETTERS and aerodynamics.stability_derivatives['Cdrag_delta_' + letter] is None and high_lift_keys[0] in sub_sur:
            # quadratic in deflection with the angle-of-attack cross term (see train_VLM_surrogates)
            p, q, r0, r1 = [compute_stability_derivative(sub_sur[key], trans_sur.get(key) if trans_sur is not None else None,
                                                         sup_sur.get(key) if sup_sur is not None else None, h_sub, h_sup, Mach)
                            for key in high_lift_keys]
            conditions.aerodynamics.coefficients.drag.induced.inviscid += p * deflection + q * deflection**2 + (r0 + r1 * deflection) * AoA * deflection
        else:
            conditions.aerodynamics.coefficients.drag.induced.inviscid += derivative['Cdrag'] * xp.abs(deflection)

        cs_conditions.static_stability.coefficients.Y += derivative['CY'] * deflection
        cs_conditions.static_stability.coefficients.L += derivative['CL'] * deflection
        cs_conditions.static_stability.coefficients.N += derivative['CN'] * deflection
        cs_conditions.static_stability.coefficients.M += derivative['CM'] * deflection

    # the deformed wing of the reduced-order model, as increments over the rigid wing
    if reduced_order_flexible_wing_is_flown(state.analyses):
        flexible_wing = reduced_order_flexible_wing(state, vehicle)
        conditions.aerodynamics.coefficients.lift.inviscid.total   += flexible_wing.lift
        conditions.aerodynamics.coefficients.drag.induced.inviscid += flexible_wing.induced_drag
        conditions.static_stability.coefficients.M                 += flexible_wing.moment
        conditions.aerodynamics.coefficients.lift.spanwise          = conditions.aerodynamics.coefficients.lift.spanwise + flexible_wing.spanwise_lift
        add_flexible_wing_slopes(derivatives, overrides, flexible_wing)

    # body-axis forces: the inviscid lift and induced drag, surfaces included, turned by the angle of attack, Etkin & Reid (5.1,1)
    lift = conditions.aerodynamics.coefficients.lift.inviscid.total
    drag = conditions.aerodynamics.coefficients.drag.induced.inviscid
    conditions.static_stability.coefficients.X = lift * xp.sin(AoA) - drag * xp.cos(AoA)
    conditions.static_stability.coefficients.Z = -(lift * xp.cos(AoA) + drag * xp.sin(AoA))

    return

def evaluate_no_surrogate(state,settings,vehicle):
    """Evaluates forces and moments directly using VLM.
    
    Assumptions:
        
    Source:
        None

    Args:
        aerodynamics       : VLM analysis  [unitless]
        state      : flight conditions     [unitless]
        settings   : VLM analysis settings [unitless]
        vehicle    : vehicle configuration [unitless] 
        
    Returns: 
        None  
    """          

    # unpack
    conditions    = state.conditions
    aerodynamics  = state.analyses.aerodynamics
    n_cpts        = len(conditions.aerodynamics.angles.alpha)
    alt           =  conditions.freestream.altitude
    g             =  conditions.freestream.gravity
    V             =  conditions.freestream.velocity
    MAC           = vehicle.reference_chord
    b             =  vehicle.reference_span

    # every lattice solve below is on the rigid wing, or on the converged deformed wing when the mission flies the
    # exact flexible wing; the beams then carry the masses of the flight conditions
    VLM_results, structure, convergence = lattice_solution(conditions, settings, vehicle, state.analyses, conditions)
    if structure is not None:
        conditions.aerostructures             = structure
        conditions.aerostructures.convergence = convergence
    Clift = VLM_results.CLift
    Cdrag = VLM_results.CDrag_induced
    CX    = VLM_results.CX
    CY    = VLM_results.CY
    CZ    = VLM_results.CZ
    CL    = VLM_results.CL
    CM    = VLM_results.CM
    CN    = VLM_results.CN
    Clift_spanwise = VLM_results.sectional_CLift

    # the deformed wing of the reduced-order model, as increments over the rigid wing; the body-axis forces turn
    # with the angle of attack, Etkin & Reid (5.1,1)
    if reduced_order_flexible_wing_is_flown(state.analyses):
        flexible_wing = reduced_order_flexible_wing(state, vehicle)
        alpha         = conditions.aerodynamics.angles.alpha
        Clift         = Clift + flexible_wing.lift
        Cdrag         = Cdrag + flexible_wing.induced_drag
        CM            = CM    + flexible_wing.moment
        Clift_spanwise = Clift_spanwise + flexible_wing.spanwise_lift
        CX            = CX    + flexible_wing.lift * np.sin(alpha) - flexible_wing.induced_drag * np.cos(alpha)
        CZ            = CZ    - flexible_wing.lift * np.cos(alpha) - flexible_wing.induced_drag * np.sin(alpha)

    conditions.aerodynamics.coefficients.lift.inviscid.wings          = VLM_results.CLift_wings 
    conditions.aerodynamics.coefficients.lift.inviscid.total          = Clift
    conditions.aerodynamics.coefficients.lift.spanwise                = Clift_spanwise
    conditions.aerodynamics.coefficients.drag.induced.wings           = VLM_results.CDrag_induced_wings
    conditions.aerodynamics.coefficients.drag.induced.spanwise        = VLM_results.sectional_CDrag_induced
    conditions.aerodynamics.coefficients.drag.induced.inviscid        = Cdrag
    conditions.aerodynamics.coefficients.differential_surface_pressure= VLM_results.CP
    conditions.aerodynamics.angles.induced                            = VLM_results.alpha_induced    
    conditions.aerodynamics.spanwise_stations                         = VLM_results.spanwise_stations
    conditions.aerodynamics.gamma                                     = VLM_results.gamma

    # corrections 
    RCAIDE.Library.Methods.Aerodynamics.Common.Lift.fuselage_correction(state,settings,vehicle)     
    for wing in  vehicle.wings: 
        RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_drag_wing(state,settings,wing)
    for fuslage in vehicle.fuselages: 
        RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_drag_fuselage(state,settings,fuslage)
    for boom in vehicle.booms: 
        RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_drag_fuselage(state,settings,boom)      
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_drag_nacelle(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_drag_pylon(state,settings,vehicle) 
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_total(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.induced_drag(state,settings,vehicle) 
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.cooling_drag(state,settings,vehicle)     
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.compressibility_drag(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.miscellaneous_drag(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.form_drag(state,settings,vehicle)   
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.trim_drag(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.total_drag(state,settings,vehicle)
    

    # no side force in symmetric flight: no sideslip, bank, aileron or rudder at any control point
    xp        = array_namespace(CY, conditions.aerodynamics.angles.beta, conditions.aerodynamics.angles.phi)
    aileron   = getattr(conditions.control_surfaces, 'aileron', None)
    rudder    = getattr(conditions.control_surfaces, 'rudder', None)
    symmetric = xp.all(conditions.aerodynamics.angles.beta == 0) & xp.all(conditions.aerodynamics.angles.phi == 0)
    if aileron is not None:
        symmetric = symmetric & xp.all(aileron.deflection == 0)
    if rudder is not None:
        symmetric = symmetric & xp.all(rudder.deflection == 0)
    CY = xp.where(symmetric, 0., CY)
    conditions.static_stability.coefficients.X     = CX 
    conditions.static_stability.coefficients.Y     = CY 
    conditions.static_stability.coefficients.Z     = CZ 
    conditions.static_stability.coefficients.L     = CL 
    conditions.static_stability.coefficients.M     = CM  
    conditions.static_stability.coefficients.N     = CN      
    return


def evaluate_no_surrogate_stability_derivatives(state,settings,vehicle):
    """Slopes of the forces and moments with the flight angles, speeds, rates and control surface deflections, each
    from a lattice solve at a perturbed flight condition, and the pitching moment at zero lift.

    Assumptions:
        No residual reads these slopes, so they are taken once, at the conditions of the converged segment

    Source:
        None

    Args:
        state      : flight conditions     [unitless]
        settings   : VLM analysis settings [unitless]
        vehicle    : vehicle configuration [unitless] 
        
    Returns: 
        None  
    """          

    # unpack
    conditions    = state.conditions
    aerodynamics  = state.analyses.aerodynamics
    n_cpts        = len(conditions.aerodynamics.angles.alpha)
    alt           =  conditions.freestream.altitude
    g             =  conditions.freestream.gravity
    V             =  conditions.freestream.velocity
    MAC           = vehicle.reference_chord
    b             =  vehicle.reference_span

    # --------------------------------------------------------------------------------------------      
    # Unpack Pertubations 
    # --------------------------------------------------------------------------------------------   
    delta_angle     = aerodynamics.training.angle_purtubation     
    delta_speed     = aerodynamics.training.speed_purtubation   
    delta_rate      = aerodynamics.training.rate_purtubation
    delta_ctrl_surf = aerodynamics.training.control_surface_purtubation

    # --------------------------------------------------------------------------------------------      
    # Equilibrium Condition 
    # --------------------------------------------------------------------------------------------
    equilibrium_conditions =  create_conditions(n_cpts,alt,g,V,MAC,conditions.energy)
    VLM_results = lattice_solution(equilibrium_conditions, settings, vehicle, state.analyses, conditions)[0]
    CY_0     = VLM_results.CY
    CZ_0     = VLM_results.CZ
    CL_0     = VLM_results.CL
    CM_0     = VLM_results.CM
    CN_0     = VLM_results.CN
    # induced-only baseline; rate/control-surface derivatives below diff against raw induced drag, not total_drag
    Cdrag_induced_0 = VLM_results.CDrag_induced
     
    # pitching moment at zero lift, from cases at +/- the reference perturbation
    reference = []
    for sign in (1, -1):
        reference_conditions = create_conditions(n_cpts,alt,g,V,MAC,conditions.energy)
        reference_conditions.aerodynamics.angles.alpha[:,0] = sign * aerodynamics.training.reference_angle_perturbation
        reference.append(lattice_solution(reference_conditions, settings, vehicle, state.analyses, conditions)[0])
    conditions.static_stability.coefficients.M_zero_lift = compute_zero_lift_moment(reference[0].CLift, reference[1].CLift,
                                                                                    reference[0].CM, reference[1].CM)
    
    # Dimensionalize the lift and drag for each wing   
    equilibrium_conditions.aerodynamics.coefficients.lift.inviscid.wings          = VLM_results.CLift_wings 
    equilibrium_conditions.aerodynamics.coefficients.lift.inviscid.total          = VLM_results.CLift
    equilibrium_conditions.aerodynamics.coefficients.lift.spanwise                = VLM_results.sectional_CLift
    equilibrium_conditions.aerodynamics.coefficients.drag.induced.wings           = VLM_results.CDrag_induced_wings
    equilibrium_conditions.aerodynamics.coefficients.drag.induced.spanwise        = VLM_results.sectional_CDrag_induced
    equilibrium_conditions.aerodynamics.coefficients.drag.induced.inviscid        = VLM_results.CDrag_induced
    equilibrium_conditions.aerodynamics.coefficients.differential_surface_pressure= VLM_results.CP
    equilibrium_conditions.aerodynamics.angles.induced                            = VLM_results.alpha_induced    
    equilibrium_conditions.aerodynamics.spanwise_stations                         = VLM_results.spanwise_stations    
    
    equilibrium_state                    = RCAIDE.Framework.Mission.Common.State()
    equilibrium_state.conditions         = equilibrium_conditions
    equilibrium_state.analyses           = state.analyses
    equilibrium_segment                  = RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Altitude()
    equilibrium_segment.conditions       = equilibrium_conditions
    equilibrium_segment.state.conditions = equilibrium_conditions
    orientation(equilibrium_segment)
    orientations(equilibrium_segment)

    apply_drag_corrections(equilibrium_state,settings,vehicle)

    T_wind2inertial = equilibrium_conditions.frames.wind.transform_to_inertial
    Cdrag_0         = equilibrium_state.conditions.aerodynamics.coefficients.drag.total
    Clift_0         = equilibrium_conditions.aerodynamics.coefficients.lift.total
    CX_0            = orientation_product(T_wind2inertial,Cdrag_0)[:,0][:,None]

    # CY/CZ/CL/CM/CN baselines are always the induced-only values from the equilibrium VLM()
    # call above (never re-derived through drag corrections); Clift/Cdrag/CX mix viscous and
    # induced baselines depending on perturbation type -- see assign_moment_derivatives().
    baseline_coefficients = {'Clift': Clift_0, 'Cdrag': Cdrag_induced_0, 'CX': CX_0, 'CY': CY_0,
                              'CZ': CZ_0, 'CL': CL_0, 'CM': CM_0, 'CN': CN_0}

    # the sideslip, velocity and rate perturbations below are about the flight angle of attack
    def flight_alpha_conditions():
        perturbed = create_conditions(n_cpts,alt,g,V,MAC,conditions.energy)
        perturbed.aerodynamics.angles.alpha[:,0] = conditions.aerodynamics.angles.alpha[:,0]
        return perturbed
    VLM_flight      = lattice_solution(flight_alpha_conditions(), settings, vehicle, state.analyses, conditions)[0]
    flight_baseline = {'Clift': VLM_flight.CLift, 'Cdrag': VLM_flight.CDrag_induced, 'CX': VLM_flight.CX, 'CY': VLM_flight.CY,
                       'CZ': VLM_flight.CZ, 'CL': VLM_flight.CL, 'CM': VLM_flight.CM, 'CN': VLM_flight.CN}

    # --------------------------------------------------------------------------------------------      
    # Alpha Purtubation: central difference about the flight condition
    # --------------------------------------------------------------------------------------------    
    delta_reference = aerodynamics.training.reference_angle_perturbation
    results_alpha   = []
    for sign in (1, -1):
        pertubation_conditions = create_conditions(n_cpts,alt,g,V,MAC,conditions.energy)
        pertubation_conditions.aerodynamics.angles.alpha[:,0] = conditions.aerodynamics.angles.alpha[:,0] + sign * delta_reference
        results_alpha.append(lattice_solution(pertubation_conditions, settings, vehicle, state.analyses, conditions)[0])
    conditions.static_stability.derivatives.Clift_alpha = (results_alpha[0].CLift - results_alpha[1].CLift) / (2 * delta_reference)
    conditions.static_stability.derivatives.Cdrag_alpha = (results_alpha[0].CDrag_induced - results_alpha[1].CDrag_induced) / (2 * delta_reference)
    minus_alpha = {key: results_alpha[1][key] for key in ('CY', 'CZ', 'CL', 'CM', 'CN')}
    assign_moment_derivatives(conditions, 'alpha', results_alpha[0], minus_alpha, 2 * delta_reference)
    if reduced_order_flexible_wing_is_flown(state.analyses):
        add_flexible_wing_slopes(conditions.static_stability.derivatives, aerodynamics.stability_derivatives, conditions.aerostructures.flexible_wing)

    # --------------------------------------------------------------------------------------------      
    # Beta Purtubation  
    # --------------------------------------------------------------------------------------------   
    pertubation_conditions =  flight_alpha_conditions() 
    pertubation_conditions.aerodynamics.angles.beta         += delta_angle  

    VLM_results = lattice_solution(pertubation_conditions, settings, vehicle, state.analyses, conditions)[0]
    conditions.static_stability.derivatives.Clift_beta = (VLM_results.CLift        - flight_baseline['Clift'])        / (delta_angle)
    conditions.static_stability.derivatives.Cdrag_beta = (VLM_results.CDrag_induced - flight_baseline['Cdrag']) / (delta_angle)
    conditions.static_stability.derivatives.CX_beta    = (VLM_results.CX           - flight_baseline['CX'])            / (delta_angle)
    assign_moment_derivatives(conditions, 'beta', VLM_results, flight_baseline, delta_angle)

    # --------------------------------------------------------------------------------------------      
    # U-Velocity Pertubation: central difference about the flight condition, nondimensional u0 dC/du
    # --------------------------------------------------------------------------------------------   
    # Reproduces the wing that apply_drag_corrections()'s "for wing in vehicle.wings" loop
    # behind as an ordinary leaked loop variable, before that loop was factored into its own
    # function scope -- same value, just no longer an accidental side effect.
    wing = list(vehicle.wings)[-1]
    results_u = []
    V_high, V_low = V + delta_speed, np.maximum(V - delta_speed, 1E-6)
    for speed in (V_high, V_low):
        pertubation_conditions = create_conditions(n_cpts,alt,g,speed,MAC,conditions.energy)
        pertubation_conditions.aerodynamics.angles.alpha[:,0] = conditions.aerodynamics.angles.alpha[:,0]
        results_u.append(lattice_solution(pertubation_conditions, settings, vehicle, state.analyses, conditions)[0])
    denominator = (V_high - V_low) / np.maximum(V, 1E-6)
    conditions.static_stability.derivatives.Clift_u = (results_u[0].CLift - results_u[1].CLift) / denominator
    conditions.static_stability.derivatives.Cdrag_u = (results_u[0].CDrag_induced - results_u[1].CDrag_induced) / denominator
    minus_u = {key: results_u[1][key] for key in ('CY', 'CZ', 'CL', 'CM', 'CN')}
    assign_moment_derivatives(conditions, 'u', results_u[0], minus_u, denominator)

    # --------------------------------------------------------------------------------------------      
    # V-Velocity Pertubation 
    # -------------------------------------------------------------------------------------------  
    pertubation_conditions =  flight_alpha_conditions() 
    pertubation_conditions.frames.inertial.velocity_vector[:,1]  += delta_speed
    pertubation_conditions.freestream.velocity                   = np.linalg.norm(pertubation_conditions.frames.inertial.velocity_vector, axis=1)[:,None] 
    pertubation_conditions.freestream.mach_number                = pertubation_conditions.freestream.velocity/ pertubation_conditions.freestream.speed_of_sound   
    pertubation_conditions.freestream.reynolds_number            = pertubation_conditions.freestream.density * pertubation_conditions.freestream.velocity / pertubation_conditions.freestream.dynamic_viscosity   
    pertubation_conditions.freestream.dynamic_pressure           = 0.5 * pertubation_conditions.freestream.density * np.sum( pertubation_conditions.freestream.velocity**2, axis=1)[:,None] 
    

    VLM_results = lattice_solution(pertubation_conditions, settings, vehicle, state.analyses, conditions)[0]
    conditions.static_stability.derivatives.Clift_v = (VLM_results.CLift        - flight_baseline['Clift'])        / (delta_speed)
    conditions.static_stability.derivatives.Cdrag_v = (VLM_results.CDrag_induced - flight_baseline['Cdrag']) / (delta_speed)
    conditions.static_stability.derivatives.CX_v    = (VLM_results.CX           - flight_baseline['CX'])            / (delta_speed)
    assign_moment_derivatives(conditions, 'v', VLM_results, flight_baseline, delta_speed)

    # --------------------------------------------------------------------------------------------      
    # W-Velocity Pertubation 
    # --------------------------------------------------------------------------------------------  
    pertubation_conditions =  flight_alpha_conditions()    
    pertubation_conditions.frames.inertial.velocity_vector[:,2]  += delta_speed 
    pertubation_conditions.freestream.velocity                   = np.linalg.norm(pertubation_conditions.frames.inertial.velocity_vector, axis=1)[:,None]     
    pertubation_conditions.freestream.mach_number                = pertubation_conditions.freestream.velocity / pertubation_conditions.freestream.speed_of_sound   
    pertubation_conditions.freestream.reynolds_number            = pertubation_conditions.freestream.density * pertubation_conditions.freestream.velocity /  pertubation_conditions.freestream.dynamic_viscosity 
    pertubation_conditions.freestream.dynamic_pressure           = 0.5 * pertubation_conditions.freestream.density * np.sum( pertubation_conditions.freestream.velocity**2, axis=1)[:,None] 
     
    VLM_results = lattice_solution(pertubation_conditions, settings, vehicle, state.analyses, conditions)[0]
    conditions.static_stability.derivatives.Clift_w = (VLM_results.CLift        - flight_baseline['Clift'])        / (delta_speed)
    conditions.static_stability.derivatives.Cdrag_w = (VLM_results.CDrag_induced - flight_baseline['Cdrag']) / (delta_speed)
    conditions.static_stability.derivatives.CX_w    = (VLM_results.CX           - flight_baseline['CX'])            / (delta_speed)
    assign_moment_derivatives(conditions, 'w', VLM_results, flight_baseline, delta_speed)
    

    # --------------------------------------------------------------------------------------------      
    # Roll Rate (p) Purtubation
    # --------------------------------------------------------------------------------------------  
    pertubation_conditions =  flight_alpha_conditions() 
    pertubation_conditions.static_stability.roll_rate[:,0] = delta_rate  
    pertubation_conditions.static_stability.pitch_rate[:,0]= 0 
    pertubation_conditions.static_stability.yaw_rate[:,0]  = 0 
    p_hat =  delta_rate * b / (2 * V)
    
    VLM_results   = lattice_solution(pertubation_conditions, settings, vehicle, state.analyses, conditions)[0]
    conditions.static_stability.derivatives.Clift_p = (VLM_results.CLift        - flight_baseline['Clift'])        / (p_hat)
    conditions.static_stability.derivatives.Cdrag_p = (VLM_results.CDrag_induced - flight_baseline['Cdrag']) / (p_hat)
    conditions.static_stability.derivatives.CX_p    = (VLM_results.CX           - flight_baseline['CX'])            / (p_hat)
    assign_moment_derivatives(conditions, 'p', VLM_results, flight_baseline, p_hat)

    # ---------------------------------------------------------------------------------------------------      
    # Pitch Rate (q) Purtubation
    # ---------------------------------------------------------------------------------------------------    
    pertubation_conditions = flight_alpha_conditions()
    pertubation_conditions.static_stability.roll_rate[:,0]  = 0
    pertubation_conditions.static_stability.pitch_rate[:,0] = delta_rate
    pertubation_conditions.static_stability.yaw_rate[:,0]   = 0
    q_hat = MAC * delta_rate / (2 * V)

    VLM_results = lattice_solution(pertubation_conditions, settings, vehicle, state.analyses, conditions)[0]
    conditions.static_stability.derivatives.Clift_q = (VLM_results.CLift        - flight_baseline['Clift'])        / (q_hat)
    conditions.static_stability.derivatives.Cdrag_q = (VLM_results.CDrag_induced - flight_baseline['Cdrag']) / (q_hat)
    conditions.static_stability.derivatives.CX_q    = (VLM_results.CX           - flight_baseline['CX'])            / (q_hat)
    assign_moment_derivatives(conditions, 'q', VLM_results, flight_baseline, q_hat)

    # ---------------------------------------------------------------------------------------------------      
    # Yaw Rate (r) Purtubation
    # ---------------------------------------------------------------------------------------------------     
    pertubation_conditions =  flight_alpha_conditions()
    pertubation_conditions.static_stability.roll_rate[:,0]   = 0   
    pertubation_conditions.static_stability.pitch_rate[:,0]  = 0 
    pertubation_conditions.static_stability.yaw_rate[:,0]    = delta_rate
    r_hat =  delta_rate * b / (2 * V)
    
    VLM_results = lattice_solution(pertubation_conditions, settings, vehicle, state.analyses, conditions)[0]
    conditions.static_stability.derivatives.Clift_r = (VLM_results.CLift        - flight_baseline['Clift'])        / (r_hat)
    conditions.static_stability.derivatives.Cdrag_r = (VLM_results.CDrag_induced - flight_baseline['Cdrag']) / (r_hat)
    conditions.static_stability.derivatives.CX_r    = (VLM_results.CX           - flight_baseline['CX'])            / (r_hat)
    assign_moment_derivatives(conditions, 'r', VLM_results, flight_baseline, r_hat)

    # see control_surface_registry.py for why every control surface is handled through one generic path here
    for wing in vehicle.wings:
        for control_surface in wing.control_surfaces:
            for letter, name, channel, flag, deflection_attr in cs_lookup(control_surface):
                pertubation_conditions = create_conditions(n_cpts,alt,g,V,MAC,conditions.energy)
                original_deflection    = getattr(control_surface, deflection_attr)
                # perturb relative to the current deflection, not an absolute set-point
                setattr(control_surface, deflection_attr, original_deflection + delta_ctrl_surf)
                VLM_results             = lattice_solution(pertubation_conditions, settings, vehicle, state.analyses, conditions)[0]
                setattr(control_surface, deflection_attr, original_deflection)

                perturbed_coefficients = {'Clift': VLM_results.CLift, 'Cdrag': VLM_results.CDrag_induced,
                                           'CX': VLM_results.CX, 'CY': VLM_results.CY, 'CZ': VLM_results.CZ,
                                           'CL': VLM_results.CL, 'CM': VLM_results.CM, 'CN': VLM_results.CN}

                for coeff, prime in perturbed_coefficients.items():
                    key = coeff + '_delta_' + letter
                    derivative_value = (prime - baseline_coefficients[coeff]) / delta_ctrl_surf
                    # Cdrag_delta is always non-negative, same convention as trim_drag.py
                    if coeff == 'Cdrag':
                        derivative_value = np.abs(derivative_value)
                    conditions.static_stability.derivatives[key] = derivative_value
    return

def apply_drag_corrections(state, settings, vehicle):
    """Runs the standard parasite/induced/misc drag buildup chain used throughout
    evaluate_no_surrogate() -- factored out since it's called identically (same
    functions, same order) on 4 different states there."""
    RCAIDE.Library.Methods.Aerodynamics.Common.Lift.fuselage_correction(state,settings,vehicle)
    for wing in vehicle.wings:
        RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_drag_wing(state,settings,wing)
    for fuslage in vehicle.fuselages:
        RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_drag_fuselage(state,settings,fuslage)
    for boom in vehicle.booms:
        RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_drag_fuselage(state,settings,boom)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_drag_nacelle(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_drag_pylon(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.parasite_total(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.induced_drag(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.cooling_drag(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.compressibility_drag(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.miscellaneous_drag(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.form_drag(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.trim_drag(state,settings,vehicle)
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.total_drag(state,settings,vehicle)

def assign_moment_derivatives(conditions, suffix, VLM_results, baseline_coefficients, denom):
    """Computes and stores the CY/CZ/CL/CM/CN stability derivatives for one perturbation
    (suffix e.g. 'beta', 'p', 'u') -- the part of every perturbation block in
    evaluate_no_surrogate() that's identical regardless of perturbation type: always the
    perturbation's own (induced-only) VLM_results against the induced-only baseline.
    Clift/Cdrag/CX aren't included here since whether their baseline is viscous or
    induced-only differs by perturbation type -- each call site assigns those 3 directly."""
    d = conditions.static_stability.derivatives
    d['CY_' + suffix] = (VLM_results.CY - baseline_coefficients['CY']) / denom
    d['CZ_' + suffix] = (VLM_results.CZ - baseline_coefficients['CZ']) / denom
    d['CL_' + suffix] = (VLM_results.CL - baseline_coefficients['CL']) / denom
    d['CM_' + suffix] = (VLM_results.CM - baseline_coefficients['CM']) / denom
    d['CN_' + suffix] = (VLM_results.CN - baseline_coefficients['CN']) / denom

def reduced_order_flexible_wing(state, vehicle):
    """Solves the static aeroelastic reduced-order model at each control point, stores the structure in
    conditions.aerostructures and returns the increments of the deformed wing over the rigid wing (see
    evaluate_reduced_order_model). The lift and induced drag by wing stay those of the rigid wing."""
    evaluate_reduced_order_model(state, state.analyses.aerostructures.settings, vehicle)
    return state.conditions.aerostructures.flexible_wing


def add_flexible_wing_slopes(derivatives, overrides, flexible_wing):
    """Adds the slopes of the flexible-wing increments with the angle of attack to the lift, induced drag and
    pitching moment slopes that the user did not prescribe."""
    for coefficient, increment in (('Clift_alpha', flexible_wing.lift_alpha), ('Cdrag_alpha', flexible_wing.induced_drag_alpha), ('CM_alpha', flexible_wing.moment_alpha)):
        if getattr(overrides, coefficient, None) is None:
            derivatives[coefficient] = derivatives[coefficient] + increment
    return


def lattice_solution(aerodynamic_conditions, settings, vehicle, analyses, mass_conditions):
    """Vortex lattice results at each control point: on the rigid wing, or, when the mission flies the exact
    flexible wing, on the wing deformed until the lattice and the beams agree.

    Assumptions:
    None

    Source:
    N/A

    Inputs:
    aerodynamic_conditions   conditions to solve the lattice at, a flight condition or a perturbation of it    [-]
    settings                 vortex lattice settings                                                          [-]
    vehicle                  vehicle                                                                          [-]
    analyses                 analyses of the segment (aerodynamics, aerostructures)                           [-]
    mass_conditions          flight conditions, whose masses the beams carry                                  [-]

    Outputs:
    VLM_results              vortex lattice results
    structure                beam results by wing tag on the deformed wing, or None on the rigid wing
    convergence              convergence of each control point (see converge_aeroelastic_at_control_points), or None
    """
    if exact_flexible_wing_is_flown(analyses):
        return converge_aeroelastic_at_control_points(aerodynamic_conditions, settings, vehicle, analyses.aerostructures, mass_conditions,
                                                      lattice_layouts=analyses.aerodynamics.lattice_layouts)
    # on NumPy the lattice structure is found from the vehicle as it is now; on JAX it is the layout of the analysis
    xp      = array_namespace(aerodynamic_conditions.aerodynamics.angles.alpha, aerodynamic_conditions.freestream.velocity)
    layouts = None if xp is np else analyses.aerodynamics.lattice_layouts
    return VLM(aerodynamic_conditions, settings, vehicle, layouts=layouts), None, None


def create_conditions(n_cpts,altitude,g,V,MAC,energy_conditions):
    
    atmosphere                                                         = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    atmo_data                                                          = atmosphere.compute_values(altitude =altitude)  
    equilibrium_conditions                                             = RCAIDE.Framework.Mission.Common.Results()
    equilibrium_conditions.expand_rows(n_cpts,override=False)
    equilibrium_conditions.energy                                      = deepcopy(energy_conditions)
    equilibrium_conditions.freestream.density[:,0]                     = atmo_data.density[:,0]
    equilibrium_conditions.freestream.gravity[:,0]                     = g[:,0]
    equilibrium_conditions.freestream.speed_of_sound[:,0]              = atmo_data.speed_of_sound[:,0]
    equilibrium_conditions.freestream.dynamic_viscosity[:,0]           = atmo_data.dynamic_viscosity[:,0]
    equilibrium_conditions.aerodynamics.angles.alpha[:,0]              = 1E-12
    equilibrium_conditions.freestream.temperature[:,0]                 = atmo_data.temperature[:,0]
    equilibrium_conditions.freestream.velocity[:,0]                    = V[:,0]    
    equilibrium_conditions.frames.inertial.velocity_vector[:,0]        = equilibrium_conditions.freestream.velocity[:,0]
    equilibrium_conditions.freestream.mach_number                      = equilibrium_conditions.freestream.velocity/equilibrium_conditions.freestream.speed_of_sound
    equilibrium_conditions.freestream.dynamic_pressure                 = 0.5 * equilibrium_conditions.freestream.density *  (equilibrium_conditions.freestream.velocity ** 2)
    equilibrium_conditions.freestream.reynolds_number                  = equilibrium_conditions.freestream.density * equilibrium_conditions.freestream.velocity * MAC/ equilibrium_conditions.freestream.dynamic_viscosity  

    return equilibrium_conditions

def compute_stability_derivative(sub_sur,trans_sur,sup_sur,h_sub,h_sup,Mach):
    if trans_sur ==  None and  sup_sur == None:
        derivative = h_sub(Mach)*sub_sur(Mach) 
        return derivative
        
    derivative = h_sub(Mach)*sub_sur(Mach) +   (1 - (h_sup(Mach) + h_sub(Mach)))*trans_sur(Mach)  + h_sup(Mach)*sup_sur(Mach) 
    return derivative



def compute_coefficients(sub_sur_Clift,sub_sur_Cdrag,sub_sur_CX,sub_sur_CY,sub_sur_CZ,sub_sur_CL,sub_sur_CM,sub_sur_CN,
                         trans_sur_Clift,trans_sur_Cdrag,trans_sur_CX,trans_sur_CY,trans_sur_CZ,trans_sur_CL,trans_sur_CM,trans_sur_CN,
                         sup_sur_Clift,sup_sur_Cdrag,sup_sur_CX,sup_sur_CY,sup_sur_CZ,sup_sur_CL,sup_sur_CM,sup_sur_CN, sub_sur_cl_spanwise, trans_sur_cl_spanwise, sup_sur_cl_spanwise,
                         h_sub,h_sup,Mach, pts): 
    

     #  subsonic 
    xp                 = array_namespace(pts)
    sub_Clift          = xp.atleast_2d(sub_sur_Clift(pts)).T  
    sub_Cdrag          = xp.atleast_2d(sub_sur_Cdrag(pts)).T  
    sub_CX             = xp.atleast_2d(sub_sur_CX(pts)).T 
    sub_CY             = xp.atleast_2d(sub_sur_CY(pts)).T     
    sub_CZ             = xp.atleast_2d(sub_sur_CZ(pts)).T     
    sub_CL             = xp.atleast_2d(sub_sur_CL(pts)).T     
    sub_CM             = xp.atleast_2d(sub_sur_CM(pts)).T     
    sub_CN             = xp.atleast_2d(sub_sur_CN(pts)).T
    sub_Clift_y        = sub_sur_cl_spanwise(pts) 
    
    
    if trans_sur_Clift ==  None and  sup_sur_Clift == None:
    
        results       = Data() 
        results.Clift = h_sub(Mach) * sub_Clift
        results.Cdrag = h_sub(Mach) * sub_Cdrag
        results.CX    = h_sub(Mach) * sub_CX   
        results.CY    = h_sub(Mach) * sub_CY   
        results.CZ    = h_sub(Mach) * sub_CZ   
        results.CL    = h_sub(Mach) * sub_CL   
        results.CM    = h_sub(Mach) * sub_CM   
        results.CN    = h_sub(Mach) * sub_CN
        results.Clift_spanwise = h_sub(Mach)*sub_Clift_y
        
        return results
   
    
    # transonic   
    trans_Clift   = xp.atleast_2d(trans_sur_Clift(pts)).T  
    trans_Cdrag   = xp.atleast_2d(trans_sur_Cdrag(pts)).T  
    trans_CX      = xp.atleast_2d(trans_sur_CX(pts)).T 
    trans_CY      = xp.atleast_2d(trans_sur_CY(pts)).T     
    trans_CZ      = xp.atleast_2d(trans_sur_CZ(pts)).T     
    trans_CL      = xp.atleast_2d(trans_sur_CL(pts)).T     
    trans_CM      = xp.atleast_2d(trans_sur_CM(pts)).T     
    trans_CN      = xp.atleast_2d(trans_sur_CN(pts)).T
    trans_Clift_y = trans_sur_cl_spanwise(pts) 

    # supersonic 
    sup_Clift     = xp.atleast_2d(sup_sur_Clift(pts)).T  
    sup_Cdrag     = xp.atleast_2d(sup_sur_Cdrag(pts)).T  
    sup_CX        = xp.atleast_2d(sup_sur_CX(pts)).T 
    sup_CY        = xp.atleast_2d(sup_sur_CY(pts)).T     
    sup_CZ        = xp.atleast_2d(sup_sur_CZ(pts)).T     
    sup_CL        = xp.atleast_2d(sup_sur_CL(pts)).T     
    sup_CM        = xp.atleast_2d(sup_sur_CM(pts)).T     
    sup_CN        = xp.atleast_2d(sup_sur_CN(pts)).T   
    sup_Clift_y   = sup_sur_cl_spanwise(pts)          

    # apply 
    results       = Data() 
    results.Clift = h_sub(Mach)*sub_Clift + (1 - (h_sup(Mach) + h_sub(Mach)))*trans_Clift  + h_sup(Mach)*sup_Clift
    results.Cdrag = h_sub(Mach)*sub_Cdrag + (1 - (h_sup(Mach) + h_sub(Mach)))*trans_Cdrag  + h_sup(Mach)*sup_Cdrag
    results.CX    = h_sub(Mach)*sub_CX    + (1 - (h_sup(Mach) + h_sub(Mach)))*trans_CX     + h_sup(Mach)*sup_CX   
    results.CY    = h_sub(Mach)*sub_CY    + (1 - (h_sup(Mach) + h_sub(Mach)))*trans_CY     + h_sup(Mach)*sup_CY   
    results.CZ    = h_sub(Mach)*sub_CZ    + (1 - (h_sup(Mach) + h_sub(Mach)))*trans_CZ     + h_sup(Mach)*sup_CZ   
    results.CL    = h_sub(Mach)*sub_CL    + (1 - (h_sup(Mach) + h_sub(Mach)))*trans_CL     + h_sup(Mach)*sup_CL   
    results.CM    = h_sub(Mach)*sub_CM    + (1 - (h_sup(Mach) + h_sub(Mach)))*trans_CM     + h_sup(Mach)*sup_CM   
    results.CN    = h_sub(Mach)*sub_CN    + (1 - (h_sup(Mach) + h_sub(Mach)))*trans_CN     + h_sup(Mach)*sup_CN
    results.Clift_spanwise = h_sub(Mach)*sub_Clift_y    + (1 - (h_sup(Mach) + h_sub(Mach)))*trans_Clift_y     + h_sup(Mach)*sup_Clift_y

    return results


