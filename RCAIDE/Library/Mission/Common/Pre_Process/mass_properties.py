# RCAIDE/Library/Missions/Common/Pre_Process/mass_properties.py
# 
# 
# Created: Mar 2025, M. Clarke
# Modified: Aug 2025 S. Shekar, Jan 2026 A. Molloy

# ----------------------------------------------------------------------------------------------------------------------
#  RCAIDE
# ---------------------------------------------------------------------------------------------------------------------- 
import RCAIDE 
from RCAIDE.Framework.Core import Data, array_namespace
from RCAIDE.Library.Mission.Common.Pre_Process.configurations import apply_configuration
from RCAIDE.Library.Methods.Mass_Properties.Moment_of_Inertia  import compute_vehicle_moment_of_inertia
from RCAIDE.Library.Methods.Mass_Properties.Center_of_Gravity  import compute_vehicle_center_of_gravity 
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.compute_fuel_mass import compute_fuel_mass
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.set_vehicle_fuel_mass import set_vehicle_fuel_mass
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.compute_fuel_tank_capacity import compute_fuel_tank_capacity
from RCAIDE.Library.Mission.Common.Pre_Process.mass_properties_correction_factors   import apply_correction_factors
from RCAIDE.Library.Mission.Common.Pre_Process.mass_properties_report import print_mass_report, write_mass_report   
from scipy.optimize import brentq
import numpy as np
import pandas as pd 

# ----------------------------------------------------------------------------------------------------------------------
#  mass_properties
# ----------------------------------------------------------------------------------------------------------------------  
def mass_properties(mission):
    """Calculate and update mass properties for all mission segments.
    
    Performs weight analysis, center of gravity computation, and moment of inertia 
    calculations for each mission segment. Handles multiple analysis scenarios including
    user-defined weights, MTOW-based calculations, and iterative weight convergence.
    
    Parameters
    ----------
    mission : RCAIDE.Framework.Mission
        Mission object containing segments with weight analysis requirements.
        
    Raises
    ------
    AttributeError
        If max_takeoff weight is not defined.
    AssertionError
        If payload exceeds max_payload or fuel exceeds max_fuel.
        
    Notes
    -----
    The function operates in three main modes:
    
    1. **Pre-defined weights**: Uses existing takeoff weight if provided
    2. **Simple MTOW**: Falls back to MTOW if aircraft_type undefined
    3. **Full analysis**: Performs complete weight buildup with iterations, if the 
          setting update_takeoff_weight is True then it updates the aircraft takeoff weight 
          with the new one based on the buildup. otherwise the takeoff weight is not adjusted
    
    To complete a weight breakdown the methods require an aircraft to have the following
    defined: MTOW, payload and/or fuel weight, aircraft method type (included in the weights 
    analysis type most times), max fuel and max zero fuel weights or neither. If
    the user desires to have the takeoff weight calculated by the weight breakdown
    used for further analyses then specify under the weight analysis settings 
    "update_takeoff_weight == True".

    Algorithm Flow
    ~~~~~~~~~~~~~~
    
    .. code-block:: text
    
        For each segment:
        ├── Check if weights analysis exists
        ├── Validate MTOW defined (required)
        ├── If aircraft_type undefined → Use MTOW for takeoff weight
        ├── Else if no payload/fuel → Use MTOW  
        ├── Else → Perform weight analysis:
        │   ├── Check payload/fuel limits
        │   ├── If max_fuel/max_zero_fuel undefined:
        │   │   └── Iterate to convergence (max 100 iterations)
        │   │       ├── Initial guess from regression
        │   │       ├── Evaluate weights
        │   │       ├── Apply corrections
        │   │       └── Check convergence (<10 kg residual)
        │   ├── Single evaluation
        |   └── Apply correction factors if specified
        ├── Update takeoff weight if requested
        ├── Update CG if requested
        ├── Update MOI if requested
        └── Copy vehicle to aerodynamics
    
    Weight Equations
    ~~~~~~~~~~~~~~~~
    
    .. math::
    
        W_{takeoff} = W_{OEW} + W_{payload} + W_{fuel}
        
        W_{OEW} = W_{empty} + W_{operational}
        
        W_{max\\_zero\\_fuel} = W_{OEW} + W_{max\\_payload}
        
        W_{max\\_fuel} = W_{MTOW} - W_{OEW} - W_{min\\_payload}
    
    Initial Regression Estimates
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    
    When max_fuel or max_zero_fuel undefined:
    
    .. math::
    
        W_{max\\_fuel}^{(0)} = 0.477 \\cdot W_{MTOW} - 13455
        
        W_{max\\_zero\\_fuel}^{(0)} = 0.6269 \\cdot W_{MTOW} + 20505
    """
 
    # the components are placed once for each run of segments that fly the same configuration
    placed_configuration = None
    for i ,  segment in enumerate(mission.segments):
        if segment.analyses.weights == None:
            raise AssertionError('Define weights analysis method')
        else: 
            apply_configuration(segment.analyses.vehicle, segment.configuration)
            mass_properties_preprocess_routine(segment, i, place_components = segment.configuration.tag != placed_configuration)
            placed_configuration = segment.configuration.tag
                
    return

def mass_properties_preprocess_routine(segment, i = 0, place_components = True):
    analyses         = segment.analyses
    weights_analysis = analyses.weights 
    
    # ---------------------------------------------------------------------------------------------------------------------------
    # STEP 1: Compute fuel mass and max fuel mass for the vehicle based on the fuel tanks defined in the vehicle
    # ---------------------------------------------------------------------------------------------------------------------------    
    update_max_fuel_mass = weights_analysis.settings.update_max_fuel_mass                       
    update_fuel_mass     = weights_analysis.settings.update_fuel_mass   
    # Later segments inherit segment 0's mass properties, so a fuel load computed there stays computed
    fuel_specified = analyses.vehicle.mass_properties.get('computed_fuel') is None
    if i == 0 and weights_analysis.settings.run_weights_analysis:
        fuel_specified = clear_computed_fuel_and_takeoff(analyses.vehicle, weights_analysis.computed_masses)
    compute_fuel_mass(analyses.vehicle, update_fuel_mass, update_max_fuel_mass)
    
    # ---------------------------------------------------------------------------------------------------------------------------
    # STEP 2:  Pre-checks for weights analysis 
    # ---------------------------------------------------------------------------------------------------------------------------      
    if analyses.vehicle.mass_properties.max_takeoff == None:
        # For all weights analysis a maximum take off weight needs to be defined by the user
        raise AttributeError("Max Takeoff Weight for aircraft not defined")
    # orig_takeoff_weight = analyses.vehicle.mass_properties.takeoff
    
    if weights_analysis.aircraft_type == None:
        # If an aircraft type is not defined analysis cannot be performed, and the maximum take off weight will be assumed to be the takeoff weight 
        print('\n Warning: Weight Analysis type not defined')
        if analyses.vehicle.mass_properties.takeoff == None:
            print('\n Using Maximum Takeoff Weight')
            analyses.vehicle.mass_properties.takeoff = analyses.vehicle.mass_properties.max_takeoff  
    
    elif analyses.vehicle.mass_properties.takeoff == None and analyses.vehicle.mass_properties.payload == None and analyses.vehicle.mass_properties.fuel == None:
        # Without either fuel on board or payload on board, takeoff weight cannot be computed thus the takeoff weight is assumed to be max takeoff 
        print('Warning: Payload or fuel weight not defined; assuming takeoff weight is MTOW')
        analyses.vehicle.mass_properties.takeoff = analyses.vehicle.mass_properties.max_takeoff
    elif weights_analysis.settings.run_weights_analysis:
    
        # ---------------------------------------------------------------------------------------------------------------------------
        # STEP 3: Run weights analysis 
        # ---------------------------------------------------------------------------------------------------------------------------         
        # a wing weight from the thicknesses of its wing box is a given mass for the weight buildups
        if i == 0 and weights_analysis.settings.wing_weight_method == 'wing_box':
            # imported here: the aerostructures methods import the mission pre-process
            from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_mass import compute_wing_mass_from_wing_box
            from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing import wing_beam_layout
            for wing in analyses.vehicle.wings:
                if isinstance(wing, RCAIDE.Library.Components.Wings.Main_Wing) and not isinstance(wing, RCAIDE.Library.Components.Wings.Blended_Wing_Body):
                    # the number of elements of each wing segment is structure: found from NumPy values and held by the
                    # analysis, which a pass with JAX values reads
                    if array_namespace(wing.spans.projected, wing.percent_span_unexposed, *[wing_segment.percent_span_location for wing_segment in wing.segments]) is np:
                        weights_analysis.wing_box_layouts[wing.tag] = Data(segment_elements = wing_beam_layout(wing, weights_analysis.settings.wing_box_elements, weights_analysis.settings.wing_box_elements_by_segment))
                    wing.mass_properties.mass            = compute_wing_mass_from_wing_box(wing, weights_analysis.settings.wing_box_elements, weights_analysis.settings.wing_to_wing_box_mass_ratio, weights_analysis.wing_box_layouts[wing.tag])
                    wing.mass_properties.calculated_flag = False

        # Read before the weight buildups, which may overwrite it with full tanks
        prescribed_takeoff = analyses.vehicle.mass_properties.takeoff
        if i == 0 and analyses.vehicle.mass_properties.payload > analyses.vehicle.mass_properties.max_payload:
            print('Warning: Prescribed payload weight is greater than maximum payload weight')
        # every segment flies the same vehicle, so the weights estimated for the first segment hold
        if i == 0 and weights_analysis.settings.iterate_mtow:
            solve_for_mtow(analyses, weights_analysis, i)

        elif i == 0:
            if analyses.vehicle.mass_properties.max_zero_fuel == None:
                # Before proceeding to the weight buildups, the buildups need either the max fuel capacity or the max zero fuel to compute OEW 
                print('\n Warning: Max Fuel or Max Zero Fuel not defined. Iterating to find these values.')
                iterate_max_fuel_and_max_zero_fuel(analyses)  
            
            _ = weights_analysis.evaluate(analyses.vehicle) 

            if analyses.vehicle.mass_properties.payload > analyses.vehicle.mass_properties.max_payload:
                print('Warning: Computed payload weight is greater than maximum payload weight')        
            
            # Compute OEW
            if weights_analysis.settings.overwrite_operating_empty_weight:
                analyses.vehicle.mass_properties.operating_empty = analyses.vehicle.mass_properties.weight_breakdown.empty.total
                            
            # Apply correction factors  if any
            apply_correction_factors(analyses)
 

        # Fuel the user did not define is computed and capped; prescribed masses are kept and only checked
        if not fuel_specified and weights_analysis.propulsion_architecture != 'Electric':
            compute_mission_fuel_load(analyses.vehicle, prescribed_takeoff)

        # Re-seed tank conditions: the energy Pre_Process appended them before the fuel load was known
        for network in analyses.vehicle.networks:
            for source in network.sources:
                if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank):
                    source.append_operating_conditions(segment)

        # Compute takeoff weight and max zero fuel weight 
        if prescribed_takeoff == None:
            analyses.vehicle.mass_properties.takeoff = analyses.vehicle.mass_properties.operating_empty  + analyses.vehicle.mass_properties.payload+ analyses.vehicle.mass_properties.fuel    
            analyses.vehicle.mass_properties.computed_takeoff = analyses.vehicle.mass_properties.takeoff
        else:
            analyses.vehicle.mass_properties.takeoff = prescribed_takeoff
        if i == 0:
            analyses.vehicle.mass_properties.computed_fuel = None if fuel_specified else analyses.vehicle.mass_properties.fuel

        analyses.vehicle.mass_properties.max_zero_fuel = analyses.vehicle.mass_properties.operating_empty\
                                                                    + analyses.vehicle.mass_properties.max_payload

        # ---------------------------------------------------------------------------------------------------------------------------
        # STEP 4: Print weight statements and apply weight factors
        # ---------------------------------------------------------------------------------------------------------------------------
        # the limits are checked and the statements printed by a pass with NumPy values; one with JAX values only computes
        vehicle_mass = analyses.vehicle.mass_properties
        if i == 0 and array_namespace(vehicle_mass.operating_empty, vehicle_mass.payload, vehicle_mass.fuel, vehicle_mass.takeoff) is np:
            mass_limit_warnings = check_mass_limits(analyses.vehicle, prescribed_takeoff)
            for message in mass_limit_warnings:
                print('Warning: ' + message)
            if weights_analysis.print_weight_analysis_report and type(weights_analysis) != RCAIDE.Framework.Analyses.Weights.Weights:
                print_mass_report(analyses, prescribed_takeoff, fuel_specified, mass_limit_warnings)
            if weights_analysis.settings.write_mass_properties:
                excel_filename = write_mass_report(analyses)     
    
    # ---------------------------------------------------------------------------------------------------------------------------     
    #  STEP 5: Compute Center of Gravity   
    # --------------------------------------------------------------------------------------------------------------------------- 
    if weights_analysis.settings.run_center_of_gravity_analysis: 
        centre_of_gravity_df = pd.DataFrame(columns=["Component", "Mass (kg)", "CG x (m)", "CG y (m)", "CG z (m)" ])
        if i != 0:
            verbose_flag = False
        else:
            verbose_flag = weights_analysis.print_weight_analysis_report
        _ ,_, _, centre_of_gravity_df = compute_vehicle_center_of_gravity(analyses.vehicle,centre_of_gravity_df,
                                                overwrite_center_of_gravity =  weights_analysis.settings.run_center_of_gravity_analysis ,
                                                segment=segment,
                                                verbose=verbose_flag,
                                                place_components=place_components)  
        # checked and reported from NumPy values
        plain_center = array_namespace(*analyses.vehicle.mass_properties.center_of_gravity[0]) is np
        if i == 0 and plain_center:
            check_center_of_gravity(analyses.vehicle)

        if i==0 and weights_analysis.settings.write_mass_properties:
            # Centre of Gravity sheet
            with pd.ExcelWriter(excel_filename, engine="openpyxl",mode="a",if_sheet_exists="replace") as writer:
                centre_of_gravity_df.to_excel(writer,sheet_name="Centre of Gravity",index=False)
            print(f"CG breakdown written to Excel:\n  {excel_filename}")

        if plain_center:
            analyses.vehicle.mass_properties.center_of_gravity_breakdown = centre_of_gravity_df  
    else:
        # use the vehicle's prescribed center of gravity
        CG = np.atleast_2d(np.array(analyses.vehicle.mass_properties.center_of_gravity, dtype=float))
        segment.state.conditions.weights.vehicle.global_center_of_gravity = CG * segment.state.ones_row(1)

    # ---------------------------------------------------------------------------------------------------------------------------         
    # STEP 6: Compute Moment of Inertia 
    # --------------------------------------------------------------------------------------------------------------------------- 
    if weights_analysis.settings.run_moments_of_inertia_analysis:
        moment_of_inertia_df = pd.DataFrame(columns=["Component", "Mass (kg)","Ixx (kg·m²)","Iyy (kg·m²)","Izz (kg·m²)","Ixy (kg·m²)","Ixz (kg·m²)","Iyz (kg·m²)", ])
        overwrite_MOI = False
        tensor = analyses.vehicle.mass_properties.moments_of_inertia.tensor
        if np.all(tensor == 0):
            overwrite_MOI = True
        if i != 0:
            verbose_flag = False
        else:
            verbose_flag = weights_analysis.print_weight_analysis_report
        _ ,moment_of_inertia_df = compute_vehicle_moment_of_inertia(analyses.vehicle,moment_of_inertia_df,
                                            overwrite_moment_of_intertia = overwrite_MOI,
                                            segment=segment,
                                            verbose=verbose_flag) 
        if i==0 and weights_analysis.settings.write_mass_properties:
            # Moment of Inertia sheet
            with pd.ExcelWriter(excel_filename, engine="openpyxl",mode="a",if_sheet_exists="replace") as writer:
                moment_of_inertia_df.to_excel(writer,sheet_name="Moment of Inertia",index=False)
            print(f"MOI breakdown written to Excel:\n  {excel_filename}") 
    else:
        # use the vehicle's prescribed moment of inertia tensor
        tensor      = np.array(analyses.vehicle.mass_properties.moments_of_inertia.tensor, dtype=float)
        ones_row    = segment.state.ones_row
        vehicle_MOI = segment.state.conditions.weights.vehicle
        for i_axis, axis_i in enumerate('xyz'):
            for j_axis, axis_j in enumerate('xyz'):
                vehicle_MOI['moments_of_inertia_I' + axis_i + axis_j] = tensor[i_axis, j_axis] * ones_row(1)

    return


def clear_computed_fuel_and_takeoff(vehicle, computed_masses=None):
    """Resets a takeoff mass and fuel load left over from a previous evaluation, so a re-evaluated mission recomputes
    them; values the user changed since then differ from the computed ones and are kept. Returns True if the fuel
    load is specified by the user.

    Which masses were computed is decided by comparing numbers, so it is decided on NumPy values and kept in
    computed_masses (of the weights analysis); a pass on JAX values reads what the pass on NumPy values decided.
    Without computed_masses the decisions are made here and not kept, which serves a vehicle with NumPy values."""
    if computed_masses is None:
        computed_masses = Data()
    mp        = vehicle.mass_properties
    tanks     = [source for network in vehicle.networks for source in network.sources
                 if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank)]
    tank_fuel = sum(tank.fuel.mass_properties.mass for tank in tanks)

    if array_namespace(mp.takeoff, mp.get('computed_takeoff'), mp.fuel, mp.get('computed_fuel'), tank_fuel) is np:
        computed_masses.takeoff    = mp.get('computed_takeoff') is not None and mp.takeoff == mp.computed_takeoff
        computed_masses.tank_fuel  = mp.get('computed_fuel') is not None and abs(tank_fuel - mp.computed_fuel) <= 1e-6 * max(mp.computed_fuel, 1.0)
        computed_masses.total_fuel = computed_masses.tank_fuel and mp.fuel == mp.computed_fuel

    if computed_masses.takeoff:
        mp.takeoff = None
    if computed_masses.tank_fuel:
        for tank in tanks:
            tank.fuel.mass_properties.mass = 0
        if computed_masses.total_fuel:
            mp.fuel = 0

    if array_namespace(mp.fuel, *[tank.fuel.mass_properties.mass for tank in tanks]) is np:
        computed_masses.fuel_specified = bool(mp.fuel) or any(tank.fuel.mass_properties.mass > 0 for tank in tanks)
    return computed_masses.fuel_specified

def compute_mission_fuel_load(vehicle, prescribed_takeoff = None):
    """Sets a fuel load the user did not define: takeoff mass (MTOW unless prescribed, and never above MTOW) minus
    OEW and payload, capped by the tank capacity (tanks without a modeled volume add none) and max_fuel, and split across
    the tanks by capacity."""
    mp       = vehicle.mass_properties
    tanks    = [source for network in vehicle.networks for source in network.sources
                if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank)]
    target   = mp.max_takeoff if prescribed_takeoff is None else min(prescribed_takeoff, mp.max_takeoff)
    fuel     = max(target - mp.operating_empty - mp.payload, 0)
    capacity = sum(max(compute_fuel_tank_capacity(tank), 0) for tank in tanks)
    if capacity > 0:
        fuel = min(fuel, capacity)
    if mp.max_fuel:
        fuel = min(fuel, mp.max_fuel)
    set_vehicle_fuel_mass(vehicle, fuel)
    return

def check_mass_limits(vehicle, prescribed_takeoff = None):
    """Returns a message for each mass limit the vehicle violates. Nothing is modified: prescribed masses are flown
    as given."""
    mp        = vehicle.mass_properties
    tanks     = [source for network in vehicle.networks for source in network.sources
                 if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank)]
    zero_fuel = mp.operating_empty + mp.payload
    fuel      = mp.fuel if mp.fuel else 0
    messages  = []
    if zero_fuel > mp.max_takeoff:
        messages.append(f'OEW plus payload ({zero_fuel:.1f} kg) exceeds MTOW ({mp.max_takeoff:.1f} kg)')
    elif zero_fuel + fuel > mp.max_takeoff * (1 + 1e-6):
        messages.append(f'OEW plus payload plus fuel ({zero_fuel + fuel:.1f} kg) exceeds MTOW ({mp.max_takeoff:.1f} kg)')
    capacity = sum(max(compute_fuel_tank_capacity(tank), 0) for tank in tanks)
    if capacity > 0 and fuel > capacity * (1 + 1e-6):
        messages.append(f'Fuel load ({fuel:.1f} kg) exceeds the tank capacity ({capacity:.1f} kg)')
    if prescribed_takeoff is not None:
        if prescribed_takeoff > mp.max_takeoff:
            messages.append(f'Prescribed takeoff mass ({prescribed_takeoff:.1f} kg) exceeds MTOW ({mp.max_takeoff:.1f} kg)')
        if prescribed_takeoff < zero_fuel * (1 - 1e-6):
            messages.append(f'Prescribed takeoff mass ({prescribed_takeoff:.1f} kg) is below OEW plus payload ({zero_fuel:.1f} kg)')
        elif abs(prescribed_takeoff - zero_fuel - fuel) > 1e-3 * prescribed_takeoff:
            messages.append(f'Prescribed takeoff mass ({prescribed_takeoff:.1f} kg) differs from OEW plus payload plus fuel '
                            f'({zero_fuel + fuel:.1f} kg); the mission flies the prescribed takeoff mass')
    return messages

def iterate_max_fuel_and_max_zero_fuel(analyses, max_iterations=100):
    # Inital guess for max fuel and max zero fuel based on regressional analysis which use max takeoff weight of the aircraft
    compute_max_fuel = False
    if analyses.vehicle.mass_properties.max_fuel == None:
        analyses.vehicle.mass_properties.max_fuel =  0.477*analyses.vehicle.mass_properties.max_takeoff -13455
        compute_max_fuel = True
    analyses.vehicle.mass_properties.max_zero_fuel = 0.6269*analyses.vehicle.mass_properties.max_takeoff + 20505
    
    iteration = 0

    # Convergence loop
    while iteration < max_iterations:                               
        # Run weights analysis ! 
        _ = analyses.weights.evaluate(analyses.vehicle)
        
        # Compute OEW
        if analyses.weights.settings.overwrite_operating_empty_weight:
            analyses.vehicle.mass_properties.operating_empty = analyses.vehicle.mass_properties.weight_breakdown.empty.total
                        
        # Apply Correction Factors if any
        apply_correction_factors(analyses)

        analyses.vehicle.mass_properties.takeoff         = analyses.vehicle.mass_properties.operating_empty + analyses.vehicle.mass_properties.payload + analyses.vehicle.mass_properties.fuel                    
        mew_max_zero_fuel                                = analyses.vehicle.mass_properties.operating_empty + analyses.vehicle.mass_properties.max_payload
        residual_max_zero_fuel                           = abs(mew_max_zero_fuel - analyses.vehicle.mass_properties.max_zero_fuel)
        analyses.vehicle.mass_properties.max_zero_fuel   = mew_max_zero_fuel
        
        residual_max_fuel = 0
        if compute_max_fuel:
            new_max_fuel       = analyses.vehicle.mass_properties.max_takeoff - analyses.vehicle.mass_properties.operating_empty - analyses.vehicle.mass_properties.min_payload
            fuel_tanks = [source for network in analyses.vehicle.networks for source in network.sources
                          if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank)]
            if fuel_tanks:
                max_fuel_by_volume = sum(compute_fuel_tank_capacity(tank) for tank in fuel_tanks)
                new_max_fuel       = min(new_max_fuel, max_fuel_by_volume)
            residual_max_fuel  = abs(new_max_fuel - analyses.vehicle.mass_properties.max_fuel)
            analyses.vehicle.mass_properties.max_fuel = new_max_fuel
        
        iteration += 1
        if residual_max_fuel < 1 and residual_max_zero_fuel <1:
            break
        else:
            analyses.vehicle.mass_properties.max_zero_fuel += residual_max_zero_fuel * 0.1
            if compute_max_fuel:
                analyses.vehicle.mass_properties.max_fuel      += residual_max_fuel * 0.1

    return


def solve_for_mtow(analyses, weights_analysis, i, max_bracket_expansions=10):
    """Solves for MTOW that satisfies the target capacity fraction.

    The MTOW capacity fraction is MTOW / (OEW + Max Fuel + Max Payload).
    Uses brentq for superlinear convergence instead of fixed-point iteration.

    The initial bracket is +/-50% of the current MTOW guess. If that bracket
    does not contain a root (the residual has the same sign at both ends),
    it is expanded, in the direction indicated by the sign of the residual,
    until a sign change is found or max_bracket_expansions is exhausted. A
    vehicle whose real max_fuel/OEW/max_payload combination cannot satisfy
    mtow_capacity_fraction anywhere near the initial guess raises rather than
    silently returning an unconverged bracket edge.
    """

    target_fraction    = weights_analysis.settings.mtow_capacity_fraction
    max_zero_fuel_flag = analyses.vehicle.mass_properties.max_zero_fuel is None

    if max_zero_fuel_flag and i == 0:
        print('\n Warning: Max Fuel or Max Zero Fuel not defined. Iterating to find these values.')

    def mtow_residual(mtow):
        analyses.vehicle.mass_properties.max_takeoff = mtow
        if max_zero_fuel_flag:
            analyses.vehicle.mass_properties.max_zero_fuel = None
            iterate_max_fuel_and_max_zero_fuel(analyses)
        _ = weights_analysis.evaluate(analyses.vehicle)
        analyses.vehicle.mass_properties.operating_empty = analyses.vehicle.mass_properties.weight_breakdown.empty.total
        apply_correction_factors(analyses)
        oew         = analyses.vehicle.mass_properties.operating_empty
        max_fuel    = analyses.vehicle.mass_properties.max_fuel
        max_payload = analyses.vehicle.mass_properties.max_payload
        return target_fraction - mtow / (oew + max_fuel + max_payload)

    mtow_0  = analyses.vehicle.mass_properties.max_takeoff
    lo, hi  = 0.5 * mtow_0, 1.5 * mtow_0
    r_lo, r_hi = mtow_residual(lo), mtow_residual(hi)

    expansions = 0
    while r_lo * r_hi > 0 and expansions < max_bracket_expansions:
        if r_hi > 0:
            # target fraction not yet reached even at the top of the bracket: MTOW/capacity
            # is still below target, so the root (if any) lies above hi
            hi   *= 1.5
            r_hi  = mtow_residual(hi)
        else:
            # MTOW/capacity already exceeds target at the bottom of the bracket: the root
            # (if any) lies below lo
            lo   *= 0.5
            r_lo  = mtow_residual(lo)
        expansions += 1

    if r_lo * r_hi > 0:
        raise RuntimeError(
            f"solve_for_mtow: could not bracket a root for mtow_capacity_fraction="
            f"{target_fraction} after {expansions} bracket expansions "
            f"(searched [{lo:.0f}, {hi:.0f}] kg, residuals {r_lo:.4f} / {r_hi:.4f}). "
            f"The vehicle's OEW/max_fuel/max_payload combination cannot satisfy this "
            f"capacity fraction near the initial MTOW guess of {mtow_0:.0f} kg -- check "
            f"that mtow_capacity_fraction is calibrated against this vehicle's actual "
            f"(e.g. tank-derived) max_fuel rather than copied from another vehicle."
        )

    # converged to round-off, so a repeated estimate gives the same takeoff weight
    mtow_converged = brentq(mtow_residual, lo, hi, xtol=1e-8)

    # Final evaluation to leave vehicle in correct state
    mtow_residual(mtow_converged)
    analyses.vehicle.mass_properties.max_takeoff = mtow_converged

    return

def check_center_of_gravity(vehicle):
    """Prints a warning when the components miss or double count operating empty mass, or the empty aircraft would tip onto its tail."""
    mass_properties = vehicle.mass_properties
    OEW_CG_mass_percentage = mass_properties.get('OEW_CG_mass_percentage')
    OEW_CG                 = mass_properties.get('operating_empty_center_of_gravity')
    if OEW_CG_mass_percentage is not None and abs(OEW_CG_mass_percentage - 100) > 2:
        print(f'Warning: components carry {OEW_CG_mass_percentage:.1f}% of the operating empty weight; the center of gravity omits or double counts mass.')
    main_gears = [gear for gear in vehicle.landing_gears if isinstance(gear, RCAIDE.Library.Components.Landing_Gear.Main_Landing_Gear)]
    if len(main_gears) > 0 and OEW_CG is not None:
        x_OEW       = np.array(OEW_CG)[0][0]
        x_main_gear = np.mean([np.array(gear.mass_properties.center_of_gravity)[0][0] + np.array(gear.origin)[0][0] for gear in main_gears])
        if x_OEW > x_main_gear:
            print(f'Warning: operating empty center of gravity (x = {x_OEW:.2f} m) is aft of the main landing gear (x = {x_main_gear:.2f} m).')
    return
