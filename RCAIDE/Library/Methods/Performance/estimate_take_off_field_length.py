# estimate_take_off_field_length.py 
#
# Created: Apr 2025, M. Clarke  
# ----------------------------------------------------------------------
#   Imports
# ----------------------------------------------------------------------

# RCAIDE Imports
import RCAIDE
from RCAIDE.Framework.Core            import Data, Units     
from RCAIDE.Library.Methods.Aerodynamics.Common.Drag import * 
from RCAIDE.Library.Methods.Aerodynamics.Common.Lift import *
from RCAIDE.Library.Mission.Common.Pre_Process.energy import energy 
from RCAIDE.Library.Methods.Performance.estimate_maximum_lift_coefficient import estimate_maximum_lift_coefficient
from RCAIDE.Library.Methods.Performance.compute_airport_conditions import compute_airport_conditions
from RCAIDE.Library.Mission.Common.Pre_Process  import geometry_preprocess_routine 

# package imports
import numpy as np

# ----------------------------------------------------------------------
#  Compute field length required for takeoff
# ----------------------------------------------------------------------
def estimate_take_off_field_length(analyses=None,altitude = 0, delta_ISA = 0):
    r"""
    Computes the takeoff field length and the second segment climb gradient for a given vehicle configuration.

    Parameters
    ----------
    vehicle : Vehicle
        The vehicle instance containing:
            - mass_properties.takeoff : float
                Takeoff weight [kg]
            - reference_area : float
                Wing reference area [m²]
            - V2_VS_ratio : float, optional
                Ratio of V2 to the 1-g reference stall speed; 1.13 by default, the minimum of
                14 CFR 25.107(b)(1) for two- and three-engine airplanes
            - networks.*.number_of_engines : int
                Number of engines per network
    analyses : Analyses
        Container with atmosphere and aerodynamic analyses
    altitude : float, optional
        Airport altitude [m], default 0
    delta_ISA : float, optional
        Temperature offset from ISA conditions [K], default 0

    Returns
    -------
    results : Conditions
        One row: the airport, the aircraft at its takeoff safety speed V2, and
        field_length : ndarray
            Required takeoff field length [m]
        second_segment_climb_gradient : ndarray
            Climb gradient with one engine out [unitless]
        stall_speed, maximum_lift_coefficient : ndarray
            Stall speed [m/s] and maximum lift coefficient of the configuration

    Notes
    -----
    The takeoff field length is computed using empirical correlations:
    .. math::
        TOFL = k_0 + k_1(V_2^2/T/W) + k_2(V_2^2/T/W)^2

    where k₀, k₁, k₂ depend on number of engines:
        * 2 engines: [857.4, 2.476, 0.00014]
        * 3 engines: [667.9, 2.343, 0.000093]
        * 4 engines: [486.7, 2.282, 0.0000705]

    **Major Assumptions**
        * Sea level standard conditions unless specified
        * Standard V2 speed ratio (1.20 × stall speed)
        * No wind conditions
        * Dry runway surface
        * For second segment climb:
            - One engine inoperative
            - Only validated for two-engine aircraft

    **Theory**
    Second segment climb gradient is computed as:

    .. math::
        \gamma = T/W - 1/L/D

    where L/D includes effects of:
        * Windmilling drag
        * Asymmetric drag
        * High-lift device drag

    References
    ----------
    [1] Stanford University AA241 Aircraft Design Course Notes http://adg.stanford.edu/aa241/AircraftDesign.html

    See Also
    --------
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.windmilling_drag
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.asymmetry_drag
    """  
    if analyses is None:
        raise AttributeError('RCAIDE analyses must be defined')

    # ---------------------------------------------- 
    # Preprocess Geometry 
    # ---------------------------------------------- 
    geometry_preprocess_routine(analyses)

    # ----------------------------------------------
    # Unpack
    # ---------------------------------------------- 
    vehicle         = analyses.vehicle
    atmo            = analyses.atmosphere 
    weight          = vehicle.mass_properties.takeoff
    reference_area  = vehicle.reference_area 
    V2_VS_ratio     = vehicle.flight_envelope.V2_VS_ratio 

    # ==============================================
    # Computing atmospheric conditions
    # ==============================================
    atmo_values       = atmo.compute_values(altitude,delta_ISA) 
    p                 = atmo_values.pressure
    T                 = atmo_values.temperature
    rho               = atmo_values.density
    a                 = atmo_values.speed_of_sound
    mu                = atmo_values.dynamic_viscosity
    sea_level_gravity = atmo.planet.sea_level_gravity

    # ==============================================
    # Determining vehicle maximum lift coefficient
    # ==============================================
    # Condition to CLmax calculation: 90KTAS @ airport
    state                                         = RCAIDE.Framework.Mission.Common.State()
    state.conditions                              = RCAIDE.Framework.Mission.Common.Results()  
    state.conditions.freestream.density           = rho
    state.conditions.freestream.velocity          = 90. * Units.knots
    state.conditions.freestream.dynamic_viscosity = mu

    settings = analyses.aerodynamics.settings

    maximum_lift_coefficient = estimate_maximum_lift_coefficient(analyses, altitude, delta_ISA).maximum_lift_coefficient

    # ==============================================
    # Computing speeds (Vs, V2, 0.7*V2)
    # ==============================================
    stall_speed       = (2 * weight * sea_level_gravity / (rho * reference_area * maximum_lift_coefficient)) ** 0.5
    V2_speed          = V2_VS_ratio * stall_speed

    # ==============================================
    # Determining vehicle number of engines
    # ==============================================
    engine_number = 0.
    for network in vehicle.networks : # may have than one network
        engine_number += len(network.propulsors)
    if engine_number == 0:
        raise ValueError("No engine found in the vehicle")

    # ==============================================
    # Getting engine thrust
    # ==============================================


    # Step 28: Static Sea Level Thrust  
    planet                                            = RCAIDE.Library.Attributes.Planets.Earth()
    atmosphere_sls                                    = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    atmo_data                                         = atmosphere_sls.compute_values(0.0,0.0)

    p                                                 = atmo_data.pressure
    T                                                 = atmo_data.temperature
    rho                                               = atmo_data.density
    a                                                 = atmo_data.speed_of_sound
    mu                                                = atmo_data.dynamic_viscosity
    Cp                                                = atmo_data.constant_pressure_specific_heat
    gamma                                             = atmo_data.specific_heat
    k_thermal                                         = atmo_data.thermal_conductivity
    Pr                                                = atmo_data.prandtl_number
    nu                                                = atmo_data.kinematic_viscosity

    conditions                                        = RCAIDE.Framework.Mission.Common.Results()
    conditions.freestream.altitude                    = np.atleast_2d(0)
    conditions.freestream.mach_number                 = np.atleast_2d(0.01)
    conditions.freestream.pressure                    = np.atleast_2d(p)
    conditions.freestream.temperature                 = np.atleast_2d(T)
    conditions.freestream.density                     = np.atleast_2d(rho)
    conditions.freestream.dynamic_viscosity           = np.atleast_2d(mu)
    conditions.freestream.kinematic_viscosity         = np.atleast_2d(nu)
    conditions.freestream.thermal_conductivity        = np.atleast_2d(k_thermal)
    conditions.freestream.prandtl_number              = np.atleast_2d(Pr)
    conditions.freestream.gravity                     = np.atleast_2d(planet.sea_level_gravity)
    conditions.freestream.speed_of_sound              = np.atleast_2d(a)
    conditions.freestream.velocity                    = np.atleast_2d(a*0.01)
    conditions.freestream.constant_pressure_specific_heat = np.atleast_2d(Cp)
    conditions.freestream.specific_heat               = np.atleast_2d(gamma)
    conditions.frames.inertial.position_vector        = np.array([[0, 0, -altitude]])   
 

    analysis                 = RCAIDE.Framework.Analyses.Vehicle()
    analysis.vehicle         = vehicle
    energy_analysis          = RCAIDE.Framework.Analyses.Energy.Energy()
    analysis.append(energy_analysis)

    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    segment = RCAIDE.Framework.Mission.Segments.Segment()
    segment.hybrid_power_split_ratio             = None
    segment.battery_fuel_cell_power_split_ratio  = None
    segment.temperature_deviation                = delta_ISA
    segment.initial_battery_conditions           = Data()
    segment.initial_battery_conditions.state_of_charge      = 1.0
    segment.initial_battery_conditions.cell_temperature      = None
    segment.initial_battery_conditions.charge_throughput     = None
    segment.initial_battery_conditions.increment_battery_age = False
    segment.analyses.extend( analysis)
    segment.state.conditions  = conditions
    segment.conditions        = segment.state.conditions
    # single control point: 1×1 differentiation / integration matrices for static evaluation
    segment.state.numerics.time.control_points = np.array([[0.0]])
    segment.state.numerics.time.differentiate  = np.zeros((1, 1))
    segment.state.numerics.time.integrate      = np.zeros((1, 1))
    mission.append_segment(segment)  
    
    # initalize mission
    energy(mission)

    # set up battery unknowns (normally done in the full mission pre-process pipeline)
    for network in vehicle.networks:
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack):
                source.append_unknowns_and_residuals(segment)

    thrust =  np.array([[0.0, 0.0, 0.0]])
    for network in vehicle.networks:
        for propulsor in  network.propulsors:
            segment.state.conditions.energy.propulsors[propulsor.tag].throttle = np.array([[1.0]])  # takeoff rating
            
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank):
                fuel = source.fuel
                segment.state.conditions.weights.components.mass[fuel.tag] = np.array([[0]])                
                
        network.evaluate(segment.state,vehicle)
        thrust += conditions.energy.total_force_vector

    # ==============================================
    # Calculate takeoff distance
    # ==============================================

    # Defining takeoff distance equations coefficients 
    takeoff_constants = np.zeros(3)
    if engine_number == 2:
        takeoff_constants[0] =   857.4
        takeoff_constants[1] =   2.476
        takeoff_constants[2] =   0.00014
    elif engine_number == 3:
        takeoff_constants[0] = 667.9
        takeoff_constants[1] =   2.343
        takeoff_constants[2] =   0.000093
    elif engine_number == 4:
        takeoff_constants[0] = 486.7
        takeoff_constants[1] =   2.282
        takeoff_constants[2] =   0.0000705
    elif engine_number >  4:
        takeoff_constants[0] = 486.7
        takeoff_constants[1] =   2.282
        takeoff_constants[2] =   0.0000705
        print('The vehicle has more than 4 engines. Using 4 engine correlation. Result may not be correct.')
    else:
        takeoff_constants[0] = 857.4
        takeoff_constants[1] =   2.476
        takeoff_constants[2] =   0.00014
        print('Incorrect number of engines: {0:.1f}. Using twin engine correlation.'.format(engine_number))

    # Define takeoff index   (V2^2 / (T/W)
    takeoff_index = V2_speed**2. / (thrust[0][0] / weight)

    # Calculating takeoff field length
    takeoff_field_length = 0.
    for idx,constant in enumerate(takeoff_constants):
        takeoff_field_length += constant * takeoff_index**idx
    takeoff_field_length = takeoff_field_length * Units.ft

    # second segment climb gradient, with one engine out

    # Getting engine thrust at V2 (update only speed related conditions)
    state.conditions.freestream.dynamic_pressure  = np.array(np.atleast_1d(0.5 * rho * V2_speed**2))
    state.conditions.freestream.velocity          = np.array(np.atleast_1d(V2_speed))
    state.conditions.freestream.mach_number       = np.array(np.atleast_1d(V2_speed/ a))
    state.conditions.freestream.dynamic_viscosity = np.array(np.atleast_1d(mu))
    state.conditions.freestream.density           =  np.array(np.atleast_1d(rho))

    # engine condition
    num_propulsors =  0
    for network in vehicle.networks:
        num_propulsors += len(network.propulsors) 
        for propulsor in  network.propulsors: 
            engine_out_location = propulsor.origin[0][1] 
    thrust  = thrust * (num_propulsors -1 )/num_propulsors
    single_engine_thrust =  np.linalg.norm(thrust /num_propulsors)

    # Compute windmilling drag
    windmilling_drag_coefficient = windmilling_drag(vehicle,state)

    # Compute asymmetry drag   
    asymmetry_drag_coefficient = asymmetry_drag(state, vehicle,engine_out_location, single_engine_thrust, windmilling_drag_coefficient)

    # Compute l over d ratio for takeoff condition, NO engine failure
    l_over_d = estimate_2ndseg_lift_drag_ratio(state,settings,vehicle) 

    # Compute L over D ratio for takeoff condition, WITH engine failure
    clv2            = maximum_lift_coefficient / (V2_VS_ratio) **2
    cdv2_all_engine = clv2 / l_over_d
    cdv2            = cdv2_all_engine + asymmetry_drag_coefficient + windmilling_drag_coefficient
    l_over_d_v2     = clv2 / cdv2

    # Compute 2nd segment climb gradient
    # thrust is a force vector; its x component is the thrust along the flight path
    second_seg_climb_gradient = thrust[:, 0:1] / (weight*sea_level_gravity) - 1. / l_over_d_v2

    results                               = compute_airport_conditions(analyses, altitude, delta_ISA)
    results.freestream.velocity           = V2_speed
    results.weights.vehicle.mass          = np.array([[weight]]) * 1.0
    results.field_length                  = takeoff_field_length
    results.second_segment_climb_gradient = second_seg_climb_gradient
    results.stall_speed                   = stall_speed
    results.maximum_lift_coefficient      = maximum_lift_coefficient
    return results
    
    
def estimate_2ndseg_lift_drag_ratio(state,settings,geometry):
    """Estimates the 2nd segment climb lift to drag ratio (all engine operating)
    
    Assumptions:
    All engines operating

    Source:
    Fig. 27.34 of "Aerodynamic Design of Transport Airplane" - Obert

    Inputs:
    config.
      V2_VS_ratio              [Unitless]
      wings.
        areas.reference        [m^2]
	spans.projected        [m]
	aspect_ratio           [Unitless]
      maximum_lift_coefficient [Unitless]

    Outputs:
    lift_drag_ratio            [Unitless]

    Properties Used:
    N/A
    """ 
    # Unpack 
    V2_VS_ratio    = geometry.flight_envelope.V2_VS_ratio 

    # getting geometrical data (aspect ratio) 
    for wing in geometry.wings:
        if not (isinstance(wing,RCAIDE.Library.Components.Wings.Main_Wing) or isinstance(wing,RCAIDE.Library.Components.Wings.Blended_Wing_Body)): continue 
        aspect_ratio = wing.aspect_ratio  

    # ==============================================
    # Determining vehicle maximum lift coefficient
    # ==============================================
    maximum_lift_coefficient = compute_max_lift_coeff(state,settings,geometry)

    # Compute CL in V2
    lift_coeff = maximum_lift_coefficient / (V2_VS_ratio ** 2)

    # Estimate L/D in 2nd segment condition, ALL ENGINES OPERATIVE!
    lift_drag_ratio = -6.464 * lift_coeff + 7.264 * aspect_ratio ** 0.5

    return lift_drag_ratio    