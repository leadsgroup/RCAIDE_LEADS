# RCAIDE/Library/Methods/Weights/Buildups/eVTOL/compute_weight.py
# 
# 
# Created:  Sep 2024, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE
import RCAIDE
from RCAIDE.Framework.Core                                          import Units, Data 
import RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Electric.VTOL.Physics_Based as EVTOL
import RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Electric.Common as EVTOL_Common
from RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Conventional.Common import compute_payload_weight

# package imports 
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
# Compute Operating Empty Weight 
# ----------------------------------------------------------------------------------------------------------------------
def compute_operating_empty_weight(vehicle,settings = None): 
    """ Calculates the empty vehicle mass for an EVTOL-type aircraft including seats,
        avionics, servomotors, ballistic recovery system, rotor and hub assembly,
        transmission, and landing gear. 
        
        The buildup is one pass at the vehicle's maximum takeoff mass, as in the source. It does not close the
        takeoff mass on the built-up mass: output.max_takeoff is the built-up mass (empty plus payload), to be
        compared with vehicle.mass_properties.max_takeoff by the caller.

        settings.miscelleneous_weight_factor (the source's 10 percent "fudge factor") multiplies the masses estimated
        here (structure, rotors, wiring, fixed equipment). The battery, fuel cell, motors, speed controllers, nacelles
        and thermal management are taken at the masses the components carry.

        Sources:
        Project Vahana Conceptual Trade Study, configWeight.m and computePerformance.m
        https://github.com/VahanaOpenSource/vahanaTradeStudy


        Inputs: 
            vehicle:                     RCAIDE Config Data Stucture 
            max_tip_mach:               Allowable Tip Mach Number                      [Unitless]
            disk_area_factor:           Inverse of Disk Area Efficiency                [Unitless]
            max_thrust_to_weight_ratio: Allowable Thrust to Weight Ratio               [Unitless]
            safety_factor               Safety Factor in vehicle design                [Unitless]
            max_g_load                  Maximum g-forces load for certification        [UNitless]
            motor_efficiency:           Motor Efficiency                               [Unitless]

        Outputs: 
            outputs:                    Data Dictionary of Component Masses [kg]

        Output data dictionary has the following book-keeping hierarchical structure:

            Output
                empty.
                    propulsion.
                        total, engines, thrust_reversers, miscellaneous, fuel_system, battery, motors
                    structural.
                        total, wings, fuselage, empennage, landing_gear, nacelle, booms, paint
                    systems.
                        total, control_systems, apu, electrical, avionics, hydraulics, furnishings, air_conditioner, instruments
                payload.
                    total, passengers, baggage, cargo
                operational_items.
                    total, misc, flight_crew, flight_attendants, passenger_service
                empty.total, zero_fuel_weight, max_takeoff
    """

    MTOW        = vehicle.mass_properties.max_takeoff


    miscelleneous_weight_factor   = settings.miscelleneous_weight_factor
    safety_factor                 = settings.safety_factor
    disk_area_factor              = settings.disk_area_factor
    max_thrust_to_weight_ratio    = settings.max_thrust_to_weight_ratio
    max_g_load                    = settings.max_g_load

    # Set up data structures for RCAIDE weight methods
    weight                                  = Data()
    weight.battery                          = 0.0
    weight.fuel_cell                        = 0.0
    weight.payload                          = 0.0
    weight.servos                           = 0.0
    weight.hubs                             = 0.0
    weight.booms                            = 0.0
    weight.BRS                              = 0.0
    weight.motors                           = 0.0
    weight.controllers                      = 0.0
    weight.nacelles                         = 0.0
    weight.rotors                           = 0.0
    weight.rotors                           = 0.0
    weight.fuselage                         = 0.0
    weight.wiring                           = 0.0
    weight.wings                            = Data()
    weight.wings_total                      = 0.0
    weight.thermal_management_system        = Data()
    
    #-------------------------------------------------------------------------------
    # Default Values
    #-------------------------------------------------------------------------------
    atmosphere                    = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    atmo_data                     = atmosphere.compute_values(0, 0)
    rho_ref                       = atmo_data.density[0, 0]
    maxLift                       = MTOW * max_thrust_to_weight_ratio * 9.81
    AvgBladeCD                    = 0.012

    #-------------------------------------------------------------------------------
    # Fixed Weights
    #-------------------------------------------------------------------------------

    #-------------------------------------------------------------------------------             
    # Payload Weight
    #-------------------------------------------------------------------------------  
    payload = compute_payload_weight(vehicle, W_passenger=70.* Units.kg, W_baggage=0 * Units.lbs) 
    
    num_seats           = vehicle.number_of_seats or vehicle.number_of_passengers
    weight.seats        = num_seats * 15.            * Units.kg
    weight.passengers   = payload.passengers
    weight.avionics     = 15.                        * Units.kg
    weight.landing_gear = MTOW * 0.02                * Units.kg
    weight.ECS          = num_seats * 7.             * Units.kg

    # Determine length scale
    length_scale = 1.
    if len(vehicle.fuselages) == 0.:
        for wing in vehicle.wings:
            if isinstance(wing ,RCAIDE.Library.Components.Wings.Main_Wing):
                if wing.chords.root>length_scale:
                    length_scale = wing.chords.root
                    nose_length  = 0.25*wing.chords.root
    else:
        for fuse in vehicle.fuselages:
            nose   = fuse.lengths.nose
            length = fuse.lengths.total
            if length > length_scale:
                length_scale = length
                nose_length  = nose

    #-------------------------------------------------------------------------------
    # Network Weight
    #-------------------------------------------------------------------------------
    maxLiftPower           = 0
    total_number_of_rotors = 0
    maxVTip                = 0
    eta                    = 0
    for network in vehicle.networks:
        for system in network.systems:
            if type(system) == RCAIDE.Library.Components.Powertrain.Systems.Avionics:
                weight.avionics += system.mass_properties.mass * Units.kg
            if type(system) == RCAIDE.Library.Components.Powertrain.Systems.Environmental_Controls:
                system.mass_properties.mass = weight.ECS
            if type(system) == RCAIDE.Library.Components.Powertrain.Systems.Electrical:
                system.mass_properties.mass = weight.wiring
            if type(system) == RCAIDE.Library.Components.Powertrain.Systems.Furnishings:
                system.mass_properties.mass = weight.seats
     
        #-------------------------------------------------------------------------------
        # Powertain 
        #-------------------------------------------------------------------------------            
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack):
                weight.battery += source.mass_properties.mass * Units.kg

        for converter in network.converters:
            if isinstance(converter, RCAIDE.Library.Components.Powertrain.Converters.Generic_Fuel_Cell_Stack):
                weight.fuel_cell += converter.mass_properties.mass * Units.kg

        # Servo, Hub and BRS Weights
        lift_rotor_hub_weight   = 4.   * Units.kg
        prop_hub_weight         = 4.   * Units.kg
        lift_rotor_BRS_weight   = 16.  * Units.kg

        # Rotor Weight
        number_of_propellers    = 0.0
        number_of_lift_rotors   = 0.0
        total_number_of_rotors  = 0.0
        lift_rotor_servo_weight = 0.0

        #-------------------------------------------------------------------------------
        # Propulsors
        #-------------------------------------------------------------------------------
        for propulsor in network.propulsors:
            rotor = propulsor.rotor
            if type(rotor) == RCAIDE.Library.Components.Powertrain.Converters.Propeller:
                ''' Propeller Weight '''
                number_of_propellers       += 1
                rTip_ref                   = rotor.tip_radius
                bladeSol_ref               = rotor.blade_solidity
                prop_servo_weight          = 5.2 * Units.kg
                propeller_mass             = EVTOL_Common.compute_rotor_weight(rotor, maxLift/5.) * Units.kg
                weight.rotors              += propeller_mass
                rotor.mass_properties.mass  =  propeller_mass + prop_hub_weight + prop_servo_weight
                maxVTip                     = rotor.cruise.design_angular_velocity * rotor.tip_radius
                weight.servos              += prop_servo_weight
                weight.hubs                += prop_hub_weight

            if (type(rotor) == RCAIDE.Library.Components.Powertrain.Converters.Lift_Rotor or type(rotor) == RCAIDE.Library.Components.Powertrain.Converters.Prop_Rotor) or type(rotor) == RCAIDE.Library.Components.Powertrain.Converters.Rotor:
                ''' Lift Rotor, Prop-Rotor or Rotor Weight '''
                number_of_lift_rotors       += 1
                rTip_ref                    = rotor.tip_radius
                bladeSol_ref                = rotor.blade_solidity
                maxVTip                     = rotor.hover.design_angular_velocity * rotor.tip_radius
                lift_rotor_servo_weight     = 0.65 * Units.kg
                if rotor.oei.design_thrust == None:
                    design_thrust = rotor.hover.design_thrust
                else:
                    design_thrust =rotor.oei.design_thrust
                lift_rotor_mass             = EVTOL_Common.compute_rotor_weight(rotor,design_thrust)
                weight.rotors               += lift_rotor_mass
                rotor.mass_properties.mass  =  lift_rotor_mass + lift_rotor_hub_weight + lift_rotor_servo_weight
                weight.servos               += lift_rotor_servo_weight
                weight.hubs                 += lift_rotor_hub_weight

            # Motor, speed controller and nacelle: the masses the components carry
            eta                 = propulsor.motor.efficiency
            weight.motors      += propulsor.motor.mass_properties.mass
            for component, group in ((propulsor.electronic_speed_controller, 'controllers'), (propulsor.nacelle, 'nacelles')):
                if component is not None:
                    weight[group] += component.mass_properties.mass

        total_number_of_rotors  = int(number_of_lift_rotors + number_of_propellers)
        if total_number_of_rotors > 1:
            prop_BRS_weight     = 16.   * Units.kg
        else:
            prop_BRS_weight     = 0.   * Units.kg

        # Add associated weights
        weight.BRS   += (prop_BRS_weight + lift_rotor_BRS_weight)
        maxLiftPower = 1.15*maxLift*(disk_area_factor*np.sqrt(maxLift/(2*rho_ref*np.pi*rTip_ref**2)) + bladeSol_ref*AvgBladeCD/8*maxVTip**3/(maxLift/(rho_ref*np.pi*rTip_ref**2)))
        # Tail Rotor
        if number_of_lift_rotors == 1: # this assumes that the vehicle is an electric helicopter with a tail rotor
            maxLiftOmega   = maxVTip/rTip_ref
            maxLiftTorque  = maxLiftPower / maxLiftOmega
            for propulsor in network.propulsors:
                if isinstance(propulsor.rotor, RCAIDE.Library.Components.Powertrain.Converters.Lift_Rotor):
                    tailrotor = propulsor.rotor
                    weight.tail_rotor  = EVTOL_Common.compute_rotor_weight(tailrotor, 1.5*maxLiftTorque/(1.25*rTip_ref))*0.2 * Units.kg
                    weight.rotors     += weight.tail_rotor
                    break

        #-------------------------------------------------------------------------------
        # Thermal Management System Weight
        #-------------------------------------------------------------------------------
        tms_weight = 0.0
        coolant_lines = [d for d in network.distributors if isinstance(d, RCAIDE.Library.Components.Powertrain.Distributors.Coolant_Line)]
        for coolant_line in coolant_lines:
            weight.thermal_management_system.battery_module = Data()  # Add container for battery module
            for source in network.sources:
                if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack):
                    for i, battery_module in enumerate(source.modules):
                        HAS = battery_module.heat_acquisition_system
                        if HAS is not None and battery_module.assigned_distributors is not None and coolant_line.tag in battery_module.assigned_distributors[0]:
                            module_key = f'module_{i+1}'  # Create unique key for each module
                            weight.thermal_management_system.battery_module[module_key] = HAS.mass_properties.mass
                            tms_weight +=  HAS.mass_properties.mass

            for tag, item in coolant_line.items():
                if tag == 'heat_exchangers':
                    for heat_exchanger in item:
                        weight.thermal_management_system[heat_exchanger.tag] = heat_exchanger.mass_properties.mass
                        tms_weight +=  heat_exchanger.mass_properties.mass
                if tag == 'reservoirs':
                    for reservoir in item:
                        weight.thermal_management_system[reservoir.tag] = reservoir.mass_properties.mass
                        tms_weight +=  reservoir.mass_properties.mass
    weight.thermal_management_system.total = tms_weight
    
    #-------------------------------------------------------------------------------
    # Wing and Motor Wiring Weight
    #-------------------------------------------------------------------------------
    maxSpan =  0
    for wing in vehicle.wings:
        maxSpan = max(wing.spans.projected, maxSpan)
        if wing.symbolic:
            wing_weight = 0
        else:
            wing_weight               = EVTOL.compute_wing_weight(wing, vehicle, maxLift/5, safety_factor= safety_factor, max_g_load =  max_g_load )
            wing_tag                  = wing.tag
            if wing.mass_properties.mass > 0 and not wing.mass_properties.calculated_flag:   # a mass given to the wing is kept
                wing_weight = wing.mass_properties.mass
            else:
                wing.mass_properties.calculated_flag = True
            weight.wings[wing_tag]    = wing_weight
            wing.mass_properties.mass = wing_weight
        weight.wings_total           += wing_weight

        # compute_wiring_weight weight
        if isinstance(wing, RCAIDE.Library.Components.Wings.Main_Wing):
            wiring_weight  = EVTOL_Common.compute_wiring_weight(wing, vehicle, maxLiftPower/(eta*total_number_of_rotors)) * Units.kg
        else:
            wiring_weight =  0
        weight.wiring  += wiring_weight

    #-------------------------------------------------------------------------------
    # Landing Gear Weight
    #------------------------------------------------------------------------------- 
    for LG in vehicle.landing_gears:
        if isinstance(LG, RCAIDE.Library.Components.Landing_Gear.Main_Landing_Gear):
            LG.mass_properties.mass =  2 / 3 *  weight.landing_gear 
        if isinstance(LG, RCAIDE.Library.Components.Landing_Gear.Nose_Landing_Gear):
            LG.mass_properties.mass = 1 / 3 *  weight.landing_gear 

    #-------------------------------------------------------------------------------
    # Fuselage  Weight
    #-------------------------------------------------------------------------------
    for fuse in  vehicle.fuselages:
        fuselage_weight = EVTOL.compute_fuselage_weight(fuse, maxSpan, MTOW )
        fuse.mass_properties.center_of_gravity[0][0] = .45*fuse.lengths.total
        fuse.mass_properties.mass                    =  fuselage_weight
        weight.fuselage += fuselage_weight

    #-------------------------------------------------------------------------------
    # Boom Weight
    #-------------------------------------------------------------------------------
    for boom in vehicle.booms:
        boom_weight                = EVTOL.compute_boom_weight(boom) * Units.kg
        weight.booms               += boom_weight
        boom.mass_properties.mass  =  boom_weight

    #-------------------------------------------------------------------------------
    # Pack Up Outputs
    #-------------------------------------------------------------------------------
    output                                            = Data()
    output.empty                                      = Data()

    # the miscellaneous factor multiplies the masses estimated here; the battery, fuel cell, motors, speed controllers,
    # nacelles and thermal management carry their own masses and are not factored
    # structural
    output.empty.structural                           = Data()
    output.empty.structural.wings                     = miscelleneous_weight_factor * weight.wings_total
    output.empty.structural.fuselage                  = miscelleneous_weight_factor * weight.fuselage
    output.empty.structural.empennage                 = 0.0
    output.empty.structural.landing_gear              = miscelleneous_weight_factor * weight.landing_gear
    output.empty.structural.nacelle                   = weight.nacelles
    output.empty.structural.booms                     = miscelleneous_weight_factor * weight.booms
    output.empty.structural.paint                     = 0.0
    output.empty.structural.total                     = (output.empty.structural.wings + output.empty.structural.fuselage
                                                        + output.empty.structural.empennage + output.empty.structural.landing_gear
                                                        + output.empty.structural.nacelle + output.empty.structural.booms
                                                        + output.empty.structural.paint)

    # propulsion
    output.empty.propulsion                           = Data()
    output.empty.propulsion.engines                   = miscelleneous_weight_factor * weight.rotors 
    output.empty.propulsion.thrust_reversers          = 0.0
    output.empty.propulsion.miscellaneous             = miscelleneous_weight_factor * weight.BRS + weight.fuel_cell
    output.empty.propulsion.fuel_system               = 0.0
    output.empty.propulsion.fuel_tanks                = 0.0
    output.empty.propulsion.electrical_cabling        = miscelleneous_weight_factor * weight.wiring
    output.empty.propulsion.thermal_management        = weight.thermal_management_system.total
    output.empty.propulsion.battery                   = weight.battery
    output.empty.propulsion.motors                    = weight.motors + weight.controllers + miscelleneous_weight_factor * (weight.servos + weight.hubs)
    output.empty.propulsion.total                     = (output.empty.propulsion.engines + output.empty.propulsion.thrust_reversers
                                                        + output.empty.propulsion.miscellaneous + output.empty.propulsion.fuel_system
                                                        + output.empty.propulsion.electrical_cabling + output.empty.propulsion.thermal_management
                                                        + output.empty.propulsion.battery + output.empty.propulsion.motors)

    # systems
    output.empty.systems                              = Data()
    output.empty.systems.control_systems              = 0.0
    output.empty.systems.apu                          = 0.0
    output.empty.systems.electrical                   = 0.0
    output.empty.systems.avionics                     = miscelleneous_weight_factor * weight.avionics
    output.empty.systems.hydraulics                   = 0.0
    output.empty.systems.furnishings                  = miscelleneous_weight_factor * weight.seats
    output.empty.systems.air_conditioner              = miscelleneous_weight_factor * weight.ECS
    output.empty.systems.instruments                  = 0.0
    output.empty.systems.total                        = (output.empty.systems.control_systems + output.empty.systems.apu
                                                        + output.empty.systems.electrical + output.empty.systems.avionics
                                                        + output.empty.systems.hydraulics + output.empty.systems.furnishings
                                                        + output.empty.systems.air_conditioner + output.empty.systems.instruments)

    # payload
    output.payload                  = Data()
    output.payload.passengers       = weight.passengers
    output.payload.baggage          = 0.0
    output.payload.cargo            = weight.payload
    output.payload.total            = output.payload.passengers + output.payload.baggage + output.payload.cargo

    # operational items
    output.operational_items                      = Data()
    output.operational_items.misc                 = 0.0
    output.operational_items.flight_crew          = 0.0
    output.operational_items.flight_attendants    = 0.0
    output.operational_items.passenger_service    = 0.0
    output.operational_items.total                = (output.operational_items.misc + output.operational_items.flight_crew
                                                    + output.operational_items.flight_attendants + output.operational_items.passenger_service)

    # total weight
    output.empty.total        = output.empty.systems.total + output.empty.propulsion.total + output.empty.structural.total + output.operational_items.total
    output.zero_fuel_weight   = output.empty.total + output.payload.total
    output.max_takeoff        = output.empty.total + output.payload.total

    return output






