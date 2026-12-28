# RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Hydrogen/BWB/Semi_Empirical/ccompute_propulsion_system_weight.py
#
#
# Created:  Sep 2024, M. Clarke
# Modified: Jul 2026, S. Sharma

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE
import  RCAIDE
from RCAIDE.Framework.Core    import Units ,  Data
from RCAIDE.Library.Methods.Mass_Properties.Center_of_Gravity.compute_distributor_center_of_gravity import compute_distributor_center_of_gravity

# python imports
import  numpy as  np
from RCAIDE.Library.Methods.Mass_Properties.mass_is_given import mass_is_given
# ----------------------------------------------------------------------------------------------------------------------
#  Propulsion Systems Weight
# ----------------------------------------------------------------------------------------------------------------------
def compute_propulsion_system_weight(vehicle, settings):
    """ Calculate the weight of the propulsion system of the whole vehicle, including:
        - dry engine weight
        - fuel system weight (tanks, fuel lines, pumps and fuel cells)
        - thurst reversers weight
        - electrical system weight
        - starter engine weight
        - nacelle weight

        Assumptions:
            1) Rated thrust per scaled engine and rated thurst for baseline are the same
            2) Engine weight scaling parameter is 1.15
            3) Enginge inlet weight scaling exponent is 1
            4) Baseline inlet weight is 0 lbs as in example files FLOPS
            5) Baseline nozzle weight is 0 lbs as in example files FLOPS
            6) Engines (turbofan, turbojet, turboprop) of equal sea level static thrust (to 1e-6) are one FLOPS engine type
            7) The nacelle of an engine type is the first nacelle among its engines; a type without one has no nacelle,
               starter or engine controls weight

        Source:
            The Flight Optimization System Weight Estimation Method

        Inputs:
            vehicle - data dictionary with vehicle properties                   [dimensionless]
                -.flight_envelope.design_mach_number: design mach number for cruise flight
                -.networks: every network; its turbofan, turbojet and turboprop propulsors are the engines
                    propulsor.sealevel_static_thrust: thrust at sea level                   [N]
                    propulsor.nacelle.diameter, .length: nacelle size                       [m]
                    propulsor.mass_properties.mass: engine, thrust reverser, starter and controls of one engine when
                                                    given by the user (calculated_flag False) [kg]

        Outputs:
            output - data dictionary with weights                               [kilograms]
                    - output.W_prop: total propulsive system weight
                    - output.W_thrust_reverser: thurst reverser weight
                    - output.W_starter: starter engine weight
                    - output.W_engine_controls: engine controls weight
                    - output.W_tanks, W_fuel_lines, W_pumps, W_fuel_cells: fuel system weights
                    - output.W_nacelle: nacelle weight
                    - output.W_engine: dry engine weight, and the given mass of user-given engines
            Each estimated propulsor gets its own engine group (engine, thrust reverser, starter, controls) as its
            mass (calculated_flag True) and every nacelle its share of its engine type's nacelle weight.

        Properties Used:
            N/A
    """
    Propulsors = RCAIDE.Library.Components.Powertrain.Propulsors

    # engines grouped by type; propulsors of other kinds (electric, piston) are not FLOPS transport engines
    engine_types    = []  # one list of engines per type
    ref_propulsor   = None  # the last engine, which sizes unsized fuel pumps
    number_of_tanks = 0
    for network in vehicle.networks:
        for propulsor in network.propulsors:
            if isinstance(propulsor, Propulsors.Turbofan) or isinstance(propulsor, Propulsors.Turbojet) or isinstance(propulsor, Propulsors.Turboprop):
                same_type = False
                for engines in engine_types:
                    if not same_type and np.all(np.isclose(propulsor.sealevel_static_thrust, engines[0].sealevel_static_thrust, rtol=1e-6)):
                        engines.append(propulsor)
                        same_type = True
                if not same_type:
                    engine_types.append([propulsor])
                ref_propulsor = propulsor
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank):
                number_of_tanks += 1
    NENG = sum(len(engines) for engines in engine_types)

    WENG_total = 0.0
    WTHR_total = 0.0
    WSTART_total = 0.0
    WEC_total  = 0.0
    WNAC_total = 0.0
    WUSER      = 0.0
    for engines in engine_types:
        type_propulsor = engines[0]
        type_nacelle   = None  # the first nacelle among the engines of this type
        for propulsor in engines:
            if type_nacelle is None and propulsor.nacelle is not None:
                type_nacelle = propulsor.nacelle
        N              = len(engines)
        WENG           = compute_engine_weight(vehicle, type_propulsor)
        WTHR           = compute_thrust_reverser_weight(type_propulsor, N)
        WNAC, WEC, WSTART = 0.0, 0.0, 0.0
        if type_nacelle != None:
            WNAC        = compute_nacelle_weight(type_propulsor, type_nacelle, N)
            WEC, WSTART = compute_misc_propulsion_system_weight(vehicle, type_propulsor, type_nacelle, N)

        # an engine mass given on the propulsor (engine, thrust reverser, starter and engine controls of one engine, as
        # RCAIDE reports it) replaces those FLOPS estimates for that engine; the nacelle and fuel system stay as computed
        user_engines = [propulsor for propulsor in engines if mass_is_given(propulsor)]
        N_estimated  = N - len(user_engines)
        for propulsor in engines:
            if propulsor in user_engines:
                WUSER += propulsor.mass_properties.mass
            else:
                propulsor.mass_properties.mass            = (WENG * N + WTHR + WSTART + WEC) / N  # one engine of this type
                propulsor.mass_properties.calculated_flag = True
            if propulsor.nacelle != None:
                propulsor.nacelle.mass_properties.mass = WNAC / N

        estimated_fraction = N_estimated / N
        WENG_total   += WENG * N_estimated
        WTHR_total   += WTHR * estimated_fraction
        WSTART_total += WSTART * estimated_fraction
        WEC_total    += WEC * estimated_fraction
        WNAC_total   += WNAC

    WTANK, WLINE, WPUMP, WFC = compute_fuel_system_weight(vehicle, ref_propulsor)
    WENG_total += WUSER
    WPRO   = WENG_total + WTANK + WLINE + WPUMP + WFC + WEC_total + WSTART_total + WTHR_total # Nacelle weight is not included in the propulsion system weight. it is included in the structural weight.

    output                      = Data()
    output.W_prop               = WPRO
    output.W_thrust_reverser    = WTHR_total
    output.W_starter            = WSTART_total
    output.W_engine_controls    = WEC_total
    output.W_tanks              = WTANK
    output.W_fuel_lines         = WLINE
    output.W_pumps              = WPUMP
    output.W_fuel_cells         = WFC
    output.W_nacelle            = WNAC_total
    output.W_engine             = WENG_total
    output.number_of_engines    = NENG
    output.number_of_fuel_tanks = number_of_tanks
    return output


def compute_fuel_system_weight(vehicle,ref_propulsor):
    """ Calculates the weight of the fuel system based on Wess ****update l
        Source:
            The Flight Optimization System Weight Estimation Method

        Inputs:
            vehicle - data dictionary with vehicle properties                   [dimensionless]
                -.design_mach_number: design mach number
                -   [kg]

        Outputs:
            WFSYS: Fuel system weight                                       [kg]

        Properties Used:
            N/A
    """
    WTANK = 0
    WLINE = 0
    WPUMP = 0
    WFC   = 0

    for network in vehicle.networks:
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank):
                WTANK += source.tank_accesories_weight_factor * (source.insulation.mass_properties.mass + source.inner_structure.mass_properties.mass)

        for distributor in network.distributors:
            if isinstance(distributor, RCAIDE.Library.Components.Powertrain.Distributors.Fuel_Line):
                compute_distributor_center_of_gravity(distributor, vehicle, length=0)
                WLINE += distributor.mass_properties.mass
                compute_transfer_pump_weight(network, distributor,ref_propulsor)

        for converter in network.converters:
            if issubclass(type(converter),RCAIDE.Library.Components.Powertrain.Converters.Pump):
                WPUMP += converter.mass_properties.mass
            elif issubclass(type(converter),RCAIDE.Library.Components.Powertrain.Converters.Generic_Fuel_Cell_Stack):
                if converter.mass_properties.mass == 0:
                    converter.mass_properties.mass = converter.design_power / converter.specific_power
                WFC += converter.mass_properties.mass
            elif issubclass(type(converter),RCAIDE.Library.Components.Powertrain.Converters.Reformer_Fuel_Cell):
                # reformer + fuel cell + balance of plant as one system (Mak and Meier, NASA/CR-2007-214461/VOL1, Tables 27-28)
                converter.mass_properties.mass = converter.design_power / converter.system_specific_power
                WFC += converter.mass_properties.mass

    return WTANK, WLINE, WPUMP, WFC


def compute_transfer_pump_weight(network, fuel_line,ref_propulsor):
    """ Sizes and weighs a fuel line's transfer/boost pump and wires it into the network.
    Called from compute_fuel_system_weight for every Fuel_Line in a network, so this must be
    idempotent: safe to call again on the next MTOW-iteration pass without appending the pump
    twice into network.converters.

    Design point mostly comes from the pump's own attributes (set at vehicle_setup() time) --
    this is the same formula formerly in the standalone design_pump(), merged in here since
    design_pump() only ever ran once, up front, and this function's own mass==0 guard meant its
    result was silently overridden by design_pump()'s whenever both ran. Mass flow is the
    exception: rather than an explicit pump.design_mass_flow_rate, it's still estimated from the
    reference engine's thrust via a reference SFC, as this function did before the merge.

    Sizing chain (NASA SP-8107-style): fluid power Pf = mdot*dP/rho, shaft power Ps = Pf/eta.

    power_density (design_power / mass, before the casting_and_mount_factor margin) is a
    per-vehicle input, not derived -- set pump.power_density explicitly; falls back to
    15000 W/kg (a generic electric pump figure) if unset. See git history for the previous
    fuel-type-keyed (200/400 W/kg) SFC-derived default this replaced.

    Inputs:
            network                           - the vehicle's Fuel network
            fuel_line                         - Fuel_Line whose auto-created .pump is sized
            ref_propulsor                     - reference engine whose design_thrust (per-engine
                                                 cruise design point, not sealevel_static_thrust)
                                                 drives the reference-SFC mass-flow estimate

    Outputs:
            pump - the sized, positioned, network-wired Pump component

    Properties Used:
            N/A
    """
    reference_sfc = 0.08/3600
    reference_fuel_specific_energy = 48.632e6

    for converter in network.converters:
        if type(converter) is RCAIDE.Library.Components.Powertrain.Converters.Pump:
            pump = converter

            # check if the pump's mass is defined or not
            if pump.mass_properties.mass == 0.0:

                # check to see if the pump is connected to the fuel line
                if fuel_line.tag in pump.assigned_distributors[0]:
                    fuel = pump.working_fluid

                    # pressure rise
                    pressure_rise = pump.design_outlet_pressure - pump.design_inlet_pressure

                    # mass flow, estimated from reference engine thrust via reference SFC
                    thermal_power_per_N = reference_sfc * reference_fuel_specific_energy
                    m_dot               = ref_propulsor.design_thrust * thermal_power_per_N / fuel.specific_energy

                    # volumetric flow rate
                    Q = m_dot / fuel.density

                    # hydraulic power
                    hydraulic_power = Q * pressure_rise

                    # shaft power
                    total_efficiency = pump.efficiency * pump.turbine_efficiency
                    shaft_power      = hydraulic_power / total_efficiency 
                    power_density    = pump.power_density 

                    pump.design_power         = shaft_power
                    pump.mass_properties.mass = (shaft_power / power_density) * pump.casting_and_mount_factor

    return


def compute_nacelle_weight(ref_propulsor,ref_nacelle,NENG):
    """ Calculates the nacelle weight based on the FLOPS method

        Assumptions:
            1) All nacelles are identical
            2) The number of nacelles is the same as the number of engines

        Source:
            The Flight Optimization System Weight Estimation Method

        Inputs:
            ref_propulsor    - data dictionary for the specific network that is being estimated [dimensionless]
                -.number_of_engines: number of engines
                -.engine_lenght: total length of engine                                  [m]
                -.sealevel_static_thrust: sealevel static thrust of engine               [N]
            nacelle.
                -.diameter: diameter of nacelle                                          [m]
            WENG    - dry engine weight                                                  [kg]


        Outputs:
            WNAC: nacelle weight                                                         [kg]

        Properties Used:
            N/A
    """
    TNAC   = NENG + 0.5 * (NENG - 2 * np.floor(NENG / 2.))
    DNAC   = ref_nacelle.diameter / Units.ft
    XNAC   = ref_nacelle.length / Units.ft
    FTHRST = ref_propulsor.sealevel_static_thrust * 1 / Units.lbf
    WNAC   = 0.25 * TNAC * DNAC * XNAC * FTHRST ** 0.36
    return WNAC * Units.lbs


def compute_thrust_reverser_weight(ref_propulsor,NENG):
    """ Calculates the weight of the thrust reversers of the aircraft

        Assumptions:

        Source:
            The Flight Optimization System Weight Estimation Method

        Inputs:
            ref_propulsor    - data dictionary for the specific network that is being estimated [dimensionless]
                -.number_of_engines: number of engines
                -.sealevel_static_thrust: sealevel static thrust of engine  [N]

        Outputs:
            WTHR: Thrust reversers weight                                   [kg]

        Properties Used:
            N/A
    """
    TNAC = NENG + 1. / 2 * (NENG - 2 * np.floor(NENG / 2.))
    THRUST = ref_propulsor.sealevel_static_thrust * 1 / Units.lbf
    WTHR = 0.034 * THRUST * TNAC
    return WTHR * Units.lbs


def compute_misc_propulsion_system_weight(vehicle,ref_propulsor,ref_nacelle,NENG ):
    """ Calculates the miscellaneous engine weight based on the FLOPS method, electrical control system weight
        and starter engine weight

        Assumptions:
            1) All nacelles are identical
            2) The number of nacelles is the same as the number of engines

        Source:
            The Flight Optimization System Weight Estimation Method

        Inputs:
            vehicle - data dictionary with vehicle properties                            [dimensionless]
                 -.design_mach_number: design mach number
            ref_propulsor    - data dictionary for the specific network that is being estimated [dimensionless]
                -.number_of_engines: number of engines
                -.sealevel_static_thrust: sealevel static thrust of engine               [N]
            nacelle
                -.diameter: diameter of nacelle                                          [m]

        Outputs:
            WEC: electrical engine control system weight                                 [kg]
            WSTART: starter engine weight                                                [kg]

        Properties Used:
            N/A
    """
    THRUST  = ref_propulsor.sealevel_static_thrust * 1 / Units.lbf
    WEC     = 0.26 * NENG * THRUST ** 0.5
    FNAC    = ref_nacelle.diameter / Units.ft
    VMAX    = vehicle.flight_envelope.maximum_mach_operational if vehicle.flight_envelope.maximum_mach_operational > 0 else vehicle.flight_envelope.design_mach_number   # FLOPS VMAX: maximum Mach number
    WSTART  = 11.0 * NENG * VMAX ** 0.32 * FNAC ** 1.6
    return WEC * Units.lbs, WSTART * Units.lbs


def compute_engine_weight(vehicle, ref_propulsor):
    """ Calculates the dry engine weight based on the FLOPS method
        Assumptions:
            Rated thrust per scaled engine and rated thurst for baseline are the same
            Engine weight scaling parameter is 1.15
            Enginge inlet weight scaling exponent is 1
            Baseline inlet weight is 0 lbs as in example files FLOPS
            Baseline nozzle weight is 0 lbs as in example files FLOPS

        Source:
            The Flight Optimization System Weight Estimation Method

        Inputs:
            vehicle - data dictionary with vehicle properties                   [dimensionless]
                -.systems.accessories: type of aircraft (short-range, commuter
                                                        medium-range, long-range,
                                                        sst, cargo)
            ref_propulsor    - data dictionary for the specific network that is being estimated [dimensionless]
                -.sealevel_static_thrust: sealevel static thrust of engine  [N]

        Outputs:
            WENG: dry engine weight                                         [kg]

        Properties Used:
            N/A
    """
    EEXP = 1.15
    EINL = 1
    ENOZ = 1
    THRSO = ref_propulsor.sealevel_static_thrust * 1 / Units.lbf
    THRUST = THRSO
    WENGB = THRSO / 5.5
    WINLB = 0 / Units.lbs
    WNOZB = 0 / Units.lbs
    WENGP = WENGB * (THRUST / THRSO) ** EEXP
    WINL = WINLB * (THRUST / THRSO) ** EINL
    WNOZ = WNOZB * (THRUST / THRSO) ** ENOZ
    WENG = WENGP + WINL + WNOZ
    return WENG * Units.lbs
