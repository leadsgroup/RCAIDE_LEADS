# RCAIDE/Library/Methods/Mission/Common/Pre_Process/mass_properties_correction_factors.py
#
#
# Created: Apr 2026, M. Clarke
# Modified: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core import array_namespace
from RCAIDE.Library.Methods.Mass_Properties.mass_is_given import mass_is_given
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Weight Correction Factors and Additions
# ----------------------------------------------------------------------------------------------------------------------
def apply_correction_factors(analyses):
    """Applies the weight correction factors and additions of the weights settings to the weight breakdown and to the
    components that carry each weight, so the breakdown, the operating empty weight and the component masses agree.

    Assumptions:
        1) A mass given by the user (calculated_flag False) is used as given: an engine, a system or a main wing with a
           given mass is not scaled
        2) The engines, thrust reversers and miscellaneous factors scale the estimated engines, each in proportion to
           its mass
        3) Additions to the empty weight (paint, for example) have no location and are on no component
        4) Operational items factors and additions are spread over the operational items of the cabins

    Inputs:
        analyses.weights.settings.weight_correction_factors.empty.<group>.<item>     [dimensionless]
        analyses.weights.settings.weight_correction_factors.operational_items.<item> [dimensionless]
        analyses.weights.settings.weight_correction_additions.empty.<group>.<item>   [kg]
        analyses.weights.settings.weight_correction_additions.operational_items.<item> [kg]
        analyses.vehicle.mass_properties.weight_breakdown

    Outputs:
        analyses.vehicle.mass_properties.weight_breakdown and the component masses, updated; .operating_empty is set
        to the breakdown total unless settings.overwrite_operating_empty_weight is False
    """
    settings        = analyses.weights.settings
    vehicle         = analyses.vehicle
    mass_properties = vehicle.mass_properties
    breakdown       = mass_properties.weight_breakdown
    Wings           = RCAIDE.Library.Components.Wings
    Propulsors      = RCAIDE.Library.Components.Powertrain.Propulsors

    # engines the buildups size, split into estimated and user-given
    engines = []
    for network in vehicle.networks:
        for propulsor in network.propulsors:
            if isinstance(propulsor, (Propulsors.Turbofan, Propulsors.Turbojet, Propulsors.Turboprop,
                                      Propulsors.Internal_Combustion_Engine, Propulsors.Constant_Speed_Internal_Combustion_Engine)):
                engines.append(propulsor)
    estimated_engines = [propulsor for propulsor in engines if propulsor.mass_properties.calculated_flag]

    # a main wing with a given mass (calculated_flag False) is not scaled
    given_wing_mass   = sum(wing.mass_properties.mass for wing in vehicle.wings
                            if isinstance(wing, Wings.Main_Wing) and mass_is_given(wing))
    user_engine_mass  = sum(propulsor.mass_properties.mass for propulsor in engines if not propulsor.mass_properties.calculated_flag)

    # ------------------------------------------------------------------------------------------------------------------
    #  factors on the empty weight
    # ------------------------------------------------------------------------------------------------------------------
    engine_group_change = 0.0
    for group, factors in settings.weight_correction_factors.empty.items():
        for item, factor in factors.items():
            if group not in breakdown.empty or item not in breakdown.empty[group]:
                raise ValueError(f"weight correction factor {group}.{item} has no entry in the weight breakdown")
            scaled_weight = breakdown.empty[group][item]
            if group == 'propulsion' and item == 'engines':
                scaled_weight = scaled_weight - user_engine_mass
            if group == 'structural' and item == 'wings':
                scaled_weight = scaled_weight - given_wing_mass
            change = scaled_weight * (factor - 1)
            breakdown.empty[group][item]     += change
            breakdown.empty[group].total     += change
            breakdown.empty.total            += change

            # the components that carry this weight
            if group == 'structural':
                if item == 'wings':
                    for wing in vehicle.wings:
                        if isinstance(wing, Wings.Main_Wing) and not mass_is_given(wing):
                            wing.mass_properties.mass *= factor
                elif item == 'empennage':
                    for wing in vehicle.wings:
                        if isinstance(wing, Wings.Horizontal_Tail) or isinstance(wing, Wings.Vertical_Tail):
                            wing.mass_properties.mass *= factor
                elif item == 'center_body' or item == 'aft_center_body':
                    for wing in vehicle.wings:
                        if isinstance(wing, Wings.Blended_Wing_Body):
                            wing[item].mass_properties.mass *= factor
                elif item == 'fuselage':
                    for fuselage in vehicle.fuselages:
                        fuselage.mass_properties.mass *= factor
                elif item == 'landing_gear':
                    for landing_gear in vehicle.landing_gears:
                        landing_gear.mass_properties.mass *= factor
                elif item == 'booms':
                    for boom in vehicle.booms:
                        boom.mass_properties.mass *= factor
                elif item == 'nacelle':
                    for network in vehicle.networks:
                        for propulsor in network.propulsors:
                            if propulsor.nacelle is not None:
                                propulsor.nacelle.mass_properties.mass *= factor
            elif group == 'propulsion' and item in ['engines', 'thrust_reversers', 'miscellaneous']:
                engine_group_change += change
            elif group == 'propulsion' and item == 'fuel_system':   # carried by the integral and non-integral tanks
                Fuel_Tanks = RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks
                for network in vehicle.networks:
                    for source in network.sources:
                        if isinstance(source, Fuel_Tanks.Fuel_Tank) and not isinstance(source, Fuel_Tanks.Cryogenic_Tank) and not isinstance(source, Fuel_Tanks.Pressurized_Tank):
                            source.mass_properties.mass *= factor

    estimated_engine_mass = sum(propulsor.mass_properties.mass for propulsor in estimated_engines)
    if estimated_engine_mass > 0:
        for propulsor in estimated_engines:
            propulsor.mass_properties.mass *= 1 + engine_group_change / estimated_engine_mass

    # ------------------------------------------------------------------------------------------------------------------
    #  systems: an estimated system is scaled, and each breakdown entry is the sum of its components
    # ------------------------------------------------------------------------------------------------------------------
    Systems      = RCAIDE.Library.Components.Powertrain.Systems
    system_types = {Systems.Avionics: 'avionics', Systems.Flight_Controls: 'control_systems', Systems.Auxiliary_Power_Unit: 'apu',
                    Systems.Electrical: 'electrical', Systems.Hydraulics: 'hydraulics', Systems.Environmental_Controls: 'air_conditioner',
                    Systems.Instruments: 'instruments', Systems.Furnishings: 'furnishings'}
    all_systems  = [system for network in vehicle.networks for system in network.systems]
    for system_type, name in system_types.items():
        # a JAX mass is one a buildup computed: it cannot be compared with zero while it is traced
        components = [system for system in all_systems if type(system) == system_type
                      and (array_namespace(system.mass_properties.mass) is not np or system.mass_properties.mass != 0)]
        if len(components) == 0:
            continue
        for system in components:
            if system.mass_properties.calculated_flag:
                system.mass_properties.mass *= settings.weight_correction_factors.empty.systems.get(name, 1.0)
        change = sum(system.mass_properties.mass for system in components) - breakdown.empty.systems.get(name, 0.0)
        breakdown.empty.systems[name]     = breakdown.empty.systems.get(name, 0.0) + change
        breakdown.empty.systems.total    += change
        breakdown.empty.total            += change

    # ------------------------------------------------------------------------------------------------------------------
    #  additions to the empty weight
    # ------------------------------------------------------------------------------------------------------------------
    for group, additions in settings.weight_correction_additions.empty.items():
        for item, addition in additions.items():
            breakdown.empty[group][item]      = breakdown.empty[group].get(item, 0.0) + addition
            breakdown.empty[group].total     += addition
            breakdown.empty.total            += addition

    # ------------------------------------------------------------------------------------------------------------------
    #  operational items: factors, then additions, spread over the operational items of the cabins
    # ------------------------------------------------------------------------------------------------------------------
    operational_items_before = breakdown.operational_items.total
    for item, factor in settings.weight_correction_factors.get('operational_items', {}).items():
        if item not in breakdown.operational_items:
            raise ValueError(f"weight correction factor operational_items.{item} has no entry in the weight breakdown")
        change = breakdown.operational_items[item] * (factor - 1)
        breakdown.operational_items[item]  += change
        breakdown.operational_items.total  += change
        breakdown.empty.total              += change
    for item, addition in settings.weight_correction_additions.operational_items.items():
        breakdown.operational_items[item]   = breakdown.operational_items.get(item, 0.0) + addition
        breakdown.operational_items.total  += addition
        breakdown.empty.total              += addition
    if operational_items_before > 0:
        hosts = list(vehicle.fuselages) + [wing for wing in vehicle.wings if isinstance(wing, Wings.Blended_Wing_Body)]
        for host in hosts:
            host.operational_items.mass_properties.mass *= breakdown.operational_items.total / operational_items_before

    # the operating empty weight follows the breakdown unless the user prescribes it
    if settings.overwrite_operating_empty_weight:
        mass_properties.operating_empty = breakdown.empty.total
    return
