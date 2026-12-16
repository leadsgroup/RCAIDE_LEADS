# VnV/Verification/analysis_weights/test_weight_bookkeeping.py
#
# Checks that the weights stay consistent: the operating empty weight, the weight breakdown and the masses of the
# components (which the center of gravity and moments of inertia use) must agree, with and without weight correction
# factors, and the weights must not silently use inputs the geometry pre-processing has not set.

# ----------------------------------------------------------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------------------------------------------------------
import sys
import os
import numpy as np
from types import SimpleNamespace

import RCAIDE
from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Methods.Geometry.Planform import wing_planform
from RCAIDE.Library.Mission.Common.Pre_Process.geometry import geometry_preprocess_routine
from RCAIDE.Library.Mission.Common.Pre_Process.mass_properties_correction_factors import apply_correction_factors

sys.path.append(os.path.join(os.path.split(os.path.split(sys.path[0])[0])[0], 'Vehicles'))
from Boeing_737  import vehicle_setup as boeing_737_setup
from Embraer_190 import vehicle_setup as embraer_190_setup
from Concorde    import vehicle_setup as concorde_setup

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    check_correction_factors_conserve_mass()
    check_user_engine_mass_is_not_scaled()
    check_given_wing_mass_is_kept()
    check_operational_items_factor()
    check_wing_without_control_surfaces()
    check_cabin_layout_is_required()
    check_supersonic_transport_wing()
    print('test_weight_bookkeeping passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_correction_factors_conserve_mass():
    # each set of factors must change the operating empty weight and the component masses by the same amount, and
    # leave the breakdown total equal to the operating empty weight
    for method in ['FLOPS', 'Raymer']:
        for name in ['engines', 'thrust reversers and miscellaneous', 'structure', 'systems', 'fuel system', 'operational items']:
            vehicle, weights = evaluate_weights(boeing_737_setup(), method)
            OEW_before       = vehicle.mass_properties.operating_empty
            mass_before      = component_mass(vehicle)
            factors          = weights.settings.weight_correction_factors
            if name == 'engines':
                factors.empty.propulsion.engines = 1.1
            elif name == 'thrust reversers and miscellaneous':
                factors.empty.propulsion.thrust_reversers = 1.5
                factors.empty.propulsion.miscellaneous    = 2.0
            elif name == 'structure':
                factors.empty.structural.wings        = 1.2
                factors.empty.structural.empennage    = 0.9
                factors.empty.structural.fuselage     = 1.05
                factors.empty.structural.landing_gear = 1.1
                factors.empty.structural.nacelle      = 1.3
            elif name == 'systems':
                factors.empty.systems.electrical  = 2.7
                factors.empty.systems.furnishings = 0.9
            elif name == 'fuel system':
                factors.empty.propulsion.fuel_system = 1.4
            elif name == 'operational items':
                factors.operational_items      = Data()
                factors.operational_items.misc = 1.5
                weights.settings.weight_correction_additions.operational_items.ETOPS = 1000.0
            apply_correction_factors(SimpleNamespace(vehicle=vehicle, weights=weights))

            OEW_change  = vehicle.mass_properties.operating_empty - OEW_before
            mass_change = component_mass(vehicle) - mass_before
            breakdown   = vehicle.mass_properties.weight_breakdown
            assert abs(OEW_change) > 1.0, f'{method} {name}: the factors changed nothing'
            assert abs(OEW_change - mass_change) < 1e-6 * abs(OEW_change), \
                   f'{method} {name}: operating empty weight changed by {OEW_change:.3f} kg, the components by {mass_change:.3f} kg'
            assert abs(breakdown.empty.total - vehicle.mass_properties.operating_empty) < 1e-6, f'{method} {name}: breakdown total is not the operating empty weight'
    return


def check_user_engine_mass_is_not_scaled():
    # the Embraer 190 gives its engine mass (EASA TCDS IM.E.021), so an engines factor must change nothing
    vehicle, weights = evaluate_weights(embraer_190_setup(), 'FLOPS')
    OEW_before       = vehicle.mass_properties.operating_empty
    engine_masses    = [propulsor.mass_properties.mass for network in vehicle.networks for propulsor in network.propulsors]
    weights.settings.weight_correction_factors.empty.propulsion.engines = 1.1
    apply_correction_factors(SimpleNamespace(vehicle=vehicle, weights=weights))
    assert abs(vehicle.mass_properties.operating_empty - OEW_before) < 1e-6
    for mass, propulsor in zip(engine_masses, [propulsor for network in vehicle.networks for propulsor in network.propulsors]):
        assert propulsor.mass_properties.mass == mass
    return


def check_given_wing_mass_is_kept():
    # a main wing given a mass (calculated_flag False leaves it) keeps it through the
    # weight build-up and a wings correction factor, while an estimated wing is estimated again at each evaluation
    for method in ['FLOPS', 'Raymer']:
        vehicle, weights = evaluate_weights(boeing_737_setup(), method)
        wing             = vehicle.wings.main_wing
        estimate         = wing.mass_properties.mass
        OEW_estimate     = vehicle.mass_properties.operating_empty
        assert wing.mass_properties.calculated_flag

        # estimated: a heavier aircraft gets a heavier wing
        vehicle.mass_properties.max_takeoff *= 1.1
        weights.evaluate(vehicle)
        assert wing.mass_properties.mass > estimate * (1 + 1e-6), (method, wing.mass_properties.mass, estimate)
        vehicle.mass_properties.max_takeoff /= 1.1
        weights.evaluate(vehicle)
        assert abs(wing.mass_properties.mass - estimate) < 1e-6 * estimate

        # given: kept, and the empty weight changes by the difference
        given                                = 1.15 * estimate
        wing.mass_properties.mass            = given
        wing.mass_properties.calculated_flag = False
        weights.evaluate(vehicle)
        vehicle.mass_properties.operating_empty = vehicle.mass_properties.weight_breakdown.empty.total
        assert wing.mass_properties.mass == given and not wing.mass_properties.calculated_flag
        assert abs(vehicle.mass_properties.weight_breakdown.empty.structural.wings - given) < 1e-6
        assert abs(vehicle.mass_properties.operating_empty - OEW_estimate - (given - estimate)) < 1e-6 * OEW_estimate

        # a wings correction factor does not scale it
        OEW_given = vehicle.mass_properties.operating_empty
        weights.settings.weight_correction_factors.empty.structural.wings = 1.2
        apply_correction_factors(SimpleNamespace(vehicle=vehicle, weights=weights))
        assert wing.mass_properties.mass == given
        assert abs(vehicle.mass_properties.operating_empty - OEW_given) < 1e-6
        assert abs(vehicle.mass_properties.weight_breakdown.empty.structural.wings - given) < 1e-6
    return


def check_operational_items_factor():
    # a factor on one operational item changes the operating empty weight by that item times (factor - 1)
    vehicle, weights = evaluate_weights(boeing_737_setup(), 'FLOPS')
    OEW_before       = vehicle.mass_properties.operating_empty
    item             = vehicle.mass_properties.weight_breakdown.operational_items.misc
    weights.settings.weight_correction_factors.operational_items      = Data()
    weights.settings.weight_correction_factors.operational_items.misc = 1.5
    apply_correction_factors(SimpleNamespace(vehicle=vehicle, weights=weights))
    assert abs(vehicle.mass_properties.operating_empty - OEW_before - 0.5 * item) < 1e-6
    return


def check_wing_without_control_surfaces():
    # a wing with no control surfaces modeled takes the FLOPS default flap area ratio of 0.333, so it weighs what
    # the same wing weighs with one surface of that area
    FLOPS    = RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Conventional.Transport.FLOPS
    settings = RCAIDE.Framework.Analyses.Weights.Conventional_Transport().settings
    weights  = []
    for modeled in [False, True]:
        vehicle = boeing_737_setup()
        wing    = vehicle.wings.main_wing
        for tag in list(wing.control_surfaces.keys()):
            del wing.control_surfaces[tag]
        wing_planform(wing)
        if modeled:
            flap      = RCAIDE.Library.Components.Wings.Control_Surfaces.Flap()
            flap.area = 0.333 * wing.areas.reference
            wing.append_control_surface(flap)
        weights.append(FLOPS.compute_wing_weight(vehicle, wing, 0.0, 'Simple', settings, 1))
    assert weights[0] > 0
    assert abs(weights[0] - weights[1]) < 1e-9 * weights[1]
    return


def check_cabin_layout_is_required():
    # the weights of an aircraft whose cabin has not been laid out would be those of an aircraft with no seats
    vehicle = boeing_737_setup()
    for wing in vehicle.wings:
        wing_planform(wing)
    weights         = RCAIDE.Framework.Analyses.Weights.Conventional_Transport()
    weights.vehicle = vehicle
    raised          = False
    try:
        weights.evaluate(vehicle)
    except ValueError:
        raised = True
    assert raised, 'the weights ran without the cabin layout'
    return

def check_supersonic_transport_wing():
    # the wing of a supersonic transport comes from the General Dynamics fighter wing equation (Roskam, Part V,
    # Eq. 5.9). For the Concorde (3,856 ft^2, aspect ratio 1.83, 3% thick, 67.8 deg leading edge sweep, ultimate
    # load factor 3.75, 408,000 lb) it gives 22,170 kg, 12.0% of the takeoff weight, where the Mach 2.2 transport of
    # NASA TM X-73936 has 12.2% (Roskam, Part V, Table A12.1a) and the subsonic transport equations give about 7%
    vehicle, weights = evaluate_weights(concorde_setup(), 'FLOPS')
    wing_weight      = vehicle.mass_properties.weight_breakdown.empty.structural.wings
    assert abs(wing_weight - 22167.) < 0.005 * 22167., f'supersonic transport wing weight is {wing_weight:.0f} kg'
    assert 0.11 < wing_weight / vehicle.mass_properties.max_takeoff < 0.13
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helper functions
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_weights(vehicle, method):
    # geometry pre-processing, then the weights, as a mission does
    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = vehicle
    analyses.append(RCAIDE.Framework.Analyses.Geometry.Geometry())
    geometry_preprocess_routine(analyses)
    weights          = RCAIDE.Framework.Analyses.Weights.Conventional_Transport()
    weights.method   = method
    weights.vehicle  = vehicle
    weights.evaluate(vehicle)
    vehicle.mass_properties.operating_empty = vehicle.mass_properties.weight_breakdown.empty.total
    return vehicle, weights


def component_mass(vehicle):
    # the masses the center of gravity sums for the operating empty weight
    mass = 0.0
    for wing in vehicle.wings:
        mass += wing.mass_properties.mass
    for fuselage in vehicle.fuselages:
        mass += fuselage.mass_properties.mass + fuselage.operational_items.mass_properties.mass
    for landing_gear in vehicle.landing_gears:
        mass += landing_gear.mass_properties.mass
    for network in vehicle.networks:
        for propulsor in network.propulsors:
            mass += propulsor.mass_properties.mass
            if propulsor.nacelle is not None:
                mass += propulsor.nacelle.mass_properties.mass
        for system in network.systems:
            mass += system.mass_properties.mass
        for source in network.sources:
            mass += source.mass_properties.mass
    return float(np.sum(mass))


if __name__ == '__main__':
    main()
