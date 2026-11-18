# VnV/Verification/analysis_weights/test_flap_ratio_default.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import RCAIDE
from RCAIDE.Library.Methods.Geometry.Planform import wing_planform

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Vehicles'))
from Boeing_737 import vehicle_setup

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # FLOPS takes the flapped fraction of a main wing from the wing when it is set, and otherwise from the type of
    # aircraft: 0.22 for a supersonic transport, 0.33 for the others. The default is not written onto the wing, so a
    # later change of the aircraft type is used. The reference is the same wing with its flap_ratio set to the value
    # of the default, which must give the same weights.
    check_default_not_written()
    check_default_equals_set_value('medium range', 0.33)
    check_default_equals_set_value('sst', 0.22)
    check_changed_aircraft_type_is_used()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_default_not_written():
    vehicle = transport()
    flap_weights(vehicle)
    assert vehicle.wings.main_wing.flap_ratio is None, f"the weights wrote flap_ratio {vehicle.wings.main_wing.flap_ratio} onto the wing"
    print('  the default flapped fraction is not written onto the wing')
    return


def check_default_equals_set_value(accessories, flap_ratio):
    by_default = transport(accessories)
    set_value  = transport(accessories)
    set_value.wings.main_wing.flap_ratio = flap_ratio
    default_weights = flap_weights(by_default)
    set_weights     = flap_weights(set_value)
    for name in default_weights:
        assert default_weights[name] == set_weights[name], f"{accessories} {name}: {default_weights[name]} by default against {set_weights[name]} with flap_ratio {flap_ratio}"
    print(f"  {accessories}: the default gives the weights of flap_ratio {flap_ratio}")
    return


def check_changed_aircraft_type_is_used():
    # the same vehicle estimated as a medium-range transport and then as a supersonic transport
    vehicle = transport('medium range')
    flap_weights(vehicle)
    vehicle.systems.accessories = 'sst'
    changed  = flap_weights(vehicle)
    expected = flap_weights(transport('sst'))
    for name in changed:
        assert changed[name] == expected[name], f"{name}: {changed[name]} after the change against {expected[name]} for a supersonic transport"
    print('  a changed aircraft type changes the flapped fraction at the next estimate')
    return


def transport(accessories='medium range'):
    vehicle = vehicle_setup()
    vehicle.systems.accessories = accessories
    for wing in vehicle.wings:
        wing_planform(wing)
        if isinstance(wing, RCAIDE.Library.Components.Wings.Main_Wing):
            vehicle.reference_area = wing.areas.reference
    return vehicle


def flap_weights(vehicle):
    """The FLOPS weights that the flapped fraction enters: the main wing and the flight control systems."""
    weights        = RCAIDE.Framework.Analyses.Weights.Conventional_Transport()
    weights.method = 'FLOPS'
    breakdown      = weights.evaluate(vehicle)
    return {'main wing': float(vehicle.wings.main_wing.mass_properties.mass),
            'flight controls': float(breakdown.empty.systems.control_systems)}


if __name__ == '__main__':
    main()
