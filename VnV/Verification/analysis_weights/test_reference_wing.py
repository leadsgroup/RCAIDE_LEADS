# VnV/Verification/analysis_weights/test_reference_wing.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Conventional.Common import reference_wing

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The wing a weight method takes its span, sweep and area from: the main wing of the vehicle, or without one the
    # wing with the largest reference area. The second case was written out in four weight methods, three of which
    # returned the last wing of the vehicle in place of the largest.
    check_main_wing_is_taken()
    check_last_of_several_main_wings_is_taken()
    check_largest_wing_is_taken_without_a_main_wing()
    check_blended_wing_body_counts_when_asked()
    check_vehicle_without_wings()
    print('test_reference_wing passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_main_wing_is_taken():
    # a main wing is taken even when another wing is larger
    Wings   = RCAIDE.Library.Components.Wings
    vehicle = vehicle_with_wings([(Wings.Wing, 'canard', 30.), (Wings.Main_Wing, 'main', 20.), (Wings.Wing, 'tail', 5.)])
    assert reference_wing(vehicle).tag == 'main'
    return

def check_last_of_several_main_wings_is_taken():
    Wings   = RCAIDE.Library.Components.Wings
    vehicle = vehicle_with_wings([(Wings.Main_Wing, 'front', 20.), (Wings.Main_Wing, 'rear', 10.)])
    assert reference_wing(vehicle).tag == 'rear'
    return

def check_largest_wing_is_taken_without_a_main_wing():
    # the largest wing wherever it is in the vehicle: first, in the middle and last
    Wings = RCAIDE.Library.Components.Wings
    for areas in ([30., 5., 10.], [5., 30., 10.], [5., 10., 30.]):
        wings   = [(Wings.Wing, f'wing_{area:.0f}', area) for area in areas]
        vehicle = vehicle_with_wings(wings)
        assert reference_wing(vehicle).tag == 'wing_30', f"areas {areas}: {reference_wing(vehicle).tag}"
    return

def check_blended_wing_body_counts_when_asked():
    # a wing that is neither a main wing nor a blended wing body is not taken while one of those is on the vehicle
    Wings   = RCAIDE.Library.Components.Wings
    vehicle = vehicle_with_wings([(Wings.Blended_Wing_Body, 'body', 40.), (Wings.Wing, 'fin', 50.)])
    assert reference_wing(vehicle, blended_wing_body=True).tag == 'body'
    return

def check_vehicle_without_wings():
    assert reference_wing(RCAIDE.Vehicle()) is None
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Vehicle
# ----------------------------------------------------------------------------------------------------------------------
def vehicle_with_wings(wings):
    # a vehicle with one wing per (class, tag, reference area)
    vehicle = RCAIDE.Vehicle()
    for wing_class, tag, area in wings:
        wing                 = wing_class()
        wing.tag             = tag
        wing.areas.reference = area
        vehicle.append_component(wing)
    return vehicle


if __name__ == '__main__':
    main()
