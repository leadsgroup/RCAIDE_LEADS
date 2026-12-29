# VnV/Verification/analysis_weights/test_component_center_of_gravity_placement.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Library.Methods.Mass_Properties.Center_of_Gravity import compute_fuselage_center_of_gravity
from RCAIDE.Library.Methods.Mass_Properties.Center_of_Gravity import compute_boom_center_of_gravity
from RCAIDE.Library.Methods.Mass_Properties.Center_of_Gravity import compute_cuboid_center_of_gravity
from RCAIDE.Library.Methods.Mass_Properties.Center_of_Gravity import compute_cylinder_center_of_gravity
from RCAIDE.Library.Methods.Mass_Properties.Center_of_Gravity import compute_propulsor_center_of_gravity

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The center of gravity of a fuselage, a boom, an engine, its nacelle and a cuboid or cylinder shaped component
    # is placed from its length at every setup. It was placed only while it was zero, so a component made longer
    # between two designs kept the center of gravity of the first design.
    check_fuselage_follows_its_length()
    check_boom_follows_its_length()
    check_cuboid_and_cylinder_follow_their_length()
    check_engine_and_nacelle_follow_their_own_lengths()
    check_lateral_and_vertical_positions_are_kept()
    print('test_component_center_of_gravity_placement passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_fuselage_follows_its_length():
    # 45 percent of the length (Chai, Crisafulli and Mason, AIAA Paper 95-3882, Table 4)
    fuselage = RCAIDE.Library.Components.Fuselages.Fuselage()
    for length, stored in ((30., 13.5), (36., 16.2)):
        fuselage.lengths.total = length
        compute_fuselage_center_of_gravity(fuselage)
        assert abs(fuselage.mass_properties.center_of_gravity[0][0] - stored) < 1e-12, (length, fuselage.mass_properties.center_of_gravity)
    return

def check_boom_follows_its_length():
    boom = RCAIDE.Library.Components.Booms.Boom()
    for length, stored in ((4., 2.), (6., 3.)):
        boom.lengths.total = length
        compute_boom_center_of_gravity(boom)
        assert abs(boom.mass_properties.center_of_gravity[0][0] - stored) < 1e-12, (length, boom.mass_properties.center_of_gravity)
    return

def check_cuboid_and_cylinder_follow_their_length():
    component = RCAIDE.Library.Components.Component()
    for place in (compute_cuboid_center_of_gravity, compute_cylinder_center_of_gravity):
        for length, stored in ((2., 1.), (3., 1.5)):
            place(component, length)
            assert abs(component.mass_properties.center_of_gravity[0][0] - stored) < 1e-12, (place.__name__, length)
    return

def check_engine_and_nacelle_follow_their_own_lengths():
    # each at 52.5 percent of its own length, measured from its own origin; the nacelle of this engine starts 1 m
    # ahead of it and is 1.5 m longer
    turbofan         = RCAIDE.Library.Components.Powertrain.Propulsors.Turbofan()
    turbofan.origin  = [[10., 4., -1.]]
    nacelle          = RCAIDE.Library.Components.Nacelles.Nacelle()
    nacelle.origin   = [[9., 4., -1.]]
    turbofan.nacelle = nacelle
    for length, engine_stored, nacelle_stored in ((3., 1.575, 2.3625), (4., 2.1, 2.8875)):
        turbofan.length = length
        nacelle.length  = length + 1.5
        compute_propulsor_center_of_gravity(turbofan)
        assert abs(turbofan.mass_properties.center_of_gravity[0][0] - engine_stored) < 1e-12, (length, turbofan.mass_properties.center_of_gravity)
        assert abs(nacelle.mass_properties.center_of_gravity[0][0] - nacelle_stored) < 1e-12, (length, nacelle.mass_properties.center_of_gravity)

    # an engine without a length sits at the center of gravity of its nacelle: 9 + 2.8875 - 10
    turbofan.length = 0.
    compute_propulsor_center_of_gravity(turbofan)
    assert abs(turbofan.mass_properties.center_of_gravity[0][0] - 1.8875) < 1e-12, turbofan.mass_properties.center_of_gravity
    return

def check_lateral_and_vertical_positions_are_kept():
    # only the position along the length is placed
    fuselage = RCAIDE.Library.Components.Fuselages.Fuselage()
    fuselage.lengths.total = 30.
    fuselage.mass_properties.center_of_gravity = [[0., 0.2, -0.4]]
    compute_fuselage_center_of_gravity(fuselage)
    assert fuselage.mass_properties.center_of_gravity == [[13.5, 0.2, -0.4]], fuselage.mass_properties.center_of_gravity
    return


if __name__ == '__main__':
    main()
