# VnV/Verification/analysis_weights/test_evtol_operating_empty_weight.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import io
import contextlib
import numpy as np

import RCAIDE
from RCAIDE.Library.Methods.Geometry.Planform import wing_planform
from RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Electric.VTOL.Physics_Based.compute_operating_empty_weight import compute_operating_empty_weight

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Vehicles'))
from Stopped_Rotor_EVTOL import vehicle_setup

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The electric VTOL buildup on the stopped rotor vehicle, against values worked out here from the vehicle:
    # the landing gear is 2 percent of the maximum takeoff mass (Vahana configWeight.m), the buildup is one pass at
    # that mass, the miscellaneous factor multiplies the estimated masses only, and the masses of the speed
    # controllers and nacelles are counted when the components carry them.
    check_one_pass_at_maximum_takeoff_mass()
    check_component_masses_not_factored()
    check_controllers_and_nacelles_counted()
    check_settings_are_used()
    print('test_evtol_operating_empty_weight passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_one_pass_at_maximum_takeoff_mass():
    vehicle, settings = stopped_rotor()
    for mass in (2000., 2700., 3500.):
        vehicle.mass_properties.max_takeoff = mass
        output   = compute_operating_empty_weight(vehicle, settings)
        expected = settings.miscelleneous_weight_factor * 0.02 * mass
        assert np.isclose(output.empty.structural.landing_gear, expected, rtol=1e-12), f"landing gear {output.empty.structural.landing_gear} against {expected} at {mass} kg"
        assert np.isclose(output.max_takeoff, output.empty.total + output.payload.total, rtol=1e-12)
    print('  the buildup is one pass at the maximum takeoff mass of the vehicle')
    return


def check_component_masses_not_factored():
    vehicle, settings = stopped_rotor()
    battery = sum(source.mass_properties.mass for network in vehicle.networks for source in network.sources)
    motors  = sum(propulsor.motor.mass_properties.mass for network in vehicle.networks for propulsor in network.propulsors)
    settings.miscelleneous_weight_factor = 1.0
    plain    = compute_operating_empty_weight(vehicle, settings)
    settings.miscelleneous_weight_factor = 1.1
    factored = compute_operating_empty_weight(vehicle, settings)
    assert np.isclose(factored.empty.propulsion.battery, battery, rtol=1e-12), f"battery {factored.empty.propulsion.battery} against the pack mass {battery}"
    # the motors line holds the motors and the estimated servos and hubs: only the second part is factored
    servos_and_hubs = plain.empty.propulsion.motors - motors
    assert servos_and_hubs > 0.
    assert np.isclose(factored.empty.propulsion.motors, motors + 1.1 * servos_and_hubs, rtol=1e-12)
    # every other line of the empty mass is estimated, so the factor multiplies all of it
    estimated = plain.empty.total - battery - motors
    assert np.isclose(factored.empty.total, battery + motors + 1.1 * estimated, rtol=1e-12)
    print('  the miscellaneous factor multiplies the estimated masses, not the battery and the motors')
    return


def check_controllers_and_nacelles_counted():
    vehicle, settings = stopped_rotor()
    before = compute_operating_empty_weight(vehicle, settings)
    added_controllers, added_nacelles = 0., 0.
    for network in vehicle.networks:
        for propulsor in network.propulsors:
            if propulsor.electronic_speed_controller is not None:
                propulsor.electronic_speed_controller.mass_properties.mass += 2.
                added_controllers += 2.
            if propulsor.nacelle is not None:
                propulsor.nacelle.mass_properties.mass += 10.
                added_nacelles += 10.
    assert added_controllers > 0., "the vehicle has no speed controller"
    after = compute_operating_empty_weight(vehicle, settings)
    assert np.isclose(after.empty.propulsion.motors - before.empty.propulsion.motors, added_controllers, rtol=1e-10)
    assert np.isclose(after.empty.structural.nacelle - before.empty.structural.nacelle, added_nacelles, rtol=1e-10)
    assert np.isclose(after.empty.total - before.empty.total, added_controllers + added_nacelles, rtol=1e-10)
    print(f"  speed controller and nacelle masses are counted ({added_controllers:.0f} kg and {added_nacelles:.0f} kg added)")
    return

def check_settings_are_used():
    # each factor of the analysis settings reaches the buildup: raising it raises the empty mass
    vehicle, settings = stopped_rotor()
    reference = compute_operating_empty_weight(vehicle, settings).empty.total
    for name in ('safety_factor', 'disk_area_factor', 'max_thrust_to_weight_ratio', 'max_g_load', 'miscelleneous_weight_factor'):
        value          = settings[name]
        settings[name] = 1.2 * value
        raised         = compute_operating_empty_weight(vehicle, settings).empty.total
        settings[name] = value
        assert raised > reference, f"settings.{name} does not change the empty mass ({raised} against {reference})"
        print(f"  settings.{name} raised by 20 percent: empty mass {reference:.2f} to {raised:.2f} kg")
    assert np.isclose(compute_operating_empty_weight(vehicle, settings).empty.total, reference, rtol=1e-12)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Vehicle
# ----------------------------------------------------------------------------------------------------------------------
def stopped_rotor():
    with contextlib.redirect_stdout(io.StringIO()):
        vehicle = vehicle_setup(False)
    for wing in vehicle.wings:
        wing_planform(wing)
    return vehicle, RCAIDE.Framework.Analyses.Weights.Electric_VTOL().settings


if __name__ == '__main__':
    main()
