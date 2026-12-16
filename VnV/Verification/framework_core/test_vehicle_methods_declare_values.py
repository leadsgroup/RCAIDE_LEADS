# VnV/Verification/framework_core/test_vehicle_methods_declare_values.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import importlib
import os
import sys
import time

import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Mission.Common.Pre_Process import undeclared_vehicle_paths
from RCAIDE.Library.Mission.Common.Pre_Process.geometry import geometry_preprocess_routine
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import VLM

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # Every aircraft in VnV/Vehicles is built, its configurations made, and the methods every aircraft goes through
    # run on it: the geometry setup (planforms, cabin layout, fuel volume and tanks) and the vortex lattice at one
    # flight condition. No method may leave a value on the vehicle that no class declares. The mission tests check
    # the same after setup and after the solve; this test also reaches aircraft that no mission test flies, and it
    # names the aircraft and the method when a merged branch writes an undeclared value.
    vnv_folder = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
    sys.path.insert(0, os.path.join(vnv_folder, 'Vehicles'))
    sys.path.insert(0, os.path.join(vnv_folder, 'Vehicles', 'Rotors'))
    start_folder = os.getcwd()
    os.chdir(os.path.join(vnv_folder, 'Vehicles'))

    # aircraft module and the arguments its vehicle_setup takes in the VnV tests
    aircraft = [('ATR_72', ()), ('BWB', ()), ('Boeing_737', ()), ('Boeing_787', ()), ('CRM', ()), ('Cessna_172', ()),
                ('Concorde', ()), ('Electric_Twin_Otter', ('lithium_ion_nmc', None)), ('Embraer_190', ()),
                ('Hydrogen_BWB', ()), ('Hydrogen_Fuel_Cell_Twin_Otter', ('PEM',)), ('Lockheed_C5a', ()),
                ('Lockheed_Martin_F22', ()), ('NASA_X48', (True, 'Blade_Element_Momentum_Theory')),
                ('NASA_X57', ('Blade_Element_Momentum_Theory_Helmholtz_Wake',)), ('Navion', ()),
                ('Stopped_Rotor_EVTOL', (False,)), ('Tiltrotor_EVTOL', (False,)), ('Tiltwing_EVTOL', (False,)),
                ('all_electric_ATR_72', ()), ('parallel_hybrid_electric_ATR_72', ()),
                ('series_hybrid_electric_ATR_72', ()), ('series_hybrid_electric_ATR_72_dual_bus', ())]
    try:
        failures = []
        for name, arguments in aircraft:
            failures += check_aircraft(name, arguments)
    finally:
        os.chdir(start_folder)

    assert len(failures) == 0, "Methods added values that no class declares:\n" + "\n".join(failures)
    print('test_vehicle_methods_declare_values passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_aircraft(name, arguments):
    """Runs the methods on one aircraft and returns a line per value a method added that no class declares."""
    start   = time.time()
    module  = importlib.import_module(name)
    vehicle = module.vehicle_setup(*arguments)
    failures = []

    # values the vehicle script set itself are allowed (they cannot be design variables); methods may add none
    recorded = set(undeclared_vehicle_paths(vehicle))
    steps    = [('configs_setup', lambda: configs_setup(module, vehicle)),
                ('geometry setup', lambda: geometry(vehicle)),
                ('vortex lattice', lambda: vortex_lattice(vehicle))]
    for step, run in steps:
        run()
        added = [path for path in undeclared_vehicle_paths(vehicle) if path not in recorded]
        failures += [f"  {name}, {step}: {path}" for path in added]
        recorded.update(added)
    print(f"  {name}: {len(failures)} undeclared values added, {time.time() - start:.1f} s")
    return failures


def configs_setup(module, vehicle):
    if hasattr(module, 'configs_setup'):
        module.configs_setup(vehicle)
    return


def geometry(vehicle):
    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = vehicle
    analyses.append(RCAIDE.Framework.Analyses.Geometry.Geometry())
    geometry_preprocess_routine(analyses)
    return


def vortex_lattice(vehicle):
    """The vortex lattice of the vehicle at one flight condition, on a coarse lattice."""
    settings = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method().settings
    settings.number_of_spanwise_vortices  = 20
    settings.number_of_chordwise_vortices = 6
    one        = np.ones((1, 1))
    conditions = RCAIDE.Framework.Mission.Common.Results()
    conditions.freestream.mach_number      = 0.3 * one
    conditions.freestream.velocity         = 100. * one
    conditions.aerodynamics.angles.alpha   = 2. * Units.deg * one
    conditions.aerodynamics.angles.beta    = 0. * one
    conditions.static_stability.pitch_rate = 0. * one
    conditions.static_stability.roll_rate  = 0. * one
    conditions.static_stability.yaw_rate   = 0. * one
    VLM(conditions, settings, vehicle)
    return


if __name__ == '__main__':
    main()
