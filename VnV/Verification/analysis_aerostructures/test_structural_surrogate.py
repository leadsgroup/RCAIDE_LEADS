# VnV/Verification/analysis_aerostructures/test_structural_surrogate.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                       import Data, Units
from RCAIDE.Library.Methods.Performance                                          import aircraft_aerostructural_analysis
from RCAIDE.Library.Mission.Common.Pre_Process                                   import geometry_preprocess_routine
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.evaluate_FEA  import evaluate_surrogate, evaluate_no_surrogate
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model import aerodynamic_conditions
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import full_fuel_masses, control_surface_structural_conditions

from copy import deepcopy
import numpy as np
import sys
import os

base_dir      = os.path.dirname(os.path.abspath(__file__))
vehicles_path = os.path.abspath(os.path.join(base_dir, "..", "..", "Vehicles"))
if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)

from Boeing_737 import vehicle_setup, configs_setup

# The structural surrogate of the Boeing 737, trained on a small grid, against the direct beam solve at one of its
# training points, where the interpolation is exact. The wing is solved under rigid-wing loads in both.

MACH   = 0.5
ALPHA  = 3.0 * Units.degrees
WINGS  = ('main_wing', 'horizontal_stabilizer')

# fuel and empty tank masses [kg] given to the two wing tanks; different so a mix-up shows
FUEL_MASSES       = {'integral_tank': 5000.0, 'integral_tank2': 3000.0}
EMPTY_TANK_MASSES = {'integral_tank':  300.0, 'integral_tank2':  200.0}

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    analyses = trained_analyses()
    direct   = direct_solve(analyses.aerodynamics.training.altitude)
    check_surrogate_reproduces_the_direct_solve(analyses, direct)
    check_streamwise_twist_is_continuous(direct)
    check_direct_evaluation_in_a_segment(analyses, direct)
    check_training_uses_fuel_mass()
    check_control_surface_training_uses_fuel_mass()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def build_analyses():
    configs          = configs_setup(vehicle_setup())
    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = configs.base
    geometry         = RCAIDE.Framework.Analyses.Geometry.Geometry()
    geometry.settings.compute_fuel_volume = False
    analyses.append(geometry)
    aerodynamics     = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.training.Mach            = np.array([0.3, MACH])
    aerodynamics.training.angle_of_attack = np.array([0.0, 3.0, 6.0]) * Units.degrees
    analyses.append(aerodynamics)
    aerostructures   = RCAIDE.Framework.Analyses.Aerostructures.Finite_Element_Analysis()
    aerostructures.settings.discretization       = 40
    aerostructures.settings.aeroelastic_coupling = 'decoupled'
    analyses.append(aerostructures)
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())
    return analyses


def trained_analyses():
    analyses = build_analyses()
    geometry_preprocess_routine(analyses)
    analyses.aerodynamics.initialize(analyses.vehicle, analyses.aerostructures)
    analyses.aerostructures.initialize(analyses.vehicle, analyses.aerodynamics)
    return analyses


def direct_solve(altitude):
    alpha = np.array([[ALPHA]])
    return aircraft_aerostructural_analysis(analyses         = build_analyses(),
                                            angle_of_attacks = alpha,
                                            mach_numbers     = np.ones_like(alpha) * MACH,
                                            altitude         = np.ones_like(alpha) * altitude)


def build_fuel_vehicle():
    """Boeing 737 whose two wing tanks each carry their own fuel, with known fuel and empty tank masses."""
    vehicle = vehicle_setup()
    for network in vehicle.networks:
        for source in network.sources:
            if source.tag in FUEL_MASSES:
                # give each tank its own fuel object and tag, as the training keys fuel by tag
                source.fuel                           = deepcopy(source.fuel)
                source.fuel.tag                       = source.tag + '_fuel'
                source.fuel.mass_properties.mass      = FUEL_MASSES[source.tag]
                source.mass_properties.mass           = EMPTY_TANK_MASSES[source.tag]
    return vehicle


def mission_state(analyses):
    """One control point at the training point, as a mission segment would hold it."""
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976().compute_values(analyses.aerodynamics.training.altitude)
    conditions = RCAIDE.Framework.Mission.Common.Results()
    conditions.aerodynamics.angles.alpha  = np.array([[ALPHA]])
    conditions.freestream.mach_number     = np.array([[MACH]])
    conditions.freestream.density         = np.array([[atmosphere.density[0, 0]]])
    conditions.freestream.velocity        = np.array([[MACH * atmosphere.speed_of_sound[0, 0]]])
    conditions.aerostructures             = Data()
    state            = Data()
    state.conditions = conditions
    state.analyses   = analyses
    return state

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_surrogate_reproduces_the_direct_solve(analyses, direct):
    state = mission_state(analyses)
    evaluate_surrogate(state, analyses.aerostructures.settings, analyses.vehicle)
    for tag in WINGS:
        surrogate = state.conditions.aerostructures[tag]
        for axis in range(3):
            for field in ('deflection', 'rotation'):
                reference = direct[tag][field][0, :, axis]
                error     = np.max(np.abs(surrogate[field][0, :, axis] - reference))
                assert error < 1e-6 * np.max(np.abs(direct[tag][field][0])), (tag, field, axis, error)
        reference = direct[tag].elastic_twist[0, :, 0]
        assert np.max(np.abs(surrogate.elastic_twist[0, :, 0] - reference)) < 1e-6 * np.max(np.abs(reference)), tag

    # the 737 has a vertical tail, which has no beam: no surrogate and no results
    assert 'vertical_stabilizer' not in analyses.aerostructures.surrogates.subsonic.deflection_w
    assert 'vertical_stabilizer' not in analyses.aerostructures.surrogates.subsonic.rotation_y
    assert 'vertical_stabilizer' not in state.conditions.aerostructures
    return


def check_streamwise_twist_is_continuous(direct):
    # the projection of the rotation on the local beam axis jumps where the beam's sweep changes, at the raked tip of
    # the 737 wing; the rotation about y, the streamwise twist, does not
    wing            = direct.main_wing
    streamwise_step = np.max(np.abs(np.diff(wing.rotation[0, :, 1])))
    projected_step  = np.max(np.abs(np.diff(wing.elastic_twist[0, :, 0])))
    assert streamwise_step < 0.1 * projected_step, (streamwise_step, projected_step)
    return


def check_direct_evaluation_in_a_segment(analyses, direct):
    # without the surrogate a segment solves the lattice and the beam at its control points; at the same
    # condition this is the direct solve
    altitude   = analyses.aerodynamics.training.altitude
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976().compute_values(altitude)
    velocity   = MACH * atmosphere.speed_of_sound[0, 0]
    conditions = aerodynamic_conditions(MACH, ALPHA)
    conditions.freestream.velocity                   = np.array([[velocity]])
    conditions.freestream.density                    = np.array([[atmosphere.density[0, 0]]])
    conditions.freestream.dynamic_pressure           = np.array([[0.5 * atmosphere.density[0, 0] * velocity**2]])
    conditions.freestream.gravitational_acceleration = np.array([[9.81]])       # that of the direct solve
    for tag, mass in full_fuel_masses(analyses.vehicle, 1).items():
        conditions.weights.components.mass[tag] = mass
    conditions.aerostructures = Data()
    state            = Data()
    state.conditions = conditions
    state.analyses   = analyses
    evaluate_no_surrogate(state, analyses.aerostructures.settings, analyses.vehicle)
    for tag in WINGS:
        for field in ('deflection', 'rotation'):
            error = np.max(np.abs(state.conditions.aerostructures[tag][field][0] - direct[tag][field][0]))
            assert error < 1e-6 * np.max(np.abs(direct[tag][field][0])), (tag, field, error)
    return


def check_training_uses_fuel_mass():
    # the training conditions must carry the fuel, as the mission does, not the empty tank
    vehicle     = build_fuel_vehicle()
    fuel_masses = full_fuel_masses(vehicle, 4)
    for tank_tag, fuel_mass in FUEL_MASSES.items():
        values = fuel_masses[tank_tag + '_fuel']
        assert values.shape == (4, 1), values.shape
        assert np.all(values == fuel_mass), (tank_tag, values[0, 0], fuel_mass)
    return


def check_control_surface_training_uses_fuel_mass():
    vehicle    = build_fuel_vehicle()
    Mach       = np.array([0.3, 0.5, 0.7])
    conditions = control_surface_structural_conditions(Mach, 340.0, 1.225, vehicle)
    for tank_tag, fuel_mass in FUEL_MASSES.items():
        values = conditions.weights.components.mass[tank_tag + '_fuel']
        assert values.shape == (3, 1), values.shape
        assert np.all(values == fuel_mass), (tank_tag, values[0, 0], fuel_mass)
    return


if __name__ == '__main__':
    main()
    print('test_structural_surrogate passed')
