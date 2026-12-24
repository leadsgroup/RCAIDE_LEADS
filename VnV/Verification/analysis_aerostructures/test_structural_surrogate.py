# VnV/Verification/analysis_aerostructures/test_structural_surrogate.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                       import Data, Units
from RCAIDE.Library.Methods.Performance                                          import compute_aircraft_aerostructural_polars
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

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # a training point of the surrogate, where its interpolation is exact
    mach     = 0.5
    alpha    = 3.0 * Units.degrees
    analyses = trained_analyses(mach)
    direct   = direct_solve(mach, alpha, analyses.aerodynamics.training.altitude)
    check_surrogate_reproduces_the_direct_solve(analyses, direct, mach, alpha)
    check_streamwise_twist_is_continuous(direct)
    check_direct_evaluation_in_a_segment(analyses, direct, mach, alpha)
    check_training_uses_fuel_mass()
    check_control_surface_training_uses_fuel_mass()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def build_analyses(mach):
    configs          = configs_setup(vehicle_setup())
    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = configs.base
    geometry         = RCAIDE.Framework.Analyses.Geometry.Geometry()
    geometry.settings.compute_fuel_volume = False
    analyses.append(geometry)
    aerodynamics     = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.training.Mach            = np.array([0.3, mach])
    aerodynamics.training.angle_of_attack = np.array([0.0, 3.0, 6.0]) * Units.degrees
    analyses.append(aerodynamics)
    aerostructures   = RCAIDE.Framework.Analyses.Aerostructures.Finite_Element_Analysis()
    aerostructures.settings.discretization       = 40
    aerostructures.settings.aeroelastic_coupling = 'decoupled'
    analyses.append(aerostructures)
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())
    return analyses


def trained_analyses(mach):
    analyses = build_analyses(mach)
    geometry_preprocess_routine(analyses)
    analyses.aerodynamics.initialize(analyses.vehicle, analyses.aerostructures)
    analyses.aerostructures.initialize(analyses.vehicle, analyses.aerodynamics)
    return analyses


def direct_solve(mach, alpha, altitude):
    alphas = np.array([[alpha]])
    return compute_aircraft_aerostructural_polars(analyses         = build_analyses(mach),
                                                  angle_of_attacks = alphas,
                                                  mach_numbers     = np.ones_like(alphas) * mach,
                                                  altitude         = np.ones_like(alphas) * altitude)


def build_fuel_vehicle(fuel_masses, empty_tank_masses):
    """Boeing 737 whose two wing tanks each carry their own fuel, with the given fuel and empty tank masses [kg]."""
    vehicle = vehicle_setup()
    for network in vehicle.networks:
        for source in network.sources:
            if source.tag in fuel_masses:
                # give each tank its own fuel object and tag, as the training keys fuel by tag
                source.fuel                           = deepcopy(source.fuel)
                source.fuel.tag                       = source.tag + '_fuel'
                source.fuel.mass_properties.mass      = fuel_masses[source.tag]
                source.mass_properties.mass           = empty_tank_masses[source.tag]
    return vehicle


def mission_state(analyses, mach, alpha):
    """One control point at the training point, as a mission segment would hold it."""
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976().compute_values(analyses.aerodynamics.training.altitude)
    conditions = RCAIDE.Framework.Mission.Common.Results()
    conditions.aerodynamics.angles.alpha  = np.array([[alpha]])
    conditions.freestream.mach_number     = np.array([[mach]])
    conditions.freestream.density         = np.array([[atmosphere.density[0, 0]]])
    conditions.freestream.velocity        = np.array([[mach * atmosphere.speed_of_sound[0, 0]]])
    conditions.aerostructures             = Data()
    state            = Data()
    state.conditions = conditions
    state.analyses   = analyses
    return state

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_surrogate_reproduces_the_direct_solve(analyses, direct, mach, alpha):
    state = mission_state(analyses, mach, alpha)
    evaluate_surrogate(state, analyses.aerostructures.settings, analyses.vehicle)
    for tag in ('main_wing', 'horizontal_stabilizer'):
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


def check_direct_evaluation_in_a_segment(analyses, direct, mach, alpha):
    # without the surrogate a segment solves the lattice and the beam at its control points; at the same
    # condition this is the direct solve
    altitude   = analyses.aerodynamics.training.altitude
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976().compute_values(altitude)
    velocity   = mach * atmosphere.speed_of_sound[0, 0]
    conditions = aerodynamic_conditions(mach, alpha)
    conditions.freestream.velocity                   = np.array([[velocity]])
    conditions.freestream.density                    = np.array([[atmosphere.density[0, 0]]])
    conditions.freestream.dynamic_pressure           = np.array([[0.5 * atmosphere.density[0, 0] * velocity**2]])
    conditions.freestream.gravity = np.array([[9.81]])       # that of the direct solve
    for tag, mass in full_fuel_masses(analyses.vehicle, 1).items():
        conditions.weights.components.mass[tag] = mass
    conditions.aerostructures = Data()
    state            = Data()
    state.conditions = conditions
    state.analyses   = analyses
    evaluate_no_surrogate(state, analyses.aerostructures.settings, analyses.vehicle)
    for tag in ('main_wing', 'horizontal_stabilizer'):
        for field in ('deflection', 'rotation'):
            error = np.max(np.abs(state.conditions.aerostructures[tag][field][0] - direct[tag][field][0]))
            assert error < 1e-6 * np.max(np.abs(direct[tag][field][0])), (tag, field, error)
    return


def check_training_uses_fuel_mass():
    # the training conditions must carry the fuel, as the mission does, not the empty tank. The two tanks are given
    # different fuel and empty masses [kg], so a mix-up shows
    tank_fuel   = {'integral_tank': 5000.0, 'integral_tank2': 3000.0}
    vehicle     = build_fuel_vehicle(tank_fuel, {'integral_tank': 300.0, 'integral_tank2': 200.0})
    fuel_masses = full_fuel_masses(vehicle, 4)
    for tank_tag, fuel_mass in tank_fuel.items():
        values = fuel_masses[tank_tag + '_fuel']
        assert values.shape == (4, 1), values.shape
        assert np.all(values == fuel_mass), (tank_tag, values[0, 0], fuel_mass)
    return


def check_control_surface_training_uses_fuel_mass():
    # as above, with the control surface training conditions
    tank_fuel  = {'integral_tank': 5000.0, 'integral_tank2': 3000.0}
    vehicle    = build_fuel_vehicle(tank_fuel, {'integral_tank': 300.0, 'integral_tank2': 200.0})
    Mach       = np.array([0.3, 0.5, 0.7])
    conditions = control_surface_structural_conditions(Mach, 340.0, 1.225, vehicle)
    for tank_tag, fuel_mass in tank_fuel.items():
        values = conditions.weights.components.mass[tank_tag + '_fuel']
        assert values.shape == (3, 1), values.shape
        assert np.all(values == fuel_mass), (tank_tag, values[0, 0], fuel_mass)
    return


if __name__ == '__main__':
    main()
    print('test_structural_surrogate passed')
