# VnV/Verification/analysis_aerostructures/test_static_aeroelastic_model.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                                   import Units, Data
from RCAIDE.Library.Methods.Performance                                                      import aircraft_aerostructural_analysis
from RCAIDE.Library.Mission.Common.Pre_Process                                               import geometry_preprocess_routine
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model  import build_static_aeroelastic_model, solve_static_aeroelastic_model, aerodynamic_conditions, divergence_dynamic_pressure
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.converge_aeroelastic       import converge_aeroelastic
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution  import generate_vortex_distribution
from RCAIDE.Library.Methods.Geometry.Planform                                                import wing_planform
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM                           import VLM

from copy import deepcopy
import numpy as np
import sys
import os

base_dir      = os.path.dirname(os.path.abspath(__file__))
vehicles_path = os.path.abspath(os.path.join(base_dir, "..", "..", "Vehicles"))
if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)

from Boeing_737 import vehicle_setup, configs_setup

# flight condition of the checks
MACH       = 0.5
ALTITUDE   = 3000.0
ALPHA      = 3.0 * Units.degrees

# fuel [kg] in the two wing tanks; different so a mix-up between tanks shows
FUEL_MASSES = {'integral_tank': 5000.0, 'integral_tank2': 2000.0}

# battery module [kg] spread along each half of the wing box
BATTERY_MODULE_MASS = 1500.0

# a straight wing whose elastic axis (35% chord) is behind its aerodynamic centre diverges in torsion
STRAIGHT_WING_MACH  = 0.3
STRAIGHT_WING_ALPHA = 0.02 * Units.degrees   # small, so the deflections stay small at every dynamic pressure
SEMI_SPAN           = 10.0
CHORD               = 2.0

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    model = build_model()
    check_one_way_matches_the_beam_solve(model)
    check_coupled_matches_the_coupled_iteration(model)
    check_fuel_enters_by_tank(model)
    check_feedback_vanishes_without_dynamic_pressure(model)
    check_vertical_wings_are_left_out(model)
    check_lift_of_each_wing(model)

    analyses = build_straight_wing_analyses()
    straight = build_static_aeroelastic_model(analyses.vehicle, analyses.aerodynamics.settings, analyses.aerostructures.settings,
                                              [STRAIGHT_WING_MACH], number_of_stations=8)
    q_D      = divergence_dynamic_pressure(straight, STRAIGHT_WING_MACH, STRAIGHT_WING_ALPHA)
    check_divergence_pressure_is_above_strip_theory(straight, analyses, q_D)
    check_response_grows_toward_divergence(straight, q_D)
    check_model_matches_the_coupled_iteration_near_divergence(straight, analyses, q_D)
    check_solve_flags_dynamic_pressures_above_divergence(straight, q_D)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def build_analyses(coupled):
    """Boeing 737 whose two wing tanks each carry their own fuel, so the direct solve reads each tank's mass."""
    vehicle = vehicle_setup()
    for network in vehicle.networks:
        for source in network.sources:
            if source.tag in FUEL_MASSES:
                source.fuel                      = deepcopy(source.fuel)
                source.fuel.tag                  = source.tag + '_fuel'
                source.fuel.mass_properties.mass = FUEL_MASSES[source.tag]

    # a battery module filling the starboard wing box from 30% to 60% span, and its mirror image
    network = list(vehicle.networks.values())[0]
    pack    = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack()
    for tag, y in [('starboard_module', 7.0), ('port_module', -7.0)]:
        module                      = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules.Lithium_Ion_NMC()
        module.tag                  = tag
        module.origin               = [[16.0, y, -0.5]]
        module.wing_tag             = 'main_wing'
        module.percent_span_bounds  = [0.3, 0.6]
        module.mass_properties.mass = BATTERY_MODULE_MASS
        pack.append_module(module)
    network.sources.append(pack)
    configs = configs_setup(vehicle)

    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = configs.base
    geometry         = RCAIDE.Framework.Analyses.Geometry.Geometry()
    geometry.settings.compute_fuel_volume = False
    analyses.append(geometry)
    analyses.append(RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method())
    aerostructures = RCAIDE.Framework.Analyses.Aerostructures.Finite_Element_Analysis()
    aerostructures.settings.discretization        = 100
    aerostructures.settings.aeroelastic_coupling = 'coupled' if coupled else 'decoupled'
    analyses.append(aerostructures)
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())
    return analyses


def build_model():
    """Static aeroelastic model with the flight condition on its Mach and angle of attack tables."""
    analyses = build_analyses(coupled=True)
    geometry_preprocess_routine(analyses)
    return build_static_aeroelastic_model(analyses.vehicle, analyses.aerodynamics.settings, analyses.aerostructures.settings,
                                          mach_numbers=[MACH], angles_of_attack=np.array([0.0, 3.0, 6.0]) * Units.degrees,
                                          number_of_stations=4)


def direct_solve(coupled):
    alpha = np.array([[ALPHA]])
    return aircraft_aerostructural_analysis(analyses         = build_analyses(coupled),
                                            angle_of_attacks = alpha,
                                            mach_numbers     = np.ones_like(alpha) * MACH,
                                            altitude         = np.ones_like(alpha) * ALTITUDE)


def dynamic_pressure():
    atmo = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976().compute_values(ALTITUDE)
    return 0.5 * atmo.density[0, 0] * (MACH * atmo.speed_of_sound[0, 0])**2

def build_straight_wing_analyses():
    """One rectangular, unswept wing: 10 m semi-span, 2 m chord, spars at 10% and 60% chord, no inertial loads."""
    vehicle                = RCAIDE.Vehicle()
    vehicle.tag            = 'straight_wing'
    vehicle.reference_area = 2 * SEMI_SPAN * CHORD

    wing                         = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag                     = 'main_wing'
    wing.spans.projected         = 2 * SEMI_SPAN
    wing.chords.root             = CHORD
    wing.chords.tip              = CHORD
    wing.chords.mean_aerodynamic = CHORD
    wing.taper                   = 1.0
    wing.areas.reference         = 2 * SEMI_SPAN * CHORD
    wing.aspect_ratio            = 2 * SEMI_SPAN / CHORD
    wing.thickness_to_chord      = 0.15
    wing.sweeps.quarter_chord    = 0.0
    wing.xz_plane_symmetric      = True
    for tag, span_location in [('root', 0.0), ('tip', 1.0)]:
        segment                       = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag                   = tag
        segment.percent_span_location = span_location
        segment.root_chord_percent    = 1.0
        segment.thickness_to_chord    = 0.15
        segment.sweeps.quarter_chord  = 0.0
        segment.dihedral_outboard     = 0.0
        wing.append_segment(segment)
    wing_planform(wing)
    vehicle.append_component(wing)

    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = vehicle
    geometry         = RCAIDE.Framework.Analyses.Geometry.Geometry()
    geometry.settings.compute_fuel_volume = False
    analyses.append(geometry)
    analyses.append(RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method())
    aerostructures = RCAIDE.Framework.Analyses.Aerostructures.Finite_Element_Analysis()
    aerostructures.settings.discretization        = 100
    aerostructures.settings.load_factor          = 0.0
    aerostructures.settings.aeroelastic_coupling = 'coupled'
    analyses.append(aerostructures)
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())
    geometry_preprocess_routine(analyses)
    return analyses


def tip_twist(model, q, coupled=True):
    return solve_static_aeroelastic_model(model, STRAIGHT_WING_MACH, q, STRAIGHT_WING_ALPHA, load_factor=0.0, coupled=coupled).main_wing.rotation[-1, 1]

# ----------------------------------------------------------------------------------------------------------------------
#  Tests
# ----------------------------------------------------------------------------------------------------------------------
def check_one_way_matches_the_beam_solve(model):
    # without feedback the model is the beam solve under rigid loads, structure, engines, fuel and the battery
    # modules spread along the wing box, on every wing that is not vertical
    direct = direct_solve(coupled=False)
    result = solve_static_aeroelastic_model(model, MACH, dynamic_pressure(), ALPHA, fuel_masses=FUEL_MASSES, coupled=False)
    for tag in ('main_wing', 'horizontal_stabilizer'):
        scale = np.max(np.abs(direct[tag].deflection[0]))
        error = np.max(np.abs(result[tag].deflection - direct[tag].deflection[0])) / scale
        assert error < 1e-6, (tag, error)
        scale = np.max(np.abs(direct[tag].rotation[0]))
        error = np.max(np.abs(result[tag].rotation - direct[tag].rotation[0])) / scale
        assert error < 1e-6, (tag, error)

        # and so are the stresses recovered from it
        for field in ('normal_stress', 'shear_stress'):
            scale = np.max(np.abs(direct[tag][field][0]))
            error = np.max(np.abs(result[tag][field] - direct[tag][field][0])) / scale
            assert error < 1e-6, (tag, field, error)
        assert np.allclose(result[tag].margin_of_safety, direct[tag].margin_of_safety[0], rtol=1e-6)
    return


def check_coupled_matches_the_coupled_iteration(model):
    # with feedback the model matches the fixed-point iteration that rebuilds the mesh
    direct = direct_solve(coupled=True)
    result = solve_static_aeroelastic_model(model, MACH, dynamic_pressure(), ALPHA, fuel_masses=FUEL_MASSES, coupled=True)

    tip_deflection        = result.main_wing.deflection[-1, 2]
    direct_tip_deflection = direct.main_wing.deflection[0, -1, 2]
    assert abs(tip_deflection - direct_tip_deflection) < 0.01 * abs(direct_tip_deflection), (tip_deflection, direct_tip_deflection)

    tip_twist        = result.main_wing.rotation[-1, 1]
    direct_tip_twist = direct.main_wing.rotation[0, -1, 1]
    assert abs(tip_twist - direct_tip_twist) < 0.02 * abs(direct_tip_twist), (tip_twist, direct_tip_twist)

    lift_coefficient        = result.CLift
    direct_lift_coefficient = direct.lift_coefficient[0, 0]
    assert abs(lift_coefficient - direct_lift_coefficient) < 0.01 * abs(direct_lift_coefficient), (lift_coefficient, direct_lift_coefficient)

    peak_stress        = np.max(result.main_wing.normal_stress)
    direct_peak_stress = np.max(direct.main_wing.normal_stress[0])
    assert abs(peak_stress - direct_peak_stress) < 0.01 * direct_peak_stress, (peak_stress, direct_peak_stress)

    # the feedback is not negligible here, so the agreement above is a real check
    one_way = solve_static_aeroelastic_model(model, MACH, dynamic_pressure(), ALPHA, fuel_masses=FUEL_MASSES, coupled=False)
    assert abs(one_way.main_wing.deflection[-1, 2] - tip_deflection) > 0.03 * abs(tip_deflection)
    return


def check_fuel_enters_by_tank(model):
    # the response is linear in each tank's fuel, and the two tanks do not act alike
    q = dynamic_pressure()
    def tip(fuel_masses):
        return solve_static_aeroelastic_model(model, MACH, q, ALPHA, fuel_masses=fuel_masses, coupled=False).main_wing.deflection[-1, 2]
    empty    = tip({})
    inboard  = tip({'integral_tank': 1000.0}) - empty
    outboard = tip({'integral_tank2': 1000.0}) - empty
    both     = tip({'integral_tank': 3000.0, 'integral_tank2': 2000.0}) - empty
    assert inboard < 0.0 and outboard < 0.0                 # fuel in the wing relieves the upward bending
    assert abs(outboard) > abs(inboard)                     # more so further outboard
    assert abs(both - (3 * inboard + 2 * outboard)) < 1e-10 * abs(both)
    return


def check_feedback_vanishes_without_dynamic_pressure(model):
    # at zero dynamic pressure only the inertial loads remain and the coupled and one-way responses agree
    coupled = solve_static_aeroelastic_model(model, MACH, 0.0, ALPHA, fuel_masses=FUEL_MASSES, coupled=True)
    one_way = solve_static_aeroelastic_model(model, MACH, 0.0, ALPHA, fuel_masses=FUEL_MASSES, coupled=False)
    assert np.allclose(coupled.main_wing.deflection, one_way.main_wing.deflection, rtol=0, atol=1e-14)
    assert coupled.main_wing.deflection[-1, 2] < 0.0        # the wing sags under its own weight, engines and fuel
    return


def check_vertical_wings_are_left_out(model):
    # the 737 has a vertical tail. The beam discretization measures span along y, which is zero on a vertical wing,
    # so it has no beam: the model does not hold it, it has no results, and it does not decide whether the point is within range
    results = solve_static_aeroelastic_model(model, MACH, dynamic_pressure(), ALPHA, fuel_masses=FUEL_MASSES)
    assert 'vertical_stabilizer' not in model.wings and 'vertical_stabilizer' not in results
    assert results.main_wing.tip_deflection_ratio < 0.15 and results.within_validated_range

    # the direct solve leaves it out as well, and its results for the other wings are finite
    direct = direct_solve(coupled=True)
    assert 'vertical_stabilizer' not in direct
    for tag in ('main_wing', 'horizontal_stabilizer'):
        assert np.all(np.isfinite(direct[tag].deflection)) and np.all(np.isfinite(direct[tag].margin_of_safety))
    return


def check_lift_of_each_wing(model):
    # the lift of the wing and of the horizontal tail add up to the lift of the aircraft, with and without the
    # feedback, and the wing carries most of it
    for coupled in (True, False):
        results = solve_static_aeroelastic_model(model, MACH, dynamic_pressure(), ALPHA, fuel_masses=FUEL_MASSES, coupled=coupled)
        total   = results.main_wing.CLift + results.horizontal_stabilizer.CLift
        assert abs(total - results.CLift) < 1e-3 * abs(results.CLift), (total, results.CLift)
        assert 0.5 * results.CLift < results.main_wing.CLift < 1.2 * results.CLift
    # without the feedback the wing's lift is that of the vortex lattice on the undeformed aircraft
    analyses = build_analyses(coupled=False)
    geometry_preprocess_routine(analyses)
    rigid    = VLM(aerodynamic_conditions(MACH, ALPHA), analyses.aerodynamics.settings, analyses.vehicle)
    one_way  = solve_static_aeroelastic_model(model, MACH, dynamic_pressure(), ALPHA, fuel_masses=FUEL_MASSES, coupled=False)
    for tag in ('main_wing', 'horizontal_stabilizer'):
        reference = rigid.CLift_wings[tag][0, 0] * analyses.vehicle.wings[tag].areas.reference / analyses.vehicle.reference_area
        assert abs(one_way[tag].CLift - reference) < 0.01 * abs(rigid.CLift[0, 0]), (tag, one_way[tag].CLift, reference)
    return


def check_divergence_pressure_is_above_strip_theory(model, analyses, q_D):
    # strip theory for a uniform wing: GJ theta'' + q e c a_0 theta = 0 with theta(0) = 0 and theta'(l) = 0 first
    # has a solution at q_D = (pi / 2l)^2 GJ / (e c a_0). It uses the two-dimensional lift slope a_0 = 2 pi, so it
    # is below the finite wing's
    wing      = analyses.vehicle.wings.main_wing
    GJ        = wing.structural.material.shear_modulus * model.wings.main_wing.beam.J[0]
    e         = (0.35 - 0.25) * CHORD
    q_D_strip = (np.pi / (2 * SEMI_SPAN))**2 * GJ / (e * CHORD * 2 * np.pi)
    assert q_D_strip < q_D < 2.0 * q_D_strip, (q_D, q_D_strip)
    return


def check_response_grows_toward_divergence(model, q_D):
    # with one dominant mode the coupled twist is the one-way twist times 1 / (1 - q / q_D)
    for ratio in (0.3, 0.5, 0.9):
        growth = tip_twist(model, ratio * q_D) / tip_twist(model, ratio * q_D, coupled=False)
        assert abs(growth * (1 - ratio) - 1.0) < 0.05, (ratio, growth)
    return


def check_model_matches_the_coupled_iteration_near_divergence(model, analyses, q_D):
    # the fixed-point iteration at half the divergence pressure, where it contracts by one half per iteration
    q                                                = 0.5 * q_D
    conditions                                       = aerodynamic_conditions(STRAIGHT_WING_MACH, STRAIGHT_WING_ALPHA)
    conditions.freestream.dynamic_pressure           = np.array([[q]])
    conditions.freestream.density                    = np.array([[1.225]])
    conditions.freestream.gravitational_acceleration = np.array([[9.81]])
    conditions.aerostructures                        = Data()
    conditions.control_surfaces                      = Data()
    conditions.weights                               = Data(components=Data(mass=Data()))
    jig_VD = generate_vortex_distribution(conditions, analyses.aerodynamics.settings, analyses.vehicle)
    _, structural, history = converge_aeroelastic(conditions, analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, jig_VD, 1e-8, 100)

    direct = structural.main_wing.rotation[0, -1, 1]
    assert abs(tip_twist(model, q) - direct) < 0.02 * abs(direct), (tip_twist(model, q), direct)

    # its early steps, before round-off, shrink by q / q_D, which gives the divergence pressure independently of the model
    contraction = history[3] / history[2]
    assert abs(contraction - 0.5) < 0.02, contraction
    return


def check_solve_flags_dynamic_pressures_above_divergence(model, q_D):
    # the solve never raises; the determinant passes through zero at q_D and the flag follows it
    def solve(q):
        return solve_static_aeroelastic_model(model, STRAIGHT_WING_MACH, q, STRAIGHT_WING_ALPHA, load_factor=0.0)
    assert abs(solve(0.0).divergence_determinant - 1.0) < 1e-12
    assert solve(0.99 * q_D).divergence_determinant > 0.0
    assert solve(1.01 * q_D).divergence_determinant < 0.0
    assert solve(0.5 * q_D).within_validated_range
    assert not solve(1.01 * q_D).within_validated_range

    # below divergence, a deflection past the validated ratio is flagged too, and the solution is still returned
    large = solve_static_aeroelastic_model(model, STRAIGHT_WING_MACH, 0.3 * q_D, 4.0 * Units.degrees, load_factor=0.0)
    assert large.divergence_determinant > 0.0
    assert large.main_wing.tip_deflection_ratio > 0.15 and not large.within_validated_range
    assert np.all(np.isfinite(large.main_wing.deflection))
    return


if __name__ == '__main__':
    main()
    print('test_static_aeroelastic_model passed')
