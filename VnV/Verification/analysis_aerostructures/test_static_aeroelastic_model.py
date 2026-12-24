# VnV/Verification/analysis_aerostructures/test_static_aeroelastic_model.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                                   import Units, Data
from RCAIDE.Library.Methods.Performance                                                      import compute_aircraft_aerostructural_polars
from RCAIDE.Library.Mission.Common.Pre_Process                                               import geometry_preprocess_routine
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model  import build_static_aeroelastic_model, solve_static_aeroelastic_model, trim_static_aeroelastic_model, aerodynamic_conditions, divergence_dynamic_pressure
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.converge_aeroelastic       import converge_aeroelastic, converge_aeroelastic_at_control_points
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution  import generate_vortex_distribution
from RCAIDE.Library.Methods.Geometry.Planform                                                import wing_planform
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM                           import VLM
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.evaluate_FEA              import evaluate_reduced_order_model

from copy import deepcopy
import numpy as np
import sys
import os

base_dir      = os.path.dirname(os.path.abspath(__file__))
vehicles_path = os.path.abspath(os.path.join(base_dir, "..", "..", "Vehicles"))
if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)

from Boeing_737 import vehicle_setup, configs_setup

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # flight condition of the Boeing 737 checks; the two wing tanks hold different fuel masses [kg], so a mix-up shows
    flight             = Data()
    flight.mach        = 0.5
    flight.altitude    = 3000.0
    flight.alpha       = 3.0 * Units.degrees
    flight.fuel_masses = {'integral_tank': 5000.0, 'integral_tank2': 2000.0}

    model = build_model(flight)
    check_one_way_matches_the_beam_solve(model, flight)
    check_coupled_matches_the_coupled_iteration(model, flight)
    check_fuel_enters_by_tank(model, flight)
    check_feedback_vanishes_without_dynamic_pressure(model, flight)
    check_vertical_wings_are_left_out(model, flight)
    check_lift_of_each_wing(model, flight)
    check_mission_segment_with_the_reduced_order_model(model, flight)

    # a straight wing whose elastic axis (35% chord) is behind its aerodynamic center diverges in torsion; a small
    # angle of attack keeps the deflections small at every dynamic pressure
    straight_flight       = Data()
    straight_flight.mach  = 0.3
    straight_flight.alpha = 0.02 * Units.degrees

    analyses = build_straight_wing_analyses()
    straight = build_static_aeroelastic_model(analyses.vehicle, analyses.aerodynamics.settings, analyses.aerostructures.settings,
                                              [straight_flight.mach], number_of_stations=8)
    q_D      = divergence_dynamic_pressure(straight, straight_flight.mach, straight_flight.alpha)
    check_divergence_pressure_is_above_strip_theory(straight, analyses, q_D)
    check_response_grows_toward_divergence(straight, straight_flight, q_D)
    check_model_matches_the_coupled_iteration_near_divergence(straight, analyses, straight_flight, q_D)
    check_solve_flags_dynamic_pressures_above_divergence(straight, straight_flight, q_D)
    check_induced_drag_of_the_deformed_wing(straight, analyses, straight_flight, q_D)
    check_coupled_iteration_does_not_depend_on_its_start(analyses, straight_flight, q_D)
    check_control_points_are_converged_one_by_one(analyses, straight_flight, q_D)
    check_model_linearized_about_a_flight_shape(straight, analyses, straight_flight, q_D)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def build_analyses(coupled, flight):
    """Boeing 737 whose two wing tanks each carry their own fuel, so the direct solve reads each tank's mass."""
    vehicle = vehicle_setup()
    for network in vehicle.networks:
        for source in network.sources:
            if source.tag in flight.fuel_masses:
                source.fuel                      = deepcopy(source.fuel)
                source.fuel.tag                  = source.tag + '_fuel'
                source.fuel.mass_properties.mass = flight.fuel_masses[source.tag]

    # a battery module filling the starboard wing box from 30% to 60% span, and its mirror image
    network = list(vehicle.networks.values())[0]
    pack    = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack()
    for tag, y in [('starboard_module', 7.0), ('port_module', -7.0)]:      # 1500 kg in each module
        module                      = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules.Lithium_Ion_NMC()
        module.tag                  = tag
        module.origin               = [[16.0, y, -0.5]]
        module.wing_tag             = 'main_wing'
        module.percent_span_bounds  = [0.3, 0.6]
        module.mass_properties.mass = 1500.0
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


def build_model(flight):
    """Static aeroelastic model with the flight condition on its Mach and angle of attack tables."""
    analyses = build_analyses(coupled=True, flight=flight)
    geometry_preprocess_routine(analyses)
    return build_static_aeroelastic_model(analyses.vehicle, analyses.aerodynamics.settings, analyses.aerostructures.settings,
                                          mach_numbers=[flight.mach], angles_of_attack=np.array([0.0, 3.0, 6.0]) * Units.degrees,
                                          number_of_stations=4)


def direct_solve(coupled, flight):
    alpha = np.array([[flight.alpha]])
    return compute_aircraft_aerostructural_polars(analyses         = build_analyses(coupled, flight),
                                                  angle_of_attacks = alpha,
                                                  mach_numbers     = np.ones_like(alpha) * flight.mach,
                                                  altitude         = np.ones_like(alpha) * flight.altitude)


def dynamic_pressure(flight):
    atmo = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976().compute_values(flight.altitude)
    return 0.5 * atmo.density[0, 0] * (flight.mach * atmo.speed_of_sound[0, 0])**2

def build_straight_wing_analyses():
    """One rectangular, unswept wing: 10 m semi-span, 2 m chord, spars at 10% and 60% chord, no inertial loads."""
    vehicle                = RCAIDE.Vehicle()
    vehicle.tag            = 'straight_wing'
    vehicle.reference_area = 40.0

    wing                         = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag                     = 'main_wing'
    wing.spans.projected         = 20.0
    wing.chords.root             = 2.0
    wing.chords.tip              = 2.0
    wing.chords.mean_aerodynamic = 2.0
    wing.taper                   = 1.0
    wing.areas.reference         = 40.0
    wing.aspect_ratio            = 10.0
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


def tip_twist(model, straight_flight, q, coupled=True):
    return solve_static_aeroelastic_model(model, straight_flight.mach, q, straight_flight.alpha, load_factor=0.0, coupled=coupled).main_wing.rotation[-1, 1]

# ----------------------------------------------------------------------------------------------------------------------
#  Tests
# ----------------------------------------------------------------------------------------------------------------------
def check_one_way_matches_the_beam_solve(model, flight):
    # without feedback the model is the beam solve under rigid loads, structure, engines, fuel and the battery
    # modules spread along the wing box, on every wing that is not vertical
    direct = direct_solve(coupled=False, flight=flight)
    result = solve_static_aeroelastic_model(model, flight.mach, dynamic_pressure(flight), flight.alpha, fuel_masses=flight.fuel_masses, coupled=False)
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


def check_coupled_matches_the_coupled_iteration(model, flight):
    # with feedback the model matches the fixed-point iteration that rebuilds the mesh
    direct = direct_solve(coupled=True, flight=flight)
    result = solve_static_aeroelastic_model(model, flight.mach, dynamic_pressure(flight), flight.alpha, fuel_masses=flight.fuel_masses, coupled=True)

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
    one_way = solve_static_aeroelastic_model(model, flight.mach, dynamic_pressure(flight), flight.alpha, fuel_masses=flight.fuel_masses, coupled=False)
    assert abs(one_way.main_wing.deflection[-1, 2] - tip_deflection) > 0.03 * abs(tip_deflection)
    return


def check_fuel_enters_by_tank(model, flight):
    # the response is linear in each tank's fuel, and the two tanks do not act alike
    q = dynamic_pressure(flight)
    def tip(fuel_masses):
        return solve_static_aeroelastic_model(model, flight.mach, q, flight.alpha, fuel_masses=fuel_masses, coupled=False).main_wing.deflection[-1, 2]
    empty    = tip({})
    inboard  = tip({'integral_tank': 1000.0}) - empty
    outboard = tip({'integral_tank2': 1000.0}) - empty
    both     = tip({'integral_tank': 3000.0, 'integral_tank2': 2000.0}) - empty
    assert inboard < 0.0 and outboard < 0.0                 # fuel in the wing relieves the upward bending
    assert abs(outboard) > abs(inboard)                     # more so further outboard
    assert abs(both - (3 * inboard + 2 * outboard)) < 1e-10 * abs(both)
    return


def check_feedback_vanishes_without_dynamic_pressure(model, flight):
    # at zero dynamic pressure only the inertial loads remain and the coupled and one-way responses agree
    coupled = solve_static_aeroelastic_model(model, flight.mach, 0.0, flight.alpha, fuel_masses=flight.fuel_masses, coupled=True)
    one_way = solve_static_aeroelastic_model(model, flight.mach, 0.0, flight.alpha, fuel_masses=flight.fuel_masses, coupled=False)
    assert np.allclose(coupled.main_wing.deflection, one_way.main_wing.deflection, rtol=0, atol=1e-14)
    assert coupled.main_wing.deflection[-1, 2] < 0.0        # the wing sags under its own weight, engines and fuel
    return


def check_vertical_wings_are_left_out(model, flight):
    # the 737 has a vertical tail. The beam discretization measures span along y, which is zero on a vertical wing,
    # so it has no beam: the model does not hold it, it has no results, and it does not decide whether the point is within range
    results = solve_static_aeroelastic_model(model, flight.mach, dynamic_pressure(flight), flight.alpha, fuel_masses=flight.fuel_masses)
    assert 'vertical_stabilizer' not in model.wings and 'vertical_stabilizer' not in results
    assert results.main_wing.tip_deflection_ratio < 0.15 and results.within_validated_range

    # the direct solve leaves it out as well, and its results for the other wings are finite
    direct = direct_solve(coupled=True, flight=flight)
    assert 'vertical_stabilizer' not in direct
    for tag in ('main_wing', 'horizontal_stabilizer'):
        assert np.all(np.isfinite(direct[tag].deflection)) and np.all(np.isfinite(direct[tag].margin_of_safety))
    return


def check_lift_of_each_wing(model, flight):
    # the lift of the wing and of the horizontal tail add up to the lift of the aircraft, with and without the
    # feedback, and the wing carries most of it
    for coupled in (True, False):
        results = solve_static_aeroelastic_model(model, flight.mach, dynamic_pressure(flight), flight.alpha, fuel_masses=flight.fuel_masses, coupled=coupled)
        total   = results.main_wing.CLift + results.horizontal_stabilizer.CLift
        assert abs(total - results.CLift) < 1e-3 * abs(results.CLift), (total, results.CLift)
        assert 0.5 * results.CLift < results.main_wing.CLift < 1.2 * results.CLift
    # without the feedback the wing's lift is that of the vortex lattice on the undeformed aircraft
    analyses = build_analyses(coupled=False, flight=flight)
    geometry_preprocess_routine(analyses)
    rigid    = VLM(aerodynamic_conditions(flight.mach, flight.alpha), analyses.aerodynamics.settings, analyses.vehicle)
    one_way  = solve_static_aeroelastic_model(model, flight.mach, dynamic_pressure(flight), flight.alpha, fuel_masses=flight.fuel_masses, coupled=False)
    for tag in ('main_wing', 'horizontal_stabilizer'):
        reference = rigid.CLift_wings[tag][0, 0] * analyses.vehicle.wings[tag].areas.reference / analyses.vehicle.reference_area
        assert abs(one_way[tag].CLift - reference) < 0.01 * abs(rigid.CLift[0, 0]), (tag, one_way[tag].CLift, reference)
    return


def check_mission_segment_with_the_reduced_order_model(model, flight):
    # with use_reduced_order_model the analysis builds the model at initialization and a segment solves it at each
    # control point with that point's angle of attack and the fuel then in each tank. The model built by the analysis
    # is the one of build_model, so each point is its direct solve
    analyses = build_analyses(coupled=True, flight=flight)
    geometry_preprocess_routine(analyses)
    aerostructures = analyses.aerostructures
    aerostructures.settings.use_reduced_order_model                = True
    aerostructures.settings.use_flexible_wing_aerodynamics         = False
    aerostructures.settings.reduced_order_model.mach_numbers       = np.array([flight.mach])
    aerostructures.settings.reduced_order_model.angles_of_attack   = np.array([0.0, 3.0, 6.0]) * Units.degrees
    aerostructures.settings.reduced_order_model.number_of_stations = 4
    aerostructures.settings.reduced_order_model.trim_to_mission_lift = False
    aerostructures.settings.reduced_order_model.attitude_load_factor = False
    aerostructures.initialize(analyses.vehicle, analyses.aerodynamics)

    # two control points: the flight condition with full tanks, and 1 degree higher with the tanks half empty
    alphas     = np.array([[flight.alpha], [flight.alpha + 1.0 * Units.degrees]])
    tank_fuel  = [dict(flight.fuel_masses), {tank: 0.5 * mass for tank, mass in flight.fuel_masses.items()}]
    conditions = RCAIDE.Framework.Mission.Common.Results()
    conditions.aerodynamics.angles.alpha  = alphas
    conditions.freestream.mach_number     = np.ones((2, 1)) * flight.mach
    conditions.freestream.dynamic_pressure = np.ones((2, 1)) * dynamic_pressure(flight)
    conditions.freestream.gravity         = np.ones((2, 1)) * 9.81
    for tank in flight.fuel_masses:
        conditions.energy.sources[tank]           = Data()
        conditions.energy.sources[tank].fuel_mass = np.array([[tank_fuel[0][tank]], [tank_fuel[1][tank]]])
    state            = Data()
    state.conditions = conditions
    state.analyses   = analyses
    aerostructures.process.compute.structural(state, aerostructures.settings, analyses.vehicle)
    assert aerostructures.process.compute.structural is evaluate_reduced_order_model

    for i in range(2):
        direct = solve_static_aeroelastic_model(model, flight.mach, dynamic_pressure(flight), alphas[i, 0], fuel_masses=tank_fuel[i], coupled=True)
        for tag in ('main_wing', 'horizontal_stabilizer'):
            segment = state.conditions.aerostructures[tag]
            assert np.allclose(segment.deflection[i], direct[tag].deflection, rtol=1e-10, atol=1e-14), tag
            assert np.allclose(segment.rotation[i], direct[tag].rotation, rtol=1e-10, atol=1e-14), tag
            assert np.allclose(segment.margin_of_safety[i], direct[tag].margin_of_safety, rtol=1e-10), tag
        assert state.conditions.aerostructures.within_validated_range[i, 0] == direct.within_validated_range

    # less fuel relieves the wing less, so the half-empty tanks at the higher angle of attack bend the tip further up
    tip = state.conditions.aerostructures.main_wing.deflection[:, -1, 2]
    assert tip[1] > tip[0], tip

    # with the defaults the angle of attack is the one at which the deformed main wing carries the mission lift, and
    # the inertial load factor is cos(gamma + alpha); in a 5 degree climb at a lift coefficient of 0.4 this is the
    # trimmed solution of the model at that load factor
    aerostructures.settings.reduced_order_model.trim_to_mission_lift = True
    aerostructures.settings.reduced_order_model.attitude_load_factor = True
    gamma = 5.0 * Units.degrees
    conditions.aerodynamics.coefficients.lift.total = np.ones((2, 1)) * 0.4
    conditions.frames.inertial.velocity_vector      = np.tile([np.cos(gamma), 0.0, -np.sin(gamma)], (2, 1)) * 100.0
    aerostructures.process.compute.structural(state, aerostructures.settings, analyses.vehicle)
    for i in range(2):
        n_z             = np.cos(gamma + alphas[i, 0])
        alpha, direct   = trim_static_aeroelastic_model(model, flight.mach, dynamic_pressure(flight), 0.4, load_factor=n_z, fuel_masses=tank_fuel[i])
        results         = state.conditions.aerostructures
        assert abs(results.angle_of_attack[i, 0] - alpha) < 1e-12 and abs(results.load_factor[i, 0] - n_z) < 1e-15
        assert abs(direct.main_wing.CLift - 0.4) < 1e-6
        assert np.allclose(results.main_wing.deflection[i], direct.main_wing.deflection, rtol=1e-10, atol=1e-14)
    return


def check_divergence_pressure_is_above_strip_theory(model, analyses, q_D):
    # strip theory for a uniform wing: GJ theta'' + q e c a_0 theta = 0 with theta(0) = 0 and theta'(l) = 0 first
    # has a solution at q_D = (pi / 2l)^2 GJ / (e c a_0). It uses the two-dimensional lift slope a_0 = 2 pi, so it
    # is below the finite wing's
    wing      = analyses.vehicle.wings.main_wing
    GJ        = wing.structural.material.shear_modulus * model.wings.main_wing.beam.J[0]
    chord     = wing.chords.root
    semi_span = wing.spans.projected / 2
    e         = (0.35 - 0.25) * chord
    q_D_strip = (np.pi / (2 * semi_span))**2 * GJ / (e * chord * 2 * np.pi)
    assert q_D_strip < q_D < 2.0 * q_D_strip, (q_D, q_D_strip)
    return


def check_response_grows_toward_divergence(model, straight_flight, q_D):
    # with one dominant mode the coupled twist is the one-way twist times 1 / (1 - q / q_D)
    for ratio in (0.3, 0.5, 0.9):
        growth = tip_twist(model, straight_flight, ratio * q_D) / tip_twist(model, straight_flight, ratio * q_D, coupled=False)
        assert abs(growth * (1 - ratio) - 1.0) < 0.05, (ratio, growth)
    return


def check_model_matches_the_coupled_iteration_near_divergence(model, analyses, straight_flight, q_D):
    # the fixed-point iteration at half the divergence pressure, where it contracts by one half per iteration
    q                                                = 0.5 * q_D
    conditions                                       = aerodynamic_conditions(straight_flight.mach, straight_flight.alpha)
    conditions.freestream.dynamic_pressure           = np.array([[q]])
    conditions.freestream.density                    = np.array([[1.225]])
    conditions.freestream.gravity = np.array([[9.81]])
    conditions.aerostructures                        = Data()
    conditions.control_surfaces                      = Data()
    conditions.weights                               = Data(components=Data(mass=Data()))
    jig_VD = generate_vortex_distribution(conditions, analyses.aerodynamics.settings, analyses.vehicle)
    _, structural, history = converge_aeroelastic(conditions, analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, jig_VD, 1e-8, 100)

    direct = structural.main_wing.rotation[0, -1, 1]
    assert abs(tip_twist(model, straight_flight, q) - direct) < 0.02 * abs(direct), (tip_twist(model, straight_flight, q), direct)

    # its early steps, before round-off, shrink by q / q_D, which gives the divergence pressure independently of the model
    contraction = history[3] / history[2]
    assert abs(contraction - 0.5) < 0.02, contraction
    return


def check_solve_flags_dynamic_pressures_above_divergence(model, straight_flight, q_D):
    # the solve never raises; the determinant passes through zero at q_D and the flag follows it
    def solve(q):
        return solve_static_aeroelastic_model(model, straight_flight.mach, q, straight_flight.alpha, load_factor=0.0)
    assert abs(solve(0.0).divergence_determinant - 1.0) < 1e-12
    assert solve(0.99 * q_D).divergence_determinant > 0.0
    assert solve(1.01 * q_D).divergence_determinant < 0.0
    assert solve(0.5 * q_D).within_validated_range
    assert not solve(1.01 * q_D).within_validated_range

    # below divergence, a deflection past the validated ratio is flagged too, and the solution is still returned
    large = solve_static_aeroelastic_model(model, straight_flight.mach, 0.3 * q_D, 4.0 * Units.degrees, load_factor=0.0)
    assert large.divergence_determinant > 0.0
    assert large.main_wing.tip_deflection_ratio > 0.15 and not large.within_validated_range
    assert np.all(np.isfinite(large.main_wing.deflection))
    return


def check_induced_drag_of_the_deformed_wing(model, analyses, straight_flight, q_D):
    # the induced drag of the model is the Trefftz plane of the vortex lattice method with the model's strip loads on
    # the wake trace of the deformed lattice. At 4 degrees, a point of the model's angle of attack table:
    alpha  = 4.0 * Units.degrees
    mach   = straight_flight.mach
    def coupled_iteration(q):
        conditions                                       = aerodynamic_conditions(mach, alpha)
        conditions.freestream.dynamic_pressure           = np.array([[q]])
        conditions.freestream.density                    = np.array([[1.225]])
        conditions.freestream.gravity = np.array([[9.81]])
        conditions.aerostructures                        = Data()
        conditions.control_surfaces                      = Data()
        conditions.weights                               = Data(components=Data(mass=Data()))
        jig_VD = generate_vortex_distribution(conditions, analyses.aerodynamics.settings, analyses.vehicle)
        rigid  = VLM(conditions, analyses.aerodynamics.settings, analyses.vehicle)
        deformed, _, _ = converge_aeroelastic(conditions, analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, jig_VD, 1e-9, 60)
        return rigid.CDrag_induced[0, 0], deformed.CDrag_induced[0, 0]

    # without dynamic pressure the wing is rigid, and the drag is that of the vortex lattice method itself
    q          = 0.1 * q_D
    rigid_drag, deformed_drag = coupled_iteration(q)
    at_rest    = solve_static_aeroelastic_model(model, mach, 0.0, alpha, load_factor=0.0, compute_induced_drag=True)
    assert abs(at_rest.CDrag_induced - rigid_drag) < 1e-10 * rigid_drag and at_rest.CDrag_induced == at_rest.CDrag_induced_rigid

    # at a tenth of the divergence pressure the tip deflects by 8% of the semispan and the lift grows by 9%; the
    # drag is within 1% of the vortex lattice on the rebuilt mesh, and its change from the rigid wing within 3%
    solution   = solve_static_aeroelastic_model(model, mach, q, alpha, load_factor=0.0, compute_induced_drag=True)
    assert 0.07 < solution.main_wing.tip_deflection_ratio < 0.09
    assert abs(solution.CDrag_induced_rigid - rigid_drag) < 1e-10 * rigid_drag
    assert abs(solution.CDrag_induced - deformed_drag) < 0.01 * deformed_drag, (solution.CDrag_induced, deformed_drag)
    increment  = solution.CDrag_induced - solution.CDrag_induced_rigid
    assert abs(increment - (deformed_drag - rigid_drag)) < 0.03 * (deformed_drag - rigid_drag), (increment, deformed_drag - rigid_drag)

    # without the aerodynamic feedback the loads are those of the rigid wing, and so is the drag
    one_way    = solve_static_aeroelastic_model(model, mach, q, alpha, load_factor=0.0, coupled=False, compute_induced_drag=True)
    assert one_way.CDrag_induced == one_way.CDrag_induced_rigid

    # stored values
    assert np.isclose(solution.CDrag_induced_rigid, 0.0040354511230448475, rtol=1e-6), solution.CDrag_induced_rigid
    assert np.isclose(solution.CDrag_induced,       0.004930865038700162,  rtol=1e-6), solution.CDrag_induced
    return


def check_coupled_iteration_does_not_depend_on_its_start(analyses, straight_flight, q_D):
    # the coupled iteration is a fixed point, so it reaches the same solution from the rigid wing and from the
    # deformed shape of a nearby condition, and from its own solution it stops at once
    def conditions_at(alpha):
        conditions                                       = aerodynamic_conditions(straight_flight.mach, alpha)
        conditions.freestream.dynamic_pressure           = np.array([[0.1 * q_D]])
        conditions.freestream.density                    = np.array([[1.225]])
        conditions.freestream.gravity = np.array([[9.81]])
        conditions.aerostructures                        = Data()
        conditions.control_surfaces                      = Data()
        conditions.weights                               = Data(components=Data(mass=Data()))
        return conditions
    def iterate(alpha, start=None):
        return converge_aeroelastic(conditions_at(alpha), analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, jig_VD, 1e-10, 100,
                                    initial_structural_results=start)
    jig_VD = generate_vortex_distribution(conditions_at(0.0), analyses.aerodynamics.settings, analyses.vehicle)

    _, nearby, _                  = iterate(4.0 * Units.degrees)
    cold, cold_structure, history = iterate(4.5 * Units.degrees)
    warm, warm_structure, _       = iterate(4.5 * Units.degrees, start=nearby)
    for field in ('CLift', 'CDrag_induced', 'CM'):
        assert abs(warm[field][0, 0] - cold[field][0, 0]) < 1e-9 * abs(cold[field][0, 0]), field
    assert np.allclose(warm_structure.main_wing.deflection, cold_structure.main_wing.deflection, rtol=1e-9, atol=1e-12)

    _, _, restart = iterate(4.5 * Units.degrees, start=cold_structure)
    assert len(restart) == 1 and len(history) > 5, (len(restart), len(history))
    return


def check_control_points_are_converged_one_by_one(analyses, straight_flight, q_D):
    # two control points of a segment, at 2 and 4 degrees and at different dynamic pressures, converged together,
    # against each converged alone
    alphas    = np.array([[2.0], [4.0]]) * Units.degrees
    pressures = np.array([[0.05], [0.1]]) * q_D
    density   = 1.225
    segment   = RCAIDE.Framework.Mission.Common.Results()
    segment.expand_rows(2, override=False)
    segment.aerodynamics.angles.alpha     = alphas
    segment.freestream.mach_number        = np.ones((2, 1)) * straight_flight.mach
    segment.freestream.density            = np.ones((2, 1)) * density
    segment.freestream.velocity           = np.sqrt(2 * pressures / density)
    segment.freestream.dynamic_pressure   = pressures
    segment.freestream.gravity            = np.ones((2, 1)) * 9.81
    lattice, structure, convergence = converge_aeroelastic_at_control_points(segment, analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, segment)
    assert np.all(convergence.converged) and lattice.CLift.shape == (2, 1) and structure.main_wing.deflection.shape[0] == 2

    for i in range(2):
        conditions                                       = aerodynamic_conditions(straight_flight.mach, alphas[i, 0])
        conditions.freestream.velocity                   = segment.freestream.velocity[i:i + 1]
        conditions.freestream.dynamic_pressure           = pressures[i:i + 1]
        conditions.freestream.density                    = np.array([[density]])
        conditions.freestream.gravity = np.array([[9.81]])
        conditions.aerostructures                        = Data()
        conditions.control_surfaces                      = Data()
        conditions.weights                               = Data(components=Data(mass=Data()))
        jig_VD = generate_vortex_distribution(conditions, analyses.aerodynamics.settings, analyses.vehicle)
        alone, alone_structure, history = converge_aeroelastic(conditions, analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, jig_VD, 1e-8, 100)
        for field in ('CLift', 'CDrag_induced', 'CM'):
            assert abs(lattice[field][i, 0] - alone[field][0, 0]) < 1e-12 * abs(alone[field][0, 0]), (field, i)
        assert np.allclose(structure.main_wing.deflection[i], alone_structure.main_wing.deflection[0], rtol=1e-12, atol=1e-15)
        assert convergence.iterations[i, 0] == len(history)

    # a control point that is not given enough iterations is returned as it stands and flagged, not raised
    _, _, starved = converge_aeroelastic_at_control_points(segment, analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, segment, maximum_iterations=2)
    assert not np.any(starved.converged) and np.all(starved.iterations == 2)
    return


def check_model_linearized_about_a_flight_shape(model, analyses, straight_flight, q_D):
    # the model linearized about the shape the wing takes at 4 degrees and a tenth of the divergence pressure, where
    # the tip is deflected by 8% of the semispan, against the coupled iteration and the model about the undeformed wing
    mach = straight_flight.mach
    def coupled_iteration(alpha, q):
        conditions                             = aerodynamic_conditions(mach, alpha)
        conditions.freestream.dynamic_pressure = np.array([[q]])
        conditions.freestream.density          = np.array([[1.225]])
        conditions.freestream.gravity          = np.array([[9.81]])
        conditions.aerostructures              = Data()
        conditions.control_surfaces            = Data()
        conditions.weights                     = Data(components=Data(mass=Data()))
        jig_VD = generate_vortex_distribution(conditions, analyses.aerodynamics.settings, analyses.vehicle)
        lattice, structure, _ = converge_aeroelastic(conditions, analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, jig_VD, 1e-10, 100)
        return lattice, structure
    def solve(a_model, alpha, q, coupled=True):
        return solve_static_aeroelastic_model(a_model, mach, q, alpha, load_factor=0.0, coupled=coupled, compute_induced_drag=True)

    alpha                = 4.0 * Units.degrees
    lattice, flight_shape = coupled_iteration(alpha, 0.1 * q_D)
    about_flight_shape   = build_static_aeroelastic_model(analyses.vehicle, analyses.aerodynamics.settings, analyses.aerostructures.settings,
                                                          [mach], number_of_stations=8, reference_deformation=flight_shape)

    # at the reference condition it is the coupled solution
    at_reference = solve(about_flight_shape, alpha, 0.1 * q_D)
    assert abs(at_reference.CLift - lattice.CLift[0, 0]) < 1e-8 * lattice.CLift[0, 0]
    assert abs(at_reference.CDrag_induced - lattice.CDrag_induced[0, 0]) < 1e-8 * lattice.CDrag_induced[0, 0]
    assert np.allclose(at_reference.main_wing.deflection, flight_shape.main_wing.deflection[0], rtol=1e-8, atol=1e-12)
    assert at_reference.main_wing.tip_departure_ratio < 1e-9 and 0.08 < at_reference.main_wing.tip_deflection_ratio < 0.09

    # half as much dynamic pressure again moves the tip by 5% of the semispan from the reference: lift and induced
    # drag stay within 0.2% and tip twist within 1.5% of the coupled iteration, where the model about the undeformed
    # wing, 13% from its own reference, is 0.5%, 0.8% and 3.9% off
    lattice, structure = coupled_iteration(alpha, 0.15 * q_D)
    near    = solve(about_flight_shape, alpha, 0.15 * q_D)
    far     = solve(model, alpha, 0.15 * q_D)
    twist   = structure.main_wing.rotation[0, -1, 1]
    assert 0.04 < near.main_wing.tip_departure_ratio < 0.06 and near.within_validated_range
    assert abs(near.CLift - lattice.CLift[0, 0]) < 0.002 * lattice.CLift[0, 0] < abs(far.CLift - lattice.CLift[0, 0])
    assert abs(near.CDrag_induced - lattice.CDrag_induced[0, 0]) < 0.002 * lattice.CDrag_induced[0, 0] < abs(far.CDrag_induced - lattice.CDrag_induced[0, 0])
    assert abs(near.main_wing.rotation[-1, 1] - twist) < 0.015 * abs(twist) < abs(far.main_wing.rotation[-1, 1] - twist)

    # far from the reference shape the solution is still returned, and flagged
    beyond = solve(about_flight_shape, alpha, 0.24 * q_D)
    assert beyond.main_wing.tip_departure_ratio > 0.10 and not beyond.within_validated_range and np.all(np.isfinite(beyond.main_wing.deflection))

    # the one-way response and the rigid-wing coefficients are those of the undeformed wing, whatever the reference
    one_way, one_way_jig = solve(about_flight_shape, alpha, 0.1 * q_D, coupled=False), solve(model, alpha, 0.1 * q_D, coupled=False)
    assert np.allclose(one_way.main_wing.deflection, one_way_jig.main_wing.deflection, rtol=1e-12, atol=1e-15)
    assert one_way.CLift == one_way_jig.CLift and near.CLift_rigid == far.CLift_rigid and near.CDrag_induced_rigid == far.CDrag_induced_rigid

    # stored values
    assert np.isclose(near.CLift,         0.40485179833225643, rtol=1e-6), near.CLift
    assert np.isclose(near.CDrag_induced, 0.0055703731674087474, rtol=1e-6), near.CDrag_induced
    return


if __name__ == '__main__':
    main()
    print('test_static_aeroelastic_model passed')
