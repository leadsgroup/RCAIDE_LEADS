# VnV/Verification/analysis_aerostructures/test_flexible_wing_cruise.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                                   import Units, Data
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model  import aerodynamic_conditions, solve_static_aeroelastic_model
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM                           import VLM
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.evaluate_VLM                  import evaluate_no_surrogate
from RCAIDE.Library.Mission.Common.Pre_Process                                               import geometry_preprocess_routine
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.converge_aeroelastic       import converge_aeroelastic
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution  import generate_vortex_distribution

import numpy as np
import sys
import os

base_dir      = os.path.dirname(os.path.abspath(__file__))
vehicles_path = os.path.abspath(os.path.join(base_dir, "..", "..", "Vehicles"))
if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)

from Cessna_172 import vehicle_setup

# One cruise segment of the Cessna 172, with its wing box thinned so that the tip deflects by 2.6% of the semispan,
# flown on the rigid wing, on the flexible wing with the coupled iteration at every control point (the exact path)
# and on the flexible wing of the reduced-order model. The exact segment is checked against coupled solves built by
# hand from its final state, and the reduced-order segment against direct solves of its model and against the
# exact segment.

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    rigid,    rigid_analyses    = fly_cruise('decoupled')
    flexible, flexible_analyses = fly_cruise('coupled')
    check_flexible_segment_is_the_coupled_solution(flexible, flexible_analyses)
    check_lift_curve_slope_is_that_of_the_flexible_wing(flexible, flexible_analyses)
    check_flexible_wing_against_rigid_wing(rigid, flexible)
    reduced, reduced_analyses   = fly_cruise('coupled', use_reduced_order_model=True)
    check_reduced_order_segment_is_the_model_solution(reduced, reduced_analyses)
    check_reduced_order_model_against_exact_path(rigid, flexible, reduced)
    check_stored_values(rigid, flexible, reduced)
    check_exact_path_switches_the_surrogates_off_outside_a_mission()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def build_analyses(aeroelastic_coupling, use_reduced_order_model=False):
    """Analyses of the Cessna 172 with a coarse lattice and the vortex lattice evaluated directly. The structure is
    the beam solved directly, or the reduced-order model built at the cruise Mach number."""
    vehicle = vehicle_setup()

    # the exact flexible wing keeps the default surrogates switched on here: the mission switches them off itself
    exact   = aeroelastic_coupling == 'coupled' and not use_reduced_order_model

    # a wing box of 0.5 mm skins and webs without stringers, so the wing is flexible enough to show the coupling
    structure                                        = vehicle.wings.main_wing.structural
    structure.top_skin.thickness                     = 0.0005
    structure.bottom_skin.thickness                  = 0.0005
    structure.top_skin.stringer_smeared_thickness    = 0.0
    structure.bottom_skin.stringer_smeared_thickness = 0.0
    structure.front_spar.web_thickness               = 0.0005
    structure.rear_spar.web_thickness                = 0.0005

    configuration     = RCAIDE.Library.Components.Configs.Config(vehicle)
    configuration.tag = 'base'

    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = configuration
    analyses.append(RCAIDE.Framework.Analyses.Geometry.Geometry())
    weights          = RCAIDE.Framework.Analyses.Weights.Conventional_General_Aviation()
    weights.method   = 'Raymer'
    analyses.append(weights)
    aerodynamics     = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings.number_of_spanwise_vortices  = 6
    aerodynamics.settings.number_of_chordwise_vortices = 2
    aerodynamics.settings.use_surrogate                = exact
    analyses.append(aerodynamics)
    aerostructures   = RCAIDE.Framework.Analyses.Aerostructures.Finite_Element_Analysis()
    aerostructures.settings.discretization       = 20
    aerostructures.settings.use_surrogate        = exact
    aerostructures.settings.aeroelastic_coupling = aeroelastic_coupling
    aerostructures.settings.use_reduced_order_model                = use_reduced_order_model
    aerostructures.settings.reduced_order_model.mach_numbers       = np.array([0.185])
    aerostructures.settings.reduced_order_model.angles_of_attack   = np.array([0.0, 2.0, 4.0]) * Units.degrees
    aerostructures.settings.reduced_order_model.number_of_stations = 6
    analyses.append(aerostructures)
    analyses.append(RCAIDE.Framework.Analyses.Energy.Energy())
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())
    return analyses


def fly_cruise(aeroelastic_coupling, use_reduced_order_model=False):
    """The analyses of build_analyses over a 10 nmi cruise at 8,000 ft and 119 kt, with two control points."""
    analyses = build_analyses(aeroelastic_coupling, use_reduced_order_model)
    vehicle  = analyses.vehicle

    mission      = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag  = 'mission'
    Segments     = RCAIDE.Framework.Mission.Segments
    base_segment = Segments.Segment()
    base_segment.state.numerics.number_of_control_points = 2
    segment      = Segments.Cruise.Constant_Speed_Constant_Altitude(base_segment)
    segment.tag  = 'cruise'
    segment.analyses.extend(analyses)
    segment.altitude                                                = 8000. * Units.feet
    segment.air_speed                                               = 119.  * Units.knots
    segment.distance                                                = 10.   * Units.nautical_mile
    segment.flight_dynamics.force_x                                 = True
    segment.flight_dynamics.force_z                                 = True
    segment.assigned_control_variables.throttle.active              = True
    segment.assigned_control_variables.throttle.assigned_propulsors = [[propulsor.tag for network in vehicle.networks for propulsor in network.propulsors]]
    segment.assigned_control_variables.pitch_angle.active           = True
    mission.append_segment(segment)

    results = mission.evaluate()
    cruise  = results.segments.cruise
    assert cruise.converged
    return cruise, cruise.analyses


def coupled_solve(segment, analyses, i, alpha):
    """The coupled iteration at control point i of the segment and at the angle of attack alpha, on conditions
    written here from the segment's freestream and the masses on board."""
    flight                                 = segment.conditions
    conditions                             = aerodynamic_conditions(flight.freestream.mach_number[i, 0], alpha)
    conditions.freestream.velocity         = flight.freestream.velocity[i:i + 1]
    conditions.freestream.density          = flight.freestream.density[i:i + 1]
    conditions.freestream.dynamic_pressure = flight.freestream.dynamic_pressure[i:i + 1]
    conditions.freestream.gravity          = flight.freestream.gravity[i:i + 1]
    conditions.energy                      = flight.energy
    conditions.aerostructures              = Data()
    conditions.weights                     = Data(components=Data(mass=Data()))
    for tag, mass in flight.weights.components.mass.items():
        conditions.weights.components.mass[tag] = mass[i:i + 1]
    jig_VD = generate_vortex_distribution(conditions, analyses.aerodynamics.settings, analyses.vehicle)
    lattice, structure, history = converge_aeroelastic(conditions, analyses.aerodynamics.settings, analyses.vehicle, analyses.aerostructures, jig_VD, 1e-8, 100)
    assert history[-1] < 1e-8
    return lattice, structure

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_flexible_segment_is_the_coupled_solution(flexible, analyses):
    # at the angle of attack the segment converged to, the lift, induced drag and structure it holds are those of
    # the coupled iteration at each control point, and every point is flagged as converged
    flight = flexible.conditions
    assert not analyses.aerodynamics.settings.use_surrogate and not analyses.aerostructures.settings.use_surrogate
    assert np.all(flight.aerostructures.convergence.converged)
    for i in range(2):
        lattice, structure = coupled_solve(flexible, analyses, i, flight.aerodynamics.angles.alpha[i, 0])
        assert abs(flight.aerodynamics.coefficients.lift.inviscid.total[i, 0] - lattice.CLift[0, 0]) < 1e-7 * lattice.CLift[0, 0]
        assert abs(flight.aerodynamics.coefficients.drag.induced.inviscid[i, 0] - lattice.CDrag_induced[0, 0]) < 1e-7 * lattice.CDrag_induced[0, 0]
        for tag in ('main_wing', 'horizontal_stabilizer'):
            assert np.allclose(flight.aerostructures[tag].deflection[i], structure[tag].deflection[0], rtol=1e-6, atol=1e-10), tag
            assert np.allclose(flight.aerostructures[tag].margin_of_safety[i], structure[tag].margin_of_safety[0], rtol=1e-6), tag
    return


def check_lift_curve_slope_is_that_of_the_flexible_wing(flexible, analyses):
    # the stability derivatives are differences of coupled solves too: the lift-curve slope the segment holds is the
    # central difference of the coupled lift about the flight angle of attack
    flight = flexible.conditions
    step   = analyses.aerodynamics.training.reference_angle_perturbation
    for i in range(2):
        alpha    = flight.aerodynamics.angles.alpha[i, 0]
        above, _ = coupled_solve(flexible, analyses, i, alpha + step)
        below, _ = coupled_solve(flexible, analyses, i, alpha - step)
        slope    = (above.CLift[0, 0] - below.CLift[0, 0]) / (2 * step)
        assert abs(flight.static_stability.derivatives.Clift_alpha[i, 0] - slope) < 1e-6 * slope, (flight.static_stability.derivatives.Clift_alpha[i, 0], slope)
    return


def check_flexible_wing_against_rigid_wing(rigid, flexible):
    # the wing box is behind the aerodynamic center, so bending twists the wing nose up: the flexible wing has the
    # steeper lift curve, trims at a lower angle of attack and deflects more than under the rigid-wing loads
    r, f = rigid.conditions, flexible.conditions
    assert 'convergence' not in r.aerostructures
    assert np.all(f.static_stability.derivatives.Clift_alpha > 1.02 * r.static_stability.derivatives.Clift_alpha)
    assert np.all(f.aerodynamics.angles.alpha < r.aerodynamics.angles.alpha - 0.05 * Units.degrees)
    assert np.all(f.aerostructures.main_wing.deflection[:, -1, 2] > 1.01 * r.aerostructures.main_wing.deflection[:, -1, 2])

    # both carry the weight of the aircraft
    assert np.allclose(f.aerodynamics.coefficients.lift.total, r.aerodynamics.coefficients.lift.total, rtol=1e-3)
    return


def check_reduced_order_segment_is_the_model_solution(reduced, analyses):
    # at the angle of attack the segment converged to, the inviscid lift, induced drag and pitching moment it holds
    # are those of the rigid lattice plus the increments of a direct solve of the model, and the structure is that
    # solve; the lift-curve slope is the rigid one plus the central difference of the lift increment
    flight = reduced.conditions
    model  = analyses.aerostructures.static_aeroelastic_model
    step   = analyses.aerodynamics.training.reference_angle_perturbation
    tanks  = [tag for tag in flight.energy.sources.keys() if 'fuel_mass' in flight.energy.sources[tag]]
    assert np.all(flight.aerostructures.within_validated_range)
    for i in range(2):
        alpha, mach = flight.aerodynamics.angles.alpha[i, 0], flight.freestream.mach_number[i, 0]
        fuel        = {tank: flight.energy.sources[tank].fuel_mass[i, 0] for tank in tanks}
        solutions   = []
        lattices    = []
        for angle in (alpha, alpha + step, alpha - step):
            solutions.append(solve_static_aeroelastic_model(model, mach, flight.freestream.dynamic_pressure[i, 0], angle, load_factor=flight.aerostructures.load_factor[i, 0],
                                                            gravity=flight.freestream.gravity[i, 0], fuel_masses=fuel, coupled=True, compute_induced_drag=True))
            lattices.append(VLM(aerodynamic_conditions(mach, angle), analyses.aerodynamics.settings, analyses.vehicle))
        solution, rigid = solutions[0], lattices[0]
        lift   = rigid.CLift[0, 0] + solution.CLift - solution.CLift_rigid
        drag   = rigid.CDrag_induced[0, 0] + solution.CDrag_induced - solution.CDrag_induced_rigid
        moment = rigid.CM[0, 0] + solution.CM - solution.CM_rigid
        slope  = (lattices[1].CLift[0, 0] - lattices[2].CLift[0, 0] + (solutions[1].CLift - solutions[1].CLift_rigid) - (solutions[2].CLift - solutions[2].CLift_rigid)) / (2 * step)
        assert abs(flight.aerodynamics.coefficients.lift.inviscid.total[i, 0] - lift) < 1e-7 * lift
        assert abs(flight.aerodynamics.coefficients.drag.induced.inviscid[i, 0] - drag) < 1e-7 * drag
        assert abs(flight.static_stability.coefficients.M[i, 0] - moment) < 1e-7 * abs(moment)
        # the lift by span station, which the transonic wave drag reads, carries the model's change of each strip
        spanwise = rigid.sectional_CLift[0] + solution.sectional_CLift - solution.sectional_CLift_rigid
        assert np.allclose(flight.aerodynamics.coefficients.lift.spanwise[i], spanwise, rtol=1e-6, atol=1e-9)
        assert np.max(np.abs(solution.sectional_CLift - solution.sectional_CLift_rigid)) > 1e-4
        assert abs(flight.static_stability.derivatives.Clift_alpha[i, 0] - slope) < 1e-6 * slope, (flight.static_stability.derivatives.Clift_alpha[i, 0], slope)
        for tag in ('main_wing', 'horizontal_stabilizer'):
            assert np.allclose(flight.aerostructures[tag].deflection[i], solution[tag].deflection, rtol=1e-10, atol=1e-14), tag
            assert np.allclose(flight.aerostructures[tag].margin_of_safety[i], solution[tag].margin_of_safety, rtol=1e-10), tag
    return


def check_reduced_order_model_against_exact_path(rigid, flexible, reduced):
    # the reduced-order model is the ballpark tool and the coupled iteration the reference: at this tip deflection of
    # 2.6% of the semispan it recovers the change of the trim angle from the rigid wing within 1%, and the lift-curve
    # slope, induced drag and tip deflection of the exact segment within 0.1%
    r, f, m = rigid.conditions, flexible.conditions, reduced.conditions
    change_exact   = f.aerodynamics.angles.alpha - r.aerodynamics.angles.alpha
    change_reduced = m.aerodynamics.angles.alpha - r.aerodynamics.angles.alpha
    assert np.allclose(change_reduced, change_exact, rtol=1e-2), (change_reduced, change_exact)
    assert np.allclose(m.static_stability.derivatives.Clift_alpha, f.static_stability.derivatives.Clift_alpha, rtol=1e-3)
    assert np.allclose(m.aerodynamics.coefficients.drag.induced.inviscid, f.aerodynamics.coefficients.drag.induced.inviscid, rtol=1e-3)
    assert np.allclose(m.aerostructures.main_wing.deflection[:, -1, 2], f.aerostructures.main_wing.deflection[:, -1, 2], rtol=1e-3)
    return


def check_exact_path_switches_the_surrogates_off_outside_a_mission():
    # the flexible segment above flew with the default surrogate settings and the mission switched them off (see
    # check_flexible_segment_is_the_coupled_solution). Initialized by hand, the aerostructures analysis does the
    # same to itself and to the vortex lattice; with the reduced-order model it leaves the vortex lattice as set
    analyses = build_analyses('coupled')
    assert analyses.aerodynamics.settings.use_surrogate and analyses.aerostructures.settings.use_surrogate
    geometry_preprocess_routine(analyses)
    analyses.aerostructures.initialize(analyses.vehicle, analyses.aerodynamics)
    assert not analyses.aerodynamics.settings.use_surrogate and not analyses.aerostructures.settings.use_surrogate
    assert analyses.aerodynamics.process.compute.lift.inviscid_wings is evaluate_no_surrogate

    analyses = build_analyses('coupled', use_reduced_order_model=True)
    analyses.aerodynamics.settings.use_surrogate = True
    geometry_preprocess_routine(analyses)
    analyses.aerostructures.initialize(analyses.vehicle, analyses.aerodynamics)
    assert analyses.aerodynamics.settings.use_surrogate
    return


def check_stored_values(rigid, flexible, reduced):
    r, f, m = rigid.conditions, flexible.conditions, reduced.conditions
    values = {'rigid angle of attack [deg]':     np.degrees(r.aerodynamics.angles.alpha[0, 0]),
              'flexible angle of attack [deg]':  np.degrees(f.aerodynamics.angles.alpha[0, 0]),
              'rigid lift-curve slope':          r.static_stability.derivatives.Clift_alpha[0, 0],
              'flexible lift-curve slope':       f.static_stability.derivatives.Clift_alpha[0, 0],
              'rigid induced drag':              r.aerodynamics.coefficients.drag.induced.inviscid[0, 0],
              'flexible induced drag':           f.aerodynamics.coefficients.drag.induced.inviscid[0, 0],
              'rigid tip deflection [m]':        r.aerostructures.main_wing.deflection[0, -1, 2],
              'flexible tip deflection [m]':     f.aerostructures.main_wing.deflection[0, -1, 2],
              'reduced angle of attack [deg]':   np.degrees(m.aerodynamics.angles.alpha[0, 0]),
              'reduced lift-curve slope':        m.static_stability.derivatives.Clift_alpha[0, 0],
              'reduced induced drag':            m.aerodynamics.coefficients.drag.induced.inviscid[0, 0],
              'reduced tip deflection [m]':      m.aerostructures.main_wing.deflection[0, -1, 2]}
    stored = {'rigid angle of attack [deg]':     1.3719985431777197,
              'flexible angle of attack [deg]':  1.2804391484309285,
              'rigid lift-curve slope':          5.385772026747049,
              'flexible lift-curve slope':       5.534258484141074,
              'rigid induced drag':              0.004058526830011396,
              'flexible induced drag':           0.004063787501696427,
              'rigid tip deflection [m]':        0.14348633203086592,
              'flexible tip deflection [m]':     0.14573584815486093,
              'reduced angle of attack [deg]':   1.2799948671656336,
              'reduced lift-curve slope':        5.536336050746524,
              'reduced induced drag':            0.004066093452114618,
              'reduced tip deflection [m]':      0.14568161753388556}
    for name, value in values.items():
        assert np.isclose(value, stored[name], rtol=1e-5), (name, value, stored[name])
    return


if __name__ == '__main__':
    main()
    print('test_flexible_wing_cruise passed')
