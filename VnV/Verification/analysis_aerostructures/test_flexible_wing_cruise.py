# VnV/Verification/analysis_aerostructures/test_flexible_wing_cruise.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                                   import Units, Data
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model  import aerodynamic_conditions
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
# flown on the rigid wing and on the flexible wing with the coupled iteration at every control point (the exact
# path). The flexible segment is checked against coupled solves built by hand from its final state.

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    rigid,    rigid_analyses    = fly_cruise('decoupled')
    flexible, flexible_analyses = fly_cruise('coupled')
    check_flexible_segment_is_the_coupled_solution(flexible, flexible_analyses)
    check_lift_curve_slope_is_that_of_the_flexible_wing(flexible, flexible_analyses)
    check_flexible_wing_against_rigid_wing(rigid, flexible)
    check_stored_values(rigid, flexible)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def fly_cruise(aeroelastic_coupling):
    """Cessna 172 over a 10 nmi cruise at 8,000 ft and 119 kt, two control points, with a coarse lattice and the
    vortex lattice and beam evaluated directly."""
    vehicle = vehicle_setup()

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
    aerodynamics.settings.use_surrogate                = False
    analyses.append(aerodynamics)
    aerostructures   = RCAIDE.Framework.Analyses.Aerostructures.Finite_Element_Analysis()
    aerostructures.settings.discretization       = 20
    aerostructures.settings.use_surrogate        = False
    aerostructures.settings.aeroelastic_coupling = aeroelastic_coupling
    analyses.append(aerostructures)
    analyses.append(RCAIDE.Framework.Analyses.Energy.Energy())
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())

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


def check_stored_values(rigid, flexible):
    r, f = rigid.conditions, flexible.conditions
    values = {'rigid angle of attack [deg]':     np.degrees(r.aerodynamics.angles.alpha[0, 0]),
              'flexible angle of attack [deg]':  np.degrees(f.aerodynamics.angles.alpha[0, 0]),
              'rigid lift-curve slope':          r.static_stability.derivatives.Clift_alpha[0, 0],
              'flexible lift-curve slope':       f.static_stability.derivatives.Clift_alpha[0, 0],
              'rigid induced drag':              r.aerodynamics.coefficients.drag.induced.inviscid[0, 0],
              'flexible induced drag':           f.aerodynamics.coefficients.drag.induced.inviscid[0, 0],
              'rigid tip deflection [m]':        r.aerostructures.main_wing.deflection[0, -1, 2],
              'flexible tip deflection [m]':     f.aerostructures.main_wing.deflection[0, -1, 2]}
    stored = {'rigid angle of attack [deg]':     1.3719985431777197,
              'flexible angle of attack [deg]':  1.2794040072691455,
              'rigid lift-curve slope':          5.385772026747049,
              'flexible lift-curve slope':       5.534300101807559,
              'rigid induced drag':              0.004058526830011396,
              'flexible induced drag':           0.00406383098740153,
              'rigid tip deflection [m]':        0.14397956659647626,
              'flexible tip deflection [m]':     0.1462474088139857}
    for name, value in values.items():
        assert np.isclose(value, stored[name], rtol=1e-5), (name, value, stored[name])
    return


if __name__ == '__main__':
    main()
    print('test_flexible_wing_cruise passed')
