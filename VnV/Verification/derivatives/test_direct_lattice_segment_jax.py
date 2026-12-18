# VnV/Verification/derivatives/test_direct_lattice_segment_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A segment that solves the vortex lattice directly (use_surrogate = False), compiled. The lattice is generated
    # from the vehicle inside the compiled residual, so the residual follows a change of the aircraft. A Cessna 172
    # cruise is solved with the compiled Jacobian and with the finite-difference Jacobian on NumPy: the two must
    # agree and equal stored values. The derivative of the converged unknowns with the twist, the aspect ratio and
    # the sweep of the main wing, from the compiled residual without solving again, is compared with the mission
    # solved again at the moved designs.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Vehicles")))

    mission = build_mission({}, 'compiled')
    mission.evaluate()
    check_compiled_solution(mission, tolerance=1e-9)
    # the solved-again difference approaches the compiled value as step**2: 1.2e-3, 1.2e-5 and 1.2e-7 for the
    # twist at steps of 1e-2, 1e-3 and 1e-4 rad
    check_design_derivative(mission, 'wing_twist',        step=1e-4, tolerance=1e-6)
    check_design_derivative(mission, 'wing_aspect_ratio', step=1e-4, tolerance=1e-6)
    check_design_derivative(mission, 'wing_sweep',        step=1e-4, tolerance=1e-6)

    print('test_direct_lattice_segment_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_compiled_solution(mission, tolerance):
    reference = build_mission({}, 'finite_difference')
    reference.evaluate()
    values    = solution(mission)
    expected  = solution(reference)
    error     = np.max(np.abs(values - expected) / np.abs(expected))
    print(f"  compiled against finite-difference Jacobian: largest relative difference {error:.1e}")
    assert mission.segments.cruise.converged and reference.segments.cruise.converged
    assert error <= tolerance

    # angle of attack, lift coefficient, drag coefficient and lift-curve slope at the first control point
    stored = np.array([0.023945891911016592, 0.3878171419718143, 0.03131531335541825, 5.385772026747053])
    print("  solution:", [repr(float(value)) for value in values])
    assert np.max(np.abs(values - stored) / np.abs(stored)) <= 1e-8
    return


def check_design_derivative(mission, parameter, step, tolerance):
    from RCAIDE.Library.Mission.Solver.mission_derivative import mission_derivative
    from RCAIDE.Library.Mission.Solver.compiled_residual  import unknowns_vector

    # without solving again: the mission built at the two moved designs, not solved
    derivative = mission_derivative(mission, build_mission({parameter: step}, 'compiled'), step, build_mission({parameter: -step}, 'compiled'))
    computed   = np.asarray(derivative[0].unknowns)

    # central difference of the mission solved at the two moved designs
    unknowns = []
    for move in (step, -step):
        moved = build_mission({parameter: move}, 'compiled')
        moved.evaluate()
        assert moved.segments.cruise.converged
        unknowns.append(np.asarray(unknowns_vector(moved.segments.cruise.state.unknowns)))
    expected = (unknowns[0] - unknowns[1]) / (2 * step)

    error = np.max(np.abs(computed - expected) / np.abs(expected))
    print(f"  d(unknowns)/d({parameter}): compiled {computed}, solved again {expected}, largest relative difference {error:.1e}")
    assert error <= tolerance
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Mission
# ----------------------------------------------------------------------------------------------------------------------
def solution(mission):
    conditions = mission.segments.cruise.conditions
    return np.array([float(conditions.aerodynamics.angles.alpha[0, 0]),
                     float(conditions.aerodynamics.coefficients.lift.total[0, 0]),
                     float(conditions.aerodynamics.coefficients.drag.total[0, 0]),
                     float(conditions.static_stability.derivatives.Clift_alpha[0, 0])])


def build_mission(design, jacobian):
    """A 10 nmi cruise of the Cessna 172 at 8,000 ft and 119 kt with a coarse lattice solved directly. The design
    moves the twist (wing_twist, rad) and the quarter-chord sweep (wing_sweep, rad) of the main wing and scales its
    aspect ratio at fixed area (wing_aspect_ratio, fraction)."""
    from Cessna_172 import vehicle_setup

    vehicle = vehicle_setup()
    wing    = vehicle.wings.main_wing
    wing.twists.root          = wing.twists.root + design.get('wing_twist', 0.)
    wing.twists.tip           = wing.twists.tip  + design.get('wing_twist', 0.)
    wing.aspect_ratio         = wing.aspect_ratio * (1. + design.get('wing_aspect_ratio', 0.))
    wing.sweeps.quarter_chord = wing.sweeps.quarter_chord + design.get('wing_sweep', 0.)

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
    analyses.append(RCAIDE.Framework.Analyses.Energy.Energy())
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())

    mission      = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag  = 'mission'
    Segments     = RCAIDE.Framework.Mission.Segments
    base_segment = Segments.Segment()
    base_segment.state.numerics.number_of_control_points = 2
    base_segment.state.numerics.mission_solver.jacobian  = jacobian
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
    return mission


if __name__ == '__main__':
    main()
