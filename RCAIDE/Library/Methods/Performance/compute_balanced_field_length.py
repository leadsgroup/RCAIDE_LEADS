# compute_balanced_field_length.py
#
# Created: Aug 2026, M. Clarke
# ----------------------------------------------------------------------
#   Imports
# ----------------------------------------------------------------------

# RCAIDE Imports
import RCAIDE
from RCAIDE.Framework.Core import Units, array_namespace
from .compute_take_off_field_length import compute_take_off_field_length, number_of_engines
from .compute_full_throttle_thrust import compute_full_throttle_thrust

# package imports
import numpy as np

# ----------------------------------------------------------------------
#  Compute balanced field length
# ----------------------------------------------------------------------
def compute_balanced_field_length(analyses=None, altitude=0., delta_ISA=0., obstacle_height=35.*Units.ft,
                                    rolling_friction_coefficient=0.025, braking_friction_coefficient=0.4,
                                    recognition_time=2.0, lift_off_speed_ratio=1.1):
    """
    Computes the true balanced field length (BFL): the runway length required to take off and
    clear a specified obstacle when one engine fails at the decision speed V1, where V1 is chosen
    such that the accelerate-stop distance equals the accelerate-go (continued takeoff) distance.

    Parameters
    ----------
    analyses : Analyses
        Container with atmosphere and aerodynamic analyses
    altitude : float, optional
        Airport altitude [m], default 0
    delta_ISA : float, optional
        Temperature offset from ISA conditions [K], default 0
    obstacle_height : float, optional
        Screen height that must be cleared on a continued (one-engine-inoperative) takeoff [m],
        default 35 ft per FAR 25.113
    rolling_friction_coefficient : float, optional
        Ground roll rolling-resistance coefficient (brakes off), default 0.025
    braking_friction_coefficient : float, optional
        Effective braking-resistance coefficient (max braking, brakes on), default 0.4
    recognition_time : float, optional
        Pilot recognition/transition time [s] credited at V1 before deceleration begins during an
        accelerate-stop, default 2.0 s per FAR 25.109(f)
    lift_off_speed_ratio : float, optional
        Ratio of liftoff speed to stall speed (V_LOF/Vs), default 1.1

    Returns
    -------
    results : Conditions
        One row: the airport, and
        field_length : ndarray
            Balanced field length [m]
        decision_speed : ndarray
            Balanced V1 (decision speed) [m/s]
        stall_speed, maximum_lift_coefficient, second_segment_climb_gradient : ndarray
            As compute_take_off_field_length gives them
        converged : ndarray
            False where no decision speed up to the liftoff speed balances the two distances (the decision speed
            is then at an end of its range and the field length is the longer of the two distances), or the climb
            gradient with one engine out is not positive

    Notes
    -----
    Distinct from ``compute_take_off_field_length``, which is a purely empirical (all-engines
    correlation + static second-segment climb-gradient check) estimate that never actually
    accounts for engine-failure ground dynamics. This function instead integrates the point-mass
    ground-roll equations of motion through three flight phases and solves for V1:

    1. All-engines-operating (AEO) ground roll from a standstill to V1.
    2. **Accelerate-go**: one engine fails at V1; ground roll continues on one-engine-inoperative
       (OEI) thrust to liftoff speed, followed by a straight-line OEI climb-out (using the
       second-segment climb gradient from ``compute_take_off_field_length``) to clear the
       obstacle.
    3. **Accelerate-stop**: one engine fails at V1; speed is held for ``recognition_time`` before
       maximum braking is applied, decelerating the aircraft to a stop.

    V1 is found by Newton's method such that the accelerate-go distance equals the accelerate-stop
    distance (both phases start from the identical AEO ground roll, so this is a monotonic,
    well-posed root-finding problem: accelerate-go distance decreases with V1, accelerate-stop
    distance increases with V1). The slope of the balance with V1 is exact, -V1/a at the two ends.

    **Major Assumptions**
        * 1-DOF point-mass ground roll; lift and drag scale with V^2 at a constant ground-attitude
          lift coefficient, set so that lift equals weight exactly at liftoff speed
          (:math:`C_{L,ground} = W / (0.5 \\rho V_{LOF}^2 S)`)
        * Takeoff-configuration lift-to-drag ratio during the ground roll follows the same
          empirical correlation used for the second-segment climb check (Obert's chart, as in
          ``compute_take_off_field_length``)
        * One-engine-inoperative ground thrust is the remaining engines' share of all-engines
          thrust at the same speed, i.e. :math:`T_{OEI} = T_{AEO} \\cdot (N-1)/N`
        * No reverse thrust credit during the accelerate-stop braking phase (brakes/spoilers only)
        * The OEI airborne segment from liftoff to obstacle height is approximated as a straight
          climb at the constant second-segment climb gradient (small-angle approximation)
        * Dry, level, paved runway; no wind

    **Theory**
    Ground-roll equation of motion:

    .. math::
        m \\frac{dV}{dt} = T(V) - D(V) - \\mu (W - L(V))

    with :math:`\\mu = \\mu_{roll}` while accelerating and :math:`\\mu = \\mu_{brake}` while braking.
    Distance is the integral of V / (dV/dt) over speed, by Gauss-Legendre quadrature with 24 points.

    References
    ----------
    [1] Federal Aviation Regulations, Part 25.109 (Accelerate-stop distance), 25.111 (Takeoff
        path), 25.113 (Takeoff distance and takeoff run).
    [2] Raymer, D.P., "Aircraft Design: A Conceptual Approach", AIAA, Ch. 17 (balanced field
        length / accelerate-stop, accelerate-go construction).
    [3] Torenbeek, E., "Synthesis of Subsonic Airplane Design", Ch. 6 (takeoff ground-roll point
        mass equations of motion).

    See Also
    --------
    RCAIDE.Library.Methods.Performance.compute_take_off_field_length
    """
    if analyses is None:
        raise AttributeError('RCAIDE analyses must be defined')

    # ==============================================
    # Stall speed, liftoff speed and second segment climb gradient at the airport
    # ==============================================
    vehicle        = analyses.vehicle
    results        = compute_take_off_field_length(analyses, altitude, delta_ISA)
    xp             = array_namespace(results.stall_speed, results.second_segment_climb_gradient)
    mass           = results.weights.vehicle.mass[0, 0]
    density        = results.freestream.density[0, 0]
    gravity        = results.freestream.gravity[0, 0]
    climb_gradient = results.second_segment_climb_gradient[0, 0]
    reference_area = vehicle.reference_area
    v_lift_off     = lift_off_speed_ratio * results.stall_speed[0, 0]

    # ground-attitude lift coefficient: lift equals weight at liftoff
    cl_ground = mass * gravity / (0.5 * density * v_lift_off ** 2 * reference_area)

    # lift to drag ratio of the takeoff configuration (Obert), as in the second segment climb gradient
    for wing in vehicle.wings:
        if not (isinstance(wing, RCAIDE.Library.Components.Wings.Main_Wing) or
                isinstance(wing, RCAIDE.Library.Components.Wings.Blended_Wing_Body)):
            continue
        aspect_ratio = wing.aspect_ratio
    lift_drag_ratio_ground = -6.464 * cl_ground + 7.264 * aspect_ratio ** 0.5
    drag_area_ground       = cl_ground * reference_area / lift_drag_ratio_ground

    # ==============================================
    # Thrust of all engines against speed, sampled at full throttle
    # ==============================================
    engine_number  = number_of_engines(vehicle)
    speed_samples  = xp.linspace(0.5, v_lift_off * 1.05, 12)
    thrust_samples = xp.stack([xp.linalg.norm(compute_full_throttle_thrust(analyses, altitude, delta_ISA, speed_samples[k])) for k in range(12)])

    # ==============================================
    # Ground roll: acceleration at a speed, and distance as the integral of v / a over speed
    # ==============================================
    nodes, weights = np.polynomial.legendre.leggauss(24)

    def acceleration(v, engines_operating, friction_coefficient):
        thrust = xp.interp(v, speed_samples, thrust_samples) * engines_operating / engine_number
        drag   = drag_area_ground * 0.5 * density * v ** 2
        normal = mass * gravity * (1. - (v / v_lift_off) ** 2)
        return (thrust - drag - friction_coefficient * normal) / mass

    def distance(v_start, v_end, engines_operating, friction_coefficient):
        v = 0.5 * (v_start + v_end) + 0.5 * (v_end - v_start) * nodes
        return 0.5 * (v_end - v_start) * xp.sum(weights * v / acceleration(v, engines_operating, friction_coefficient))

    # ==============================================
    # Decision speed: accelerate-go distance equals accelerate-stop distance
    # ==============================================
    # the roll to V1 on all engines is in both distances, so the balance is of what follows the failure
    climb_out_distance = obstacle_height / climb_gradient
    decision_speed     = 0.9 * v_lift_off
    for iteration in range(15):
        go_after_failure   = distance(decision_speed, v_lift_off, engine_number - 1, rolling_friction_coefficient) + climb_out_distance
        stop_after_failure = decision_speed * recognition_time + distance(decision_speed, 0., 0, braking_friction_coefficient)
        residual           = go_after_failure - stop_after_failure
        slope              = -decision_speed / acceleration(decision_speed, engine_number - 1, rolling_friction_coefficient) \
                             - recognition_time + decision_speed / acceleration(decision_speed, 0, braking_friction_coefficient)
        decision_speed     = xp.clip(decision_speed - residual / slope, 0.01 * v_lift_off, v_lift_off)

    go_after_failure   = distance(decision_speed, v_lift_off, engine_number - 1, rolling_friction_coefficient) + climb_out_distance
    stop_after_failure = decision_speed * recognition_time + distance(decision_speed, 0., 0, braking_friction_coefficient)
    roll_to_decision   = distance(0., decision_speed, engine_number, rolling_friction_coefficient)

    # without a balance the decision speed is at an end of its range and the longer distance is the field length
    results.field_length   = xp.reshape(roll_to_decision + xp.maximum(go_after_failure, stop_after_failure), (1, 1))
    results.decision_speed = xp.reshape(decision_speed, (1, 1))
    results.converged      = xp.reshape((xp.abs(go_after_failure - stop_after_failure) < 1e-6) & (climb_gradient > 0), (1, 1))
    return results
