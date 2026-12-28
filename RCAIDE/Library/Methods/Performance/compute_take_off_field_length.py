# compute_take_off_field_length.py 
#
# Created: Apr 2025, M. Clarke  
# ----------------------------------------------------------------------
#   Imports
# ----------------------------------------------------------------------

# RCAIDE Imports
import RCAIDE
from RCAIDE.Framework.Core import Units, array_namespace
from RCAIDE.Library.Methods.Aerodynamics.Common.Drag.windmilling_drag import windmilling_drag
from RCAIDE.Library.Methods.Aerodynamics.Common.Drag.asymmetry_drag import asymmetry_drag
from RCAIDE.Library.Methods.Performance.compute_stall_speed import compute_stall_speed
from RCAIDE.Library.Methods.Performance.compute_full_throttle_thrust import compute_full_throttle_thrust


# ----------------------------------------------------------------------
#  Compute field length required for takeoff
# ----------------------------------------------------------------------
def compute_take_off_field_length(analyses=None,altitude = 0, delta_ISA = 0):
    r"""
    Computes the takeoff field length and the second segment climb gradient for a given vehicle configuration.

    Parameters
    ----------
    vehicle : Vehicle
        The vehicle instance containing:
            - mass_properties.takeoff : float
                Takeoff weight [kg]
            - reference_area : float
                Wing reference area [m²]
            - V2_VS_ratio : float, optional
                Ratio of V2 to the 1-g reference stall speed; 1.13 by default, the minimum of 14 CFR 25.107(b)(1)
                for two- and three-engine turbopropeller and reciprocating airplanes and for turbojet airplanes
                without provisions that reduce the power-on stall speed with one engine out ((b)(2) gives 1.08 for
                the others)
            - networks.*.number_of_engines : int
                Number of engines per network
    analyses : Analyses
        Container with atmosphere and aerodynamic analyses
    altitude : float, optional
        Airport altitude [m], default 0
    delta_ISA : float, optional
        Temperature offset from ISA conditions [K], default 0

    Returns
    -------
    results : Conditions
        One row: the airport, the aircraft at its takeoff safety speed V2, and
        field_length : ndarray
            Required takeoff field length [m]
        second_segment_climb_gradient : ndarray
            Climb gradient with one engine out [unitless]
        stall_speed, maximum_lift_coefficient : ndarray
            Stall speed [m/s] and maximum lift coefficient of the configuration

    Notes
    -----
    The takeoff field length is computed using empirical correlations:
    .. math::
        TOFL = k_0 + k_1(V_2^2/T/W) + k_2(V_2^2/T/W)^2

    where k₀, k₁, k₂ depend on number of engines:
        * 2 engines: [857.4, 2.476, 0.00014]
        * 3 engines: [667.9, 2.343, 0.000093]
        * 4 engines: [486.7, 2.282, 0.0000705]

    The thrust of the index is that of all engines at full throttle at 0.7 V2 at the airport, and the thrust of the
    climb gradient that at V2 at the airport, as in SUAVE's estimate_take_off_field_length, which gives [1] as its
    source. The page of [1] could not be read (2026-12), so the thrust condition is checked against that code only.

    **Major Assumptions**
        * V2 is the vehicle's V2_VS_ratio times the 1-g stall speed
        * No wind conditions
        * Dry runway surface
        * For second segment climb:
            - One engine inoperative
            - Only validated for two-engine aircraft

    **Theory**
    Second segment climb gradient is computed as:

    .. math::
        \gamma = T/W - 1/L/D

    where L/D includes effects of:
        * Windmilling drag
        * Asymmetric drag
        * High-lift device drag

    References
    ----------
    [1] Stanford University AA241 Aircraft Design Course Notes http://adg.stanford.edu/aa241/AircraftDesign.html

    See Also
    --------
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.windmilling_drag
    RCAIDE.Library.Methods.Aerodynamics.Common.Drag.asymmetry_drag
    """  
    if analyses is None:
        raise AttributeError('RCAIDE analyses must be defined')

    # ----------------------------------------------
    # Stall speed and takeoff safety speed at the airport
    # ----------------------------------------------
    vehicle                  = analyses.vehicle
    weight                   = vehicle.mass_properties.takeoff
    V2_VS_ratio              = vehicle.flight_envelope.V2_VS_ratio
    results                  = compute_stall_speed(analyses, altitude, delta_ISA, weight)
    maximum_lift_coefficient = results.maximum_lift_coefficient
    density                  = results.freestream.density
    gravity                  = results.freestream.gravity
    V2_speed                 = V2_VS_ratio * results.stall_speed

    # ----------------------------------------------
    # Takeoff field length, from the thrust of all engines at 0.7 V2 at the airport
    # ----------------------------------------------
    engine_number     = number_of_engines(vehicle)
    takeoff_constants = take_off_correlation_constants(engine_number)
    thrust            = compute_full_throttle_thrust(analyses, altitude, delta_ISA, 0.7 * V2_speed[0, 0])

    # takeoff index, V2^2 / (T/W)
    takeoff_index        = V2_speed**2. / (thrust[0, 0] / weight)
    takeoff_field_length = (takeoff_constants[0] + takeoff_constants[1] * takeoff_index + takeoff_constants[2] * takeoff_index**2) * Units.ft

    # ----------------------------------------------
    # Second segment climb gradient: one engine out, at V2 at the airport
    # ----------------------------------------------
    state                                        = RCAIDE.Framework.Mission.Common.State()
    state.conditions                             = RCAIDE.Framework.Mission.Common.Results()
    state.conditions.freestream.dynamic_pressure = 0.5 * density * V2_speed**2

    for network in vehicle.networks:
        for propulsor in network.propulsors:
            engine_out_location = propulsor.origin[0][1]

    thrust_at_V2          = compute_full_throttle_thrust(analyses, altitude, delta_ISA, V2_speed[0, 0])
    xp                    = array_namespace(thrust_at_V2)
    single_engine_thrust  = xp.linalg.norm(thrust_at_V2) / engine_number
    thrust_one_engine_out = thrust_at_V2[:, 0:1] * (engine_number - 1) / engine_number

    windmilling_drag_coefficient = windmilling_drag(vehicle, state)
    asymmetry_drag_coefficient   = asymmetry_drag(state, vehicle, engine_out_location, single_engine_thrust, windmilling_drag_coefficient)

    # lift to drag ratio at V2 with all engines, then with the drag of the failed engine
    clv2            = maximum_lift_coefficient / V2_VS_ratio**2
    l_over_d        = compute_2ndseg_lift_drag_ratio(maximum_lift_coefficient, vehicle)
    cdv2            = clv2 / l_over_d + asymmetry_drag_coefficient + windmilling_drag_coefficient
    l_over_d_v2     = clv2 / cdv2

    results.freestream.velocity           = V2_speed
    results.field_length                  = takeoff_field_length
    results.second_segment_climb_gradient = thrust_one_engine_out / (weight * gravity) - 1. / l_over_d_v2
    return results


def number_of_engines(vehicle):
    """The number of propulsors of the vehicle's networks."""
    engine_number = 0
    for network in vehicle.networks:
        engine_number += len(network.propulsors)
    if engine_number == 0:
        raise ValueError("No engine found in the vehicle")
    return engine_number


def take_off_correlation_constants(engine_number):
    """
    The constants k0, k1, k2 of the takeoff field length correlation, TOFL [ft] = k0 + k1 index + k2 index^2 with
    index = V2^2 / (T/W), for the number of engines of the aircraft.
    """
    if engine_number == 3:
        takeoff_constants = [667.9, 2.343, 0.000093]
    elif engine_number >= 4:
        takeoff_constants = [486.7, 2.282, 0.0000705]
        if engine_number > 4:
            print('The vehicle has more than 4 engines. Using 4 engine correlation. Result may not be correct.')
    else:
        takeoff_constants = [857.4, 2.476, 0.00014]
        if engine_number != 2:
            print('Incorrect number of engines: {0:.1f}. Using twin engine correlation.'.format(engine_number))
    return takeoff_constants


def compute_2ndseg_lift_drag_ratio(maximum_lift_coefficient, vehicle):
    """
    Estimates the lift to drag ratio of the second segment climb with all engines operating.

    Parameters
    ----------
    maximum_lift_coefficient : ndarray
        Maximum lift coefficient of the takeoff configuration [unitless]
    vehicle : Vehicle
        The configuration: flight_envelope.V2_VS_ratio and the aspect ratio of its main wing

    Returns
    -------
    lift_drag_ratio : ndarray
        Lift to drag ratio at V2 [unitless]

    References
    ----------
    [1] Obert, E., "Aerodynamic Design of Transport Aircraft", Fig. 27.34
    """
    for wing in vehicle.wings:
        if not (isinstance(wing,RCAIDE.Library.Components.Wings.Main_Wing) or isinstance(wing,RCAIDE.Library.Components.Wings.Blended_Wing_Body)): continue
        aspect_ratio = wing.aspect_ratio

    lift_coefficient = maximum_lift_coefficient / (vehicle.flight_envelope.V2_VS_ratio ** 2)
    lift_drag_ratio  = -6.464 * lift_coefficient + 7.264 * aspect_ratio ** 0.5
    return lift_drag_ratio
