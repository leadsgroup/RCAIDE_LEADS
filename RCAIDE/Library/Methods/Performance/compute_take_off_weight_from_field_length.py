# RCAIDE/Library/Methods/Performance/compute_take_off_weight_from_field_length.py

# Created: Apr 2025, M. Clarke  
# ----------------------------------------------------------------------
#   Imports
# ----------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core import Units, array_namespace
from RCAIDE.Library.Methods.Performance.compute_maximum_lift_coefficient import compute_maximum_lift_coefficient
from RCAIDE.Library.Methods.Performance.compute_full_throttle_thrust import compute_full_throttle_thrust
from RCAIDE.Library.Methods.Performance.compute_take_off_field_length import number_of_engines, take_off_correlation_constants

# ----------------------------------------------------------------------
#  Find Takeoff Weight Given TOFL
# ----------------------------------------------------------------------
def compute_take_off_weight_from_field_length(analyses=None,target_tofl=0.0,altitude = 0, delta_ISA = 0):
    r"""
    Estimates the maximum allowable takeoff weight for a given takeoff field length requirement.

    Parameters
    ----------
    analyses : Analyses
        Analyses of the takeoff configuration, with the atmosphere and the aerodynamics. Their vehicle's maximum
        takeoff mass starts the iteration.
    target_tofl : float or ndarray
        Target takeoff field length(s) [m]
    altitude : float, optional
        Airport altitude [m], default 0
    delta_ISA : float, optional
        Temperature offset from ISA conditions [K], default 0

    Returns
    -------
    results : Conditions
        One row for each field length asked for: the airport, and
        takeoff_weight : ndarray
            Maximum allowable takeoff weight for the field length [kg]
        field_length : ndarray
            The field length asked for [m]

    Notes
    -----
    The takeoff field length correlation of compute_take_off_field_length is inverted:
        1. The index of the correlation at the field length is the root of its quadratic
        2. With V2^2 proportional to the weight, index = c W^2 / T, where T is the thrust of all engines at 0.7 V2
        3. W = sqrt(index T / c) is iterated from the maximum takeoff weight; the thrust changes little with the
           weight, so ten passes converge to round-off

    converged is False where the weight still moves by more than 1e-8 in the last pass, or the field length is
    shorter than the correlation gives at any weight.

    **Major Assumptions**
        * Meets assumptions from compute_take_off_field_length

    See Also
    --------
    RCAIDE.Library.Methods.Performance.compute_take_off_field_length
    """

    if not isinstance(analyses, RCAIDE.Framework.Analyses.Analysis.Container):
        raise AttributeError('RCAIDE analyses must be defined')

    xp      = array_namespace(target_tofl, altitude, delta_ISA)
    targets = xp.reshape(xp.asarray(target_tofl, dtype=float), (-1,))
    vehicle = analyses.vehicle

    # V2^2 = speed_factor * weight, at the airport
    results      = compute_maximum_lift_coefficient(analyses, altitude, delta_ISA)
    density      = results.freestream.density[0, 0]
    gravity      = results.freestream.gravity[0, 0]
    speed_factor = vehicle.flight_envelope.V2_VS_ratio**2 * 2. * gravity / (density * vehicle.reference_area * results.maximum_lift_coefficient[0, 0])

    # index of the correlation at each field length
    k0, k1, k2 = take_off_correlation_constants(number_of_engines(vehicle))
    indices    = (-k1 + xp.sqrt(k1**2 - 4. * k2 * (k0 - targets / Units.ft))) / (2. * k2)

    weights = []
    changes = []
    for k in range(targets.shape[0]):
        weight = vehicle.mass_properties.max_takeoff * 1.0
        for iteration in range(10):
            V2       = xp.sqrt(speed_factor * weight)
            thrust   = compute_full_throttle_thrust(analyses, altitude, delta_ISA, 0.7 * V2)[0, 0]
            previous = weight
            weight   = xp.sqrt(indices[k] * thrust / speed_factor)
        weights.append(weight)
        changes.append(xp.abs(weight / previous - 1.))

    results.expand_rows(targets.shape[0], override=True)
    results.takeoff_weight = xp.reshape(xp.stack(weights), (-1, 1))
    results.field_length   = xp.reshape(targets, (-1, 1))
    results.converged      = xp.reshape(xp.stack(changes), (-1, 1)) < 1e-8
    return results
