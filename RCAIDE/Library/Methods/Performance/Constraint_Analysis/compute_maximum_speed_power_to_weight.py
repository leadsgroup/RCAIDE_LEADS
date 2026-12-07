# RCAIDE/Library/Methods/Performance/Constraint_Analysis/compute_maximum_speed_power_to_weight.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Compute Maximum Speed Power to Weight
# ----------------------------------------------------------------------------------------------------------------------
def compute_maximum_speed_power_to_weight(wing_loading, density, speed, zero_lift_drag_coefficient,
                                          aspect_ratio, oswald_efficiency, weight_fraction = 1.0):
    """
    Propulsive power to takeoff weight needed for steady level flight at a given speed.

    Parameters
    ----------
    wing_loading : array
        Takeoff wing loading [N/m^2].
    density : float
        Air density at the flight altitude [kg/m^3].
    speed : float
        Required level flight speed [m/s].
    zero_lift_drag_coefficient : float
        Zero lift drag coefficient, clean configuration [-].
    aspect_ratio : float
        Wing aspect ratio [-].
    oswald_efficiency : float
        Oswald span efficiency [-].
    weight_fraction : float, optional
        Weight at this flight condition divided by takeoff weight [-].

    Returns
    -------
    power_to_weight : array
        Propulsive power divided by takeoff weight [W/N].

    Notes
    -----
    Power equals drag times speed with a parabolic drag polar, K = 1/(pi A e):

        P_p/W = 1/2 rho V^3 C_D0 / (W/S) + 2 K (W/S) / (rho V)

    evaluated at the flight wing loading (weight_fraction times takeoff W/S) and scaled back to
    takeoff weight.

    References
    ----------
    [1] EADG whitepaper, Appendix C, maximum cruising speed constraint.
    [2] Raymer, D. P., Aircraft Design: A Conceptual Approach, AIAA, Ch. 5 (cruise power loading).
    """
    induced_drag_factor   = 1.0 / (np.pi * aspect_ratio * oswald_efficiency)
    flight_wing_loading   = weight_fraction * wing_loading

    parasite_term   = 0.5 * density * speed**3 * zero_lift_drag_coefficient / flight_wing_loading
    induced_term    = 2.0 * induced_drag_factor * flight_wing_loading / (density * speed)
    power_to_weight = weight_fraction * (parasite_term + induced_term)

    return power_to_weight
