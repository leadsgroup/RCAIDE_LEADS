# RCAIDE/Library/Methods/Performance/Constraint_Analysis/compute_stall_wing_loading.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  Compute Stall Wing Loading
# ----------------------------------------------------------------------------------------------------------------------
def compute_stall_wing_loading(stall_speed, density, maximum_lift_coefficient):
    """
    Largest wing loading that still meets a stall speed requirement.

    Parameters
    ----------
    stall_speed : float
        Required stall speed [m/s].
    density : float
        Air density at the stall condition [kg/m^3].
    maximum_lift_coefficient : float
        Maximum lift coefficient in the configuration the requirement applies to (usually landing) [-].

    Returns
    -------
    wing_loading : float
        Upper limit on wing loading [N/m^2].

    Notes
    -----
    Lift equals weight at stall, W/S = 1/2 rho V_s^2 C_L,max.

    References
    ----------
    [1] Raymer, D. P., Aircraft Design: A Conceptual Approach, AIAA, Eq. 5.6.
    [2] EADG whitepaper, Appendix C, stall speed constraint.
    """
    wing_loading = 0.5 * density * stall_speed**2 * maximum_lift_coefficient

    return wing_loading
