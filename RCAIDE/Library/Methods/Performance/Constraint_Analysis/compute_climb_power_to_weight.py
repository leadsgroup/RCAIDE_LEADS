# RCAIDE/Library/Methods/Performance/Constraint_Analysis/compute_climb_power_to_weight.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Compute Climb Power to Weight
# ----------------------------------------------------------------------------------------------------------------------
def compute_climb_power_to_weight(wing_loading, density, lift_coefficient, drag_coefficient,
                                  rate_of_climb = 0.0, climb_gradient = 0.0):
    """
    Propulsive power to weight needed for a steady climb rate or climb gradient.

    Parameters
    ----------
    wing_loading : array
        Wing loading [N/m^2].
    density : float
        Air density at the climb altitude [kg/m^3].
    lift_coefficient : float
        Lift coefficient flown in the climb [-].
    drag_coefficient : float
        Drag coefficient at that lift coefficient [-].
    rate_of_climb : float, optional
        Required rate of climb [m/s].
    climb_gradient : float, optional
        Required climb gradient, climb rate divided by flight speed [-].

    Returns
    -------
    power_to_weight : array
        Propulsive power divided by weight [W/N].

    Notes
    -----
    Steady, small angle climb with lift equal to weight:

        V     = sqrt(2 (W/S) / (rho C_L))
        P_p/W = RC + V (G + C_D/C_L)

    With G = 0 this is Roskam Eq. 3.24, with RC = 0 it is Roskam Eqs. 3.29-3.30. Roskam's
    constants 33,000, 19 and 18.97 are this equation written in ft, lbf and hp.

    References
    ----------
    [1] Roskam, J., Airplane Design Part I: Preliminary Sizing of Airplanes, DARcorporation, 1985,
        Eqs. 3.23-3.24 (rate of climb) and 3.28-3.30 (climb gradient), pp. 131-132.
    """
    speed           = np.sqrt(2.0 * wing_loading / (density * lift_coefficient))
    power_to_weight = rate_of_climb + speed * (climb_gradient + drag_coefficient / lift_coefficient)

    return power_to_weight
