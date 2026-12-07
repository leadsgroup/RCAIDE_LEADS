# RCAIDE/Library/Methods/Performance/Constraint_Analysis/compute_takeoff_power_to_weight.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Units
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Compute Takeoff Power to Weight
# ----------------------------------------------------------------------------------------------------------------------
def compute_takeoff_power_to_weight(wing_loading, takeoff_field_length, density_ratio, maximum_lift_coefficient):
    """
    Shaft power to weight needed to meet a FAR 23 takeoff field length.

    Parameters
    ----------
    wing_loading : array
        Takeoff wing loading [N/m^2].
    takeoff_field_length : float
        Required takeoff distance over a 50 ft obstacle [m].
    density_ratio : float
        Air density at the airport divided by sea level density [-].
    maximum_lift_coefficient : float
        Maximum lift coefficient in takeoff configuration [-].

    Returns
    -------
    power_to_weight : array
        Takeoff shaft power divided by takeoff weight [W/N].

    Notes
    -----
    Roskam's FAR 23 correlation, in ft and lbs^2/(ft^2 hp),

        S_TO  = 8.134 TOP23 + 0.0149 TOP23^2
        TOP23 = (W/S)(W/P) / (sigma C_L,max,TO)

    is solved for TOP23 and then for W/P. P is the rated shaft power, so the result is shaft power.
    The correlation is for propeller airplanes only.

    References
    ----------
    [1] Roskam, J., Airplane Design Part I: Preliminary Sizing of Airplanes, DARcorporation, 1985,
        Eqs. 3.2 and 3.6, pp. 95-96. Worked example p. 97: S_TO = 1500 ft gives TOP23 = 145.6.
    """
    field_length_ft  = takeoff_field_length / Units.ft
    takeoff_parameter = (-8.134 + np.sqrt(8.134**2 + 4.0 * 0.0149 * field_length_ft)) / (2.0 * 0.0149)

    wing_loading_psf = wing_loading / Units.psf
    weight_to_power  = takeoff_parameter * density_ratio * maximum_lift_coefficient / wing_loading_psf   # lbf/hp
    power_to_weight  = (Units.hp / Units.lbf) / weight_to_power

    return power_to_weight
