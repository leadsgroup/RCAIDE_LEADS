# RCAIDE/Library/Methods/Performance/Constraint_Analysis/compute_landing_wing_loading.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Units

# ----------------------------------------------------------------------------------------------------------------------
#  Compute Landing Wing Loading
# ----------------------------------------------------------------------------------------------------------------------
def compute_landing_wing_loading(landing_field_length, density_ratio, maximum_lift_coefficient,
                                 approach_distance = 1000 * Units.ft,
                                 ground_roll_factor = 1.0,
                                 landing_weight_fraction = 1.0):
    """
    Largest takeoff wing loading that still meets a landing field length requirement.

    Parameters
    ----------
    landing_field_length : float
        Required landing field length [m].
    density_ratio : float
        Air density at the airport divided by sea level density [-].
    maximum_lift_coefficient : float
        Maximum lift coefficient in landing configuration [-].
    approach_distance : float, optional
        Obstacle clearance distance S_a [m]. Raymer gives 1000 ft for an airliner on a 3 degree
        glideslope, 600 ft for general aviation power-off approaches and 450 ft for STOL.
    ground_roll_factor : float, optional
        Multiplier on the ground roll term. Raymer suggests 0.66 with thrust reversers and 1.667
        for the FAR 25 field length margin.
    landing_weight_fraction : float, optional
        Landing weight divided by takeoff weight [-].

    Returns
    -------
    wing_loading : float
        Upper limit on takeoff wing loading [N/m^2].

    Notes
    -----
    Raymer's empirical landing distance, written in ft and lbf/ft^2,

        S_landing = 80 (W/S) / (sigma C_L,max) * ground_roll_factor + S_a

    is solved for the landing wing loading, then divided by the landing weight fraction.

    References
    ----------
    [1] Raymer, D. P., Aircraft Design: A Conceptual Approach, AIAA, Eq. 5.11.
        Primary page not checked; form and S_a values confirmed by the secondary source [2].
    [2] Virginia Tech Aerodynamics open textbook, Chapter 9, Constraint Analysis.
    """
    ground_roll_ft      = (landing_field_length - approach_distance) / Units.ft
    landing_wing_loading = ground_roll_ft * density_ratio * maximum_lift_coefficient / (80.0 * ground_roll_factor) * Units.psf
    wing_loading         = landing_wing_loading / landing_weight_fraction

    return wing_loading
