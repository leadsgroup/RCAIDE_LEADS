# RCAIDE/Library/Methods/Performance/Constraint_Analysis/compute_constraint_diagram.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Data
from RCAIDE.Framework.Analyses.Atmospheric import US_Standard_1976

from .compute_stall_wing_loading            import compute_stall_wing_loading
from .compute_landing_wing_loading          import compute_landing_wing_loading
from .compute_takeoff_power_to_weight       import compute_takeoff_power_to_weight
from .compute_climb_power_to_weight         import compute_climb_power_to_weight
from .compute_maximum_speed_power_to_weight import compute_maximum_speed_power_to_weight

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Compute Constraint Diagram
# ----------------------------------------------------------------------------------------------------------------------
def compute_constraint_diagram(requirements, aircraft,
                               number_of_points = 200,
                               climb_lift_coefficient_margin = 0.2):
    """
    Constraint diagram (sizing matrix plot) for a propeller aircraft.

    Parameters
    ----------
    requirements : Requirements
        Uses stall, takeoff, landing, maximum speed and climb requirements. A requirement left as
        None is skipped.
    aircraft : Data
        Assumed aircraft properties.

        - aspect_ratio, oswald_efficiency
        - maximum_lift_coefficient.clean / .takeoff / .landing
        - zero_lift_drag_coefficient.clean / .takeoff / .landing
        - propeller_efficiency
        - number_of_engines
        - power_lapse_exponent : xi in P = P_SL (rho/rho_SL)^xi, 0 for electric motors
        - landing_weight_fraction, maximum_speed_weight_fraction : weight divided by takeoff weight
    number_of_points : int, optional
        Number of wing loading points.
    climb_lift_coefficient_margin : float, optional
        Margin below C_L,max flown in climb, Roskam uses 0.2.

    Returns
    -------
    results : Data
        - wing_loading : wing loading grid [N/m^2]
        - wing_loading_limits : Data of upper wing loading limits [N/m^2]
        - power_to_weight : Data of sea level shaft power to takeoff weight curves [W/N]
        - required_power_to_weight : envelope of all curves [W/N]
        - design_point : Data with wing_loading, power_to_weight, weight_to_power,
          limiting_wing_loading and limiting_power_constraint

    Notes
    -----
    All power curves are installed sea level shaft power, P_shaft = P_p / (eta_p sigma^xi), so they
    size the engine or motor directly. One engine inoperative requirements are scaled by
    N/(N - n_inoperative). Climb rate requirements fly the lift coefficient for maximum
    C_L^1.5/C_D, limited by C_L,max minus the margin; climb gradient requirements fly C_L,max
    minus the margin (Roskam Part I, p. 132). The design point is the highest allowed wing loading
    with the lowest power to weight there.

    References
    ----------
    [1] Roskam, J., Airplane Design Part I: Preliminary Sizing of Airplanes, DARcorporation, 1985, Ch. 3.
    [2] Raymer, D. P., Aircraft Design: A Conceptual Approach, AIAA, Ch. 5.
    [3] EADG whitepaper, Appendix C and E-19 worked example.
    """
    atmosphere        = US_Standard_1976()
    sea_level_density = density_at(atmosphere, 0.0)

    propeller_efficiency = aircraft.propeller_efficiency
    lapse_exponent       = aircraft.power_lapse_exponent
    number_of_engines    = aircraft.number_of_engines
    aspect_ratio         = aircraft.aspect_ratio
    oswald_efficiency    = aircraft.oswald_efficiency

    # ------------------------------------------------------------------------------------------------------------------
    # Wing loading limits (vertical lines)
    # ------------------------------------------------------------------------------------------------------------------
    wing_loading_limits = Data()

    if requirements.stall_speed is not None:
        density = density_at(atmosphere, requirements.stall_altitude)
        wing_loading_limits.stall = compute_stall_wing_loading(requirements.stall_speed, density,
                                                               aircraft.maximum_lift_coefficient.landing)

    if requirements.landing_field_length is not None:
        density_ratio = density_at(atmosphere, requirements.landing_altitude) / sea_level_density
        wing_loading_limits.landing = compute_landing_wing_loading(requirements.landing_field_length, density_ratio,
                                                                   aircraft.maximum_lift_coefficient.landing,
                                                                   landing_weight_fraction = aircraft.landing_weight_fraction)

    maximum_wing_loading = min(wing_loading_limits.values())
    wing_loading         = np.linspace(0.05, 1.1, number_of_points) * max(wing_loading_limits.values())

    # ------------------------------------------------------------------------------------------------------------------
    # Power to weight curves (installed sea level shaft power)
    # ------------------------------------------------------------------------------------------------------------------
    power_to_weight = Data()

    if requirements.takeoff_field_length is not None:
        density_ratio = density_at(atmosphere, requirements.takeoff_altitude) / sea_level_density
        shaft_power_to_weight = compute_takeoff_power_to_weight(wing_loading, requirements.takeoff_field_length, density_ratio,
                                                                aircraft.maximum_lift_coefficient.takeoff)
        power_to_weight.takeoff = shaft_power_to_weight / density_ratio**lapse_exponent

    if requirements.maximum_speed is not None:
        density = density_at(atmosphere, requirements.maximum_speed_altitude)
        propulsive_power_to_weight = compute_maximum_speed_power_to_weight(wing_loading, density, requirements.maximum_speed,
                                                                           aircraft.zero_lift_drag_coefficient.clean,
                                                                           aspect_ratio, oswald_efficiency,
                                                                           weight_fraction = aircraft.maximum_speed_weight_fraction)
        power_to_weight.maximum_speed = propulsive_power_to_weight / (propeller_efficiency * (density / sea_level_density)**lapse_exponent)

    for tag, climb in requirements.climb.items():
        density                  = density_at(atmosphere, climb.altitude)
        maximum_lift_coefficient = aircraft.maximum_lift_coefficient[climb.configuration]
        zero_lift_drag           = aircraft.zero_lift_drag_coefficient[climb.configuration]
        rate_of_climb            = climb.rate_of_climb
        climb_gradient           = climb.climb_gradient

        # lift coefficient flown in the climb
        lift_coefficient = maximum_lift_coefficient - climb_lift_coefficient_margin
        if climb_gradient == 0.0:
            best_climb_lift_coefficient = np.sqrt(3.0 * zero_lift_drag * np.pi * aspect_ratio * oswald_efficiency)
            lift_coefficient            = min(best_climb_lift_coefficient, lift_coefficient)
        drag_coefficient = zero_lift_drag + lift_coefficient**2 / (np.pi * aspect_ratio * oswald_efficiency)

        propulsive_power_to_weight = compute_climb_power_to_weight(wing_loading, density, lift_coefficient, drag_coefficient,
                                                                   rate_of_climb = rate_of_climb, climb_gradient = climb_gradient)

        engine_factor = number_of_engines / (number_of_engines - climb.engines_inoperative)
        power_to_weight[tag] = engine_factor * propulsive_power_to_weight / (propeller_efficiency * (density / sea_level_density)**lapse_exponent)

    # ------------------------------------------------------------------------------------------------------------------
    # Envelope and design point
    # ------------------------------------------------------------------------------------------------------------------
    curves                   = np.array(list(power_to_weight.values()))
    required_power_to_weight = np.max(curves, axis = 0)

    curves_at_limit      = np.array([np.interp(maximum_wing_loading, wing_loading, curve) for curve in curves])
    design_point         = Data()
    design_point.wing_loading               = maximum_wing_loading
    design_point.power_to_weight            = np.max(curves_at_limit)
    design_point.weight_to_power            = 1.0 / design_point.power_to_weight
    design_point.limiting_wing_loading      = list(wing_loading_limits.keys())[int(np.argmin(list(wing_loading_limits.values())))]
    design_point.limiting_power_constraint  = list(power_to_weight.keys())[int(np.argmax(curves_at_limit))]

    results = Data()
    results.wing_loading             = wing_loading
    results.wing_loading_limits      = wing_loading_limits
    results.power_to_weight          = power_to_weight
    results.required_power_to_weight = required_power_to_weight
    results.design_point             = design_point

    return results


def density_at(atmosphere, altitude):
    """Standard atmosphere density [kg/m^3] at an altitude [m]."""
    return float(atmosphere.compute_values(altitude).density[0, 0])
