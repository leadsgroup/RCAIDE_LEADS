# RCAIDE/Library/Methods/Aerostructures/Common/compute_maneuver_load_cases.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core import Data, Units

# ----------------------------------------------------------------------
#  compute_maneuver_load_cases
# ----------------------------------------------------------------------
def compute_maneuver_load_cases(vehicle, maneuvering_speed, design_cruise_speed, dive_speed, mass_states, positive_limit_load=None,
                                negative_limit_load=-1.0, sea_level_density=1.225, speed_of_sound=340.294, gravity=9.80665):
    """
    Symmetric maneuver load cases at the corners of the maneuvering envelope of a transport category aircraft, for
    each mass state: the positive limit load factor at the maneuvering speed and at the dive speed, and the negative
    limit load factor at the design cruise speed.

    The speeds are equivalent airspeeds, so the dynamic pressure of a case does not depend on altitude. The Mach
    number is that of the equivalent airspeed at sea level, where it is lowest.

    Assumptions:
        Gust load factors are not included. The negative limit load factor is held up to the design cruise speed
        and its reduction to zero at the dive speed is not a case.

    Source:
        14 CFR 25.333 and 25.337: the positive limit maneuvering load factor is 2.1 + 24,000 / (W + 10,000), with W
        the design maximum takeoff weight in pounds, not less than 2.5 and not more than 3.8, and the negative
        limit maneuvering load factor is not less than -1.0 at speeds up to the design cruise speed.

    Args:
        vehicle             : vehicle, with reference_area and mass_properties.max_takeoff
        maneuvering_speed   : design maneuvering speed, equivalent airspeed [m/s]
        design_cruise_speed : design cruise speed, equivalent airspeed [m/s]
        dive_speed          : design dive speed, equivalent airspeed [m/s]
        mass_states         : list of Data with tag, mass [kg] and fuel_masses (dict of fuel mass [kg] by fuel tank tag)
        positive_limit_load : positive limit load factor; None takes it from 14 CFR 25.337(b)
        negative_limit_load : negative limit load factor
        sea_level_density   : standard sea level density, on which equivalent airspeed is defined [kg/m^3]
        speed_of_sound      : speed of sound at sea level [m/s]
        gravity             : [m/s^2]

    Returns:
        list of Data, one per case, with tag, speed_tag, mass_state, load_factor, equivalent_airspeed [m/s],
        mach_number, dynamic_pressure [Pa], mass [kg], fuel_masses, lift_coefficient (the lift coefficient on the
        vehicle's reference area that carries load_factor times the weight), reference_area [m^2] (that area),
        gravity [m/s^2], density [kg/m^3], and control_surface_deflections, empty: the control surfaces are not deflected
    """
    if positive_limit_load is None:
        weight_lb           = vehicle.mass_properties.max_takeoff / Units.lb
        positive_limit_load = min(max(2.1 + 24000.0 / (weight_lb + 10000.0), 2.5), 3.8)

    corners = [('maneuvering speed',   maneuvering_speed,   positive_limit_load),
               ('dive speed',          dive_speed,          positive_limit_load),
               ('design cruise speed', design_cruise_speed, negative_limit_load)]

    cases = []
    for state in mass_states:
        for speed_tag, speed, load_factor in corners:
            dynamic_pressure         = 0.5 * sea_level_density * speed**2
            case                     = Data()
            case.tag                 = f'{load_factor:+.1f} g at the {speed_tag}, {state.tag}'
            case.speed_tag           = speed_tag
            case.mass_state          = state.tag
            case.load_factor         = load_factor
            case.equivalent_airspeed = speed
            case.mach_number         = speed / speed_of_sound
            case.dynamic_pressure    = dynamic_pressure
            case.mass                = state.mass
            case.fuel_masses         = state.fuel_masses
            case.lift_coefficient    = load_factor * state.mass * gravity / (dynamic_pressure * vehicle.reference_area)
            case.reference_area      = vehicle.reference_area
            case.gravity             = gravity
            case.density             = sea_level_density
            case.control_surface_deflections = {}
            cases.append(case)
    return cases
