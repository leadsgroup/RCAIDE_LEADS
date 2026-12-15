# RCAIDE/Library/Methods/Aerostructures/Common/compute_flap_load_cases.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core import Data

import numpy as np

# ----------------------------------------------------------------------
#  compute_flap_load_cases
# ----------------------------------------------------------------------
def compute_flap_load_cases(vehicle, flap_configurations, limit_load=2.0, sea_level_density=1.225, speed_of_sound=340.294, gravity=9.80665):
    """
    Symmetric maneuver load cases of a transport category aircraft with its flaps extended: the limit load factor
    at the design flap speed of each flap configuration.

    The design flap speed is the stall speed of the configuration times a factor, 1.6 for takeoff flaps and 1.8 for
    landing flaps, with the stall speed of the configuration's mass and maximum lift coefficient. The speeds are
    equivalent airspeeds, and the Mach number is that of the equivalent airspeed at sea level.

    Assumptions:
        The design flap speed is the lowest the regulation allows. The stall speed is that of the whole aircraft
        at its maximum lift coefficient with the flaps of the configuration.

    Source:
        14 CFR 25.345(a)(1): with the flaps in a takeoff, approach or landing position, maneuvering to a positive
        limit load factor of 2.0 at the design flap speeds. 14 CFR 25.335(e)(3): the design flap speed may not be
        less than 1.6 times the stall speed with takeoff flaps at maximum takeoff weight, and 1.8 times the stall
        speed with landing flaps at maximum landing weight.

    Args:
        vehicle             : vehicle, with reference_area
        flap_configurations : list of Data with tag, mass [kg], fuel_masses (dict of fuel mass [kg] by fuel tank tag),
                              control_surface_deflections (dict of deflection [rad] by control surface tag),
                              maximum_lift_coefficient and stall_speed_factor
        limit_load          : positive limit load factor with flaps extended
        sea_level_density   : standard sea level density, on which equivalent airspeed is defined [kg/m^3]
        speed_of_sound      : speed of sound at sea level [m/s]
        gravity             : [m/s^2]

    Returns:
        list of Data, one per configuration, with the fields of compute_maneuver_load_cases (tag, speed_tag,
        mass_state, load_factor, equivalent_airspeed [m/s], mach_number, dynamic_pressure [Pa], mass [kg],
        fuel_masses, lift_coefficient, gravity, density) and control_surface_deflections
    """
    area  = vehicle.reference_area
    cases = []
    for configuration in flap_configurations:
        stall_speed      = np.sqrt(2.0 * configuration.mass * gravity / (sea_level_density * area * configuration.maximum_lift_coefficient))
        speed            = configuration.stall_speed_factor * stall_speed
        dynamic_pressure = 0.5 * sea_level_density * speed**2

        case                             = Data()
        case.tag                         = f'{limit_load:+.1f} g at the design flap speed, {configuration.tag}'
        case.speed_tag                   = 'design flap speed'
        case.mass_state                  = configuration.tag
        case.load_factor                 = limit_load
        case.equivalent_airspeed         = speed
        case.mach_number                 = speed / speed_of_sound
        case.dynamic_pressure            = dynamic_pressure
        case.mass                        = configuration.mass
        case.fuel_masses                 = configuration.fuel_masses
        case.lift_coefficient            = limit_load * configuration.mass * gravity / (dynamic_pressure * area)
        case.reference_area              = area
        case.gravity                     = gravity
        case.density                     = sea_level_density
        case.control_surface_deflections = dict(configuration.control_surface_deflections)
        cases.append(case)
    return cases
