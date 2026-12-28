# RCAIDE/Library/Methods/Performance/compute_full_throttle_thrust.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core import Data, array_namespace
from RCAIDE.Library.Mission.Common.Pre_Process.energy import energy

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  compute_full_throttle_thrust
# ----------------------------------------------------------------------------------------------------------------------
def compute_full_throttle_thrust(analyses=None, altitude=0., delta_ISA=0., velocity=0.):
    """
    The thrust of all the propulsors of a configuration at full throttle, at one speed at an airport.

    Parameters
    ----------
    analyses : Analyses
        Analyses of the configuration, with the atmosphere. Their vehicle is the configuration.
    altitude : float, optional
        Airport altitude [m], default 0
    delta_ISA : float, optional
        Temperature offset from ISA conditions [K], default 0
    velocity : float, optional
        True airspeed [m/s], default 0

    Returns
    -------
    thrust : ndarray
        Force vector of the networks, shape (1, 3) [N]

    Notes
    -----
    The networks are evaluated at one control point of a segment that is not flown. The fuel tanks are empty and a
    battery is full.
    """
    xp          = array_namespace(altitude, delta_ISA, velocity)
    vehicle     = analyses.vehicle
    atmosphere  = analyses.atmosphere
    atmo_values = atmosphere.compute_values(altitude, delta_ISA)
    density     = atmo_values.density

    conditions                                            = RCAIDE.Framework.Mission.Common.Results()
    conditions.freestream.altitude                        = xp.reshape(xp.asarray(altitude, dtype=float), (1, 1))
    conditions.freestream.velocity                        = xp.reshape(xp.asarray(velocity, dtype=float), (1, 1))
    conditions.freestream.mach_number                     = velocity / atmo_values.speed_of_sound
    conditions.freestream.dynamic_pressure                = 0.5 * density * velocity ** 2
    conditions.freestream.pressure                        = atmo_values.pressure
    conditions.freestream.temperature                     = atmo_values.temperature
    conditions.freestream.density                         = density
    conditions.freestream.speed_of_sound                  = atmo_values.speed_of_sound
    conditions.freestream.dynamic_viscosity               = atmo_values.dynamic_viscosity
    conditions.freestream.kinematic_viscosity             = atmo_values.kinematic_viscosity
    conditions.freestream.thermal_conductivity            = atmo_values.thermal_conductivity
    conditions.freestream.prandtl_number                  = atmo_values.prandtl_number
    conditions.freestream.constant_pressure_specific_heat = atmo_values.constant_pressure_specific_heat
    conditions.freestream.specific_heat                   = atmo_values.specific_heat
    conditions.freestream.gravity                         = np.array([[atmosphere.planet.sea_level_gravity]])
    conditions.frames.inertial.position_vector            = xp.reshape(xp.stack([0. * altitude, 0. * altitude, -1. * altitude]), (1, 3))

    # a segment of one control point that holds the conditions; it is not flown
    energy_analyses         = RCAIDE.Framework.Analyses.Vehicle()
    energy_analyses.vehicle = vehicle
    energy_analysis         = RCAIDE.Framework.Analyses.Energy.Energy()
    energy_analysis.verbose = False   # the energy network is reported by the missions, not at every thrust evaluation
    energy_analyses.append(energy_analysis)

    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    segment = RCAIDE.Framework.Mission.Segments.Segment()
    segment.hybrid_power_split_ratio                         = None
    segment.battery_fuel_cell_power_split_ratio              = None
    segment.temperature_deviation                            = delta_ISA
    segment.initial_battery_conditions                       = Data()
    segment.initial_battery_conditions.state_of_charge       = 1.0
    segment.initial_battery_conditions.cell_temperature      = None
    segment.initial_battery_conditions.charge_throughput     = None
    segment.initial_battery_conditions.increment_battery_age = False
    segment.analyses.extend(energy_analyses)
    segment.state.conditions                   = conditions
    segment.conditions                         = segment.state.conditions
    segment.state.numerics.time.control_points = np.array([[0.0]])
    segment.state.numerics.time.differentiate  = np.zeros((1, 1))
    segment.state.numerics.time.integrate      = np.zeros((1, 1))
    mission.append_segment(segment)
    energy(mission)

    # battery unknowns, which the pre-process of a full mission would add
    for network in vehicle.networks:
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack):
                source.append_unknowns_and_residuals(segment)

    thrust = np.zeros((1, 3))
    for network in vehicle.networks:
        for propulsor in network.propulsors:
            conditions.energy.propulsors[propulsor.tag].throttle = np.array([[1.0]])
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank):
                conditions.weights.components.mass[source.fuel.tag] = np.array([[0]])
        network.evaluate(segment.state, vehicle)
        thrust = thrust + conditions.energy.total_force_vector
    return thrust
