# RCAIDE/Library/Mission/Segments/Ground/Refuel.py
#
#
# Created: Aug 2026, M. Clarke

import numpy as np
import RCAIDE
from RCAIDE.Library.Mission.Common.Initialize.flight_path import time_profile, write_flight_path
from RCAIDE.Framework.Core import array_namespace, set_at

# ----------------------------------------------------------------------------------------------------------------------
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------
def initialize_conditions(segment):
    """
    Initializes a ground refueling segment: a hold of ``segment.time`` during which each fuel tank fills at
    ``nominal_fill_rate`` toward its target. The tank performance methods cut the fill off once the target
    or the volume limit is reached.

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - time : float
                Duration of the ground hold [s]
            - refuel_target_fill_fraction : float or None
                Target as a fraction of the tank's full liquid mass [-]. None targets the tank's mission fuel
                load (``tank.fuel.mass_properties.mass``), which the mass_properties Pre_Process limits to MTOW.
            - nominal_fill_rate : float or None
                Fill rate [kg/s]. None uses 1.2 times the rate that reaches the target over ``time`` without
                boil-off, leaving margin for the boil-off during the fill.

    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.frames.inertial.time [s]
            - conditions.energy.sources[tank.tag].refuel_mass_flow_rate [kg/s]
            - conditions.energy.sources[tank.tag].refuel_target_mass [kg]

    Notes
    -----
    Incoming fuel is at the tank's bulk liquid temperature, with no chill-down transient.
    """
    # the set time from the segment's start time
    write_flight_path(segment, time=time_profile(segment, segment.time))

    # each fuel tank fills toward its target mass at the set rate, or at 1.2 times the rate that reaches it in the
    # segment's time
    vehicle = segment.analyses.vehicle
    for network in vehicle.networks:
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank):
                tank_conditions = segment.state.conditions.energy.sources[source.tag]
                if segment.state.initials.keys():
                    m_l_current = segment.state.initials.conditions.energy.sources[source.tag].fuel_mass[-1,0]
                else:
                    m_l_current = tank_conditions.fuel_mass[0,0]
                xp = array_namespace(m_l_current, source.design_full_liquid_mass, source.fuel.mass_properties.mass, segment.time)
                if segment.refuel_target_fill_fraction is not None:
                    target_mass = segment.refuel_target_fill_fraction * source.design_full_liquid_mass
                else:
                    # the fuel set on the tank, at most a full tank; a full tank when none is set
                    target_mass = xp.where(source.fuel.mass_properties.mass > 0,
                                           xp.minimum(source.fuel.mass_properties.mass, source.design_full_liquid_mass),
                                           source.design_full_liquid_mass)
                if segment.nominal_fill_rate is not None:
                    fill_rate = segment.nominal_fill_rate
                else:
                    fill_rate = 1.2 * xp.maximum(0.0, target_mass - m_l_current) / segment.time
                # NumPy keeps plain floats (the type of a value is structure for the compiled residual)
                if xp is np:
                    target_mass, fill_rate = float(target_mass), float(fill_rate)
                tank_conditions.refuel_mass_flow_rate = set_at(tank_conditions.refuel_mass_flow_rate, np.s_[:,0], fill_rate)
                tank_conditions.refuel_target_mass    = set_at(tank_conditions.refuel_target_mass, np.s_[:,0], target_mass)
    return

