# RCAIDE/Library/Missions/Segments/Ground/Battery_Charge_Discharge.py
# 
# 
# Created:  Jul 2023, M. Clarke 
import RCAIDE 
from RCAIDE.Framework.Core import  Units
import  numpy as  np 
from RCAIDE.Library.Mission.Common.Initialize.flight_path import time_profile, write_flight_path
from RCAIDE.Framework.Core import array_namespace
# ----------------------------------------------------------------------------------------------------------------------  
#  Initialize Conditions
# ----------------------------------------------------------------------------------------------------------------------    
def initialize_conditions(segment):  
    """
    Initializes conditions for battery charging or discharging on ground

    Parameters
    ----------
    segment : Segment
        The mission segment being analyzed
            - cutoff_SOC : float
                Target state of charge to reach [-]
            - cooling_time : float
                Additional time for battery cooling [s]
            - initial_battery_state_of_charge : float, optional
                Initial SOC if no previous segment [-]
            - analyses:
                energy:
                    vehicle:
                        networks : list
                            List of power networks
                            Each network contains:
                            - busses : list
                                List of electrical busses
                                Each bus contains:
                                - charging_c_rate : float
                                    Battery charging C-rate [-]
                                - battery_modules : list
                                    List of battery modules
        
        For discharging segments:
            - time : float
                Duration of discharge [s]
    
    Returns
    -------
    None
        Updates segment conditions directly:
            - conditions.frames.inertial.time [s]
    
    Notes
    -----
    This function sets up the initial conditions for a ground segment involving 
    battery charging or discharging. For charging segments, the charging time is 
    determined by the battery with the lowest state of charge.

    **Calculation Process**
    For charging:
        1. Find lowest battery state of charge
        2. Calculate charging time based on:
            t = (SOC_target - SOC_current) / C_rate
        3. Add cooling time
        4. Discretize time points

    For discharging:
        1. Use specified discharge time
        2. Discretize time points

    **Major Assumptions**
        * Charging time determined by lowest SOC battery
        * Constant C-rate charging
        * Linear SOC increase during charging
        * Uniform cooling time added

    See Also
    --------
    RCAIDE.Framework.Mission.Segments
    """
    vehicle   = segment.analyses.vehicle
    if isinstance(segment, RCAIDE.Framework.Mission.Segments.Ground.Battery_Recharge):
        # the time to charge every battery from its state of charge at the end of the segment before (or the set initial
        # one) to the cutoff, plus the cooling time; the longest of those of the last network (as before: logged, since
        # the batteries of the other networks are left out)
        for network in vehicle.networks:
            end_of_flight_soc = 1
            times = []
            for source in network.sources:
                if issubclass(type(source),RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack):
                    if segment.state.initials.keys():
                        last_soc          = segment.state.initials.conditions.energy.sources[source.tag].state_of_charge[-1, 0]
                        end_of_flight_soc = array_namespace(last_soc).minimum(end_of_flight_soc, last_soc)
                    else:
                        end_of_flight_soc = segment.initial_battery_conditions.state_of_charge
                    xp = array_namespace(end_of_flight_soc, segment.cutoff_SOC, source.charging_c_rate)
                    t = xp.maximum(((segment.cutoff_SOC-end_of_flight_soc) / source.charging_c_rate)*Units.hrs, 0)
                    times.append(t + segment.cooling_time)
        xp   = array_namespace(*times)
        duration = xp.max(xp.stack([xp.asarray(t) for t in times]))
    else:
        duration = segment.time
    write_flight_path(segment, time=time_profile(segment, duration))
    return

