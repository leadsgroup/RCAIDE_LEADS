'''
Scratch profiling script (not part of the test suite). Runs a representative, real, LL-coupled,
full-rotor-coupling segment (Vertical_Climb -- same cheap segment used by _verify_fw_dispatch.py)
under cProfile and dumps pstats sorted by cumulative and by tottime, to find out precisely where
wall-clock time actually goes in the Lifting_Line_Theory pipeline.

Usage: python _profile_ll_hotspots.py
'''
import os
import sys
import cProfile
import pstats
import io

base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

import RCAIDE
from RCAIDE.Framework.Core import Units
from vtol_aircraft_test import TR_vehicle_setup, TR_configs_setup, TR_analyses_setup, missions_setup

vehicle = TR_vehicle_setup(redesign_rotors=False)

for propulsor in vehicle.networks.electric.propulsors:
    propulsor.rotor.fidelity = 'Lifting_Line_Theory'
vehicle.networks.electric.wing_on_rotor_coupling  = True
vehicle.networks.electric.rotor_on_rotor_coupling = True

configs  = TR_configs_setup(vehicle)
analyses = TR_analyses_setup(configs)

Segments     = RCAIDE.Framework.Mission.Segments
base_segment = Segments.Segment()
mission      = RCAIDE.Framework.Mission.Sequential_Segments()
mission.tag  = 'mission'

segment                                            = Segments.Vertical_Flight.Climb(base_segment)
segment.tag                                        = "Vertical_Climb"
segment.analyses.extend(analyses.vertical_flight)
segment.altitude_start                             = 0.0  * Units.ft
segment.altitude_end                               = 50.  * Units.ft
segment.climb_rate                                 = 300. * Units['ft/min']
segment.initial_battery_conditions.state_of_charge = 1.0
segment.true_course                                = 0   * Units.degree
segment.state.numerics.mission_solver.type         = 'root_finder'
segment.state.numerics.number_of_control_points    = 8

segment.flight_dynamics.force_z                    = True

segment.assigned_control_variables.throttle.active               = True
segment.assigned_control_variables.throttle.assigned_propulsors  = [['front_port_propulsor','front_starboard_propulsor','outboard_port_propulsor',
                                                                      'outboard_starboard_propulsor','rear_port_propulsor','rear_starboard_propulsor']]
segment.assigned_control_variables.throttle.initial_guess_values = [[0.8]]

mission.append_segment(segment)
missions = missions_setup(mission)

pr = cProfile.Profile()
pr.enable()
results = missions.base_mission.evaluate()
pr.disable()

stats_path = os.path.join(base_dir, '_profile_ll_hotspots.pstats')
pr.dump_stats(stats_path)

s = io.StringIO()
ps = pstats.Stats(pr, stream=s).sort_stats('cumulative')
ps.print_stats(30)
print(s.getvalue())

print('='*70)

s2 = io.StringIO()
ps2 = pstats.Stats(pr, stream=s2).sort_stats('tottime')
ps2.print_stats(30)
print(s2.getvalue())
