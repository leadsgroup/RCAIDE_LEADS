'''
Scratch timing-only script (not part of the test suite) for the free_wake.py dispatch-
granularity change. Runs departure_transition_2 in isolation, exactly as committed in
vtol_aircraft_test.py (root_finder, no overrides -- that segment's step_size/tolerance
"fix" from 2026-12-07 was never validated and is NOT reproduced here), seeded with
approximate hand-off conditions, under full LL coupling with real default free_wake
settings (no artificial max_iter cap). Reports wall time only -- correctness/bit-exactness
is already covered by _verify_fw_dispatch.py.

Usage: python _time_fw_dispatch.py <tag>
'''
import os
import sys
import time
import numpy as np

tag = sys.argv[1]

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

segment                          = Segments.Climb.Linear_Speed_Constant_Rate(base_segment)
segment.tag                      = "departure_transition_2"
segment.analyses.extend(analyses.transition_setting_2)
segment.altitude_start           = 50.0 * Units.ft
segment.climb_rate               = 728. * Units['ft/min']
segment.air_speed_start          = 35 * Units['mph']
segment.air_speed_end            = 100 * Units['mph']
segment.altitude_end             = 500.0 * Units.ft
segment.true_course              = 0 * Units.degree
segment.initial_battery_conditions.state_of_charge = 0.95
segment.state.numerics.mission_solver.type = 'root_finder'

segment.flight_dynamics.force_x                       = True
segment.flight_dynamics.force_z                       = True

segment.assigned_control_variables.throttle.active               = True
segment.assigned_control_variables.throttle.assigned_propulsors  = [['front_port_propulsor','front_starboard_propulsor','outboard_port_propulsor',
                                                                      'outboard_starboard_propulsor','rear_port_propulsor','rear_starboard_propulsor']]
segment.assigned_control_variables.throttle.initial_guess_values = [[0.45]]
segment.assigned_control_variables.pitch_angle.active             = True
segment.assigned_control_variables.pitch_angle.initial_guess_values = [[7.5 * Units.degrees]]

mission.append_segment(segment)
missions = missions_setup(mission)

ti      = time.time()
results = missions.base_mission.evaluate()
tf      = time.time()

converged = results.segments.departure_transition_2.state.numerics.mission_solver.converged
print('='*70)
print(f'[time:{tag}] departure_transition_2 converged:', converged)
print(f'[time:{tag}] wall time (min):', round((tf-ti)/60, 3))
print('='*70)
