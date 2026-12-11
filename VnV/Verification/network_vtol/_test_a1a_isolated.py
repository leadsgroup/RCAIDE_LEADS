'''
_test_a1a_isolated.py

Isolated A/B check for arriving_transition_1a: does free_wake.py's committed
Biot-Savart cross-rotor merge (48b078e84) change this segment's converged
trim relative to the pre-merge version (79d26a650), given the SAME seed?

Not a continuity/correctness validation of the real chain -- approximate seed,
same as profile_fix_check.py's pattern. Purpose is purely A/B: run once with
whatever free_wake.py is currently on disk, tag the output.

Usage: python _test_a1a_isolated.py <tag>
'''
import os
import sys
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

segment                          = Segments.Descent.Linear_Speed_Constant_Rate(base_segment)
segment.tag                      = "arriving_transition_1a"
segment.analyses.extend(analyses.low_speed_transition)
segment.descent_rate               = 728. * Units['ft/min']
segment.air_speed_start            = 90 * Units.kts
segment.air_speed_end              = 70 * Units['mph']
segment.altitude_start             = 500.0 * Units.ft
segment.altitude_end               = 275.0 * Units.ft
segment.true_course                = 0 * Units.degree
segment.state.numerics.number_of_control_points = 8
segment.initial_battery_conditions.state_of_charge = 0.6   # approximate, late-mission seed

segment.state.numerics.mission_solver.type      = 'root_finder'
segment.state.numerics.mission_solver.step_size = 5E-2
segment.state.numerics.mission_solver.tolerance = 1E-6
segment.state.numerics.mission_solver.max_evaluations = 600

segment.flight_dynamics.force_x                       = True
segment.flight_dynamics.force_z                       = True
segment.flight_dynamics.moment_y                      = True

segment.assigned_control_variables.throttle.active                                = True
segment.assigned_control_variables.throttle.assigned_propulsors                   = [['front_port_propulsor','front_starboard_propulsor','outboard_port_propulsor',
                                                                                    'outboard_starboard_propulsor','rear_port_propulsor','rear_starboard_propulsor']]
segment.assigned_control_variables.throttle.bounds                                = [[0.15, 0.5]]
segment.assigned_control_variables.throttle.initial_guess_values              = [[0.26]]

segment.assigned_control_variables.thrust_vector_angle.active                     = True
segment.assigned_control_variables.thrust_vector_angle.assigned_propulsors        = [['front_port_propulsor','front_starboard_propulsor','outboard_port_propulsor',
                                                                                    'outboard_starboard_propulsor','rear_port_propulsor','rear_starboard_propulsor']]
segment.assigned_control_variables.thrust_vector_angle.bounds                     = [[65.0 * Units.degree, 90.0 * Units.degree]]
segment.assigned_control_variables.thrust_vector_angle.initial_guess_values       = [[84.0 * Units.degree]]

segment.assigned_control_variables.pitch_angle.active                            = True
segment.assigned_control_variables.pitch_angle.bounds                            = [[-2.0 * Units.degrees, 15.0 * Units.degrees]]
segment.assigned_control_variables.pitch_angle.initial_guess_values              = [[4.3 * Units.degrees]]

mission.append_segment(segment)
missions = missions_setup(mission)

results = missions.base_mission.evaluate()

converged   = results.segments.arriving_transition_1a.state.numerics.mission_solver.converged
throttle    = np.asarray(results.segments.arriving_transition_1a.conditions.energy.propulsors['front_port_propulsor'].throttle)
tva         = np.asarray(results.segments.arriving_transition_1a.conditions.energy.propulsors['front_port_propulsor'].commanded_thrust_vector_angle)

print('='*70)
print(f'[a1a:{tag}] converged:', converged)
print(f'[a1a:{tag}] throttle start/end:', throttle[0][0], '/', throttle[-1][0])
print(f'[a1a:{tag}] tva(deg) start/end:', tva[0][0]*180/3.14159265, '/', tva[-1][0]*180/3.14159265)
print('='*70)

np.savez(os.path.join(base_dir, f'_test_a1a_isolated_{tag}.npz'), throttle=throttle, tva=tva, converged=np.array([converged]))
