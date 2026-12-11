'''
Scratch isolated test for descent_3 (not part of the test suite). Runs descent_3 alone,
under full LL rotor-rotor/wing-rotor coupling, with the segment config controlled by argv:
  "current"  -> exactly what's committed (optimize, 4 controls, step_size=1E-2)
  "step5e2"  -> same but mission_solver.step_size raised to 5E-2 (candidate fix, same
                precedent already applied to Approach_Pattern_Curve piece _1's identical
                FD-noise-floor-near-optimum symptom)
  "square_rf" -> the previously-tried (and real-chain-failed) root_finder/moment_y/
                 dropped-blade_pitch_command reformulation, rerun here in isolation to
                 see exactly how/why it fails to converge.

Usage: python _test_descent_3_isolated.py <variant>
'''
import os
import sys
import time

base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

import RCAIDE
from RCAIDE.Framework.Core import Units
from vtol_aircraft_test import TR_vehicle_setup, TR_configs_setup, TR_analyses_setup, missions_setup

variant = sys.argv[1]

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
segment.tag                      = "descent_3"
segment.analyses.extend(analyses.cruise)
segment.climb_rate               = -300. * Units['ft/min']
segment.air_speed_start          = 115.  * Units['mph']
segment.air_speed_end            = 90 * Units.kts
segment.altitude_start           = 600.0 * Units.ft
segment.altitude_end             = 500.0 * Units.ft
segment.true_course              = 90 * Units.degree
segment.initial_battery_conditions.state_of_charge = 0.9

segment.assigned_control_variables.throttle.active               = True
segment.assigned_control_variables.throttle.assigned_propulsors  = [['front_port_propulsor','front_starboard_propulsor','outboard_port_propulsor',
                                                                      'outboard_starboard_propulsor','rear_port_propulsor','rear_starboard_propulsor']]
segment.assigned_control_variables.throttle.bounds               = [[0.15, 0.5]]
segment.assigned_control_variables.throttle.initial_guess_values = [[0.32]]
segment.assigned_control_variables.pitch_angle.active             = True
segment.assigned_control_variables.pitch_angle.bounds             = [[-2.0 * Units.degrees, 15.0 * Units.degrees]]
segment.assigned_control_variables.pitch_angle.initial_guess_values = [[4.3 * Units.degrees]]
segment.assigned_control_variables.thrust_vector_angle.active                     = True
segment.assigned_control_variables.thrust_vector_angle.assigned_propulsors        =  [['front_port_propulsor','front_starboard_propulsor','outboard_port_propulsor',
                                                                                    'outboard_starboard_propulsor','rear_port_propulsor','rear_starboard_propulsor']]
segment.assigned_control_variables.thrust_vector_angle.bounds                     = [[65.0 * Units.degrees, 90.0 * Units.degrees]]
segment.assigned_control_variables.thrust_vector_angle.initial_guess_values       = [[84.0 * Units.degrees]]

if variant in ('current', 'step5e2'):
    segment.state.numerics.mission_solver.type      = 'optimize'
    segment.state.numerics.mission_solver.step_size = 1E-2 if variant == 'current' else 5E-2
    segment.state.numerics.mission_solver.tolerance = 1E-6
    segment.state.numerics.mission_solver.objective = None

    segment.flight_dynamics.force_x = True
    segment.flight_dynamics.force_z = True

    segment.assigned_control_variables.blade_pitch_command.active                     = True
    segment.assigned_control_variables.blade_pitch_command.assigned_rotors            = [['front_port_rotor','front_starboard_rotor','outboard_port_rotor',
                                                                                        'outboard_starboard_rotor','rear_port_rotor','rear_starboard_rotor']]
    segment.assigned_control_variables.blade_pitch_command.bounds                     = [[2.0 * Units.degrees, 15.0 * Units.degrees]]
    segment.assigned_control_variables.blade_pitch_command.initial_guess_values       = [[4.5 * Units.degrees]]

elif variant == 'square_rf':
    segment.state.numerics.mission_solver.type      = 'root_finder'
    segment.state.numerics.mission_solver.step_size = 5E-2
    segment.state.numerics.mission_solver.tolerance = 1E-6

    segment.flight_dynamics.force_x  = True
    segment.flight_dynamics.force_z  = True
    segment.flight_dynamics.moment_y = True
else:
    raise ValueError(variant)

mission.append_segment(segment)
missions = missions_setup(mission)

ti      = time.time()
results = missions.base_mission.evaluate()
tf      = time.time()

seg = results.segments.descent_3
converged = seg.state.numerics.mission_solver.converged
throttle  = seg.conditions.energy.propulsors['front_port_propulsor'].throttle[-1][0]
pitch     = seg.conditions.aerodynamics.angles.theta[-1][0] if hasattr(seg.conditions.aerodynamics.angles, 'theta') else None
tva       = seg.conditions.energy.propulsors['front_port_propulsor'].commanded_thrust_vector_angle[-1][0]
fx        = seg.state.conditions.frames.inertial.total_force_vector[-1][0]
fz        = seg.state.conditions.frames.inertial.total_force_vector[-1][2]

print('='*70)
print(f'[descent_3:{variant}] converged:', converged)
print(f'[descent_3:{variant}] throttle end:', throttle)
print(f'[descent_3:{variant}] tva end (deg):', tva*180/3.14159265)
print(f'[descent_3:{variant}] final residual force_x/force_z:', fx, fz)
print(f'[descent_3:{variant}] wall time (min):', round((tf-ti)/60, 3))
print('='*70)
