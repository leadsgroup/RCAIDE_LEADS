'''
Scratch verification script (not part of the test suite) for the free_wake.py dispatch-
granularity change: runs one cheap, real segment (Vertical_Climb, LL coupled, few control
points, small free_wake_max_iter so it finishes fast) and saves the resulting wake node
positions + per-rotor residual info to a .npz keyed by a tag passed on argv, so the SAME
script can be run once against the old free_wake.py and once against the new one (file
content swapped externally between runs), then compared.

Usage: python _verify_fw_dispatch.py <tag>
'''
import os
import sys
import numpy as np

tag = sys.argv[1]

base_dir = os.path.dirname(os.path.abspath(__file__))
vehicles_path = os.path.abspath(os.path.join(base_dir, "..", "..", "Vehicles"))
if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

import RCAIDE
from RCAIDE.Framework.Core import Units
from vtol_aircraft_test import TR_vehicle_setup, TR_configs_setup, TR_analyses_setup, missions_setup

vehicle = TR_vehicle_setup(redesign_rotors=False)

for propulsor in vehicle.networks.electric.propulsors:
    propulsor.rotor.fidelity = 'Lifting_Line_Theory'
    # Force a small, deterministic iteration budget so this finishes in seconds and so any
    # genuine numeric difference (not just speed) between old/new free_wake.py shows up
    # after a SHORT, fixed number of relaxation iterations rather than being masked by both
    # versions eventually converging to the same tol.
    propulsor.rotor.wake_inputs.free_wake_max_iter = 3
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
segment.state.numerics.number_of_control_points    = 3

segment.flight_dynamics.force_z                    = True

segment.assigned_control_variables.throttle.active               = True
segment.assigned_control_variables.throttle.assigned_propulsors  = [['front_port_propulsor','front_starboard_propulsor','outboard_port_propulsor',
                                                                      'outboard_starboard_propulsor','rear_port_propulsor','rear_starboard_propulsor']]
segment.assigned_control_variables.throttle.initial_guess_values = [[0.8]]

mission.append_segment(segment)
missions = missions_setup(mission)

results = missions.base_mission.evaluate()

eval_vehicle = analyses.vertical_flight.vehicle

out = {}
for propulsor_name in ['front_port_propulsor', 'front_starboard_propulsor', 'outboard_port_propulsor',
                        'outboard_starboard_propulsor', 'rear_port_propulsor', 'rear_starboard_propulsor']:
    rotor_tag = propulsor_name.replace('propulsor', 'rotor')
    rotor = eval_vehicle.networks.electric.propulsors[propulsor_name].rotor
    nodes = np.asarray(rotor.blades.wake.nodes_body)
    out[rotor_tag + '_wake_nodes'] = nodes
    out[propulsor_name + '_throttle'] = np.asarray(results.segments.vertical_climb.conditions.energy.propulsors[propulsor_name].throttle)

np.savez(os.path.join(base_dir, f'_verify_fw_dispatch_{tag}.npz'), **out)
print(f'[verify] saved results for tag={tag}')
