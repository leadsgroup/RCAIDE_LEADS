'''
profile_fix_check.py

Isolated, fast-turnaround check for the 2026-12-07 performance fixes to
departure_transition_2 (missing FD step_size override -> free_wake noise-floor
stall) and descent_3 (underdetermined 4-control/2-residual optimize -> SLSQP
stall, matching arriving_transition_1a's precedent). Runs just these two
segments under full LL coupling (wing_on_rotor_coupling/rotor_on_rotor_coupling
= True), seeded with approximate (not chain-derived) initial conditions --
this is a timing/convergence check, not a continuity/correctness validation,
so exact upstream state doesn't matter here.

Run directly: python profile_fix_check.py
'''
import os
import sys
import time
import datetime

import RCAIDE
from RCAIDE.Framework.Core import Units

base_dir = os.path.dirname(os.path.abspath(__file__))
if base_dir not in sys.path:
    sys.path.insert(0, base_dir)

from vtol_aircraft_test import TR_vehicle_setup, TR_configs_setup, TR_analyses_setup, missions_setup, _Tee


def main():
    vehicle = TR_vehicle_setup(redesign_rotors=False)

    for propulsor in vehicle.networks.electric.propulsors:
        propulsor.rotor.fidelity = 'Lifting_Line_Theory'
    vehicle.networks.electric.wing_on_rotor_coupling  = True
    vehicle.networks.electric.rotor_on_rotor_coupling = True

    # free_wake_tol left at the vehicle default (1e-4) -- the 2026-12-07 test that loosened it
    # was explicitly rejected (physics fidelity must not be traded for speed). This script now
    # only measures the implementation-level fixes: parallel_fd on the remaining 'optimize'
    # segments, and free_wake.py's dispatch-granularity reduction.

    configs  = TR_configs_setup(vehicle)
    analyses = TR_analyses_setup(configs)

    Segments     = RCAIDE.Framework.Mission.Segments
    base_segment = Segments.Segment()
    mission      = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag  = 'mission'

    # ------------------------------------------------------------------
    #  Departure Transition 2 (seeded at Vertical_Climb/departure_transition_1's
    #  real hand-off altitude of 50ft; battery SOC approximated at 0.95, early
    #  in the mission)
    # ------------------------------------------------------------------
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
    segment.state.numerics.mission_solver.step_size = 5E-2
    segment.state.numerics.mission_solver.tolerance = 1E-6

    segment.flight_dynamics.force_x                       = True
    segment.flight_dynamics.force_z                       = True

    segment.assigned_control_variables.throttle.active               = True
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['front_port_propulsor','front_starboard_propulsor','outboard_port_propulsor',
                                                                          'outboard_starboard_propulsor','rear_port_propulsor','rear_starboard_propulsor']]
    segment.assigned_control_variables.throttle.initial_guess_values = [[0.45]]
    segment.assigned_control_variables.pitch_angle.active             = True
    segment.assigned_control_variables.pitch_angle.initial_guess_values = [[7.5 * Units.degrees]]

    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #  Descent 3 (fully self-contained -- no seeded approximation needed
    #  beyond battery SOC, which is approximated at 0.9)
    # ------------------------------------------------------------------
    segment                          = Segments.Descent.Linear_Speed_Constant_Rate(base_segment)
    segment.tag                      = "descent_3"
    segment.analyses.extend(analyses.cruise)
    segment.climb_rate               = -300. * Units['ft/min']
    segment.air_speed_start          = 115.  * Units['mph']
    segment.air_speed_end            = 90 * Units.kts
    segment.altitude_start           = 600.0 * Units.ft
    segment.altitude_end             = 500.0 * Units.ft
    segment.true_course              = 90 * Units.degree
    segment.initial_battery_conditions.state_of_charge = 0.9

    segment.state.numerics.mission_solver.type      = 'root_finder'
    segment.state.numerics.mission_solver.step_size = 5E-2
    segment.state.numerics.mission_solver.tolerance = 1E-6

    segment.flight_dynamics.force_x                       = True
    segment.flight_dynamics.force_z                       = True
    segment.flight_dynamics.moment_y                      = True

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

    mission.append_segment(segment)

    missions = missions_setup(mission)

    ti      = time.time()
    results = missions.base_mission.evaluate()
    tf      = time.time()

    dt2_converged = results.segments.departure_transition_2.state.numerics.mission_solver.converged
    d3_converged  = results.segments.descent_3.state.numerics.mission_solver.converged
    dt2_throttle  = results.segments.departure_transition_2.conditions.energy.propulsors['front_port_propulsor'].throttle[-1][0]
    dt2_tva       = results.segments.departure_transition_2.conditions.energy.propulsors['front_port_propulsor'].commanded_thrust_vector_angle[-1][0]
    d3_throttle   = results.segments.descent_3.conditions.energy.propulsors['front_port_propulsor'].throttle[-1][0]
    d3_tva        = results.segments.descent_3.conditions.energy.propulsors['front_port_propulsor'].commanded_thrust_vector_angle[-1][0]

    print('='*70)
    print('departure_transition_2 converged:', dt2_converged)
    print('departure_transition_2 throttle/tva(deg) end:', dt2_throttle, '/', dt2_tva*180/3.14159265)
    print('descent_3 converged:', d3_converged)
    print('descent_3 throttle/tva(deg) end:', d3_throttle, '/', d3_tva*180/3.14159265)
    print('Total time (min):', round((tf-ti)/60, 2))
    print('='*70)


if __name__ == '__main__':
    log_path = os.path.join(base_dir, 'profile_fix_check_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.log')
    log_file = open(log_path, 'w', encoding='utf-8', errors='replace')
    sys.stdout = _Tee(sys.stdout, log_file)
    sys.stderr = _Tee(sys.stderr, log_file)
    print('Logging to: ' + log_path)
    main()
