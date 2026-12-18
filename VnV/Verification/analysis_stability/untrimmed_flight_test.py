# vlm_pertubation_test.py
# 
# Created: May 2024, M. Clarke
 
# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 
import RCAIDE 
from RCAIDE.Framework.Core import Units     
from RCAIDE.Library.Plots       import *  

# python imports  
import pylab as plt
import numpy as np 


# local imports 
import sys 
import os

base_dir = os.path.dirname(os.path.abspath(__file__))

vehicles_path = os.path.abspath(
    os.path.join(base_dir, "..", "..", "Vehicles")
)

if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)
from Navion    import vehicle_setup, configs_setup     
import time
# ----------------------------------------------------------------------
#   Main
# ----------------------------------------------------------------------

def main(): 
    ti = time.time()
    
    # vehicle data
    vehicle  = vehicle_setup() 

    # append slat to exercise the Slat branch in evaluate_no_surrogate
    slat                     = RCAIDE.Library.Components.Wings.Control_Surfaces.Slat()
    slat.tag                 = 'slat'
    slat.span_fraction_start = 0.1
    slat.span_fraction_end   = 0.7
    slat.deflection          = 0.0 * Units.degrees
    slat.chord_fraction      = 0.1
    vehicle.wings.main_wing.append_control_surface(slat)

    # Set up vehicle configs
    configs  = configs_setup(vehicle) 

    # create analyses
    analyses = analyses_setup(configs)

    # mission analyses
    mission  = mission_setup(analyses) 

    # create mission instances (for multiple types of missions)
    missions = missions_setup(mission) 

    # mission analysis 
    results = missions.base_mission.evaluate() 

    CL        = results.segments.cruise.conditions.aerodynamics.coefficients.lift.total[0][0]
    CL_true   = 0.729644445712727
    CL_diff   = np.abs(CL - CL_true)
    print('Error: ',CL_diff)
    assert np.abs(CL_diff/CL_true) < 1e-6

    # regression guard: evaluate_no_surrogate() once stored the Slat drag derivative under the
    # Clift_delta_s key instead of Cdrag_delta_s, leaving Cdrag_delta_s at its zero default.
    Cdrag_delta_s = results.segments.cruise.conditions.static_stability.derivatives.Cdrag_delta_s[0][0]
    Clift_delta_s = results.segments.cruise.conditions.static_stability.derivatives.Clift_delta_s[0][0]
    print('Cdrag_delta_s:', Cdrag_delta_s, 'Clift_delta_s:', Clift_delta_s)
    assert Cdrag_delta_s != 0.0
    assert Cdrag_delta_s != Clift_delta_s

    check_slopes_of_a_second_configuration(analyses_setup(configs))
    check_slopes_follow_a_changed_aircraft(missions.base_mission, results)


    elapsed_time = time.time() - ti
    elapsed_time_min = elapsed_time / 60
    print('Elapsed time (min): ', elapsed_time_min)
    return  
def check_slopes_of_a_second_configuration(analyses):
    """Only the first segment's aerodynamic analysis is initialized, and the analyses of the other configurations
    take their evaluation from it: a second segment flown on another configuration's analyses must get its slopes
    as the first does."""
    mission = mission_setup(analyses)
    second  = RCAIDE.Framework.Mission.Segments.Untrimmed.Untrimmed()
    second.analyses.extend(analyses.cruise)
    second.tag             = "cruise_2"
    second.angle_of_attack = 5 * Units.degrees
    second.altitude        = 5000 * Units.feet
    second.air_speed       = 150 * Units.mph
    for axis in ('force_x', 'force_z', 'force_y', 'moment_y', 'moment_x', 'moment_z'):
        second.flight_dynamics[axis] = True
    second.assigned_control_variables.throttle.active               = True
    second.assigned_control_variables.throttle.initial_guess_values = [[0.5]]
    second.assigned_control_variables.throttle.assigned_propulsors  = [['ice_propeller']]
    mission.append_segment(second)

    results = mission.evaluate()
    first   = results.segments.cruise.conditions.static_stability.derivatives
    other   = results.segments.cruise_2.conditions.static_stability.derivatives
    for name in ('CM_alpha', 'CM_delta_e', 'Clift_alpha', 'CN_beta', 'CL_p'):
        print(name, first[name][0][0], other[name][0][0])
        assert other[name][0][0] != 0.0
        assert np.abs(other[name][0][0] - first[name][0][0]) < 1e-6 * np.abs(first[name][0][0])
    return


def check_slopes_follow_a_changed_aircraft(mission, results):
    """The slopes are taken once per converged segment: flying the same mission again after the tail is re-set
    must give the slopes of the new aircraft, not those left by the first flight."""
    first       = results.segments.cruise.conditions.static_stability.derivatives
    first_truth = {'CM_alpha': -1.1838812698213026, 'CM_delta_e': -1.545093718249974, 'Clift_alpha': 4.817230530281531}
    for name, truth in first_truth.items():
        print(name, first[name][0][0])
        assert np.abs(first[name][0][0] - truth) < 1e-6 * np.abs(truth)

    for segment in mission.segments:
        segment.analyses.vehicle.wings.horizontal_stabilizer.twists.root = 2. * Units.degrees
        segment.analyses.vehicle.wings.horizontal_stabilizer.twists.tip  = 2. * Units.degrees
    changed       = mission.evaluate().segments.cruise.conditions.static_stability.derivatives
    changed_truth = {'CM_alpha': -1.1866263053512887, 'CM_delta_e': -1.5714968429304952, 'Clift_alpha': 4.815073678928438}
    for name, truth in changed_truth.items():
        print(name, changed[name][0][0])
        assert np.abs(changed[name][0][0] - truth) < 1e-6 * np.abs(truth)
    return

# ----------------------------------------------------------------------
#   Define the Vehicle Analyses
# ----------------------------------------------------------------------

def analyses_setup(configs):

    analyses = RCAIDE.Framework.Analyses.Analysis.Container()

    # build a base analysis for each config
    for tag,config in configs.items():
        analysis = base_analysis(config, configs)
        analyses[tag] = analysis

    return analyses


def base_analysis(vehicle, configs):

    # ------------------------------------------------------------------
    #   Initialize the Analyses
    # ------------------------------------------------------------------     
    analyses = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle =  vehicle

    # ------------------------------------------------------------------
    #  Geometry
    geometry = RCAIDE.Framework.Analyses.Geometry.Geometry() 
    analyses.append(geometry)

    # ------------------------------------------------------------------
    #  Aerodynamics Analysis
    aerodynamics = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()  
    aerodynamics.settings.use_surrogate                 = False 
    analyses.append(aerodynamics) 

    # ------------------------------------------------------------------
    #  Weights
    weights = RCAIDE.Framework.Analyses.Weights.Electric_General_Aviation() 
    analyses.append(weights) 

    # ------------------------------------------------------------------
    #  Stability Analysis
    stability = RCAIDE.Framework.Analyses.Stability.Vortex_Lattice_Method()  
    stability.settings.use_surrogate                = False 
    analyses.append(stability)
    
    # ------------------------------------------------------------------
    #  Energy
    energy= RCAIDE.Framework.Analyses.Energy.Energy() 
    analyses.append(energy)

    # ------------------------------------------------------------------
    #  Planet Analysis
    planet = RCAIDE.Framework.Analyses.Planets.Earth()
    analyses.append(planet)

    # ------------------------------------------------------------------
    #  Atmosphere Analysis
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    analyses.append(atmosphere)   

    # done!
    return analyses  

def plot_mission(results): 

    # Plot Aircraft Stability 
    plot_longitudinal_stability(results)  
    
    plot_lateral_stability(results) 
    
    plot_flight_forces_and_moments(results) 
      
    return
 
# ----------------------------------------------------------------------
#   Define the Mission
# ----------------------------------------------------------------------

def mission_setup(analyses):

    # ------------------------------------------------------------------
    #   Initialize the Mission
    # ------------------------------------------------------------------ 
 
    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag = 'mission'
  
    # unpack Segments module
    Segments = RCAIDE.Framework.Mission.Segments

    #   Cruise Segment: constant Speed, constant altitude 
    segment                           = Segments.Untrimmed.Untrimmed()
    segment.analyses.extend( analyses.base )   
    segment.tag                       = "cruise"
    segment.angle_of_attack           = 5 * Units.degrees
    segment.altitude                  = 5000 * Units.feet
    segment.air_speed                 = 150 * Units.mph

    segment.flight_dynamics.force_x   = True    
    segment.flight_dynamics.force_z   = True    
    segment.flight_dynamics.force_y   = True     
    segment.flight_dynamics.moment_y  = True 
    segment.flight_dynamics.moment_x  = True
    segment.flight_dynamics.moment_z  = True

    segment.assigned_control_variables.throttle.active               = True
    segment.assigned_control_variables.throttle.initial_guess_values = [[0.5]]
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['ice_propeller']] 
        
    mission.append_segment(segment)      

    return mission 

def missions_setup(mission): 
 
    missions         = RCAIDE.Framework.Mission.Missions()
    
    # base mission 
    mission.tag  = 'base_mission'
    missions.append(mission)
 
    return missions  
 

if __name__ == '__main__': 
    main()    
    plt.show()