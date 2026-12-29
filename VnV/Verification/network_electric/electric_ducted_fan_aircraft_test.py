# Regression/scripts/Tests/network_ducted_fan/electric_ducted_fan_netowrk.py
# 
# Created:  Jul 2023, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE imports  
import RCAIDE
from RCAIDE.Framework.Core                          import Units , Data 
from RCAIDE.Library.Plots                           import *        

# python imports     
import numpy as np  
import sys
import matplotlib.pyplot as plt  
import os

# local imports 
base_dir = os.path.dirname(os.path.abspath(__file__))

vehicles_path = os.path.abspath(
    os.path.join(base_dir, "..", "..", "Vehicles")
)

if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)
from NASA_X48    import vehicle_setup as vehicle_setup
from NASA_X48    import configs_setup as configs_setup 
import time

# ----------------------------------------------------------------------------------------------------------------------
#   Main
# ----------------------------------------------------------------------------------------------------------------------

def main():
    ti = time.time()

    regression_flag = True # Keep True for regression 
    ducted_fan_type  = ['Blade_Element_Momentum_Theory', 'Rankine_Froude_Momentum_Theory']
    
    # truth values 
    thrust_truth         = [50.103484895613725, 49.78965809410486]
   
    for i in range(len(ducted_fan_type)):  
        # vehicle data
        vehicle  = vehicle_setup(regression_flag, ducted_fan_type[i]) 
        # Set up vehicle configs
        configs  = configs_setup(vehicle)
    
        # create analyses
        analyses = analyses_setup(configs)
    
        # mission analyses 
        mission = mission_setup(analyses)
        
        # create mission instances (for multiple types of missions)
        missions = missions_setup(mission) 
         
        # mission analysis 
        results = missions.base_mission.evaluate()   
        
        
        if ducted_fan_type[i] ==  'Blade_Element_Momentum_Theory':  
            if regression_flag: # if regression skip test since we cannot run DFDC 
                error = Data()
                error.thrust   = 0
            else:   
                thurst         =  np.linalg.norm(results.segments.cruise.conditions.energy.propulsors['center_propulsor'].outputs.thrust, axis=1)
                error          = Data()
                print('Thrust', thurst[0])
                error.thrust   = np.max(np.abs(thrust_truth[i]   - thurst[0] ))        
                
        elif ducted_fan_type[i] ==  'Rankine_Froude_Momentum_Theory':  
            thurst         =  np.linalg.norm(results.segments.cruise.conditions.energy.propulsors['starboard_propulsor'].outputs.thrust, axis=1)
            error          = Data()
            print('Thrust', thurst[0])
            error.thrust   = np.max(np.abs(thrust_truth[i]   - thurst[0] ))   

            # the pack carries what the three fans draw, each motor's electrical power over its inverter's efficiency,
            # plus the cable loss of the bus
            energy         = results.segments.cruise.conditions.energy
            pack_power     = energy.sources['battery_pack'].power_draw[0, 0]
            fan_power      = energy.propulsors['starboard_propulsor'].inputs.power.electrical[0, 0]
            cable_loss     = energy.distributors['electrical_line'].outputs.power.thermal[0, 0]
            motor          = energy.converters['motor2']
            assert np.isclose(fan_power, motor.inputs.voltage[0, 0] * motor.inputs.current[0, 0] / 0.95, rtol=1e-10)
            assert cable_loss > 0
            assert np.isclose(pack_power, 3 * fan_power + cable_loss, rtol=1e-10)
            assert np.isclose(pack_power, 15630.138042938215, rtol=1e-6), pack_power
        
        print('Errors:')
        print(error)
        
        for k,v in list(error.items()):
            assert(np.abs(v)<1e-5) 


    elapsed_time = time.time() - ti
    elapsed_time_min = elapsed_time / 60
    print('Elapsed time (min): ', elapsed_time_min)
    return 

# ----------------------------------------------------------------------
#   Define the Vehicle Analyses
# ----------------------------------------------------------------------

def analyses_setup(configs):
    
    analyses = RCAIDE.Framework.Analyses.Analysis.Container()
    
    # build a base analysis for each config
    for tag,config in list(configs.items()):
        analysis = base_analysis(config)
        analyses[tag] = analysis
    
    return analyses

def plot_results(results):
    # Plots fligh conditions 
    plot_flight_conditions(results)  
    
    plot_battery_cell_conditions(results) 
    
    plot_aerodynamic_forces(results)

    return

def base_analysis(vehicle):

    # ------------------------------------------------------------------
    #   Initialize the Analyses
    # ------------------------------------------------------------------     
    analyses = RCAIDE.Framework.Analyses.Vehicle() 
    analyses.vehicle =  vehicle

    # ------------------------------------------------------------------
    # Weights
    weights = RCAIDE.Framework.Analyses.Weights.Electric_Drone() 
    analyses.append(weights)

    # ------------------------------------------------------------------    
    #  Geometry
    geometry = RCAIDE.Framework.Analyses.Geometry.Geometry() 
    analyses.append(geometry)
    
    # ------------------------------------------------------------------
    #  Aerodynamics Analysis
    aerodynamics =  RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()      
    aerodynamics.settings.number_of_spanwise_vortices    = 10 # reducing the number of vortices to speed up the test 
    aerodynamics.settings.number_of_chordwise_vortices   = 5  # reducing the number of vortices to speed up the test     
    analyses.append(aerodynamics)
  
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

# ----------------------------------------------------------------------
#   Define the Mission
# ----------------------------------------------------------------------
    
def mission_setup(analyses):
    
    # ------------------------------------------------------------------
    #   Initialize the Mission
    # ------------------------------------------------------------------
    
    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag = 'the_mission'
     
    # unpack Segments module
    Segments = RCAIDE.Framework.Mission.Segments 
    base_segment = Segments.Segment()
    base_segment.state.numerics.number_of_control_points = 16 
    
    # ------------------------------------------------------------------
    #   First Climb Segment: constant Mach, constant segment angle 
    # ------------------------------------------------------------------
    
    segment = Segments.Cruise.Constant_Speed_Constant_Altitude(base_segment)
    segment.tag = "cruise" 
    segment.analyses.extend( analyses.base ) 
    segment.altitude       = 5000  * Units.feet
    segment.air_speed      = 90 *  Units.mph
    segment.distance       = 5000  
    segment.initial_battery_conditions.state_of_charge               = 1.0
                
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active                  = True           
    segment.assigned_control_variables.throttle.assigned_propulsors     = [['center_propulsor','starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.throttle.initial_guess_values    = [[0.95]]    
    segment.assigned_control_variables.pitch_angle.active                = True        
    segment.assigned_control_variables.pitch_angle.initial_guess_values  = [[2.05 * Units.degree]]                   
      
    mission.append_segment(segment) 
    return mission

def missions_setup(mission):

    missions     = RCAIDE.Framework.Mission.Missions() 
    mission.tag  = 'base_mission'
    missions.append(mission)
    
    # done!
    return missions


if __name__ == '__main__': 
    main()    
    plt.show()
        
    
        
