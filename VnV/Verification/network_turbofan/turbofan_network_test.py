# turbofan_network_test.py
# 
# Created:  Dec 2023, M. Clarke 

""" setup file for segment test regression with a Boeing 737"""

# ----------------------------------------------------------------------
#   Imports
# ----------------------------------------------------------------------
# RCAIDE imports 
import RCAIDE
from RCAIDE.Framework.Core import Units ,  Data
from RCAIDE.Library.Plots             import *       

# python imports 
import numpy as np
import pylab as plt 
import sys
import os

# local imports 
base_dir = os.path.dirname(os.path.abspath(__file__))

vehicles_path = os.path.abspath(
    os.path.join(base_dir, "..", "..", "Vehicles")
)

if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)
from Boeing_737    import vehicle_setup as vehicle_setup
from Boeing_737    import configs_setup as configs_setup 
import time

# ----------------------------------------------------------------------
#   Main
# ----------------------------------------------------------------------

def main(): 
    ti = time.time()
    # -----------------------------------------
    # Multi-Point Mission Setup 
    # -----------------------------------------

    # vehicle data
    vehicle  = vehicle_setup() 
    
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
 
    # Extract sample values from computation  
    takeoff_thrust     = results.segments.takeoff.conditions.energy.propulsors['propulsor_1'].thrust[3][0]
    ICA_climb_CL       = results.segments.ica_climb.conditions.aerodynamics.coefficients.lift.total[2][0]
    climb_throttle_1   = results.segments.climb_1.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    climb_throttle_2   = results.segments.climb_2.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    climb_throttle_3   = results.segments.climb_3.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    climb_throttle_4   = results.segments.climb_4.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    climb_throttle_5   = results.segments.climb_5.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    climb_throttle_6   = results.segments.climb_6.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    climb_throttle_7   = results.segments.climb_7.conditions.energy.propulsors['propulsor_1'].throttle[3][0] 
    climb_throttle_8   = results.segments.climb_8.conditions.energy.propulsors['propulsor_1'].throttle[3][0] 
    climb_throttle_9   = results.segments.climb_9.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    climb_throttle_10   = results.segments.climb_10.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    cruise_CL_1        = results.segments.cruise_1.conditions.aerodynamics.coefficients.lift.total[2][0]
    cruise_CL_2        = results.segments.cruise_2.conditions.aerodynamics.coefficients.lift.total[2][0] 
    descent_throttle_1 = results.segments.descent_1.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    descent_2_CL       = results.segments.descent_2.conditions.aerodynamics.coefficients.lift.total[2][0]
    curved_cruise_CL   = results.segments.curved_cruise.conditions.aerodynamics.coefficients.lift.total[2][0] 
    descent_throttle_3 = results.segments.descent_2.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    single_pt_CL_1     = results.segments.single_point_1.conditions.aerodynamics.coefficients.lift.total[0][0]
    single_pt_CL_2     = results.segments.single_point_2.conditions.aerodynamics.coefficients.lift.total[0][0]     
    cruise_4_CL        = results.segments.cruise_4.conditions.aerodynamics.coefficients.lift.total[2][0]  
    cruise_5_CL        = results.segments.cruise_5.conditions.aerodynamics.coefficients.lift.total[2][0] 
    cruise_6_CL        = results.segments.cruise_6.conditions.aerodynamics.coefficients.lift.total[2][0]    
    cruise_7_CL        = results.segments.cruise_7.conditions.aerodynamics.coefficients.lift.total[2][0]   
    cruise_8_CL        = results.segments.cruise_8.conditions.aerodynamics.coefficients.lift.total[2][0]
    descent_throttle_4 = results.segments.descent_3.conditions.energy.propulsors['propulsor_1'].throttle[3][0]
    landing_thrust     = results.segments.landing.conditions.energy.propulsors['propulsor_1'].thrust[3][0]
    
    #print values for resetting regression
    show_vals = True
    if show_vals:
        data = [takeoff_thrust, ICA_climb_CL, climb_throttle_1,   climb_throttle_2,   climb_throttle_3,   climb_throttle_4,   climb_throttle_5,  
                climb_throttle_6,   climb_throttle_7,   climb_throttle_8,   climb_throttle_9, climb_throttle_10,
                cruise_CL_1,  cruise_CL_2,   descent_throttle_1, descent_2_CL, curved_cruise_CL, descent_throttle_3,
                single_pt_CL_1,     single_pt_CL_2,     cruise_4_CL,   cruise_5_CL, cruise_6_CL,cruise_7_CL,cruise_8_CL, 
                descent_throttle_4,  landing_thrust]
        for val in data:
            print(val)
    
    # Truth values
    takeoff_thrust_truth     = 97347.93566737135
    ICA_climb_CL_truth       = 1.6903550549084199
    climb_throttle_1_truth   = 0.9835194820084169
    climb_throttle_2_truth   = 0.9201928457487474
    climb_throttle_3_truth   = 0.7435217038411913
    climb_throttle_4_truth   = 0.8513756889965424
    climb_throttle_5_truth   = 0.9112136055739666
    climb_throttle_6_truth   = 0.895342677355731
    climb_throttle_7_truth   = 0.9106438580350695
    climb_throttle_8_truth   = 0.7864538962871928
    climb_throttle_9_truth   = 0.8719836660137702
    climb_throttle_10_truth  = 0.8373020774892458
    cruise_CL_1_truth        = 0.6836301489501776
    cruise_CL_2_truth        = 0.5286802395302287
    descent_throttle_1_truth = 0.4003754731553205
    descent_2_CL_truth       = 0.6984276587453824
    curved_cruise_CL_truth   = 1.3123154271216615
    descent_throttle_3_truth = 0.1
    single_pt_CL_1_truth     = 0.24449778496873656
    single_pt_CL_2_truth     = 0.0001859290788933039
    cruise_4_CL_truth        = 0.49814554366062647
    cruise_5_CL_truth        = 0.49814153579003784
    cruise_6_CL_truth        = 0.3386385660832985
    cruise_7_CL_truth        = 0.33236832983322934
    cruise_8_CL_truth        = 0.3268278316978557
    descent_throttle_4_truth = 0.5436814315486875
    landing_thrust_truth     = 4270.067878632428
    
    # Store errors 
    error = Data()
    error.takeoff_thrust     = np.max(np.abs((takeoff_thrust       - takeoff_thrust_truth)/takeoff_thrust_truth)) 
    error.ICA_climb_CL       = np.max((np.abs(ICA_climb_CL         - ICA_climb_CL_truth))/ICA_climb_CL_truth)   
    error.climb_throttle_1   = np.max((np.abs(climb_throttle_1     - climb_throttle_1_truth))/climb_throttle_1_truth)  
    error.climb_throttle_2   = np.max((np.abs(climb_throttle_2     - climb_throttle_2_truth))/climb_throttle_2_truth)   
    error.climb_throttle_3   = np.max((np.abs(climb_throttle_3     - climb_throttle_3_truth))/climb_throttle_3_truth)   
    error.climb_throttle_4   = np.max((np.abs(climb_throttle_4     - climb_throttle_4_truth))/climb_throttle_4_truth)   
    error.climb_throttle_5   = np.max((np.abs(climb_throttle_5     - climb_throttle_5_truth))/climb_throttle_5_truth)   
    error.climb_throttle_6   = np.max((np.abs(climb_throttle_6     - climb_throttle_6_truth))/climb_throttle_6_truth)   
    error.climb_throttle_7   = np.max((np.abs(climb_throttle_7     - climb_throttle_7_truth))/climb_throttle_7_truth)   
    error.climb_throttle_8   = np.max((np.abs(climb_throttle_8     - climb_throttle_8_truth))/climb_throttle_8_truth)  
    error.climb_throttle_9   = np.max((np.abs(climb_throttle_9     - climb_throttle_9_truth))/climb_throttle_9_truth) 
    error.climb_throttle_10  = np.max((np.abs(climb_throttle_10    - climb_throttle_10_truth))/climb_throttle_10_truth) 
    error.cruise_CL_1        = np.max((np.abs(cruise_CL_1          - cruise_CL_1_truth ))/cruise_CL_1_truth)      
    error.cruise_CL_2        = np.max((np.abs(cruise_CL_2         - cruise_CL_2_truth ))/cruise_CL_2_truth)     
    error.descent_throttle_1 = np.max((np.abs(descent_throttle_1   - descent_throttle_1_truth))/descent_throttle_1_truth) 
    error.descent_2_CL       = np.max((np.abs(descent_2_CL         - descent_2_CL_truth))/descent_2_CL_truth) 
    error.curved_cruise_CL   = np.max((np.abs(curved_cruise_CL     - curved_cruise_CL_truth))/curved_cruise_CL_truth)
    error.descent_throttle_3 = np.max((np.abs(descent_throttle_3   - descent_throttle_3_truth))/descent_throttle_3_truth)
    error.single_pt_CL_1     = np.max((np.abs(single_pt_CL_1       - single_pt_CL_1_truth ))/single_pt_CL_1_truth)     
    error.single_pt_CL_2     = np.max((np.abs(single_pt_CL_2       - single_pt_CL_2_truth ))/single_pt_CL_2_truth)  
    error.cruise_4_CL        = np.max((np.abs(cruise_4_CL         - cruise_4_CL_truth))/cruise_4_CL_truth)      
    error.cruise_5_CL        = np.max((np.abs(cruise_5_CL         - cruise_5_CL_truth))/cruise_5_CL_truth)   
    error.cruise_6_CL        = np.max((np.abs(cruise_6_CL         - cruise_6_CL_truth ))/cruise_6_CL_truth)      
    error.cruise_7_CL        = np.max((np.abs(cruise_7_CL         - cruise_7_CL_truth ))/cruise_7_CL_truth)      
    error.cruise_8_CL        = np.max((np.abs(cruise_8_CL         - cruise_8_CL_truth ))/cruise_8_CL_truth)         
    error.descent_throttle_4 = np.max((np.abs(descent_throttle_4  - descent_throttle_4_truth))/descent_throttle_4_truth)  
    error.landing_thrust     = np.max((np.abs(landing_thrust      - landing_thrust_truth))/landing_thrust_truth)
     
    rows = [
        ('takeoff_thrust',     takeoff_thrust,     takeoff_thrust_truth),
        ('ICA_climb_CL',       ICA_climb_CL,       ICA_climb_CL_truth),
        ('climb_throttle_1',   climb_throttle_1,   climb_throttle_1_truth),
        ('climb_throttle_2',   climb_throttle_2,   climb_throttle_2_truth),
        ('climb_throttle_3',   climb_throttle_3,   climb_throttle_3_truth),
        ('climb_throttle_4',   climb_throttle_4,   climb_throttle_4_truth),
        ('climb_throttle_5',   climb_throttle_5,   climb_throttle_5_truth),
        ('climb_throttle_6',   climb_throttle_6,   climb_throttle_6_truth),
        ('climb_throttle_7',   climb_throttle_7,   climb_throttle_7_truth),
        ('climb_throttle_8',   climb_throttle_8,   climb_throttle_8_truth),
        ('climb_throttle_9',   climb_throttle_9,   climb_throttle_9_truth),
        ('climb_throttle_10',  climb_throttle_10,  climb_throttle_10_truth),
        ('cruise_CL_1',        cruise_CL_1,        cruise_CL_1_truth),
        ('cruise_CL_2',        cruise_CL_2,        cruise_CL_2_truth),
        ('descent_throttle_1', descent_throttle_1, descent_throttle_1_truth),
        ('descent_2_CL',       descent_2_CL,       descent_2_CL_truth),
        ('curved_cruise_CL',   curved_cruise_CL,   curved_cruise_CL_truth),
        ('descent_throttle_3', descent_throttle_3, descent_throttle_3_truth),
        ('single_pt_CL_1',     single_pt_CL_1,     single_pt_CL_1_truth),
        ('single_pt_CL_2',     single_pt_CL_2,     single_pt_CL_2_truth),
        ('cruise_4_CL',        cruise_4_CL,        cruise_4_CL_truth),
        ('cruise_5_CL',        cruise_5_CL,        cruise_5_CL_truth),
        ('cruise_6_CL',        cruise_6_CL,        cruise_6_CL_truth),
        ('cruise_7_CL',        cruise_7_CL,        cruise_7_CL_truth),
        ('cruise_8_CL',        cruise_8_CL,        cruise_8_CL_truth),
        ('descent_throttle_4', descent_throttle_4, descent_throttle_4_truth),
        ('landing_thrust',     landing_thrust,     landing_thrust_truth),
    ]
    divider = '-' * 72
    print('\n' + divider)
    print(f"  {'Parameter':<22} {'Computed':>14} {'Truth':>14} {'Rel. Error':>12}")
    print(divider)
    for name, computed, truth in rows:
        print(f"  {name:<22} {computed:>14.8g} {truth:>14.8g} {error[name]:>12.3e}")
    print(divider + '\n')

    for k,v in list(error.items()):
        assert(np.abs(v)<1e-6)
        
    plot_results(results)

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


def base_analysis(vehicle):

    # ------------------------------------------------------------------
    #   Initialize the Analyses
    # ------------------------------------------------------------------     
    analyses = RCAIDE.Framework.Analyses.Vehicle() 
    analyses.vehicle =  vehicle
    
    # ------------------------------------------------------------------
    #  geometry
    geometry = RCAIDE.Framework.Analyses.Geometry.Geometry()
    geometry.settings.overwrite_reference        = False
    analyses.append(geometry)

    # ------------------------------------------------------------------
    #  Weights
    weights                                          = RCAIDE.Framework.Analyses.Weights.Conventional_Transport() 
    weights.settings.FLOPS.fidelity = 'Complex'   # detailed FLOPS wing for the cranked wing
    analyses.append(weights)
 
    #  Aerodynamics Analysis
    aerodynamics                                        = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()  
    analyses.append(aerodynamics)
  
    #  Energy
    energy                                           = RCAIDE.Framework.Analyses.Energy.Energy() 
    analyses.append(energy)
 
    #  Planet Analysis
    planet                                           = RCAIDE.Framework.Analyses.Planets.Earth()
    analyses.append(planet)

    # ------------------------------------------------------------------
    #  Atmosphere Analysis
    atmosphere                                       = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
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
  
    Segments = RCAIDE.Framework.Mission.Segments 
    base_segment = Segments.Segment()
    base_segment.state.numerics.number_of_control_points = 4  
 
    # ------------------------------------------------------------------------------------------------------------------------------------
    #   Takeoff Roll
    # ------------------------------------------------------------------------------------------------------------------------------------

    segment = Segments.Ground.Takeoff(base_segment)
    segment.tag = "Takeoff"
    segment.analyses.extend( analyses.takeoff )
    segment.velocity_start                                           = 100.* Units.knots
    segment.velocity_end                                             = 150 * Units.knots
    segment.friction_coefficient                                     = 0.04
    segment.altitude                                                 = 0.0
    segment.state.numerics.mission_solver.type                       = "root_finder"
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Climb Segment to 2500ft: Constant Throttle Constant TAS (250kts @ 2000ft)
    # ------------------------------------------------------------------

    segment = Segments.Climb.Constant_Throttle_Constant_Speed(base_segment)
    segment.tag = "ICA_climb"
    segment.analyses.extend( analyses.cruise )
    segment.air_speed = 150 * Units.knots
    segment.altitude_start                                           = 0.0
    segment.altitude_end   = 2500   * Units.ft
    segment.throttle = 0.94

    # define flight dynamics to model
    segment.flight_dynamics.force_x                      = True
    segment.flight_dynamics.force_z                      = True

    # define flight controls
    segment.assigned_control_variables.throttle.active               = False
    segment.assigned_control_variables.pitch_angle.active             = True
    segment.assigned_control_variables.angle_of_attack.active        = True

    mission.append_segment(segment)

    # ------------------------------------------------------------------------------------------------------------------------------------
    #    Climb 1 : Constant Speed Constant Rate
    # ------------------------------------------------------------------------------------------------------------------------------------
    segment = Segments.Climb.Constant_Speed_Constant_Rate(base_segment)
    segment.tag = "climb_1"
    segment.analyses.extend( analyses.takeoff )
    segment.altitude_start                                           =  2500   * Units.ft
    segment.altitude_end                                             = 1.0  * Units.km
    segment.air_speed                                                = 150   * Units.knots
    segment.climb_rate                                               = 10.0  * Units['m/s']

    # define flight dynamics to model
    segment.flight_dynamics.force_x                                  = True
    segment.flight_dynamics.force_z                                  = True

    # define flight controls
    segment.assigned_control_variables.throttle.active               = True
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']]
    segment.assigned_control_variables.pitch_angle.active             = True

    mission.append_segment(segment)


    # ------------------------------------------------------------------------------------------------------------------------------------
    #   Climb 2 : Constant Dynamic Pressure Constant Angle
    # ------------------------------------------------------------------------------------------------------------------------------------
    segment = Segments.Climb.Constant_Dynamic_Pressure_Constant_Angle(base_segment)
    segment.tag = "climb_2"
    segment.analyses.extend( analyses.base )
    segment.altitude_end                                             = 2.    * Units.km
    segment.climb_angle                                              = 5.   * Units.degrees
    segment.dynamic_pressure                                         = 3800 * Units.pascals

    # define flight dynamics to model
    segment.flight_dynamics.force_x                                  = True
    segment.flight_dynamics.force_z                                  = True

    # define flight controls
    segment.assigned_control_variables.throttle.active               = True
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']]
    segment.assigned_control_variables.pitch_angle.active             = True

    mission.append_segment(segment)

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Climb 3 : Constant Dynamic Pressure Constant Rate 
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Climb.Constant_Dynamic_Pressure_Constant_Rate(base_segment)
    segment.tag = "climb_3"
    segment.analyses.extend( analyses.base )  
    segment.altitude_start                                           = 2.   * Units.km
    segment.altitude_end                                             = 3.   * Units.km
    segment.climb_rate                                               = 730. * Units['ft/min']    
    segment.dynamic_pressure                                         = 12000 * Units.pascals 

    segment.state.numerics.mission_solver.type       = "optimize"
    segment.state.numerics.mission_solver.objective  = "power"  #options: # None, energy , power
    
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
      
    mission.append_segment(segment)
    
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Climb 4 : Constant Mach Constant Angle 
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Climb.Constant_Mach_Constant_Angle(base_segment)
    segment.tag = "climb_4"
    segment.analyses.extend( analyses.base )  
    segment.altitude_start                                           = 3.   * Units.km
    segment.altitude_end                                             = 4.   * Units.km
    segment.mach_number                                              = 0.5
    segment.climb_angle                                              = 3.5 * Units.degrees  
    segment.assigned_control_variables.altitude.active               = True
    segment.assigned_control_variables.altitude.bounds               = [[-10, 20000]]

    segment.state.numerics.mission_solver.type       = "optimize"
    segment.state.numerics.mission_solver.objective  = None
    
    # define flight dynamics to model           
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
      
    mission.append_segment(segment)

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Climb 5 : 
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Climb.Constant_Speed_Constant_Angle(base_segment)
    segment.tag = "climb_5"
    segment.analyses.extend( analyses.base )  
    segment.altitude_end                                             = 5.    * Units.km
    segment.air_speed                                                = 200   * Units.m / Units.s
    segment.climb_angle                                              = 3.5 * Units.degrees  
    
    # define flight dynamics to model            
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
       
    mission.append_segment(segment)
    
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Climb 6 : 
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Climb.Constant_Mach_Linear_Altitude(base_segment)
    segment.tag = "climb_6"
    segment.analyses.extend( analyses.base )  
    segment.altitude_end                                             = 6. * Units.km
    segment.distance                                                 = 25. * Units.km  # ~2.3 deg, ~2000 ft/min
    segment.mach_number                                              = 0.75
                                                           
    # define flight dynamics to model                      
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Climb 7 : Constant Speed Linear Altitude 
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Climb.Constant_Speed_Linear_Altitude(base_segment)
    segment.tag = "climb_7"
    segment.analyses.extend( analyses.base )  
    segment.altitude_end                                             = 7.    * Units.km
    segment.distance                                                 = 25.   * Units.km  # ~2.3 deg, ~1800 ft/min
    segment.air_speed                                                = 230.  * Units.m / Units.s
                 
    # define flight dynamics to model              
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    mission.append_segment(segment)
 
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Climb 8 : Constant EAS Constant Rate 
    # ------------------------------------------------------------------------------------------------------------------------------------  
    segment = Segments.Climb.Constant_EAS_Constant_Rate(base_segment)
    segment.tag = "climb_8"
    segment.analyses.extend( analyses.base )  
    segment.altitude_end                                            = 8.   * Units.km    
    segment.equivalent_air_speed                                    = 150. * Units.m / Units.s
    segment.climb_rate                                              = 1.   
               
    # define flight dynamics to model            
    segment.flight_dynamics.force_x                                 = True  
    segment.flight_dynamics.force_z                                 = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active              = True           
    segment.assigned_control_variables.throttle.assigned_propulsors = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active            = True                
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Climb 9 : Constant EAS Constant Rate 
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Climb.Constant_CAS_Constant_Rate(base_segment)
    segment.tag = "climb_9"
    segment.analyses.extend( analyses.base )  
    segment.altitude_end                                            = 10.9 * Units.km    
    segment.calibrated_air_speed                                    = 150. * Units.m / Units.s
    segment.climb_rate                                              = 1.  
               
    # define flight dynamics to model            
    segment.flight_dynamics.force_x                                 = True  
    segment.flight_dynamics.force_z                                 = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active              = True           
    segment.assigned_control_variables.throttle.assigned_propulsors = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active            = True                
     
    mission.append_segment(segment)

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Climb 11 : Constant Mach Constant Angle 
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Climb.Constant_Mach_Constant_Angle(base_segment)
    segment.tag = "climb_10"
    segment.analyses.extend( analyses.base )  
    segment.altitude_start                                           = 3.   * Units.km
    segment.altitude_end                                             = 4.1   * Units.km
    segment.mach_number                                              = 0.5
    segment.climb_angle                                              = 3.5 * Units.degrees  
    
    segment.state.numerics.mission_solver.type       = "optimize"
    segment.state.numerics.mission_solver.objective  = None
    
    # define flight dynamics to model           
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True    
    segment.assigned_control_variables.altitude.active               = True            
      
    mission.append_segment(segment)
    
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Cruise Segment 1: constant Speed, constant altitude
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Cruise.Constant_Dynamic_Pressure_Constant_Altitude(base_segment)
    segment.tag = "cruise_1" 
    segment.analyses.extend(analyses.base) 
    segment.altitude                                                 = 11. * Units.km    
    # q giving the 213.8 m/s this cruise has flown: its density was once taken at sea level, where 28000 Pa
    # gives that speed; at 11 km 28000 Pa is Mach 1.33
    segment.dynamic_pressure                                         = 8340 * Units.pascals
    segment.distance                                                 = 500 * Units.km  
               
    # define flight dynamics to model            
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)     
    
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Cruise Segment 2 : Constant Pitch Rate Constant Altltude
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Cruise.Constant_Pitch_Rate_Constant_Altitude(base_segment)
    segment.tag = "cruise_2" 
    segment.analyses.extend(analyses.base) 
    segment.altitude                                                = 11. * Units.km    
    segment.pitch_rate                                              = 0.0001  * Units['rad/s/s']
    segment.pitch_final                                             = 4.  * Units.degrees 
    segment.distance                                                = 500 * Units.km   
                
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                 = True  
    segment.flight_dynamics.force_z                                 = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active              = True           
    segment.assigned_control_variables.throttle.assigned_propulsors = [['propulsor_1','propulsor_2']]
    segment.assigned_control_variables.throttle.initial_guess       = True 
    segment.assigned_control_variables.throttle.initial_guess_values= [[0.9]] 
    segment.assigned_control_variables.velocity.active              = True           
    segment.assigned_control_variables.velocity.initial_guess       = True     
    segment.assigned_control_variables.velocity.initial_guess_values= [[ 200]] 
        
    mission.append_segment(segment)   

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Cruise Segment 3 : Constant Pitch Rate Constant Altltude
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Cruise.Constant_Pitch_Rate_Constant_Altitude(base_segment)
    segment.tag = "cruise_3" 
    segment.analyses.extend(analyses.base) 
    segment.altitude                                                = 11. * Units.km    
    segment.pitch_rate                                              = 0.00015  * Units['rad/s/s']
    segment.pitch_final                                             = 4.  * Units.degrees 
    segment.distance                                                = 500 * Units.km   
                
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                 = True  
    segment.flight_dynamics.force_z                                 = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active              = True           
    segment.assigned_control_variables.throttle.assigned_propulsors = [['propulsor_1','propulsor_2']]
    segment.assigned_control_variables.throttle.initial_guess       = True 
    segment.assigned_control_variables.throttle.initial_guess_values= [[0.9]] 
    segment.assigned_control_variables.velocity.active              = True           
    segment.assigned_control_variables.velocity.initial_guess       = True     
    segment.assigned_control_variables.velocity.initial_guess_values= [[ 200]] 
    segment.assigned_control_variables.velocity.bounds              = [[-2, 343]]
        
    mission.append_segment(segment)   
    
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Descent Segment 1: Constant Speed Constant Angle 
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Descent.Constant_Speed_Constant_Angle(base_segment)
    segment.tag = "descent_1" 
    segment.analyses.extend( analyses.base ) 
    segment.altitude_start                                           = 12. * Units.km    
    segment.air_speed                                                = 150 * Units.m / Units.s 
    segment.altitude_end                                             = 6  * Units.km  
                
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)
    

    # ------------------------------------------------------------------------------------------------------------------------------------
    #   Descent 2 : Constant Throttle Constant Speed
    # ------------------------------------------------------------------------------------------------------------------------------------
    segment = Segments.Descent.Constant_Throttle_Constant_Speed(base_segment)
    segment.tag = "descent_2"
    segment.analyses.extend( analyses.base )
    segment.altitude_start                                               = 6.   * Units.km 
    segment.altitude_end                                                 = 5.   * Units.km
    segment.air_speed                                                    =  150 * Units.m / Units.s 
    segment.throttle                                                     = 0.1

    # define flight dynamics to model
    segment.flight_dynamics.force_x                                      = True
    segment.flight_dynamics.force_z                                      = True

    # define flight controls
    segment.assigned_control_variables.angle_of_attack.active                 = True
    segment.assigned_control_variables.angle_of_attack.initial_guess          = True
    segment.assigned_control_variables.angle_of_attack.initial_guess_values   = [[ 1.0 * Units.deg]]
    segment.assigned_control_variables.pitch_angle.active                 = True
    segment.assigned_control_variables.pitch_angle.initial_guess          = True
    segment.assigned_control_variables.pitch_angle.initial_guess_values   = [[ 5.0 * Units.deg]]

    mission.append_segment(segment)
    

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Curved Cruise Segment : Constant Radius Constant Speed Constant Altltude
    # ------------------------------------------------------------------------------------------------------------------------------------  
    segment     = Segments.Cruise.Curved_Constant_Radius_Constant_Speed_Constant_Altitude(base_segment)
    segment.tag = "curved_cruise" 
    segment.analyses.extend( analyses.base )   
    segment.altitude                                                  = 5  * Units.km  
    segment.air_speed                                                 = 240 * Units['mph']
    segment.turn_radius                                               = 1000 * Units.mile  
    segment.start_true_course                                         = 10 * Units.degrees 
    segment.turn_angle                                                = -1.0 * Units.degrees # + indicated right hand turn, negative indicates left-hand turn
    
    # define flight dynamics to model 
    segment.flight_dynamics.force_x                                   = True    
    segment.flight_dynamics.force_z                                   = True    
                
    # define flight controls              
    segment.assigned_control_variables.throttle.active                = True           
    segment.assigned_control_variables.throttle.assigned_propulsors   = [['propulsor_1','propulsor_2']]   
    segment.assigned_control_variables.pitch_angle.active              = True   
    
    mission.append_segment(segment)
    

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Descent Segment 2: Constant CAS Constant Angle 
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Descent.Constant_CAS_Constant_Rate(base_segment)
    segment.tag = "descent_3" 
    segment.analyses.extend( analyses.base ) 
    segment.altitude_end                                             = 2500. * Units.feet
    segment.descent_rate                                             = 2.  * Units.m / Units.s
    segment.calibrated_air_speed                                     = 100 * Units.m / Units.s
                
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
     
    mission.append_segment(segment) 

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #  Single Point Segment 1: constant Speed, constant altitude
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Single_Point.Set_Speed_Set_Altitude(base_segment)
    segment.tag = "single_point_1" 
    segment.analyses.extend(analyses.base) 
    segment.altitude                                                 =  2500. * Units.feet
    segment.air_speed                                                =  200. * Units['m/s']  
               
    # define flight dynamics to model            
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
     
    mission.append_segment(segment)    
    
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #  Single Point Segment 2: constant Speed, constant altitude
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Single_Point.Set_Speed_Set_Throttle(base_segment)
    segment.tag = "single_point_2" 
    segment.analyses.extend(analyses.base) 
    segment.altitude                                                 =  2500. * Units.feet
    segment.air_speed                                                =  200. * Units['m/s']   
    segment.throttle                                                 =  0.5 
               
    # define flight dynamics to model            
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls   
    segment.assigned_control_variables.acceleration.active           = True             
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)    

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #  Single Point Segment 3: constant Speed, constant altitude
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Single_Point.Set_Speed_Set_Throttle(base_segment)
    segment.tag = "single_point_3" 
    segment.analyses.extend(analyses.base) 
    segment.altitude                                                 =  2500. * Units.feet
    segment.air_speed                                                =  210. * Units['m/s']   
    segment.throttle                                                 =  0.5 
               
    # define flight dynamics to model            
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls   
    segment.assigned_control_variables.acceleration.active           = True   
    segment.assigned_control_variables.acceleration.bounds           = [[-2, 60]]
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)    
    
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Loiter Segment: Constant Dynamic Pressure Constant Altitude Loiter
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Cruise.Constant_Dynamic_Pressure_Constant_Altitude_Loiter(base_segment)
    segment.tag = "cruise_4" 
    segment.analyses.extend(analyses.base) 
    segment.altitude                                                 = 2500  * Units.feet
    # q giving the 140.0 m/s this loiter has flown (its density was once taken at sea level, where 12000 Pa
    # gives that speed)
    segment.dynamic_pressure                                         = 11150 * Units.pascals
                
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)  
    
        
    
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Loiter Segment: Constant Dynamic Pressure Constant Altitude Loiter
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Cruise.Constant_Dynamic_Pressure_Constant_Altitude_Loiter(base_segment)
    segment.tag = "cruise_5" 
    segment.analyses.extend(analyses.base) 
    segment.altitude                                                 = 2500  * Units.feet
    # q giving the 140.0 m/s this loiter has flown (its density was once taken at sea level, where 12000 Pa
    # gives that speed)
    segment.dynamic_pressure                                         = 11150 * Units.pascals
                
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)   
    

    
    # ------------------------------------------------------------------
    #   Loiter Segment: constant mach, constant time
    # ------------------------------------------------------------------
    
    segment = Segments.Cruise.Constant_Mach_Constant_Altitude_Loiter(base_segment)
    segment.tag = "cruise_6"

    segment.analyses.extend(analyses.cruise) 
    segment.mach_number                                              = 0.5
    segment.time                                                     = 30.0 * Units.minutes
               
    # define flight dynamics to model            
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)    
    

    
    # ------------------------------------------------------------------
    #   Loiter Segment: constant mach, constant time
    # ------------------------------------------------------------------
    
    segment = Segments.Cruise.Constant_Speed_Constant_Altitude_Loiter(base_segment)
    segment.tag = "cruise_7"

    segment.analyses.extend(analyses.cruise) 
    segment.airpseed                                                 = 168.6785
    segment.time                                                     = 30.0 * Units.minutes
               
    # define flight dynamics to model            
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)    
    
        
    # ------------------------------------------------------------------
    #   Cruise Segment: constant speed, constant altitude
    # ------------------------------------------------------------------
    
    segment = Segments.Cruise.Constant_Mach_Constant_Altitude(base_segment)
    segment.tag = "cruise_8"
    
    segment.analyses.extend( analyses.cruise )
    segment.altitude                                                 = 2500  * Units.feet
    segment.mach_number                                              = 0.5
    segment.distance                                                 = 140.0 * Units.nautical_mile    
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)
       
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Descent Segment: Constant EAS Constant Rate
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    segment = Segments.Descent.Constant_EAS_Constant_Rate(base_segment)
    segment.tag = "descent_4" 
    segment.analyses.extend( analyses.landing ) 
    segment.altitude_start                                           = 2500  * Units.feet
    segment.altitude_end                                             = 0  * Units.feet 
    segment.descent_rate                                             = 3.  * Units.m / Units.s
    segment.equivalent_air_speed                                     = 100 * Units.m / Units.s 
                
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)   

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Landing Roll
    # ------------------------------------------------------------------------------------------------------------------------------------ 

    segment = Segments.Ground.Landing(base_segment)
    segment.tag = "landing"
    segment.analyses.extend( analyses.reverse_thrust )
    segment.velocity_start                                                = 150 * Units.knots
    segment.velocity_end                                                  = 10 * Units.knots
    segment.friction_coefficient                                          = 0.4
    segment.altitude                                                      = 0.0
    segment.assigned_control_variables.elapsed_time.active                = True
    segment.assigned_control_variables.elapsed_time.initial_guess_values  = [[30.]]
    segment.state.numerics.mission_solver.type                            = "root_finder"
    mission.append_segment(segment)       

    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Non Converged Segment : Constant_Dynamic_Pressure_Constant_Altitude_Loiter
    # ------------------------------------------------------------------------------------------------------------------------------------  

    segment = Segments.Cruise.Constant_Dynamic_Pressure_Constant_Altitude_Loiter(base_segment)
    segment.tag = "cruise_non_converged" 
    segment.analyses.extend(analyses.base) 
    segment.altitude                                                 = 2500  * Units.feet
    # q giving the 140.0 m/s this loiter has flown (its density was once taken at sea level, where 12000 Pa
    # gives that speed)
    segment.dynamic_pressure                                         = 11150 * Units.pascals
    segment.state.numerics.number_of_control_points                  = 2
    segment.state.numerics.mission_solver.max_evaluations            = 10  
                
    # define flight dynamics to model             
    segment.flight_dynamics.force_x                                  = True  
    segment.flight_dynamics.force_z                                  = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['propulsor_1','propulsor_2']] 
    segment.assigned_control_variables.pitch_angle.active             = True                
    
    mission.append_segment(segment)    
    
    # ------------------------------------------------------------------------------------------------------------------------------------ 
    #   Mission definition complete    
    # ------------------------------------------------------------------------------------------------------------------------------------  
    
    return mission

def plot_results(results): 

    plot_propulsor_throttles(results)
    
    return

def missions_setup(mission): 
 
    missions     = RCAIDE.Framework.Mission.Missions() 
    mission.tag  = 'base_mission'
    missions.append(mission)
 
    return missions  


if __name__ == '__main__': 
    main()    
