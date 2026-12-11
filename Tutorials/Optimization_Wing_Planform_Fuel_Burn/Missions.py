# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 
# RCAIDE imports 
import RCAIDE
from RCAIDE.Framework.Core import Units

# ----------------------------------------------------------------------
# Set Up
# ----------------------------------------------------------------------
def setup(analyses): 
    # ------------------------------------------------------------------
    #   Base Mission
    # ------------------------------------------------------------------
    mission      = mission_setup(analyses)   
    missions     = RCAIDE.Framework.Mission.Missions() 
    mission.tag  = 'base_mission'
    missions.append(mission)

    return missions
 
# ----------------------------------------------------------------------
# Mission Setup 
# ----------------------------------------------------------------------     
def mission_setup(analyses):
    """This function defines the baseline mission that will be flown by the aircraft in order
    to compute performance."""

    # ------------------------------------------------------------------
    #   Initialize the Mission
    # ------------------------------------------------------------------

    mission = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag = 'the_mission'
  
    Segments = RCAIDE.Framework.Mission.Segments 
    base_segment = Segments.Segment()
    base_segment.state.numerics.mission_solver.type = 'root_finder'

    # ------------------------------------------------------------------
    #   Takeoff Ground Run: takeoff flaps and slats
    # ------------------------------------------------------------------

    segment = Segments.Ground.Takeoff(base_segment)
    segment.tag = "takeoff_ground_run" 
    segment.analyses.extend( analyses.takeoff )
    segment.velocity_start           = 0.* Units.knots
    segment.velocity_end             = 167.0 * Units['knots']
    segment.friction_coefficient     = 0.03
    segment.altitude                 = 0.0   
    segment.throttle                 = 1.0
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Takeoff Climb to the Screen Height: Linear Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Climb.Linear_Speed_Constant_Rate(base_segment)
    segment.tag = "takeoff_climb" 
    segment.analyses.extend( analyses.takeoff ) 
    segment.altitude_start   = 0     * Units['ft']
    segment.altitude_end     = 35    * Units['ft']
    segment.air_speed_start  = 167.0 * Units['knots']
    segment.air_speed_end    = 175.0 * Units['knots']
    segment.climb_rate       = 250   * Units['fpm']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Initial Climb with Cutback Flaps and Slats: Constant Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Climb.Constant_Speed_Constant_Rate(base_segment)
    segment.tag = "initial_climb" 
    segment.analyses.extend( analyses.cutback ) 
    segment.altitude_end   = 1000  * Units['ft']
    segment.air_speed      = 200.0 * Units['knots']
    segment.climb_rate     = 1800  * Units['fpm']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   First Climb Segment, Cutback Flaps and Slats: Linear Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Climb.Linear_Speed_Constant_Rate(base_segment)
    segment.tag = "climb_1" 
    segment.analyses.extend( analyses.cutback ) 
    segment.altitude_end   = 8000  * Units['ft']
    segment.air_speed_end  = 250   * Units['knots']
    segment.climb_rate     = 1700  * Units['fpm']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Second Climb Segment: Linear Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Climb.Linear_Speed_Constant_Rate(base_segment)
    segment.tag = "climb_2" 
    segment.analyses.extend( analyses.cruise ) 
    segment.altitude_end   = 8.0   * Units.km
    segment.air_speed_end  = 226.0 * Units['m/s']
    segment.climb_rate     = 6.0   * Units['m/s']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Third Climb Segment: Constant Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Climb.Constant_Speed_Constant_Rate(base_segment)
    segment.tag = "climb_3" 
    segment.analyses.extend( analyses.cruise )  
    segment.altitude_end = 10.5   * Units.km
    segment.air_speed    = 226.0  * Units['m/s']
    segment.climb_rate   = 3.0    * Units['m/s']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Cruise Segment: Constant Speed Constant Altitude
    # ------------------------------------------------------------------

    segment = Segments.Cruise.Constant_Speed_Constant_Altitude(base_segment)
    segment.tag = "cruise" 
    segment.analyses.extend( analyses.cruise ) 
    segment.altitude    = 10.668 * Units.km  
    segment.air_speed   = 230.412 * Units['m/s']
    # with the climbs, descents, takeoff and landing (414.9 nmi) the mission flies 1500 nmi
    segment.distance    = 1085 * Units.nmi

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   First Descent Segment, Spoilers: Constant Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Descent.Constant_Speed_Constant_Rate(base_segment)
    segment.tag = "descent_1" 
    segment.analyses.extend( analyses.descent ) 
    segment.altitude_end   = 8.0   * Units.km
    segment.air_speed      = 220.0 * Units['m/s']
    segment.descent_rate   = 4.5   * Units['m/s']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Second Descent Segment, Spoilers: Linear Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Descent.Linear_Speed_Constant_Rate(base_segment)
    segment.tag  = "descent_2" 
    segment.analyses.extend( analyses.descent ) 
    segment.altitude_end   = 6.0   * Units.km
    segment.air_speed_end  = 170.0 * Units['m/s']
    segment.descent_rate   = 5.0   * Units['m/s']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Third Descent Segment, Spoilers: Linear Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Descent.Linear_Speed_Constant_Rate(base_segment)
    segment.tag = "descent_3"  
    segment.analyses.extend( analyses.descent ) 
    segment.altitude_end   = 10000 * Units['ft']
    segment.air_speed_end  = 200.0 * Units['knots']
    segment.descent_rate   = 5.0   * Units['m/s']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Approach with Landing Flaps and Slats: Constant Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Descent.Constant_Speed_Constant_Rate(base_segment)
    segment.tag = "approach" 
    segment.analyses.extend( analyses.landing ) 
    segment.altitude_end   = 2000  * Units['ft']
    segment.air_speed      = 200.0 * Units['knots']
    segment.descent_rate   = 650   * Units['fpm']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Final Approach: Constant Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Descent.Constant_Speed_Constant_Rate(base_segment)
    segment.tag = "final_approach" 
    segment.analyses.extend( analyses.landing ) 
    segment.altitude_end   = 50.0  * Units['ft']
    segment.air_speed      = 150.0 * Units['knots']
    segment.descent_rate   = 600   * Units['fpm']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Level Off and Touchdown: Constant Speed Constant Rate
    # ------------------------------------------------------------------

    segment = Segments.Descent.Constant_Speed_Constant_Rate(base_segment)
    segment.tag = "level_off_touchdown" 
    segment.analyses.extend( analyses.landing ) 
    segment.altitude_end   = 0.0   * Units['ft']
    segment.air_speed      = 150.0 * Units['knots']
    segment.descent_rate   = 300   * Units['fpm']  

    # define flight dynamics to model 
    segment.flight_dynamics.force_x                      = True  
    segment.flight_dynamics.force_z                      = True     
    
    # define flight controls 
    segment.assigned_control_variables.throttle.active               = True           
    segment.assigned_control_variables.throttle.assigned_propulsors  = [['starboard_propulsor','port_propulsor']] 
    segment.assigned_control_variables.pitch_angle.active             = True                 
    
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Landing Roll
    # ------------------------------------------------------------------

    segment = Segments.Ground.Landing(base_segment)
    segment.tag = "landing_roll" 
    segment.analyses.extend( analyses.landing ) 
    segment.velocity_start           = 150.0 * Units['knots']
    segment.velocity_end             = 10    * Units.knots 
    segment.friction_coefficient     = 0.4
    segment.altitude                 = 0.0   
    segment.assigned_control_variables.elapsed_time.active               = True  
    segment.assigned_control_variables.elapsed_time.initial_guess_values = [[30.]]  
    mission.append_segment(segment)

    # ------------------------------------------------------------------
    #   Mission definition complete    
    # ------------------------------------------------------------------    

    return mission