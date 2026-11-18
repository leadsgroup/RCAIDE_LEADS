# RCAIDE/Framework/Analyses/Mission/Segments/Climb/Constant_Dynamic_Pressure_Constant_Angle.py
# 
# 
# Created:  Jul 2023, M. Clarke
 
# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE imports  
from RCAIDE.Framework.Core                                     import Units 
from RCAIDE.Framework.Mission.Segments.Evaluate       import Evaluate
from RCAIDE.Library.Mission                          import Common,Segments

# ----------------------------------------------------------------------------------------------------------------------
# Constant_Dynamic_Pressure_Constant_Angle
# ---------------------------------------------------------------------------------------------------------------------- 
 
class Constant_Dynamic_Pressure_Constant_Angle(Evaluate):
    """ Climb at a constant dynamic pressure at a constant angle.This segment takes longer to solve than most because 
        it has extra unknowns and residuals
    
        Assumptions:
        None
        
        Source:
        None
    """       
    
    def __defaults__(self):
        """ This sets the default solver flow. Anything in here can be modified after initializing a segment.
    
            Assumptions:
            None
    
            Source:
            N/A
    
            Inputs:
            None
    
            Outputs:
            None
    
            Properties Used:
            None
        """          
        
        # -------------------------------------------------------------------------------------------------------------- 
        #   User Inputs
        # -------------------------------------------------------------------------------------------------------------- 
        self.altitude_start            = None # Optional
        self.altitude_end              = 10.  * Units.km
        self.climb_angle               = 3.   * Units.degrees
        self.dynamic_pressure          = None
        self.true_course               = 0.0 * Units.degrees
        
        # -------------------------------------------------------------------------------------------------------------- 
        #  Mission Specific Unknowns and Residuals 
        # --------------------------------------------------------------------------------------------------------------           
        self.assigned_control_variables.altitude.active = True                             
        
        # -------------------------------------------------------------------------------------------------------------- 
        #  Mission specific processes 
        # --------------------------------------------------------------------------------------------------------------   
        initialize                                 = self.process.initialize
        # the starting guess runs before the conditions, which read the position it sets
        del initialize.conditions
        initialize.unknowns                        = Segments.Climb.Constant_Dynamic_Pressure_Constant_Angle.initialize_unknowns
        initialize.conditions                      = Segments.Climb.Constant_Dynamic_Pressure_Constant_Angle.initialize_conditions
        iterate                                    = self.process.iterate 
        iterate.unknowns.mission.mission           = Common.Unpack_Unknowns.orientation
        iterate.unknowns.kinematics                = Segments.Climb.Constant_Dynamic_Pressure_Constant_Angle.initialize_conditions
        iterate.conditions.differentials           = Common.Update.time_and_altitude_from_vertical_speed
        iterate.residuals.mission.altitude         = Common.Residuals.altitude
        return
       