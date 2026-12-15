# RCAIDE/Library/Components/Powertrain/Propulsors/Electric_Ducted_Fan.py
# 
# 
# Created:  Oct 2024, M. Clarke
# Modified: Oct 2025, M. Guidotti

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 
 # RCAIDE imports
import  RCAIDE
from RCAIDE.Framework.Core                    import Data, Container
from .   import Propulsor
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Ducted_Fan.append_electric_ducted_fan_conditions           import append_electric_ducted_fan_conditions
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Ducted_Fan.unpack_electric_ducted_fan_unknowns             import unpack_electric_ducted_fan_unknowns
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Ducted_Fan.pack_electric_ducted_fan_residuals              import pack_electric_ducted_fan_residuals 
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Ducted_Fan.compute_electric_ducted_fan_performance         import compute_electric_ducted_fan_performance, reuse_stored_electric_ducted_fan_data
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Ducted_Fan.append_electric_ducted_fan_residual_and_unknown import append_electric_ducted_fan_residual_and_unknown
 
# python imports 
import numpy as np
# ----------------------------------------------------------------------
#  Electric Ducted Fan Component
# ----------------------------------------------------------------------
class Electric_Ducted_Fan(Propulsor):
    """
    A propulsion system class that combines an electric motor with a ducted fan.
    
    Attributes
    ----------
    tag : str
        Identifier for the propulsion system, defaults to 'electric_ducted_fan'
    
    motor : None or Motor
        The electric motor component that provides rotational power
        
    ducted_fan : None or DuctedFan
        The ducted fan component that generates thrust
        
    electronic_speed_controller : None or ESC
        The electronic speed controller that regulates power to the motor, used when the propulsor has no inverters

    inverters : Container
        The inverters that drive the motor, one for each of its winding sets. A motor with one inverter draws all
        of its power from the electrical bus of the propulsor; a motor with several names the bus of each in the
        inverter's assigned_distributors
    
    Notes
    -----
    This class models an electric propulsion system where an electric motor drives 
    a ducted fan to generate thrust. The system includes an electronic speed controller 
    (ESC) to regulate power delivery from the electrical system to the motor.
    
    The ducted fan configuration provides several advantages over open propellers:
        * Higher static thrust efficiency
        * Reduced tip losses
        * Lower noise emission
        * Improved safety through shrouding
    
    **Definitions**

    'Ducted Fan'
        A propulsion device consisting of a fan enclosed within a duct/shroud 
        that improves thrust efficiency
    
    'Electronic Speed Controller (ESC)'
        Device that controls the speed of the electric motor by regulating 
        power delivery based on input commands
    
    See Also
    --------
    RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor
    """
    def __defaults__(self):    
        # setting the default values
        self.tag                          = 'electric_ducted_fan'
        self.domain                       = 'electrical'
        self.motor                        = None
        self.ducted_fan                   = None 
        self.electronic_speed_controller  = None
        self.inverters                    = Container()

    def append_operating_conditions(self,segment):
        append_electric_ducted_fan_conditions(self,segment)
        return 

    def unpack_unknowns(self,segment):
        if type(segment) != RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Altitude_No_Propulsion:        
            unpack_electric_ducted_fan_unknowns(self,segment)
        return 

    def pack_residuals(self,segment): 
        if type(segment) != RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Altitude_No_Propulsion:        
            pack_electric_ducted_fan_residuals(self,segment)
        return        

    def append_unknowns_and_residuals(self,segment):
        if type(segment) != RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Altitude_No_Propulsion:
            append_electric_ducted_fan_residual_and_unknown(self,segment)
        return 
    
    def compute_performance(self,state,network=None,center_of_gravity = [[0, 0, 0]]):
        inputs, outputs, stored_results_flag, stored_propulsor_tag =  compute_electric_ducted_fan_performance(self,state,network,center_of_gravity)
        return inputs, outputs, stored_results_flag, stored_propulsor_tag
    
    def reuse_stored_data(EDF,state,network,stored_propulsor_tag = None,center_of_gravity = [[0, 0, 0]]):
        inputs, outputs = reuse_stored_electric_ducted_fan_data(EDF,state,network,stored_propulsor_tag,center_of_gravity)
        return inputs, outputs
