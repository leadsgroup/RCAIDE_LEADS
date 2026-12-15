# RCAIDE/Library/Components/Powertrain/Propulsors/Electric_Rotor.py
#  
# 
# Created:  Mar 2024, M. Clarke
# Modified: Oct 2025, M. Guidotti

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 
 # RCAIDE imports 
import  RCAIDE
from RCAIDE.Framework.Core                    import Data, Container
from .   import Propulsor
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Rotor.unpack_electric_rotor_unknowns             import unpack_electric_rotor_unknowns
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Rotor.pack_electric_rotor_residuals              import pack_electric_rotor_residuals
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Rotor.append_electric_rotor_conditions           import append_electric_rotor_conditions
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Rotor.compute_electric_rotor_performance         import compute_electric_rotor_performance, compute_electric_rotor_drive, reuse_stored_electric_rotor_data
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Rotor.append_electric_rotor_residual_and_unknown import append_electric_rotor_residual_and_unknown
 
# python imports 
import numpy as np
# ---------------------------------------------------------------------------------------------------------------------- 
#  Electric_Rotor
# ----------------------------------------------------------------------------------------------------------------------  
class Electric_Rotor(Propulsor):
    """
    A propulsion system class that combines an electric motor with a rotor for vertical and forward flight.
    
    Attributes
    ----------
    tag : str
        Identifier for the propulsion system, defaults to 'electric_rotor'
    
    motor : None or Motor
        The electric motor component that provides rotational power
        
    rotor : None or Rotor
        The rotor component that generates lift and thrust
        
    electronic_speed_controller : None or ESC
        The electronic speed controller that regulates power to the motor, used when the propulsor has no inverters

    inverters : Container
        The inverters that drive the motor, one for each of its winding sets. A motor with one inverter draws all
        of its power from the electrical bus of the propulsor; a motor with several names the bus of each in the
        inverter's assigned_distributors
    
    Notes
    -----
    This class models an electric propulsion system where an electric motor drives 
    a rotor to generate lift and thrust. The system includes an electronic speed 
    controller (ESC) to regulate power delivery from the electrical system to the motor.
    
    The class provides methods for:
        * Computing rotor performance (thrust, moment, power)
        * Managing operating conditions
        * Handling system states and residuals
        * Reusing stored performance data for computational efficiency
    
    This propulsor type is commonly used in:
        * Multicopters
        * eVTOL aircraft
        * Hybrid helicopters
    
    **Definitions**

    'Rotor'
        A rotating assembly of airfoils (blades) that generates lift and thrust 
        through aerodynamic forces
        
    'Electronic Speed Controller (ESC)'
        Device that controls the speed of the electric motor by regulating 
        power delivery based on input commands
    
    See Also
    --------
    RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor
    RCAIDE.Library.Components.Powertrain.Propulsors.Electric_Ducted_Fan
    RCAIDE.Library.Components.Powertrain.Propulsors.Constant_Speed_ICE_Propeller
    """
    def __defaults__(self):    
        # setting the default values
        self.tag                           = 'electric_rotor'
        self.domain                        = 'electrical'
        self.motor                         = None
        self.rotor                         = None
        self.electronic_speed_controller   = None
        self.inverters                     = Container()

    def append_operating_conditions(self,segment):
        """
        Appends operating conditions of the segment.
        """            
        append_electric_rotor_conditions(self,segment)
        return
    
    def append_unknowns_and_residuals(self,segment):
        """
        Appends propulsor unknowns and residuals to the segment.
        """ 
        if type(segment) != RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Altitude_No_Propulsion:        
            append_electric_rotor_residual_and_unknown(self,segment)
        return

    def unpack_unknowns(self,segment):
        """
        Unpacks propulsor unknowns from the segment.
        """ 
        if type(segment) != RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Altitude_No_Propulsion:        
            unpack_electric_rotor_unknowns(self,segment)
        return 

    def pack_residuals(self,segment):
        """
        Packs propulsor residuals into the segment.
        """
        if type(segment) != RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Altitude_No_Propulsion:  
            pack_electric_rotor_residuals(self,segment)
        return    
    
    def compute_performance(self,state,network=None,center_of_gravity = [[0, 0, 0]]):
        """
        Computes propulsor performance including thrust, moment, and power. 
        """
        inputs, outputs, stored_results_flag, stored_propulsor_tag = compute_electric_rotor_performance(self,state,network,center_of_gravity)
        return inputs, outputs, stored_results_flag, stored_propulsor_tag
    
    def compute_drive(self,state,network):
        """
        Computes the speed controller and motor and sets the rotor operating point for a rotor wake interaction solve.
        """
        compute_electric_rotor_drive(self,state,network)
        return

    def reuse_stored_data(electric_rotor,state,network,stored_propulsor_tag = None,center_of_gravity = [[0, 0, 0]]):
        """
        Reuses stored propulsor data for performance calculations.
        """
        inputs, outputs = reuse_stored_electric_rotor_data(electric_rotor,state,network,stored_propulsor_tag,center_of_gravity)
        return inputs, outputs