# RCAIDE/Framework/Analyses/Mission/Sequential_Segments.py
# 
# 
# Created:  Jul 2023, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------  
# RCAIDE imports    
from RCAIDE.Library.Mission.Common.Segments    import sequential_segments
from RCAIDE.Library.Mission.Common.Pre_Process import configurations, geometry, aerodynamics, aerostructures, stability, energy,emissions,mass_properties, set_mission_residuals_and_unknowns, set_network_residuals_and_unknowns, hp_decompose_mission, merge_hp_decomposed_segments, record_undeclared_values, check_undeclared_values
from RCAIDE.Framework.Core                     import Container as ContainerBase
from RCAIDE.Framework.Analyses                 import Process 
from . import Segments

# ----------------------------------------------------------------------------------------------------------------------
# ANALYSIS
# ----------------------------------------------------------------------------------------------------------------------  
class Sequential_Segments(Segments.Segment.Container):
    """ Solves each segment one at time
    
        Assumptions:
        None
        
        Source:
        None
    """
    
    def __defaults__(self):
        """This sets the default values.
    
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

        self.tag = 'mission'
        self.undeclared_vehicle_values = None
        
        #   Initialize
        self.process.initialize                                      = Process()
        self.process.initialize.configurations                       = configurations
        self.process.initialize.record_undeclared_values             = record_undeclared_values
        self.process.initialize.hp_decompose_mission                 = hp_decompose_mission
        self.process.initialize.geometry                             = geometry
        self.process.initialize.energy                               = energy
        self.process.initialize.mass_properties                      = mass_properties
        self.process.initialize.aero                                 = aerodynamics
        self.process.initialize.aerostructures                       = aerostructures
        self.process.initialize.stability                            = stability
        self.process.initialize.emissions                            = emissions
        self.process.initialize.set_mission_residuals_and_unknowns   = set_mission_residuals_and_unknowns
        self.process.initialize.set_network_residuals_and_unknowns   = set_network_residuals_and_unknowns
        self.process.initialize.check_undeclared_values              = check_undeclared_values


        #   Converge
        self.process.converge    = sequential_segments

        #   Iterate
        del self.process.iterate

        self.process.merge_hp_decomposed_segments = merge_hp_decomposed_segments
        self.process.check_undeclared_values      = check_undeclared_values

        return

                        
    def evaluate(self,state=None):
        """ This executes the entire process
    
            Assumptions:
            None
    
            Source:
            N/A
    
            Inputs:
            State  [Data()]
    
            Outputs:
            State  [Data()]
    
            Properties Used:
            None
        """  
        
        if state is None:
            state = self.state
        self.process(self)
        return self     
        
    
# ----------------------------------------------------------------------
#   Container Class
# ----------------------------------------------------------------------
class Container(ContainerBase):
    """ Container for mission
    
        Assumptions:
        None
        
        Source:
        None
    """    
    
    def evaluate(self,state=None):
        """ Go through the missions, run through them, save the results
    
            Assumptions:
            None
    
            Source:
            N/A
    
            Inputs:
            state   [Data()]
    
            Outputs:
            Results [Data()]
    
            Properties Used:
            None
        """
        pass

# Link container
Sequential_Segments.Container = Container