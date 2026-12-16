# RCAIDE/Library/Missions/Common/Update/stability.py
# 
# 
# Created:  Jul 2023, M. Clarke
import RCAIDE

# ----------------------------------------------------------------------------------------------------------------------
#  Stability
# ---------------------------------------------------------------------------------------------------------------------- 
def stability(segment): 
    """ Updates the stability of the aircraft 
        
        Assumptions:
        If stability model is defined, overwrite the aerodynamics calculations
        
        Inputs:
            None 
                 
        Outputs: 
            None
      
        Properties Used:
        N/A
                    
    """   
    if evaluates_stability(segment): 
        segment.analyses.stability(segment.state,segment.analyses.vehicle)

    return


def evaluates_stability(segment):
    """True when the segment has a stability analysis and is not a vertical flight segment."""
    vertical_flight = RCAIDE.Framework.Mission.Segments.Vertical_Flight
    vertical        = type(segment) in (vertical_flight.Climb, vertical_flight.Hover, vertical_flight.Descent)
    return segment.analyses.stability != None and not vertical