# RCAIDE/Library/Missions/Common/Update/dynamic_stability.py
# 
# 
# Created:  Nov 2026, M. Clarke
from RCAIDE.Library.Mission.Common.Update.stability import evaluates_stability

# ----------------------------------------------------------------------------------------------------------------------
#  Dynamic Stability
# ---------------------------------------------------------------------------------------------------------------------- 
def dynamic_stability(segment): 
    """ Computes the dynamic flight modes of the converged segment 
        
        Assumptions:
        No residual reads the flight modes, so they are computed once, from the converged conditions
        
        Inputs:
            None 
                 
        Outputs: 
            None
      
        Properties Used:
        N/A
                    
    """   
    stability_model = segment.analyses.stability 
    if evaluates_stability(segment) and 'post_process' in stability_model.process.keys(): 
        stability_model.process.post_process(segment.state, stability_model.settings, segment.analyses.vehicle)

    return
