# RCAIDE/Library/Missions/Common/Update/stability_derivatives.py
# 
# 
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  Stability Derivatives
# ---------------------------------------------------------------------------------------------------------------------- 
def stability_derivatives(segment): 
    """ Computes the stability derivatives of the converged segment, for an aerodynamic analysis that takes them
        by perturbing the flight condition 
        
        Assumptions:
        No residual reads the stability derivatives, so they are computed once, from the converged conditions
        
        Inputs:
            None 
                 
        Outputs: 
            None
      
        Properties Used:
        N/A
                    
    """   
    aerodynamics_model = segment.analyses.aerodynamics 
    if 'post_process' in aerodynamics_model.process.keys(): 
        aerodynamics_model.process.post_process(segment, aerodynamics_model.settings, segment.analyses.vehicle)

    return
