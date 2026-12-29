# RCAIDE/Library/Methods/Mass_Properties/Center_of_Gravity/compute_boom_center_of_gravity.py 
# 
# Created:  Dec 2025, M. Clarke 


# ----------------------------------------------------------------------------------------------------------------------
#  Compute Boom Center of Gravity
# ---------------------------------------------------------------------------------------------------------------------- 
def compute_boom_center_of_gravity(boom):
    """Places the boom CG at half of its length (ASSUMED: uniform mass along the boom). It is placed at every setup,
    so it follows the length."""
    center = boom.mass_properties.center_of_gravity
    boom.mass_properties.center_of_gravity = [[0.5*boom.lengths.total, center[0][1], center[0][2]]]

    return boom.mass_properties.center_of_gravity