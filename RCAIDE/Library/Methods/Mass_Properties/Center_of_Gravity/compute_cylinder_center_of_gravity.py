# RCAIDE/Library/Methods/Mass_Properties/Center_of_Gravity/compute_cylinder_center_of_gravity.py 
# 
# Created:  Dec 2025, M. Clarke 


# ----------------------------------------------------------------------------------------------------------------------
#  Compute Cylinder Center of Gravity
# ---------------------------------------------------------------------------------------------------------------------- 
def compute_cylinder_center_of_gravity(component, length = 0):
    """Places the CG of a cylinder at half of its length (ASSUMED: uniform density). It is placed at every setup,
    so it follows the length."""
    center = component.mass_properties.center_of_gravity
    component.mass_properties.center_of_gravity = [[0.5*length, center[0][1], center[0][2]]]

    return component.mass_properties.center_of_gravity