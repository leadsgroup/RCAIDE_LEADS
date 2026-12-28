# RCAIDE/Library/Methods/Mass_Properties/Center_of_Gravity/compute_wing_integral_tank_center_of_gravity.py 
# 
# Created:  Dec 2025, M. Clarke 
 
# ----------------------------------------------------------------------------------------------------------------------
#  Compute Boom Center of Gravity
# ---------------------------------------------------------------------------------------------------------------------- 
def compute_wing_integral_tank_center_of_gravity(fuel_tank,vehicle):    
    # the tank keeps its own list: one shared with the fuel would change the structure of the vehicle
    center = fuel_tank.fuel.mass_properties.center_of_gravity[0]
    fuel_tank.mass_properties.center_of_gravity = [[center[0], center[1], center[2]]]
    return  fuel_tank.mass_properties.center_of_gravity 