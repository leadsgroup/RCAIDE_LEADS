# RCAIDE/Library/Methods/Mass_Properties/Center_of_Gravity/compute_component_center_of_gravity.py 
# 
# Created:  Dec 2025, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 

# RCAIDE imports 
import RCAIDE
from RCAIDE.Framework.Core       import array_namespace, set_at
from RCAIDE.Library.Components   import Component    

# python imports
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Recursive C.G.
# ----------------------------------------------------------------------------------------------------------------------   
def compute_component_center_of_gravity(center_of_gravity_rows,component,vehicle,total_mass,total_moment,segment=None,verbose=True,include_payload=True,include_fuel=True,place_components=True):
    """ Recursively computes the center of gravity all components and subcomponents

    Assumptions:
    None

    Source:
    N/A

    Inputs:
       compoment
       place_components   False sums the components where an earlier pass placed them, without placing them again

    Outputs:
       None
    """

    if isinstance(component,Component.Container): 
        for key in component.keys():
            item = component[key]        
            total_mass,total_moment = compute_component_center_of_gravity(center_of_gravity_rows,item,vehicle,total_mass,total_moment,segment,verbose,include_payload,include_fuel,place_components)
    if isinstance(component,Component):
        if place_components:
            component.compute_center_of_gravity(vehicle)
        total_mass,total_moment = update_mass_and_moment(total_mass,total_moment,component,segment,verbose,include_payload,include_fuel,center_of_gravity_rows)
        is_cryo_tank = isinstance(component, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank) or  isinstance(component, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Pressurized_Tank)
        for key in component.keys():
            item = component[key]
            if isinstance(item,Component.Container):
                total_mass,total_moment = compute_component_center_of_gravity(center_of_gravity_rows,item,vehicle,total_mass,total_moment,segment,verbose,include_payload,include_fuel,place_components)
            if isinstance(item,Component):
                if is_cryo_tank and not isinstance(item, RCAIDE.Library.Attributes.Propellants.Propellant):
                    continue
                if place_components:
                    item.compute_center_of_gravity(vehicle)
                total_mass,total_moment = update_mass_and_moment(total_mass,total_moment,item,segment,verbose,include_payload,include_fuel,center_of_gravity_rows)
    return total_mass,total_moment

def update_mass_and_moment(total_mass,total_moment,C,segment,verbose,include_payload,include_fuel,center_of_gravity_rows):
    center = C.mass_properties.center_of_gravity
    xp     = array_namespace(C.mass_properties.mass, *center[0], *C.origin[0])
    global_cg_loc = xp.asarray(center) + xp.asarray(C.origin)
    include_component = True
    if isinstance(C,RCAIDE.Library.Components.Fuselages.Cabins.Cabin) or isinstance(C,RCAIDE.Library.Components.Cargo_Bays.Cargo_Bay):
        if include_payload  != True:
            include_component = False
    elif isinstance(C,RCAIDE.Library.Attributes.Propellants.Propellant):
        if  include_fuel != True:
            include_component = False
                              
    symmetry = np.array([[1, 1, 1]])
    if C.yz_plane_symmetric:
        symmetry[0][0] = 0
    if C.xz_plane_symmetric:
        total_moment  = set_at(total_moment, (0, 1), 0.)
        symmetry[0][1] = 0
        global_cg_loc = set_at(global_cg_loc, (0, 1), 0.)
    if C.xy_plane_symmetric:
        symmetry[0][2] = 0
    if segment != None:
        ones_row  = segment.state.ones_row 
        segment.state.conditions.weights.components.mass[C.tag]                            = C.mass_properties.mass  * ones_row(1)   
        segment.state.conditions.weights.components.global_center_of_gravity[C.tag]        = global_cg_loc * ones_row(1)  
        segment.state.conditions.weights.components.symmetry_flag[C.tag]                   = symmetry * ones_row(1)  
    
    if include_component: 
        total_mass   = total_mass + C.mass_properties.mass
        total_moment = total_moment + C.mass_properties.mass*global_cg_loc

        # the report is made from NumPy values
        if xp is np:
            if verbose:
                name_column_width = 20
                num_column_width  = 6
                print(f"{C.tag.ljust(name_column_width)}",'\t \t', f"{str(round(C.mass_properties.mass,2)).ljust(num_column_width)}", '\t',  global_cg_loc  ) 
            # one row of the report: component, mass and center of gravity
            center_of_gravity_rows.append([C.tag, round(C.mass_properties.mass, 2), global_cg_loc[0][0], global_cg_loc[0][1], global_cg_loc[0][2]])
           
    return total_mass,total_moment
