# RCAIDE/Library/Methods/Mass_Properties/Center_of_Gravity/compute_vehicle_center_of_gravity.py 
# 
# Created:  Jul 2023, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 

# RCAIDE imports      
from RCAIDE.Framework.Core import array_namespace
from RCAIDE.Library.Methods.Mass_Properties.Center_of_Gravity.compute_component_center_of_gravity import compute_component_center_of_gravity 

# package imports 
import numpy as np  
import pandas as pd

# ----------------------------------------------------------------------------------------------------------------------
#  Computer Aircraft Center of Gravity
# ----------------------------------------------------------------------------------------------------------------------   
def compute_vehicle_center_of_gravity(vehicle,centre_of_gravity_df, overwrite_center_of_gravity=True,segment=None,verbose=True,include_payload = True, include_fuel = True, place_components = True): 
    ''' Computes the moment of inertia of aircraft 
    
    Source:
    Simplified Mass and Inertial Estimates for Aircraft with Components of Constant Density
    Moulton, B. C., and Hunsaker, D. F., “Simplified Mass and Inertial Estimates for Aircraft with Components 
    of Constant Density,” AIAA SCITECH 2023 Forum, January 2023, AIAA-2023-2432 DOI: 10.2514/
    6.2023-2432
    
    
    Assumtions:
    Assumes simplified shapes 
    
    Inputs:
    vehicle           - vehicle data structure           [m]
    place_components  - False sums the components where an earlier call placed them, for a vehicle that has not
                        changed since
    
    Outputs:
    I                 - mass moment of inertia matrix    [kg-m^2]
    
    '''
    if verbose:
        print("\n\n=== COMPONENT CENTER OF GRAVITY BREAKDOWN REPORT ===" )    
        print("Component \t \t \t Mass \t \t C.G. Location [[x,y,z]]" )    
     
    # --------------------------------------------------------------------------------------
    # Center of Gravity at Operating Empty Weight 
    # --------------------------------------------------------------------------------------
    OEW_moment      = np.array([[0.0,0.0,0.0]])
    OEW_mass        = np.array([0.0])
    # the rows of the report are collected in a list and the table is made once
    OEW_rows        = []
    for key in vehicle.keys():
        item = vehicle[key]  
        OEW_mass,OEW_moment = compute_component_center_of_gravity(OEW_rows,item,vehicle,OEW_mass,OEW_moment,None,False,False,False,place_components)    
    
    # center of gravity
    OEW_CG = OEW_moment / OEW_mass
    OEW_mass_percentage = (OEW_mass[0] / vehicle.mass_properties.operating_empty) * 100
     
    # --------------------------------------------------------------------------------------    
    # Mission Center of Gravity 
    # --------------------------------------------------------------------------------------
    mission_moment = np.array([[0.0,0.0,0.0]])
    mission_rows   = []
    mission_mass   = np.array([0.0])                
    for key in vehicle.keys():
        item = vehicle[key]  
        # the components were placed by the pass above
        mission_mass,mission_moment = compute_component_center_of_gravity(mission_rows,item,vehicle,mission_mass,mission_moment,segment,verbose,include_payload,include_fuel,False)    
    
    # print center of gravity 
    CG = mission_moment /mission_mass 
    # the report is printed and tabulated from NumPy values
    plain = array_namespace(OEW_mass, OEW_moment, mission_mass, mission_moment) is np
    if plain:
        if verbose:
            print('\n*************** Center of Gravity *************** ')
            print('OEW Center of Gravity            : ', OEW_CG) 
            print('% Mass used in OEW CG calculation: ', round(OEW_mass_percentage,2), '%')  
            print('Mission Center of Gravity        : ', CG)   
        # the report: the components that carry mass, then the operating empty aircraft
        rows  = centre_of_gravity_df.values.tolist() + [row for row in OEW_rows if row[1] != 0]
        rows.append(['Operating_Empty', round(OEW_mass[0], 2), OEW_CG[0][0], OEW_CG[0][1], OEW_CG[0][2]])
        centre_of_gravity_df = pd.DataFrame(rows, columns=centre_of_gravity_df.columns)
                  
    if segment != None:         
        ones_row  = segment.state.ones_row  
        segment.state.conditions.weights.vehicle.global_center_of_gravity = CG * ones_row(1)
            
    if overwrite_center_of_gravity and plain and (mission_mass != 0.0):
        vehicle.mass_properties.center_of_gravity = CG.tolist()
        vehicle.mass_properties.operating_empty_center_of_gravity = OEW_CG.tolist()
        vehicle.mass_properties.OEW_CG_mass_percentage = round(OEW_mass_percentage, 2)
    elif overwrite_center_of_gravity and not plain:
        # JAX values stay arrays: a traced mass cannot be compared with zero, nor listed or rounded
        vehicle.mass_properties.center_of_gravity = CG
        vehicle.mass_properties.operating_empty_center_of_gravity = OEW_CG
        vehicle.mass_properties.OEW_CG_mass_percentage = OEW_mass_percentage

    return vehicle.mass_properties.center_of_gravity, mission_mass, mission_moment, centre_of_gravity_df
