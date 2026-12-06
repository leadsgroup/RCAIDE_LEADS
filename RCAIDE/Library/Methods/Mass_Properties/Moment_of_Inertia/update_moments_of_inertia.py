# RCAIDE/Library/Methods/Stability/Common/update_moments_of_inertia.py
 
# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE imports     
import RCAIDE
from RCAIDE.Framework.Core import array_namespace, set_at

# package imports
import numpy   as np 

# ----------------------------------------------------------------------------------------------------------------------
#  update_moments_of_inertia
# ---------------------------------------------------------------------------------------------------------------------- 
def update_moments_of_inertia(state,vehicle):
    """
    Updates the vehicle center of gravity accounting for fuel consumption during flight.

    Parameters
    ----------
    vehicle : RCAIDE.Library.Components.Vehicle
        Vehicle object containing all components and fuel systems
            - networks : list
                List of propulsion networks
            - fuel_lines : list
                List of fuel lines within each network
            - fuel_tanks : list
                List of fuel tanks within each fuel line
                    - fuel : RCAIDE.Library.Components.Energy.Storages.Fuel
                        Fuel component with mass properties
                            - mass_properties : Data
                                - mass : float
                                    Current fuel mass [kg]
                                - center_of_gravity : list
                                    Fuel tank center of gravity [m]
                            - origin : list
                                Fuel tank origin location [m]
    conditions : RCAIDE.Framework.Core.Data
        Flight conditions and state data
            - aerodynamics : Data 
            - weights : Data 

    Returns
    -------
    CG : numpy.ndarray
        Updated moment of intertia tensor variables
        Shape: (1, N) where N is the number of flight conditions

    Notes
    -----
    This function calculates the moment of inertia of the vehicle by
    accounting for fuel consumption during flight.  
    
    **Major Assumptions**
        * Fuel tank locations and orientations remain constant
        * No fuel sloshing or redistribution effects
        * Vehicle structure mass remains constant
        * Fuel density is constant 
 
    """
    
    # unoack
    conditions     = state.conditions
    N              = state.numerics.number_of_control_points
    
    for network in vehicle.networks:
        for source in  network.sources: 
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank): 
                update_fuel_tank_moment_of_inertia(source,state) 
            
    # --------------------------------------------------------------------------
    # update aircraft MOI: the sum over the components, written out of place so it also runs on JAX
    # --------------------------------------------------------------------------
    names = ('moments_of_inertia_Ixx', 'moments_of_inertia_Ixy', 'moments_of_inertia_Ixz', 'moments_of_inertia_Iyx', 'moments_of_inertia_Iyy',
                 'moments_of_inertia_Iyz', 'moments_of_inertia_Izx', 'moments_of_inertia_Izy', 'moments_of_inertia_Izz')
    for name in names:
        total = np.zeros((N,1))
        for item in conditions.weights.components[name].keys():
            total = total + conditions.weights.components[name][item]
        conditions.weights.vehicle[name] = total
    return


def update_fuel_tank_moment_of_inertia(fuel_tank,state):
    conditions        = state.conditions
    center_of_gravity = conditions.weights.vehicle.global_center_of_gravity
    fuel_tag          = fuel_tank.fuel.tag

    # mass of fuel
    M_fuel            = conditions.weights.components.mass[fuel_tag]
    xp                = array_namespace(M_fuel, center_of_gravity)

    # local dimensional tensor from the non-dimensional one
    MOI_fuel_non_dim  = xp.asarray(fuel_tank.fuel.mass_properties.moments_of_inertia.non_dimensional_tensor)
    I_fuel_local      = M_fuel[:,:, None]  * MOI_fuel_non_dim[None,:,:]

    # moment arm
    if fuel_tag in conditions.weights.components.global_center_of_gravity:
        fuel_CG = conditions.weights.components.global_center_of_gravity[fuel_tag]
    else:
        fuel_CG = xp.asarray(fuel_tank.fuel.mass_properties.center_of_gravity) + xp.asarray(fuel_tank.fuel.origin)
    s       = center_of_gravity - fuel_CG
    term_1  = xp.sum(s * s, axis=1)[:,None, None] * xp.ones((1,3,3))
    term_2  = xp.eye(3)[None,:,:]
    term_3  = s[:, :, None] * s[0][None, None, :]

    # parallel axis moment
    I_fuel_par        = M_fuel[:,:, None] *  (term_1* term_2 - term_3 )

    # total moment of inertia
    I_fuel            = I_fuel_local  + I_fuel_par

    # update data structures
    # the nine entries of the tensor, row by row
    names = ('moments_of_inertia_Ixx', 'moments_of_inertia_Ixy', 'moments_of_inertia_Ixz', 'moments_of_inertia_Iyx', 'moments_of_inertia_Iyy',
                 'moments_of_inertia_Iyz', 'moments_of_inertia_Izx', 'moments_of_inertia_Izy', 'moments_of_inertia_Izz')
    for k, name in enumerate(names):
        entry = conditions.weights.components[name]
        entry[fuel_tag] = set_at(entry[fuel_tag], np.s_[:,0], I_fuel[:,k // 3,k % 3])
    return
