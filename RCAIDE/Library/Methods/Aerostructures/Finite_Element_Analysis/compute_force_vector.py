# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_force_vector.py
# 
# Created:  Mar 2026, M. Clarke, S. Sharma

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------

# Python Imports
import numpy as np 

# ----------------------------------------------------------------------
# compute_force_vector
# ----------------------------------------------------------------------
def compute_force_vector(w_x, w_y, w_z, t_y, Le, num_elem, T):
    """Consistent nodal force vector of each beam element from uniform distributed loads.

    Assumptions:
    Loads are uniform along each element

    Source:
    Przemieniecki, J. S., Theory of Matrix Structural Analysis, McGraw-Hill, 1968

    Inputs:
    w_x, w_y, w_z   distributed forces along the global axes        [N/m]
    t_y             distributed torque about the element axis       [N m/m]
    Le              element lengths                                 [m]
    num_elem        number of elements                              [-]
    T               element transformation matrices, local to global (num_elem, 12, 12)

    Outputs:
    F_global_elem   nodal forces and moments of each element in global axes (num_elem, 12)
    """
    F_local = np.zeros((num_elem, 12))

    # rotate the distributed loads into element axes, F_local = R^T F_global
    loads_global = np.column_stack((w_x, w_y, w_z))
    R_blocks     = T[:, 0:3, 0:3]
    loads_local  = np.einsum('eji,ej->ei', R_blocks, loads_global)
    w_u          = loads_local[:, 0]  # chordwise
    w_v          = loads_local[:, 1]  # axial
    w_w          = loads_local[:, 2]  # vertical

    # consistent nodal forces wL/2 and moments wL^2/12
    F_local[:,0] = w_u*Le/2; F_local[:,6] = w_u*Le/2
    F_local[:,5] = -w_u*Le**2/12; F_local[:,11] = w_u*Le**2/12

    F_local[:,1] = w_v*Le/2; F_local[:,7] = w_v*Le/2

    F_local[:,2] = w_w*Le/2; F_local[:,8] = w_w*Le/2
    F_local[:,3] = w_w*Le**2/12; F_local[:,9] = -w_w*Le**2/12

    F_local[:,4] = t_y*Le/2; F_local[:,10] = t_y*Le/2

    # back to global axes
    F_global_elem = np.einsum('eij,ej->ei', T, F_local)

    return F_global_elem
