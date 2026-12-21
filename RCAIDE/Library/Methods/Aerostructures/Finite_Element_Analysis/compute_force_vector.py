# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_force_vector.py
# 
# Created:  Mar 2026, M. Clarke, S. Sharma

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------

from RCAIDE.Framework.Core import array_namespace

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
    xp      = array_namespace(w_x, w_y, w_z, t_y, Le, T)
    F_local = compute_local_force_vector(w_x, w_y, w_z, t_y, Le, T)

    # back to global axes
    F_global_elem = xp.einsum('eij,ej->ei', T, F_local)

    return F_global_elem



def compute_local_force_vector(w_x, w_y, w_z, t_y, Le, T):
    """Consistent nodal force vector of each beam element in its own axes, from uniform distributed loads.

    Inputs:
    w_x, w_y, w_z   distributed forces along the global axes        [N/m]
    t_y             distributed torque about the element axis       [N m/m]
    Le              element lengths                                 [m]
    T               element transformation matrices, local to global (num_elem, 12, 12)

    Outputs:
    F_local         nodal forces and moments of each element in element axes (num_elem, 12)
    """
    xp = array_namespace(w_x, w_y, w_z, t_y, Le, T)

    # rotate the distributed loads into element axes, F_local = R^T F_global
    loads_global = xp.stack((w_x, w_y, w_z), axis=1)
    R_blocks     = T[:, 0:3, 0:3]
    loads_local  = xp.einsum('eji,ej->ei', R_blocks, loads_global)
    w_u          = loads_local[:, 0]  # chordwise
    w_v          = loads_local[:, 1]  # axial
    w_w          = loads_local[:, 2]  # vertical

    # consistent nodal forces wL/2 and moments wL^2/12, in the order u, v, w, theta_x, theta_y, theta_z of each node
    return xp.stack([w_u*Le/2, w_v*Le/2, w_w*Le/2,  w_w*Le**2/12, t_y*Le/2, -w_u*Le**2/12,
                     w_u*Le/2, w_v*Le/2, w_w*Le/2, -w_w*Le**2/12, t_y*Le/2,  w_u*Le**2/12], axis=1)
