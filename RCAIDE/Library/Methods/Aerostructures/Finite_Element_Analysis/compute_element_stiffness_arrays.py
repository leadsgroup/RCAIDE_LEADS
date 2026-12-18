# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_element_stiffness_arrays.py
# 
# Created: Mar 2026, M. Clarke, S. Sharma  

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core import array_namespace, set_at

# Python Imports
import numpy as np

# ----------------------------------------------------------------------
# compute_element_stiffness_arrays
# ----------------------------------------------------------------------
def compute_element_stiffness_arrays(E, G, A, J, I_xx, I_zz, Le, num_elem):
    """Stiffness matrix of each two-node, six-degree-of-freedom Euler-Bernoulli beam element in its own axes.

    The degrees of freedom of each node are ordered u, v, w, theta_x, theta_y, theta_z, with v along the element
    axis, u chordwise and w vertical, so the element carries axial force, torsion about its axis, and bending in the
    vertical and chordwise planes, uncoupled.

    Assumptions:
    Euler-Bernoulli bending without shear deformation; section properties constant along each element

    Source:
    Przemieniecki, J. S., Theory of Matrix Structural Analysis, McGraw-Hill, 1968

    Inputs:
    E, G        Young's and shear moduli                                    [Pa]
    A           section area of each element                                [m^2]
    J           torsion constant of each element                            [m^4]
    I_xx        bending inertia in the vertical plane of each element       [m^4]
    I_zz        bending inertia in the chordwise plane of each element      [m^4]
    Le          element lengths                                             [m]
    num_elem    number of elements                                          [-]

    Outputs:
    K_e         element stiffness matrices in element axes (num_elem, 12, 12)
    """
    xp = array_namespace(E, G, A, J, I_xx, I_zz, Le)

    C_EA_L   = E * A / Le
    C_GJ_L   = G * J / Le
    C_EIx_L3 = E * I_xx / (Le**3)
    C_EIz_L3 = E * I_zz / (Le**3)

    # (row, column, value) of the upper triangle; the matrix is symmetric
    upper = [
        # axial
        (1, 1, C_EA_L), (7, 7, C_EA_L), (1, 7, -C_EA_L),
        # torsion
        (4, 4, C_GJ_L), (10, 10, C_GJ_L), (4, 10, -C_GJ_L),
        # vertical bending (w), I_xx
        (2, 2, 12 * C_EIx_L3), (8, 8, 12 * C_EIx_L3), (2, 8, -12 * C_EIx_L3),
        (2, 3, 6 * C_EIx_L3 * Le), (2, 9, 6 * C_EIx_L3 * Le), (3, 8, -6 * C_EIx_L3 * Le), (8, 9, -6 * C_EIx_L3 * Le),
        (3, 3, 4 * C_EIx_L3 * Le**2), (9, 9, 4 * C_EIx_L3 * Le**2), (3, 9, 2 * C_EIx_L3 * Le**2),
        # chordwise bending (u), I_zz
        (0, 0, 12 * C_EIz_L3), (6, 6, 12 * C_EIz_L3), (0, 6, -12 * C_EIz_L3),
        (0, 5, -6 * C_EIz_L3 * Le), (0, 11, -6 * C_EIz_L3 * Le), (5, 6, 6 * C_EIz_L3 * Le), (6, 11, 6 * C_EIz_L3 * Le),
        (5, 5, 4 * C_EIz_L3 * Le**2), (11, 11, 4 * C_EIz_L3 * Le**2), (5, 11, 2 * C_EIz_L3 * Le**2),
    ]
    rows, columns, values = [], [], []
    for row, column, value in upper:
        rows.append(row); columns.append(column); values.append(value)
        if row != column:
            rows.append(column); columns.append(row); values.append(value)

    K_e = set_at(xp.zeros((num_elem, 12, 12)), (slice(None), np.array(rows), np.array(columns)), xp.stack(values, axis=1))

    return K_e