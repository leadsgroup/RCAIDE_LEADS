# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_3d_transformation_matrix.py
# 
# Created: Mar 2026, M. Clarke, S. Sharma  

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
# Python Imports
from RCAIDE.Framework.Core import array_namespace, set_at

# ----------------------------------------------------------------------
# compute_3d_transformation_matrix
# ----------------------------------------------------------------------
def compute_3d_transformation_matrix(sweep_arr, dihedral_arr, twist_arr, num_elements):
    """Transformation matrix of each beam element from its own axes to the wing's axes.

    The rotation of each element is its sweep about the vertical axis, then its dihedral about the chordwise axis,
    then its twist about the element axis, R = R_sweep R_dihedral R_twist, so that u_global = R u_local. The same
    3x3 rotation is applied to the translations and the rotations of both nodes. The angles are given per element,
    so a cranked wing of several segments is handled.

    Assumptions:
    Small deflections: the transformation is that of the undeformed wing

    Source:
    Przemieniecki, J. S., Theory of Matrix Structural Analysis, McGraw-Hill, 1968

    Inputs:
    sweep_arr      sweep of each element                                    [rad]
    dihedral_arr   dihedral of each element                                 [rad]
    twist_arr      twist of each element                                    [rad]
    num_elements   number of elements                                       [-]

    Outputs:
    T_all          transformation matrices from element to wing axes (num_elements, 12, 12)
    """
    xp = array_namespace(sweep_arr, dihedral_arr, twist_arr)

    c_sw, s_sw = xp.cos(sweep_arr), xp.sin(sweep_arr)
    c_di, s_di = xp.cos(dihedral_arr), xp.sin(dihedral_arr)
    c_tw, s_tw = xp.cos(twist_arr), xp.sin(twist_arr)
    zero, one  = xp.zeros(num_elements), xp.ones(num_elements)

    # sweep (yaw), dihedral (roll) and twist (pitch) rotations, one row of each matrix per line
    R_sweep    = xp.stack([xp.stack([ c_sw, s_sw, zero], axis=1),
                           xp.stack([-s_sw, c_sw, zero], axis=1),
                           xp.stack([ zero, zero, one ], axis=1)], axis=1)
    R_dihedral = xp.stack([xp.stack([ one , zero, zero], axis=1),
                           xp.stack([ zero, c_di, -s_di], axis=1),
                           xp.stack([ zero, s_di, c_di], axis=1)], axis=1)
    R_twist    = xp.stack([xp.stack([ c_tw, zero, s_tw], axis=1),
                           xp.stack([ zero, one , zero], axis=1),
                           xp.stack([-s_tw, zero, c_tw], axis=1)], axis=1)
    R_total    = xp.matmul(xp.matmul(R_sweep, R_dihedral), R_twist)

    # the same rotation for the translations and the rotations of both nodes
    T_all = xp.zeros((num_elements, 12, 12))
    for start in (0, 3, 6, 9):
        T_all = set_at(T_all, (slice(None), slice(start, start + 3), slice(start, start + 3)), R_total)

    return T_all