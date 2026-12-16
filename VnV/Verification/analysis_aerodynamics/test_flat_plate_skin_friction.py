# VnV/Verification/analysis_aerodynamics/test_flat_plate_skin_friction.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

from RCAIDE.Library.Methods.Aerodynamics.Common.Drag.compressible_mixed_flat_plate import compressible_mixed_flat_plate

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # Skin friction of a fully turbulent flat plate at low Mach number, where the compressibility and Reynolds
    # corrections are one. It is read from a table of ten points of the turbulent flat plate curve for transport
    # aircraft roughness (Shevell, Fundamentals of Flight, Figure 11.2). The skin friction must return the table's
    # value at each of its Reynolds numbers and fall as the Reynolds number rises, without a step. The figure is drawn
    # on logarithmic axes, where the curve is close to a straight line, so between two table points the skin friction
    # follows the straight line between them on those axes.
    check_table_points()
    check_falls_with_reynolds_number()
    check_straight_between_points_on_logarithmic_axes()
    print('test_flat_plate_skin_friction passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_table_points():
    reynolds_number = np.array([10000, 115300, 281300, 675100, 1492600, 6040200, 14920400, 58584300, 193593000, 897594100], dtype=float)
    skin_friction   = np.array([0.01273, 0.0090077, 0.00716019, 0.0058721317, 0.0049416, 0.003744045, 0.00316321, 0.002506763, 0.002064, 0.0016604122])
    computed        = turbulent_skin_friction(reynolds_number)
    error           = np.max(np.abs(computed - skin_friction) / skin_friction)
    print(f"  the ten table points are returned: largest relative difference {error:.1e}")
    assert error <= 1e-12, f"skin friction at the table's Reynolds numbers differs from the table by {error}"
    return


def check_falls_with_reynolds_number():
    reynolds_number = np.geomspace(1e4, 8.9e8, 2000)
    computed        = turbulent_skin_friction(reynolds_number)
    rising          = np.flatnonzero(np.diff(computed) > 0.)
    assert len(rising) == 0, f"skin friction rises with Reynolds number near Re = {reynolds_number[rising[0]]:.3e}"
    largest_step    = np.max(np.abs(np.diff(computed)) / computed[:-1])
    assert largest_step <= 0.02, f"skin friction steps by {largest_step} between neighbouring Reynolds numbers"
    print(f"  skin friction falls from {computed[0]:.5f} at Re = 1e4 to {computed[-1]:.5f} at Re = 8.9e8, largest step between 2000 points {largest_step:.1e}")
    return

def check_straight_between_points_on_logarithmic_axes():
    # at the geometric mean of two neighbouring table Reynolds numbers, the geometric mean of their skin frictions
    reynolds_number = np.array([14920400., 58584300.])
    skin_friction   = np.array([0.00316321, 0.002506763])
    computed        = float(turbulent_skin_friction(np.array([np.sqrt(reynolds_number[0] * reynolds_number[1])]))[0])
    expected        = float(np.sqrt(skin_friction[0] * skin_friction[1]))
    assert abs(computed - expected) <= 1e-12 * expected, f"skin friction {computed} between two table points against {expected}"
    print(f"  at Re = {np.sqrt(reynolds_number[0] * reynolds_number[1]):.3e}, between two table points, {computed:.6f}: their geometric mean")
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Skin friction
# ----------------------------------------------------------------------------------------------------------------------
def turbulent_skin_friction(reynolds_number):
    """Skin friction with transition at the leading edge, at Mach 0 where both corrections are one."""
    skin_friction, compressibility, reynolds = compressible_mixed_flat_plate(np.array(reynolds_number, dtype=float), 0., 288.15, 0.)
    assert np.allclose(compressibility, 1.) and np.allclose(reynolds, 1.)
    return skin_friction


if __name__ == '__main__':
    main()
