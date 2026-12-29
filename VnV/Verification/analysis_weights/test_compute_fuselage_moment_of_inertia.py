# VnV/Verification/analysis_weights/test_compute_fuselage_moment_of_inertia.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Library.Methods.Mass_Properties.Moment_of_Inertia import compute_fuselage_moment_of_inertia

# ----------------------------------------------------------------------------------------------------------------------
#  Fuselage with ATR 72 proportions: 27.12 m long, 2.985 m diameter, 3.375 m nose, 9.2 m tail, 1000 kg
# ----------------------------------------------------------------------------------------------------------------------
def regional_fuselage():
    fuselage                                   = RCAIDE.Library.Components.Fuselages.Fuselage()
    fuselage.mass_properties.mass              = 1000.0
    fuselage.lengths.total                     = 27.12
    fuselage.lengths.nose                      = 3.375
    fuselage.lengths.tail                      = 9.2
    fuselage.effective_diameter                = 2.985
    return fuselage


def integrate_along_axis(fuselage):
    # Independent check: slice the same hollow hemisphere, cylinder and cone into thin rings along the fuselage axis
    L       = fuselage.lengths.total
    L_nose  = fuselage.lengths.nose
    L_tail  = fuselage.lengths.tail
    R       = fuselage.effective_diameter / 2
    r       = 0.85 * R
    L_inner = L_tail * r / R

    x  = np.linspace(L_nose - R, L, 400001)
    dx = x[1] - x[0]
    outer = np.zeros_like(x)
    inner = np.zeros_like(x)
    for i in range(len(x)):
        d = x[i] - L_nose
        if d < 0:
            outer[i] = np.sqrt(max(R ** 2 - d ** 2, 0))
            inner[i] = np.sqrt(max(r ** 2 - d ** 2, 0))
        elif d <= L - L_nose - L_tail:
            outer[i] = R
            inner[i] = r
        else:
            e        = d - (L - L_nose - L_tail)
            outer[i] = R * (1 - e / L_tail)
            inner[i] = max(r * (1 - e / L_inner), 0)

    ring_area    = np.pi * (outer ** 2 - inner ** 2)
    ring_axial   = np.pi / 2 * (outer ** 4 - inner ** 4)      # per unit density and length
    density      = fuselage.mass_properties.mass / np.sum(ring_area * dx)
    x_centroid   = np.sum(ring_area * x) / np.sum(ring_area)
    I_axial      = density * np.sum(ring_axial * dx)
    I_transverse = density * np.sum((ring_axial / 2 + ring_area * (x - x_centroid) ** 2) * dx)
    return I_axial, I_transverse


# ----------------------------------------------------------------------------------------------------------------------
#  Tests
# ----------------------------------------------------------------------------------------------------------------------
def test_fuselage_inertia_matches_integration():
    fuselage = regional_fuselage()
    I, mass  = compute_fuselage_moment_of_inertia(fuselage)
    I_axial, I_transverse = integrate_along_axis(fuselage)

    assert mass == 1000.0
    np.testing.assert_allclose(I[0, 0], I_axial, rtol=1e-4)
    np.testing.assert_allclose(I[1, 1], I_transverse, rtol=1e-4)
    np.testing.assert_allclose(I[2, 2], I_transverse, rtol=1e-4)


def test_fuselage_inertia_is_axisymmetric():
    fuselage = regional_fuselage()
    I, _     = compute_fuselage_moment_of_inertia(fuselage)
    assert I[1, 1] == I[2, 2]
    assert I[0, 0] < fuselage.mass_properties.mass * (fuselage.effective_diameter / 2) ** 2   # all mass lies within R of the axis
    np.testing.assert_allclose(I - np.diag(np.diag(I)), 0.0, atol=1e-9)


def test_fuselage_inertia_stored_values():
    I, _ = compute_fuselage_moment_of_inertia(regional_fuselage())
    np.testing.assert_allclose(np.diag(I), [1673.3529, 37858.0400, 37858.0400], rtol=1e-6)
