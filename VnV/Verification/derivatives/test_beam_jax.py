# VnV/Verification/derivatives/test_beam_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import numpy as np

from RCAIDE.Framework.Core import Data, array_namespace
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA import assemble_beam_from_section, nodal_force_vector, solve_beam

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The cantilever beam of the wing structure (element matrices, assembly and solve) is written once for NumPy and
    # JAX. Its displacements on JAX are compared with NumPy and with stored values, the solve is compiled once for
    # two designs, and its derivatives with respect to the section inertia and the load are compared with the
    # closed-form solution of the Euler-Bernoulli cantilever and with finite differences.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_aerostructures"))

    check_values_on_jax(tolerance=1e-10)
    check_compiled_once()
    check_closed_form_derivatives(tolerance=1e-9)
    check_swept_beam_derivatives()
    print('test_beam_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_values_on_jax(tolerance):
    # a swept beam with dihedral under a uniform vertical load and torque: every displacement and rotation on JAX
    # equals NumPy, and the tip deflection equals its stored value
    import jax.numpy as jnp
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=np.radians(25.0), elements=40, dihedral=np.radians(5.0))
    inputs            = base_inputs(beam, nodes)
    numpy_u           = displacements(*inputs, beam, nodes, wing)
    jax_u             = displacements(*[jnp.asarray(value) for value in inputs], beam, nodes, wing)
    assert array_namespace(jax_u) is jnp
    assert np.max(np.abs(np.asarray(jax_u) - numpy_u)) <= tolerance * np.max(np.abs(numpy_u))

    stored_tip_deflection = 0.1396800088033411
    assert abs(numpy_u[-4] - stored_tip_deflection) <= 1e-9 * abs(stored_tip_deflection), numpy_u[-4]
    return


def check_compiled_once():
    # one compiled solve serves a second design: the function is traced once
    import jax
    import jax.numpy as jnp
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(elements=20)
    inputs            = [jnp.asarray(value) for value in base_inputs(beam, nodes)]
    traces            = {'count': 0}

    def tip_deflection(I_xx, I_zz, J, w_z, t_y):
        traces['count'] += 1
        return displacements(I_xx, I_zz, J, w_z, t_y, beam, nodes, wing)[-4]

    compiled = jax.jit(tip_deflection)
    first    = compiled(*inputs)
    second   = compiled(1.3 * inputs[0], *inputs[1:])
    assert traces['count'] == 1, f"the beam solve was traced {traces['count']} times for two designs"
    assert abs(float(second) - float(first) / 1.3) <= 1e-10 * abs(float(first))
    return


def check_closed_form_derivatives(tolerance):
    # straight uniform cantilever under a uniform load w_0: tip deflection w_0 L^4 / (8 E I), so its derivative with
    # respect to the load is L^4 / (8 E I) and with respect to a factor on I it is minus the deflection
    import jax
    import jax.numpy as jnp
    from test_beam_closed_form import build_beam, stiffnesses

    wing, nodes, beam = build_beam(elements=30)
    EI, _, _          = stiffnesses(wing, beam)
    L, w_0            = wing.spans.projected / 2, 2.0e3
    I_xx, I_zz, J, _, t_y = [jnp.asarray(value) for value in base_inputs(beam, nodes)]

    def tip_deflection(load, factor):
        return displacements(factor * I_xx, I_zz, J, load + 0. * I_xx, 0. * t_y, beam, nodes, wing)[-4]

    value                       = tip_deflection(w_0, 1.0)
    d_load, d_factor            = jax.grad(tip_deflection, argnums=(0, 1))(w_0, 1.0)
    exact                       = w_0 * L**4 / (8 * EI)
    assert abs(float(value)    - exact)       <= tolerance * exact
    assert abs(float(d_load)   - exact / w_0) <= tolerance * exact / w_0
    assert abs(float(d_factor) + exact)       <= tolerance * exact
    return


def check_swept_beam_derivatives():
    # the swept beam with dihedral: NumPy against JAX and compiled JAX, forward derivatives against central
    # differences of the NumPy solve, and forward against reverse
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    from test_beam_closed_form import build_beam

    wing, nodes, beam     = build_beam(sweep=np.radians(25.0), elements=40, dihedral=np.radians(5.0))
    I_xx, I_zz, J, w_z, t_y = base_inputs(beam, nodes)
    ones                  = np.ones(len(nodes.Le))

    # the section properties enter as factors of order one, so the finite-difference steps suit them
    def solve(I_xx_factor, I_zz_factor, J_factor, w_z, t_y):
        return displacements(I_xx_factor * I_xx, I_zz_factor * I_zz, J_factor * J, w_z, t_y, beam, nodes, wing)

    # central differences of two solves agree with the exact derivative to 2.8e-6 (measured; the stiffness has a
    # condition number of 5.5e7); the exact derivative itself is checked to 1e-9 in check_closed_form_derivatives
    report = check_derivatives(solve, (ones, ones, ones, w_z, t_y), value_tolerance=1e-10, derivative_tolerance=1e-5)
    print(f'  swept beam: NumPy against JAX {report.value_error:.1e}, compiled {report.compiled_error:.1e}, forward derivative against '
          f'central differences {report.jvp_error:.1e}, forward against reverse {report.vjp_consistency_error:.1e}')
    assert report.passed, report
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def base_inputs(beam, nodes):
    """Section inertias and torsion constant of each element, and a uniform vertical load [N/m] and torque [N m/m]."""
    return (np.array(beam.Ixx), np.array(beam.Izz), np.array(beam.J), 2.0e3 + 0. * nodes.Le, 150. + 0. * nodes.Le)


def displacements(I_xx, I_zz, J, w_z, t_y, reference_beam, nodes, wing):
    """Nodal displacements and rotations of the beam with these section properties under these loads."""
    section     = Data(reference_beam.section)
    section.Ixx = I_xx
    section.Izz = I_zz
    section.J   = J
    material    = wing.structural.material
    beam        = assemble_beam_from_section(section, material.youngs_modulus, material.shear_modulus, nodes)
    xp          = array_namespace(I_xx, I_zz, J, w_z, t_y)
    zeros       = xp.zeros(len(nodes.Le))
    return solve_beam(beam, nodal_force_vector(beam, nodes, zeros, zeros, w_z, t_y))


if __name__ == '__main__':
    main()
