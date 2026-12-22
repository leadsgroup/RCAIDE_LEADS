# VnV/Verification/derivatives/test_beam_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import numpy as np

from RCAIDE.Framework.Core import Data, Units, array_namespace
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA import assemble_beam_from_section, nodal_force_vector, solve_beam
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA import recover_stresses, compute_margins_of_safety
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_properties import compute_wingbox_properties, section_properties

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The cantilever beam of the wing structure is written once for NumPy and JAX. Its displacements, stresses and
    # margins of safety on JAX are checked against NumPy and stored values, and their derivatives against the
    # closed-form cantilever and central differences. The response of a wing to panel forces is in test_wing_response_jax.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_aerostructures"))

    check_values_on_jax()
    check_compiled_once()
    check_closed_form_derivatives()
    check_swept_beam_derivatives()
    check_stresses_on_jax()
    check_closed_form_stress_derivatives()
    check_rectangular_box_derivatives()
    check_skin_thickness_derivatives()
    print('test_beam_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_values_on_jax():
    # a swept beam with dihedral under a uniform vertical load and torque: every displacement and rotation on JAX
    # equals NumPy, and the tip deflection equals its stored value
    import jax.numpy as jnp
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=25.0 * Units.degrees, elements=40, dihedral=5.0 * Units.degrees)
    I_xx, I_zz, J, w_z, t_y = base_inputs(beam, nodes)
    numpy_u           = displacements(I_xx, I_zz, J, w_z, t_y, beam, nodes, wing)
    jax_u             = displacements(jnp.asarray(I_xx), jnp.asarray(I_zz), jnp.asarray(J), jnp.asarray(w_z), jnp.asarray(t_y), beam, nodes, wing)
    assert array_namespace(jax_u) is jnp
    assert np.max(np.abs(np.asarray(jax_u) - numpy_u)) <= 1e-9 * np.max(np.abs(numpy_u))

    # the vertical deflection of the tip node is the fourth entry from the end
    tip_deflection_truth = 0.1396800088033411
    assert abs(numpy_u[-4] - tip_deflection_truth) <= 1e-9 * abs(tip_deflection_truth), numpy_u[-4]
    return


def check_compiled_once():
    # one compiled solve serves a second design: the function is traced once
    import jax
    import jax.numpy as jnp
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(elements=20)
    I_xx, I_zz, J, w_z, t_y = base_inputs(beam, nodes)

    def tip_deflection(I_xx, I_zz, J, w_z, t_y):
        return displacements(I_xx, I_zz, J, w_z, t_y, beam, nodes, wing)[-4]

    compiled = jax.jit(tip_deflection)
    first    = compiled(jnp.asarray(I_xx), jnp.asarray(I_zz), jnp.asarray(J), jnp.asarray(w_z), jnp.asarray(t_y))
    second   = compiled(1.3 * jnp.asarray(I_xx), jnp.asarray(I_zz), jnp.asarray(J), jnp.asarray(w_z), jnp.asarray(t_y))
    assert compiled._cache_size() == 1, 'the beam solve was compiled again for a second design'
    assert abs(float(second) - float(first) / 1.3) <= 1e-10 * abs(float(first))
    return


def check_closed_form_derivatives():
    # straight uniform cantilever under a uniform load w_0: tip deflection w_0 L^4 / (8 E I), so its derivative with
    # respect to the load is L^4 / (8 E I) and with respect to a factor on I it is minus the deflection
    import jax
    import jax.numpy as jnp
    from test_beam_closed_form import build_beam, stiffnesses

    wing, nodes, beam = build_beam(elements=30)
    EI, _, _          = stiffnesses(wing, beam)
    L                 = wing.spans.projected / 2
    w_0               = 2.0e3
    I_xx, I_zz, J, w_z, t_y = base_inputs(beam, nodes)
    I_xx              = jnp.asarray(I_xx)
    I_zz              = jnp.asarray(I_zz)
    J                 = jnp.asarray(J)
    ones              = jnp.ones(len(nodes.Le))

    def tip_deflection(load, factor):
        return displacements(factor * I_xx, I_zz, J, load * ones, 0. * ones, beam, nodes, wing)[-4]

    value                       = tip_deflection(w_0, 1.0)
    d_load, d_factor            = jax.grad(tip_deflection, argnums=(0, 1))(w_0, 1.0)
    exact                       = w_0 * L**4 / (8 * EI)
    assert abs(float(value)    - exact)       <= 1e-9 * exact
    assert abs(float(d_load)   - exact / w_0) <= 1e-9 * exact / w_0
    assert abs(float(d_factor) + exact)       <= 1e-9 * exact
    return


def check_swept_beam_derivatives():
    # the swept beam with dihedral: NumPy against JAX and compiled JAX, forward derivatives against central
    # differences of the NumPy solve, and forward against reverse
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    from test_beam_closed_form import build_beam

    wing, nodes, beam     = build_beam(sweep=25.0 * Units.degrees, elements=40, dihedral=5.0 * Units.degrees)
    I_xx, I_zz, J, w_z, t_y = base_inputs(beam, nodes)
    ones                  = np.ones(len(nodes.Le))

    # the section properties enter as factors of order one, so the finite-difference steps suit them
    def solve(I_xx_factor, I_zz_factor, J_factor, w_z, t_y):
        return displacements(I_xx_factor * I_xx, I_zz_factor * I_zz, J_factor * J, w_z, t_y, beam, nodes, wing)

    # central differences of two solves reach about 3e-6; the exact derivative is checked in check_closed_form_derivatives
    report = check_derivatives(solve, (ones, ones, ones, w_z, t_y), value_tolerance=1e-9, derivative_tolerance=1e-5)
    print(f'  swept beam: NumPy against JAX {report.value_error:.1e}, compiled {report.compiled_error:.1e}, forward derivative against '
          f'central differences {report.jvp_error:.1e}, forward against reverse {report.vjp_consistency_error:.1e}')
    assert report.passed, report
    return


def check_stresses_on_jax():
    # every stress and every margin of the swept beam on JAX equals NumPy, and the root margin equals its stored value
    import jax.numpy as jnp
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=25.0 * Units.degrees, elements=40, dihedral=5.0 * Units.degrees)
    I_xx, I_zz, J, w_z, t_y = base_inputs(beam, nodes)
    numpy_values      = stresses_and_margins(I_xx, I_zz, J, w_z, t_y, beam, nodes, wing)
    jax_values        = stresses_and_margins(jnp.asarray(I_xx), jnp.asarray(I_zz), jnp.asarray(J), jnp.asarray(w_z), jnp.asarray(t_y), beam, nodes, wing)
    # a margin is an allowable over a stress, so it is compared where the element carries stress: toward the tip
    # the stress goes to zero and the margin magnifies the round-off of the solve
    loaded = numpy_values['normal_stress'] > 1e-2 * np.max(numpy_values['normal_stress'])
    for name in numpy_values:
        assert array_namespace(jax_values[name]) is jnp, name
        numpy_value = numpy_values[name]
        jax_value   = np.asarray(jax_values[name])
        if 'margin' in name:
            numpy_value = numpy_value[loaded]
            jax_value   = jax_value[loaded]
        difference = np.max(np.abs(jax_value - numpy_value))
        assert difference <= 1e-9 * np.max(np.abs(numpy_value)), (name, difference)

    root_margin_truth = 5.454949018251777
    assert abs(numpy_values['margin_of_safety'][0] - root_margin_truth) <= 1e-9 * abs(root_margin_truth), numpy_values['margin_of_safety'][0]
    return


def check_closed_form_stress_derivatives():
    # straight uniform cantilever under a uniform load w_0: the root moment w_0 L^2 / 2 does not depend on the
    # section, so the root stress M c / I is linear in the load and inverse in a factor on I. The margin is an
    # allowable over the stress minus one, so its derivative with respect to the load is -(margin + 1) / w_0.
    import jax
    import jax.numpy as jnp
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(elements=30)
    w_0               = 2.0e3
    I_xx, I_zz, J, w_z, t_y = base_inputs(beam, nodes)
    I_xx              = jnp.asarray(I_xx)
    I_zz              = jnp.asarray(I_zz)
    J                 = jnp.asarray(J)
    ones              = jnp.ones(len(nodes.Le))

    def root_stress_and_margin(load, factor):
        values = stresses_and_margins(factor * I_xx, I_zz, J, load * ones, 0. * ones, beam, nodes, wing)
        return jnp.stack((values['normal_stress'][0], values['tension_margin'][0]))

    stress, margin = root_stress_and_margin(w_0, 1.0)
    d_load, d_factor = jax.jacfwd(root_stress_and_margin, argnums=(0, 1))(w_0, 1.0)
    assert abs(float(d_load[0])   - float(stress) / w_0)         <= 1e-9 * float(stress) / w_0
    assert abs(float(d_factor[0]) + float(stress))               <= 1e-9 * float(stress)
    assert abs(float(d_load[1])   + (float(margin) + 1.) / w_0)  <= 1e-9 * (float(margin) + 1.) / w_0
    assert abs(float(d_factor[1]) - (float(margin) + 1.))        <= 1e-9 * (float(margin) + 1.)
    return


def check_rectangular_box_derivatives():
    # a rectangular box of width w and height h with both skins of thickness t and webs of thickness t_w: the skins
    # give I_xx = 2 (w t (h/2)^2 + w t^3 / 12), so d I_xx / d t = w h^2 / 2 + w t^2 / 2, and the area grows by 2 w
    import jax
    import jax.numpy as jnp
    import RCAIDE

    wing                 = RCAIDE.Library.Components.Wings.Main_Wing()
    w, h, t, t_web       = 1.2, 0.3, 0.004, 0.003
    x, z_upper, z_lower  = np.array([0., w]), np.array([h / 2, h / 2]), np.array([-h / 2, -h / 2])

    def area_and_inertia(skin):
        gauges  = Data(top_skin=skin, bottom_skin=skin, top_stringer=0. * skin, bottom_stringer=0. * skin, front_web=t_web, rear_web=t_web)
        section = section_properties(wing, x, z_upper, z_lower, gauges=gauges)
        return jnp.stack((section.A, section.Ixx))

    d_area, d_inertia = jax.jacfwd(area_and_inertia)(jnp.asarray(t))
    assert abs(float(d_area)    - 2 * w)                            <= 1e-12 * 2 * w
    assert abs(float(d_inertia) - (w * h**2 / 2 + w * t**2 / 2))    <= 1e-12 * w * h**2 / 2
    return


def check_skin_thickness_derivatives():
    # the swept wing with its upper skin thickness given at the root and at the tip: tip deflection and root margin
    # on NumPy against JAX and compiled JAX, forward derivatives against central differences, forward against reverse
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=25.0 * Units.degrees, elements=40, dihedral=5.0 * Units.degrees)
    material          = wing.structural.material

    # thicknesses in millimeters, so the finite-difference steps suit them
    def deflection_and_margin(root_skin, tip_skin):
        xp = array_namespace(root_skin, tip_skin)
        wing.segments.root.structural.top_skin.thickness = root_skin[0] / 1000.
        wing.segments.tip.structural.top_skin.thickness  = tip_skin[0] / 1000.
        section  = compute_wingbox_properties(wing, nodes)
        built    = assemble_beam_from_section(section, material.youngs_modulus, material.shear_modulus, nodes)
        zeros    = xp.zeros(len(nodes.Le))
        w_z      = 2.0e3 * xp.ones(len(nodes.Le))
        u        = solve_beam(built, nodal_force_vector(built, nodes, zeros, zeros, w_z, zeros))
        stresses = recover_stresses(wing, nodes, built, u, zeros, zeros, w_z, zeros)
        margins  = compute_margins_of_safety(wing, nodes, built, stresses)
        return xp.stack((u[-4], margins.margin_of_safety[0]))

    inputs = (np.array([6.0]), np.array([2.0]))
    values = deflection_and_margin(*inputs)
    report = check_derivatives(deflection_and_margin, inputs, steps=(1e-2, 1e-3, 1e-4), value_tolerance=1e-9, derivative_tolerance=1e-5)
    # the segments take the thickness of the wing again
    wing.segments.root.structural.top_skin.thickness = None
    wing.segments.tip.structural.top_skin.thickness  = None
    print(f'  skin thickness: NumPy against JAX {report.value_error:.1e}, compiled {report.compiled_error:.1e}, forward derivative against '
          f'central differences {report.jvp_error:.1e}, forward against reverse {report.vjp_consistency_error:.1e}')
    assert report.passed, report

    # tip deflection [m] and root margin of safety
    values_truth = np.array([0.14972743874668523, 5.149938815370346])
    assert np.max(np.abs(values - values_truth) / np.abs(values_truth)) <= 1e-9, list(values)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def base_inputs(beam, nodes):
    """Section inertias and torsion constant of each element, and a uniform vertical load [N/m] and torque [N m/m]."""
    ones = np.ones(len(nodes.Le))
    return np.array(beam.Ixx), np.array(beam.Izz), np.array(beam.J), 2.0e3 * ones, 150. * ones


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


def stresses_and_margins(I_xx, I_zz, J, w_z, t_y, reference_beam, nodes, wing):
    """Stresses and margins of safety of each element of the beam with these section properties under these loads."""
    section     = Data(reference_beam.section)
    section.Ixx = I_xx
    section.Izz = I_zz
    section.J   = J
    material    = wing.structural.material
    beam        = assemble_beam_from_section(section, material.youngs_modulus, material.shear_modulus, nodes)
    xp          = array_namespace(I_xx, I_zz, J, w_z, t_y)
    zeros       = xp.zeros(len(nodes.Le))
    u           = solve_beam(beam, nodal_force_vector(beam, nodes, zeros, zeros, w_z, t_y))
    stresses    = recover_stresses(wing, nodes, beam, u, zeros, zeros, w_z, t_y)
    margins     = compute_margins_of_safety(wing, nodes, beam, stresses)
    return {'normal_stress': stresses.normal_stress, 'shear_stress': stresses.shear_stress, 'corner_stress': stresses.corner_stress,
            'upper_skin_compression': stresses.upper_skin_compression, 'front_web_shear': stresses.front_web_shear,
            'tension_margin': margins.tension_margin, 'shear_margin': margins.shear_margin,
            'upper_skin_margin': margins.buckling.upper_skin_margin, 'front_web_margin': margins.buckling.front_web_margin,
            'margin_of_safety': margins.margin_of_safety}


if __name__ == '__main__':
    main()
