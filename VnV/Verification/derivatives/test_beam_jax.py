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
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA import recover_stresses, compute_margins_of_safety, wing_response
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_properties import compute_wingbox_properties, section_properties

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The cantilever beam of the wing structure (element matrices, assembly and solve) is written once for NumPy and
    # JAX. Its displacements on JAX are compared with NumPy and with stored values, the solve is compiled once for
    # two designs, and its derivatives with respect to the section inertia and the load are compared with the
    # closed-form solution of the Euler-Bernoulli cantilever and with finite differences. The stresses and the margins
    # of safety recovered from the solve are checked the same way. Last, the skin thickness of the wing box is the
    # input: the section properties against a rectangular box, and the tip deflection and root margin of the wing.
    # The response of a wing to lattice panel forces, as the finite element analysis computes it at each control
    # point, is checked against the closed form, against NumPy and for its derivatives. Its smooth utilization is
    # checked against the margins of safety, which are computed separately, and against its bounds.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_aerostructures"))

    # the stiffness matrix has a condition number of 5.5e7, so two solves of it agree to about 5.5e7 x 1.1e-16 = 6e-9;
    # NumPy against JAX measured 8.0e-11 on macOS and 1.02e-10 on Linux
    check_values_on_jax(tolerance=1e-9)
    check_compiled_once()
    check_closed_form_derivatives(tolerance=1e-9)
    check_swept_beam_derivatives()
    check_stresses_on_jax(tolerance=1e-9)
    check_closed_form_stress_derivatives(tolerance=1e-9)
    check_rectangular_box_derivatives(tolerance=1e-12)
    check_skin_thickness_derivatives()
    check_wing_response_closed_form(tolerance=2e-3)
    check_wing_response_on_jax()
    check_utilization_against_margins()
    check_utilization_derivatives()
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
    report = check_derivatives(solve, (ones, ones, ones, w_z, t_y), value_tolerance=1e-9, derivative_tolerance=1e-5)
    print(f'  swept beam: NumPy against JAX {report.value_error:.1e}, compiled {report.compiled_error:.1e}, forward derivative against '
          f'central differences {report.jvp_error:.1e}, forward against reverse {report.vjp_consistency_error:.1e}')
    assert report.passed, report
    return

def check_stresses_on_jax(tolerance):
    # every stress and every margin of the swept beam on JAX equals NumPy, and the root margin equals its stored value
    import jax.numpy as jnp
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=np.radians(25.0), elements=40, dihedral=np.radians(5.0))
    inputs            = base_inputs(beam, nodes)
    numpy_values      = stresses_and_margins(*inputs, beam, nodes, wing)
    jax_values        = stresses_and_margins(*[jnp.asarray(value) for value in inputs], beam, nodes, wing)
    # a margin is an allowable over a stress, so it is compared where the element carries stress: toward the tip
    # the stress goes to zero and the margin magnifies the round-off of the solve
    loaded = numpy_values['normal_stress'] > 1e-2 * np.max(numpy_values['normal_stress'])
    for name in numpy_values:
        assert array_namespace(jax_values[name]) is jnp, name
        elements   = loaded if 'margin' in name else slice(None)
        difference = np.max(np.abs(np.asarray(jax_values[name])[elements] - numpy_values[name][elements]))
        assert difference <= tolerance * np.max(np.abs(numpy_values[name][elements])), (name, difference)

    stored_root_margin = 5.454949018251777
    assert abs(numpy_values['margin_of_safety'][0] - stored_root_margin) <= 1e-9 * abs(stored_root_margin), numpy_values['margin_of_safety'][0]
    return


def check_closed_form_stress_derivatives(tolerance):
    # straight uniform cantilever under a uniform load w_0: the root moment w_0 L^2 / 2 does not depend on the
    # section, so the root stress M c / I is linear in the load and inverse in a factor on I. The margin is an
    # allowable over the stress minus one, so its derivative with respect to the load is -(margin + 1) / w_0.
    import jax
    import jax.numpy as jnp
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(elements=30)
    w_0               = 2.0e3
    I_xx, I_zz, J, _, t_y = [jnp.asarray(value) for value in base_inputs(beam, nodes)]

    def root_stress_and_margin(load, factor):
        values = stresses_and_margins(factor * I_xx, I_zz, J, load + 0. * I_xx, 0. * t_y, beam, nodes, wing)
        return jnp.stack((values['normal_stress'][0], values['tension_margin'][0]))

    stress, margin = root_stress_and_margin(w_0, 1.0)
    d_load, d_factor = jax.jacfwd(root_stress_and_margin, argnums=(0, 1))(w_0, 1.0)
    assert abs(float(d_load[0])   - float(stress) / w_0)         <= tolerance * float(stress) / w_0
    assert abs(float(d_factor[0]) + float(stress))               <= tolerance * float(stress)
    assert abs(float(d_load[1])   + (float(margin) + 1.) / w_0)  <= tolerance * (float(margin) + 1.) / w_0
    assert abs(float(d_factor[1]) - (float(margin) + 1.))        <= tolerance * (float(margin) + 1.)
    return

def check_rectangular_box_derivatives(tolerance):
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
    assert abs(float(d_area)    - 2 * w)                            <= tolerance * 2 * w
    assert abs(float(d_inertia) - (w * h**2 / 2 + w * t**2 / 2))    <= tolerance * w * h**2 / 2
    return


def check_skin_thickness_derivatives():
    # the swept wing with its upper skin thickness given at the root and at the tip: tip deflection and root margin
    # on NumPy against JAX and compiled JAX, forward derivatives against central differences, forward against reverse
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=np.radians(25.0), elements=40, dihedral=np.radians(5.0))
    material          = wing.structural.material

    # thicknesses in millimeters, so the finite-difference steps suit them
    def deflection_and_margin(root_skin, tip_skin):
        xp = array_namespace(root_skin, tip_skin)
        wing.segments.root.structural.top_skin.thickness = root_skin[0] / 1000.
        wing.segments.tip.structural.top_skin.thickness  = tip_skin[0] / 1000.
        section  = compute_wingbox_properties(wing, nodes)
        built    = assemble_beam_from_section(section, material.youngs_modulus, material.shear_modulus, nodes)
        zeros    = xp.zeros(len(nodes.Le))
        w_z      = 2.0e3 + zeros
        u        = solve_beam(built, nodal_force_vector(built, nodes, zeros, zeros, w_z, zeros))
        stresses = recover_stresses(wing, nodes, built, u, zeros, zeros, w_z, zeros)
        margins  = compute_margins_of_safety(wing, nodes, built, stresses)
        return xp.stack((u[-4], margins.margin_of_safety[0]))

    inputs = (np.array([6.0]), np.array([2.0]))
    values = deflection_and_margin(*inputs)
    report = check_derivatives(deflection_and_margin, inputs, steps=(1e-2, 1e-3, 1e-4), value_tolerance=1e-9, derivative_tolerance=1e-5)
    wing.segments.root.structural.top_skin.thickness = None
    wing.segments.tip.structural.top_skin.thickness  = None
    print(f'  skin thickness: NumPy against JAX {report.value_error:.1e}, compiled {report.compiled_error:.1e}, forward derivative against '
          f'central differences {report.jvp_error:.1e}, forward against reverse {report.vjp_consistency_error:.1e}')
    assert report.passed, report

    stored_values = np.array([0.14972743874668523, 5.149938815370346])
    assert np.max(np.abs(values - stored_values) / np.abs(stored_values)) <= 1e-9, list(values)
    return

def check_wing_response_closed_form(tolerance):
    # equal vertical panel forces over a straight wing, without gravity, are a uniform load w_0 on the beam: tip
    # deflection w_0 L^4 / (8 E I). The panel forces are lumped at the nodes, so the agreement is that of the mesh.
    from test_beam_closed_form import build_beam, stiffnesses

    wing, nodes, beam = build_beam(elements=40)
    EI, _, _          = stiffnesses(wing, beam)
    L, w_0            = wing.spans.projected / 2, 2.0e3
    points, forces, strips = panel_grid(wing, w_0, spanwise=80, chordwise=4)
    response          = wing_response(wing, nodes, beam, no_component_masses(), points, forces, strips, {}, 0.0, response_settings())
    exact             = w_0 * L**4 / (8 * EI)
    error             = abs(response.deflection[-1, 2] - exact) / exact
    assert error <= tolerance, error
    return


def check_wing_response_on_jax():
    # the swept wing under panel forces and its own weight: every result on JAX equals NumPy, and the tip deflection
    # and smallest margin are differentiated with respect to a factor on the panel forces and the upper skin
    # thickness at the root (forward against central differences and against reverse)
    import jax.numpy as jnp
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=np.radians(25.0), elements=40, dihedral=np.radians(5.0))
    material          = wing.structural.material
    points, forces, strips = panel_grid(wing, 2.0e3, spanwise=60, chordwise=4)
    settings          = response_settings()

    numpy_response = wing_response(wing, nodes, beam, no_component_masses(), points, forces, strips, {}, 9.81 * 2.5, settings)
    jax_response   = wing_response(wing, nodes, beam, no_component_masses(), points, jnp.asarray(forces), strips, {}, 9.81 * 2.5, settings)
    loaded         = numpy_response.normal_stress > 1e-2 * np.max(numpy_response.normal_stress)
    for name in numpy_response.keys():
        assert array_namespace(jax_response[name]) is jnp, name
        elements   = loaded if 'margin' in name else slice(None)
        difference = np.max(np.abs(np.asarray(jax_response[name])[elements] - numpy_response[name][elements]))
        assert difference <= 1e-9 * np.max(np.abs(numpy_response[name][elements])), (name, difference)

    def deflection_and_margin(load_factor, root_skin):
        xp = array_namespace(load_factor, root_skin)
        wing.segments.root.structural.top_skin.thickness = root_skin[0] / 1000.
        section  = compute_wingbox_properties(wing, nodes)
        built    = assemble_beam_from_section(section, material.youngs_modulus, material.shear_modulus, nodes)
        response = wing_response(wing, nodes, built, no_component_masses(), points, load_factor[0] * forces, strips, {}, 9.81 * 2.5, settings)
        return xp.stack((response.deflection[-1, 2], response.margin_of_safety[0]))

    inputs = (np.array([1.0]), np.array([6.0]))
    values = deflection_and_margin(*inputs)
    report = check_derivatives(deflection_and_margin, inputs, steps=(1e-2, 1e-3, 1e-4), value_tolerance=1e-9, derivative_tolerance=1e-5)
    wing.segments.root.structural.top_skin.thickness = None
    print(f'  wing response: NumPy against JAX {report.value_error:.1e}, compiled {report.compiled_error:.1e}, forward derivative against '
          f'central differences {report.jvp_error:.1e}, forward against reverse {report.vjp_consistency_error:.1e}')
    assert report.passed, report

    stored_values = np.array([0.014138847518639334, 60.173970222249736])
    assert np.max(np.abs(values - stored_values) / np.abs(stored_values)) <= 1e-9, list(values)
    return

def check_utilization_against_margins():
    # the largest utilization is 1 / (1 + smallest margin of safety), the margins being computed by other functions;
    # the smooth utilization lies between it and it plus ln(N) / sharpness, and tends to it as the sharpness grows
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=np.radians(25.0), elements=40, dihedral=np.radians(5.0))
    points, forces, strips = panel_grid(wing, 2.0e3, spanwise=60, chordwise=4)
    settings          = response_settings()
    response          = wing_response(wing, nodes, beam, no_component_masses(), points, forces, strips, {}, 9.81 * 2.5, settings)

    from_margins = 1.0 / (1.0 + np.min(response.margin_of_safety))
    assert abs(response.largest_utilization[0] - from_margins) <= 1e-9 * from_margins, (response.largest_utilization[0], from_margins)

    # four corners with four criteria, four walls with two strength criteria and two webs with one buckling
    # criterion, each wall with four sign combinations
    count = len(nodes.Le) * (4 * 4 + 4 * 2 * 4 + 2 * 4)
    assert response.largest_utilization[0] <= response.utilization[0] <= response.largest_utilization[0] + np.log(count) / 100.

    settings.utilization_aggregation_sharpness = 1.0e5
    sharp = wing_response(wing, nodes, beam, no_component_masses(), points, forces, strips, {}, 9.81 * 2.5, settings)
    assert 0.0 <= sharp.utilization[0] - sharp.largest_utilization[0] <= np.log(count) / 1.0e5

    # far from its limits, as here, nearly every utilization is close to the largest, and the aggregate sits near
    # its upper bound: 0.064 above the largest utilization, of a bound of ln(2240) / 100 = 0.077
    stored_values = np.array([0.0783165348055487, 0.014844291362434129])
    values        = np.array([response.utilization[0], response.largest_utilization[0]])
    assert np.max(np.abs(values - stored_values) / np.abs(stored_values)) <= 1e-9, list(values)
    return


def check_utilization_derivatives():
    # the smooth utilization with respect to a factor on the panel forces and the upper skin thickness at the root:
    # NumPy against JAX and compiled JAX, forward against central differences and against reverse
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=np.radians(25.0), elements=40, dihedral=np.radians(5.0))
    material          = wing.structural.material
    points, forces, strips = panel_grid(wing, 2.0e3, spanwise=60, chordwise=4)
    settings          = response_settings()

    def utilization(load_factor, root_skin):
        wing.segments.root.structural.top_skin.thickness = root_skin[0] / 1000.
        section  = compute_wingbox_properties(wing, nodes)
        built    = assemble_beam_from_section(section, material.youngs_modulus, material.shear_modulus, nodes)
        return wing_response(wing, nodes, built, no_component_masses(), points, load_factor[0] * forces, strips, {}, 9.81 * 2.5, settings).utilization

    report = check_derivatives(utilization, (np.array([1.0]), np.array([6.0])), steps=(1e-2, 1e-3, 1e-4), value_tolerance=1e-9, derivative_tolerance=1e-5)
    wing.segments.root.structural.top_skin.thickness = None
    print(f'  utilization: NumPy against JAX {report.value_error:.1e}, compiled {report.compiled_error:.1e}, forward derivative against '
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


def panel_grid(wing, load_per_span, spanwise, chordwise):
    """Points and equal vertical forces of a lattice of panels over one half wing, carrying load_per_span [N/m] of
    projected span, and its (spanwise, chordwise) counts. The points lie on the swept, raised wing."""
    semi_span = wing.spans.projected / 2
    y         = (np.arange(spanwise) + 0.5) * semi_span / spanwise
    fraction  = (np.arange(chordwise) + 0.5) / chordwise
    segment   = wing.segments.root
    x_leading = y * np.tan(segment.sweeps.quarter_chord)
    z_wing    = y * np.tan(segment.dihedral_outboard)
    points    = np.stack((np.add.outer(x_leading, fraction * wing.chords.root).ravel(), np.repeat(y, chordwise), np.repeat(z_wing, chordwise)), axis=1)
    force     = load_per_span * semi_span / spanwise / chordwise
    forces    = np.stack((np.zeros(len(points)), np.zeros(len(points)), force + np.zeros(len(points))), axis=1)
    return points, forces, (spanwise, chordwise)


def no_component_masses():
    """Component masses of a wing that carries none."""
    return Data(point_pts=np.zeros((0, 3)), point_masses=np.zeros(0), spread_masses=[], fuel_points=[], fuel_spread=[])


def response_settings():
    """The aerostructures settings that the response of a wing reads."""
    return Data(factor_of_safety=1.5, stiffened_panel_efficiency=0.8, web_shear_buckling_coefficient=5.35, verification_pressure=None,
                utilization_aggregation_sharpness=100.)


if __name__ == '__main__':
    main()
