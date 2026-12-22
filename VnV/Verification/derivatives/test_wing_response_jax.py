# VnV/Verification/derivatives/test_wing_response_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import numpy as np

from RCAIDE.Framework.Core import Data, Units, array_namespace
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA import assemble_beam_from_section, wing_response
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_properties import compute_wingbox_properties

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The response of a wing's beam to lattice panel forces, as the finite element analysis computes it at each
    # control point. It is checked against the closed-form cantilever, on JAX against NumPy and stored values, and
    # for its derivatives. Its smooth utilization is checked against the margins of safety and against its bounds.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "analysis_aerostructures"))

    check_wing_response_closed_form()
    check_wing_response_on_jax()
    check_utilization_against_margins()
    check_utilization_derivatives()
    print('test_wing_response_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_wing_response_closed_form():
    # equal vertical panel forces over a straight wing, without gravity, are a uniform load w_0 on the beam: tip
    # deflection w_0 L^4 / (8 E I). The panel forces are lumped at the nodes, so the agreement is that of the mesh.
    from test_beam_closed_form import build_beam, stiffnesses

    wing, nodes, beam = build_beam(elements=40)
    EI, _, _          = stiffnesses(wing, beam)
    L                 = wing.spans.projected / 2
    w_0               = 2.0e3
    points, forces, strips = panel_grid(wing, w_0, spanwise=80, chordwise=4)
    response          = wing_response(wing, nodes, beam, no_component_masses(), points, forces, strips, {}, 0.0, response_settings())
    exact             = w_0 * L**4 / (8 * EI)
    error             = abs(response.deflection[-1, 2] - exact) / exact
    assert error <= 2e-3, error
    return


def check_wing_response_on_jax():
    # the swept wing under panel forces and its own weight: every result on JAX equals NumPy, and the tip deflection
    # and smallest margin are differentiated with respect to a factor on the panel forces and the upper skin
    # thickness at the root (forward against central differences and against reverse)
    import jax.numpy as jnp
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=25.0 * Units.degrees, elements=40, dihedral=5.0 * Units.degrees)
    material          = wing.structural.material
    points, forces, strips = panel_grid(wing, 2.0e3, spanwise=60, chordwise=4)
    settings          = response_settings()

    numpy_response = wing_response(wing, nodes, beam, no_component_masses(), points, forces, strips, {}, 9.81 * 2.5, settings)
    jax_response   = wing_response(wing, nodes, beam, no_component_masses(), points, jnp.asarray(forces), strips, {}, 9.81 * 2.5, settings)
    loaded         = numpy_response.normal_stress > 1e-2 * np.max(numpy_response.normal_stress)
    for name in numpy_response.keys():
        assert array_namespace(jax_response[name]) is jnp, name
        numpy_value = numpy_response[name]
        jax_value   = np.asarray(jax_response[name])
        if 'margin' in name:
            # a margin is compared where the element carries stress
            numpy_value = numpy_value[loaded]
            jax_value   = jax_value[loaded]
        difference = np.max(np.abs(jax_value - numpy_value))
        assert difference <= 1e-9 * np.max(np.abs(numpy_value)), (name, difference)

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
    # the segment takes the thickness of the wing again
    wing.segments.root.structural.top_skin.thickness = None
    print(f'  wing response: NumPy against JAX {report.value_error:.1e}, compiled {report.compiled_error:.1e}, forward derivative against '
          f'central differences {report.jvp_error:.1e}, forward against reverse {report.vjp_consistency_error:.1e}')
    assert report.passed, report

    # tip deflection [m] and root margin of safety
    values_truth = np.array([0.014138847518639334, 60.173970222249736])
    assert np.max(np.abs(values - values_truth) / np.abs(values_truth)) <= 1e-9, list(values)
    return


def check_utilization_against_margins():
    # the largest utilization is 1 / (1 + smallest margin of safety), the margins being computed by other functions;
    # the smooth utilization lies between it and it plus ln(N) / sharpness, and tends to it as the sharpness grows
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=25.0 * Units.degrees, elements=40, dihedral=5.0 * Units.degrees)
    points, forces, strips = panel_grid(wing, 2.0e3, spanwise=60, chordwise=4)
    settings          = response_settings()
    response          = wing_response(wing, nodes, beam, no_component_masses(), points, forces, strips, {}, 9.81 * 2.5, settings)

    from_margins = 1.0 / (1.0 + np.min(response.margin_of_safety))
    assert abs(response.largest_utilization[0] - from_margins) <= 1e-9 * from_margins, (response.largest_utilization[0], from_margins)

    # number of utilizations aggregated in each element: 16 at the four corners, 32 of strength in the four walls and
    # 8 of buckling in the two webs (compute_structural_utilization)
    count = len(nodes.Le) * (16 + 32 + 8)
    assert response.largest_utilization[0] <= response.utilization[0] <= response.largest_utilization[0] + np.log(count) / 100.

    settings.utilization_aggregation_sharpness = 1.0e5
    sharp = wing_response(wing, nodes, beam, no_component_masses(), points, forces, strips, {}, 9.81 * 2.5, settings)
    assert 0.0 <= sharp.utilization[0] - sharp.largest_utilization[0] <= np.log(count) / 1.0e5

    # smooth utilization and largest utilization
    values_truth = np.array([0.0783165348055487, 0.014844291362434129])
    values       = np.array([response.utilization[0], response.largest_utilization[0]])
    assert np.max(np.abs(values - values_truth) / np.abs(values_truth)) <= 1e-9, list(values)
    return


def check_utilization_derivatives():
    # the smooth utilization with respect to a factor on the panel forces and the upper skin thickness at the root:
    # NumPy against JAX and compiled JAX, forward against central differences and against reverse
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    from test_beam_closed_form import build_beam

    wing, nodes, beam = build_beam(sweep=25.0 * Units.degrees, elements=40, dihedral=5.0 * Units.degrees)
    material          = wing.structural.material
    points, forces, strips = panel_grid(wing, 2.0e3, spanwise=60, chordwise=4)
    settings          = response_settings()

    def utilization(load_factor, root_skin):
        wing.segments.root.structural.top_skin.thickness = root_skin[0] / 1000.
        section  = compute_wingbox_properties(wing, nodes)
        built    = assemble_beam_from_section(section, material.youngs_modulus, material.shear_modulus, nodes)
        return wing_response(wing, nodes, built, no_component_masses(), points, load_factor[0] * forces, strips, {}, 9.81 * 2.5, settings).utilization

    report = check_derivatives(utilization, (np.array([1.0]), np.array([6.0])), steps=(1e-2, 1e-3, 1e-4), value_tolerance=1e-9, derivative_tolerance=1e-5)
    # the segment takes the thickness of the wing again
    wing.segments.root.structural.top_skin.thickness = None
    print(f'  utilization: NumPy against JAX {report.value_error:.1e}, compiled {report.compiled_error:.1e}, forward derivative against '
          f'central differences {report.jvp_error:.1e}, forward against reverse {report.vjp_consistency_error:.1e}')
    assert report.passed, report
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def panel_grid(wing, load_per_span, spanwise, chordwise):
    """Points and equal vertical forces of a lattice of panels over one half wing, carrying load_per_span [N/m] of
    projected span, and its (spanwise, chordwise) counts. The points lie on the swept, raised wing."""
    semi_span = wing.spans.projected / 2
    y         = (np.arange(spanwise) + 0.5) * semi_span / spanwise
    fraction  = (np.arange(chordwise) + 0.5) / chordwise
    segment   = wing.segments.root
    x_leading = y * np.tan(segment.sweeps.quarter_chord)
    z_wing    = y * np.tan(segment.dihedral_outboard)
    # one point for each panel, the chordwise panels of a strip one after the other
    n_points  = spanwise * chordwise
    points    = np.zeros((n_points, 3))
    for i in range(spanwise):
        for j in range(chordwise):
            points[i * chordwise + j] = [x_leading[i] + fraction[j] * wing.chords.root, y[i], z_wing[i]]
    forces       = np.zeros((n_points, 3))
    forces[:, 2] = load_per_span * semi_span / spanwise / chordwise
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
