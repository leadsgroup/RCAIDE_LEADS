# VnV/Verification/analysis_aerostructures/test_beam_closed_form.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                          import Data, Units
from RCAIDE.Library.Methods.Geometry.Planform                                       import wing_planform
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing  import discretize_wing
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA              import assemble_beam, nodal_force_vector, solve_beam, recover_stresses, self_weight_load, compute_margins_of_safety
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_properties import section_properties, wingbox_shape, wingbox_gauges
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_buckling_margins   import compute_buckling_margins
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_mass       import compute_wingbox_mass
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_rib_layout         import compute_rib_layout
import numpy as np

# The closed forms below are the solutions of the Euler-Bernoulli beam equation E I w'''' = load, and of
# G J theta' = torque, for a uniform cantilever of length L clamped at s = 0.

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    check_tip_force()
    check_uniform_load()
    check_tip_torque()
    check_rectangular_section()
    check_unequal_webs()
    check_tapered_section()
    check_box_lies_inside_the_wing()
    check_rib_layout()
    check_wing_without_a_beam_is_refused()
    check_self_weight()
    check_wingbox_mass()
    check_chordwise_tip_force()
    check_root_bending_stress()
    check_stress_signs()
    check_web_shear()
    check_skin_buckling()
    check_web_buckling()
    check_swept_beam()
    check_swept_section()
    check_swept_beam_with_dihedral()
    check_gauges_along_the_span()
    check_upper_and_lower_covers()
    check_tapered_gauge_beam()
    check_mesh_independence()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def build_beam(sweep=0.0, elements=50, dihedral=0.0):
    """Uniform rectangular wing, 10 m semi-span and 2 m chord, as a cantilever beam along its mid-spar line."""
    wing                         = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag                     = 'main_wing'
    wing.spans.projected         = 20.0
    wing.chords.root             = 2.0
    wing.chords.tip              = 2.0
    wing.taper                   = 1.0
    wing.areas.reference         = 40.0
    wing.aspect_ratio            = 10.0
    wing.thickness_to_chord      = 0.15
    wing.sweeps.quarter_chord    = sweep
    wing.xz_plane_symmetric      = True
    for tag, span_location in [('root', 0.0), ('tip', 1.0)]:
        segment                       = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag                   = tag
        segment.percent_span_location = span_location
        segment.root_chord_percent    = 1.0
        segment.thickness_to_chord    = 0.15
        segment.sweeps.quarter_chord  = sweep
        segment.dihedral_outboard     = dihedral
        wing.append_segment(segment)
    wing_planform(wing)
    node_data = discretize_wing(wing, elements)
    beam      = assemble_beam(wing, node_data, Data(spar_cutouts=False))
    return wing, node_data, beam


def stiffnesses(wing, beam):
    E, G = wing.structural.material.youngs_modulus, wing.structural.material.shear_modulus
    return E * beam.Ixx[0], E * beam.Izz[0], G * beam.J[0]


def tip_load(beam, dof, value):
    """Nodal force vector with one load on one degree of freedom of the tip node."""
    F                        = np.zeros(beam.total_dof)
    F[beam.total_dof - 6 + dof] = value
    return F

# ----------------------------------------------------------------------------------------------------------------------
#  Tests
# ----------------------------------------------------------------------------------------------------------------------
def check_tip_force():
    # w(s) = P s^2 (3L - s) / (6 E I), slope at the tip P L^2 / (2 E I)
    wing, nodes, beam = build_beam()
    semi_span         = wing.spans.projected / 2
    EI, _, _          = stiffnesses(wing, beam)
    P, L, s           = 1.0e4, semi_span, nodes.y_local
    u                 = solve_beam(beam, tip_load(beam, 2, P))
    assert np.allclose(u[2::6], P * s**2 * (3 * L - s) / (6 * EI), rtol=1e-9, atol=1e-12)
    assert abs(abs(u[-3]) - P * L**2 / (2 * EI)) < 1e-9 * P * L**2 / (2 * EI)     # rotation about x at the tip
    return


def check_uniform_load():
    # w(s) = w_0 s^2 (6 L^2 - 4 L s + s^2) / (24 E I)
    wing, nodes, beam = build_beam()
    semi_span         = wing.spans.projected / 2
    EI, _, _          = stiffnesses(wing, beam)
    w_0, L, s         = 2.0e3, semi_span, nodes.y_local
    zeros             = np.zeros_like(nodes.Le)
    u                 = solve_beam(beam, nodal_force_vector(beam, nodes, zeros, zeros, w_0 + zeros, zeros))
    assert np.allclose(u[2::6], w_0 * s**2 * (6 * L**2 - 4 * L * s + s**2) / (24 * EI), rtol=1e-9, atol=1e-12)
    return


def check_rectangular_section():
    # a box of width w and height h with flat skins. Bending: skins of thickness t_s (skin plus smeared stringers)
    # at h/2 and webs of thickness t_w. Torsion: Bredt-Batho, J = 4 (w h)^2 / (sum of side length over wall
    # thickness), where the walls are the skins and the webs alone; the smeared stringers carry no shear flow
    wing      = RCAIDE.Library.Components.Wings.Main_Wing()
    structure = wing.structural
    assert structure.top_skin.stringer_smeared_thickness > 0
    t_s, t_w  = structure.top_skin.thickness + structure.top_skin.stringer_smeared_thickness, structure.front_spar.web_thickness
    w, h      = 1.0, 0.3
    section   = section_properties(wing, [0, w], [h / 2, h / 2], [-h / 2, -h / 2])
    assert np.isclose(section.A,   2 * w * t_s + 2 * h * t_w, rtol=1e-12)
    assert np.isclose(section.Ixx, 2 * (w * t_s**3 / 12 + w * t_s * (h / 2)**2) + 2 * t_w * h**3 / 12, rtol=1e-12)
    # chordwise: the skins about the middle of the box, and each web's own thickness plus its area at w/2
    assert np.isclose(section.Izz, 2 * t_s * w**3 / 12 + 2 * (h * t_w**3 / 12 + h * t_w * (w / 2)**2), rtol=1e-12)
    assert np.isclose(section.fiber_distance_chordwise, w / 2, rtol=1e-12)
    assert np.isclose(section.J,   4 * (w * h)**2 / (2 * w / structure.top_skin.thickness + 2 * h / t_w), rtol=1e-12)
    assert np.isclose(section.fiber_distance, h / 2, rtol=1e-12) and np.isclose(section.enclosed_area, w * h, rtol=1e-12)
    return


def check_unequal_webs():
    # a front web twice as thick as the rear one moves the centroid forward of the middle of the box. With web areas
    # A_f and A_r at x = 0 and x = w and skins of area A_s centred at w/2, the centroid is at
    # x_c = (A_r w + A_s w/2) / A, and the chordwise inertia about it follows from the parallel axis theorem
    wing                               = RCAIDE.Library.Components.Wings.Main_Wing()
    structure                          = wing.structural
    structure.front_spar.web_thickness = 2 * structure.rear_spar.web_thickness
    t_s, t_f, t_r = structure.top_skin.thickness + structure.top_skin.stringer_smeared_thickness, structure.front_spar.web_thickness, structure.rear_spar.web_thickness
    w, h      = 1.0, 0.3
    A_f, A_r, A_s = h * t_f, h * t_r, 2 * w * t_s
    x_c       = (A_r * w + A_s * w / 2) / (A_f + A_r + A_s)
    Izz       = h * t_f**3 / 12 + A_f * x_c**2 + h * t_r**3 / 12 + A_r * (w - x_c)**2 + 2 * t_s * w**3 / 12 + A_s * (w / 2 - x_c)**2
    section   = section_properties(wing, [0, w], [h / 2, h / 2], [-h / 2, -h / 2])
    assert x_c < w / 2
    assert np.isclose(section.Izz, Izz, rtol=1e-12)
    assert np.isclose(section.fiber_distance_chordwise, w - x_c, rtol=1e-12)
    return


def check_tapered_section():
    # a box that is h_1 deep at the front spar and h_2 at the rear, symmetric about the chord line. Each skin is a
    # straight strip of length L from height h_1/2 to h_2/2, whose second moment about the chord line is
    # t L (z_1^2 + z_1 z_2 + z_2^2) / 3, plus its thickness about its own midline
    wing      = RCAIDE.Library.Components.Wings.Main_Wing()
    structure = wing.structural
    t_s, t_w  = structure.top_skin.thickness + structure.top_skin.stringer_smeared_thickness, structure.front_spar.web_thickness
    w, h_1, h_2 = 1.0, 0.4, 0.2
    L         = np.hypot(w, (h_1 - h_2) / 2)
    I_skin    = t_s * L * ((h_1 / 2)**2 + (h_1 / 2) * (h_2 / 2) + (h_2 / 2)**2) / 3 + t_s**3 * w**2 / L / 12
    section   = section_properties(wing, [0, w], [h_1 / 2, h_2 / 2], [-h_1 / 2, -h_2 / 2])
    assert np.isclose(section.A,   2 * t_s * L + t_w * (h_1 + h_2), rtol=1e-12)
    assert np.isclose(section.Ixx, 2 * I_skin + t_w * h_1**3 / 12 + t_w * h_2**3 / 12, rtol=1e-12)
    assert np.isclose(section.J,   4 * (w * (h_1 + h_2) / 2)**2 / (2 * L / structure.top_skin.thickness + (h_1 + h_2) / t_w), rtol=1e-12)
    assert np.isclose(section.fiber_distance, h_1 / 2, rtol=1e-12)

    # moving the box off the chord line changes nothing: the inertia is taken about the centroid
    lifted    = section_properties(wing, [0, w], [h_1 / 2 + 0.1, h_2 / 2 + 0.1], [-h_1 / 2 + 0.1, -h_2 / 2 + 0.1])
    assert np.isclose(lifted.Ixx, section.Ixx, rtol=1e-12) and np.isclose(lifted.fiber_distance, section.fiber_distance, rtol=1e-12)
    return


def check_box_lies_inside_the_wing():
    # the wing has no airfoil attached, so its section is the NACA four-digit thickness distribution at 15%
    # (Abbott and von Doenhoff, Theory of Wing Sections, Eq. 6.2). The skins of the box must lie on it, the webs
    # must be as deep as the section at the spars, and nothing may reach beyond half the largest thickness
    wing, nodes, beam = build_beam()
    chord             = wing.chords.root
    x, z_upper, z_lower = wingbox_shape(wing, nodes.Y_elems, nodes.chord_elems, nodes.spar_f_elems, nodes.spar_r_elems, nodes.total_span)
    half_thickness    = naca_half_thickness(x / chord, 0.15) * chord
    assert np.allclose(z_upper,  half_thickness, atol=1e-4 * chord)
    assert np.allclose(z_lower, -half_thickness, atol=1e-4 * chord)
    assert np.all(beam.fiber_distance <= 0.15 * chord / 2 * (1 + 1e-3))
    assert np.all(beam.enclosed_area < beam.w_box * 0.15 * chord)
    return


def naca_half_thickness(x, thickness_to_chord):
    return 5 * thickness_to_chord * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1015 * x**4)


def check_rib_layout():
    # a rib closes the box at the root and at the tip, and the ribs between are equally spaced at no more than the
    # rib spacing: 10 m at 0.6 m needs 17 bays, so 18 ribs at 10/17 m
    wing, nodes, beam = build_beam()
    semi_span         = wing.spans.projected / 2
    layout            = compute_rib_layout(wing, nodes)
    assert layout.number_of_ribs == 18 and abs(layout.pitch - semi_span / 17) < 1e-12
    assert layout.positions[0] == 0.0 and abs(layout.positions[-1] - semi_span) < 1e-12
    assert np.allclose(np.diff(layout.positions), layout.pitch)

    # the beam carries the ribs smeared along it, so that no rib changes element as the span changes: with a spacing
    # of 1 m on 50 elements of 0.2 m, every element carries a fifth of a rib, and the first and the last carry half
    # of the rib that closes the box there as well
    wing.structural.rib.spacing   = 1.0
    plain                         = RCAIDE.Library.Components.Wings.Main_Wing().structural.rib.thickness
    wing.structural.rib.thickness = 0.0
    walls                         = self_weight_load(wing, nodes, beam, 1.0)
    wing.structural.rib.thickness = plain
    ribs                          = walls - self_weight_load(wing, nodes, beam, 1.0)
    assert np.allclose(ribs / ribs[1], np.where((np.arange(50) == 0) | (np.arange(50) == 49), 3.5, 1.0), atol=1e-9)
    wing.structural.rib.spacing = 0.6

    # the pitch grows with the spacing allowed until one rib fewer is enough: 10 m is exactly 10 bays of 1 m
    for spacing, bays in ((1.0, 10), (0.999, 11), (1.11, 10), (1.12, 9), (20.0, 1)):
        wing.structural.rib.spacing = spacing
        layout                      = compute_rib_layout(wing, nodes)
        assert layout.number_of_ribs == bays + 1 and layout.pitch <= spacing + 1e-12, (spacing, layout.number_of_ribs)
    return


def check_wing_without_a_beam_is_refused():
    # a wing whose segments have not been placed along the span (its geometry was not preprocessed) has no beam
    wing                 = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.spans.projected = 20.0
    wing.chords.root     = 2.0
    for tag, span_location in [('root', 0.0), ('tip', 1.0)]:
        segment                       = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag                   = tag
        segment.percent_span_location = span_location
        wing.append_segment(segment)
    try:
        discretize_wing(wing, 10)
    except ValueError:
        return
    raise AssertionError('a wing without placed segments was discretized')


def check_self_weight():
    # weight of the wingbox walls plus that of the ribs. The walls here are those of a rectangular section. A rib is
    # a plate over the wing's own section between the spars, found here from the NACA four-digit thickness
    # distribution, and the ribs are smeared along the beam at the rib spacing, with half a rib more at each end
    wing, nodes, beam = build_beam()
    semi_span, chord  = wing.spans.projected / 2, wing.chords.root
    structure         = wing.structural
    rho               = structure.material.density
    w, h              = 1.0, 0.2
    section           = section_properties(wing, np.array([0.0, w]), np.array([h / 2, h / 2]), np.array([-h / 2, -h / 2]))
    beam.A            = np.full_like(nodes.Le, float(section.A))
    walls             = rho * float(section.A)
    x                 = np.linspace(0.10, 0.60, 20001)
    half              = naca_half_thickness(x, 0.15) * chord
    enclosed          = 2 * np.sum(0.5 * (half[1:] + half[:-1]) * np.diff(x * chord))
    spacing           = structure.rib.spacing
    load              = self_weight_load(wing, nodes, beam, 9.81)

    # 50 elements of 0.2 m at a spacing of 0.6 m: a third of a rib in each element, and half a rib more in the first
    # and in the last
    rib               = -(load[1] / 9.81 + walls) * spacing
    # the box is a polygon of 21 points on each skin, inside the curved section, so it encloses 0.06% less
    assert abs(rib - rho * enclosed * structure.rib.thickness) < 1e-3 * rib
    ribs_in_element   = -(load / 9.81 + walls) * nodes.Le / rib
    assert np.allclose(ribs_in_element[[0, 1, 2, -1]], [0.2 / spacing + 0.5, 0.2 / spacing, 0.2 / spacing, 0.2 / spacing + 0.5], atol=1e-9)
    # semi_span / spacing ribs along the beam and the closing rib: the whole ribs of a beam that is a whole number
    # of spacings long
    assert abs(np.sum(load * nodes.Le) + (walls * semi_span + rib * (semi_span / spacing + 1)) * 9.81) < 1e-9 * abs(np.sum(load * nodes.Le))

    # the load follows the gravity it is given, which carries the load factor
    assert np.allclose(self_weight_load(wing, nodes, beam, 2.5 * 9.80665), load * 2.5 * 9.80665 / 9.81, rtol=1e-12)
    return


def check_wingbox_mass():
    # the wing box mass by part against the lengths of its walls, found here from the NACA four-digit thickness
    # distribution: each skin runs along the section between the spars, each web is as deep as the section at its
    # spar, and a rib fills the area between them. Both half wings are counted.
    wing, nodes, beam = build_beam()
    semi_span, chord  = wing.spans.projected / 2, wing.chords.root
    structure         = wing.structural
    rho               = structure.material.density
    x                 = np.linspace(0.10, 0.60, 20001)
    half              = naca_half_thickness(x, 0.15) * chord
    skin_length       = np.sum(np.sqrt(np.diff(x * chord)**2 + np.diff(half)**2))
    web_depth         = 2 * (half[0] + half[-1])
    enclosed          = 2 * np.sum(0.5 * (half[1:] + half[:-1]) * np.diff(x * chord))

    mass = compute_wingbox_mass(wing, nodes, beam)
    assert abs(mass.skins     - 2 * rho * semi_span * skin_length * (structure.top_skin.thickness + structure.bottom_skin.thickness)) < 2e-4 * mass.skins
    assert abs(mass.stringers - 2 * rho * semi_span * skin_length * (structure.top_skin.stringer_smeared_thickness + structure.bottom_skin.stringer_smeared_thickness)) < 2e-4 * mass.stringers
    assert abs(mass.spars     - 2 * rho * semi_span * web_depth * structure.front_spar.web_thickness) < 2e-4 * mass.spars
    # the box is a polygon of 21 points on each skin, inside the curved section, so it encloses 0.06% less
    assert abs(mass.ribs      - 2 * rho * enclosed * structure.rib.thickness * (semi_span / structure.rib.spacing + 1)) < 1e-3 * mass.ribs
    assert abs(mass.total - (mass.skins + mass.stringers + mass.spars + mass.ribs)) < 1e-12 * mass.total

    # the total is the mass the beam carries as its own weight
    carried = 2 * np.sum(-self_weight_load(wing, nodes, beam, 9.81) * nodes.Le) / 9.81
    assert abs(mass.total - carried) < 1e-12 * mass.total
    return


def check_tip_torque():
    # theta(s) = T s / (G J)
    wing, nodes, beam = build_beam()
    _, _, GJ          = stiffnesses(wing, beam)
    T, s              = 5.0e3, nodes.y_local
    u                 = solve_beam(beam, tip_load(beam, 4, T))
    assert np.allclose(u[4::6], T * s / GJ, rtol=1e-9, atol=1e-14)
    assert np.max(np.abs(u[2::6])) < 1e-12        # torsion does not bend an unswept beam
    return


def check_chordwise_tip_force():
    # the same cubic in the chordwise plane, on E I_zz
    wing, nodes, beam = build_beam()
    semi_span         = wing.spans.projected / 2
    _, EIz, _         = stiffnesses(wing, beam)
    P, L, s           = 1.0e4, semi_span, nodes.y_local
    u                 = solve_beam(beam, tip_load(beam, 0, P))
    assert np.allclose(u[0::6], P * s**2 * (3 * L - s) / (6 * EIz), rtol=1e-9, atol=1e-12)
    return


def check_root_bending_stress():
    # a tip force P gives a root moment P L and an outer-fibre stress P L c / I, with c half the largest thickness
    # of the section between the spars (at 30% of chord for the NACA four-digit thickness distribution)
    wing, nodes, beam = build_beam()
    semi_span, chord  = wing.spans.projected / 2, wing.chords.root
    P, L              = 1.0e4, semi_span
    zeros             = np.zeros_like(nodes.Le)
    u                 = solve_beam(beam, tip_load(beam, 2, P))
    stresses          = recover_stresses(wing, nodes, beam, u, zeros, zeros, zeros, zeros)
    c                 = naca_half_thickness(0.30, 0.15) * chord
    expected          = P * L * c / beam.Ixx[0]
    assert abs(stresses.normal_stress[0] - expected) < 5e-4 * expected, (stresses.normal_stress[0], expected)     # the section is read from 201 airfoil points
    assert np.all(np.diff(stresses.normal_stress) < 0)     # the moment falls linearly to the tip

    # margins at ultimate load: the tension skin against the ultimate tensile strength and against yield at limit load
    material          = wing.structural.material
    margins           = compute_margins_of_safety(wing, nodes, beam, stresses, factor_of_safety=1.5)
    expected_margin   = min(material.ultimate_tensile_strength / (1.5 * expected), material.yield_tensile_strength / expected) - 1
    assert abs(margins.tension_margin[0] - expected_margin) < 1e-3 * abs(expected_margin), (margins.tension_margin[0], expected_margin)
    assert np.all(margins.margin_of_safety <= margins.strength_margin) and np.all(margins.margin_of_safety <= margins.buckling.margin_of_safety)
    return


def check_stress_signs():
    # an upward tip force bends the wing up: the upper skin is in compression and the lower skin in tension, by the
    # same amount on this section, which is symmetric about its chord line. A downward force reverses them. A force
    # along the beam is a uniform tension N / A, and an aft tip force puts the front spar in tension.
    wing, nodes, beam = build_beam()
    semi_span         = wing.spans.projected / 2
    P, L              = 1.0e4, semi_span
    zeros             = np.zeros_like(nodes.Le)
    bending           = P * L * beam.section.upper_skin.distance[0] / beam.Ixx[0]

    up   = recover_stresses(wing, nodes, beam, solve_beam(beam, tip_load(beam, 2,  P)), zeros, zeros, zeros, zeros)
    down = recover_stresses(wing, nodes, beam, solve_beam(beam, tip_load(beam, 2, -P)), zeros, zeros, zeros, zeros)
    assert np.allclose(up.corner_stress[0],   [-bending, -bending,  bending,  bending], rtol=1e-9)
    assert np.allclose(down.corner_stress[0], [ bending,  bending, -bending, -bending], rtol=1e-9)
    assert abs(up.upper_skin_compression[0] - bending) < 1e-9 * bending and up.lower_skin_compression[0] == 0.0
    assert abs(down.lower_skin_compression[0] - bending) < 1e-9 * bending and down.upper_skin_compression[0] == 0.0
    assert abs(up.tension_stress[0] - bending) < 1e-9 * bending

    pull = recover_stresses(wing, nodes, beam, solve_beam(beam, tip_load(beam, 1, P)), zeros, zeros, zeros, zeros)
    assert np.allclose(pull.corner_stress, P / beam.A[0], rtol=1e-9)

    aft      = recover_stresses(wing, nodes, beam, solve_beam(beam, tip_load(beam, 0, P)), zeros, zeros, zeros, zeros)
    section  = beam.section
    chordwise = P * L / beam.Izz[0]
    assert np.allclose(aft.corner_stress[0], chordwise * np.array([section.front_spar.distance[0], -section.rear_spar.distance[0],
                                                                    section.front_spar.distance[0], -section.rear_spar.distance[0]]), rtol=1e-9)
    return


def check_web_shear():
    # a tip force V is a constant shear force along the beam, carried by the two webs: V / (h_f t_f + h_r t_r) in
    # each. Without torsion the skins carry none of it.
    wing, nodes, beam = build_beam()
    V                 = 1.0e4
    zeros             = np.zeros_like(nodes.Le)
    stresses          = recover_stresses(wing, nodes, beam, solve_beam(beam, tip_load(beam, 2, V)), zeros, zeros, zeros, zeros)
    section, gauges   = beam.section, beam.section.gauges
    expected          = V / (section.front_spar.web_height * gauges.front_web + section.rear_spar.web_height * gauges.rear_web)
    assert np.allclose(stresses.front_web_shear, expected, rtol=1e-9) and np.allclose(stresses.rear_web_shear, expected, rtol=1e-9)
    assert np.all(stresses.skin_shear < 1e-9 * expected)

    # a tip torque T is a shear flow T / (2 A_m) in every wall
    T        = 5.0e3
    stresses = recover_stresses(wing, nodes, beam, solve_beam(beam, tip_load(beam, 4, T)), zeros, zeros, zeros, zeros)
    flow     = T / (2 * beam.enclosed_area)
    assert np.allclose(stresses.front_web_shear, flow / gauges.front_web, rtol=1e-9)
    assert np.allclose(stresses.skin_shear, flow / np.minimum(gauges.top_skin, gauges.bottom_skin), rtol=1e-9)
    return


def check_skin_buckling():
    # stiffened skin panel between ribs (Torenbeek, TU Delft LR-693, Eq. 72): the design stress under a compressive
    # load per unit width P_w and a rib pitch L_r is F sqrt(P_w E / L_r). With F = 0.8 and E = 72 GPa the report
    # gives 0.22e6 sqrt(P_w / L_r) (its Eq. 75).
    wing, nodes, beam = build_beam()
    semi_span         = wing.spans.projected / 2
    structure         = wing.structural
    material          = structure.material
    E, L_r, F         = material.youngs_modulus, structure.rib.spacing, 0.8
    t                 = structure.top_skin.thickness + structure.top_skin.stringer_smeared_thickness
    zeros             = np.zeros_like(nodes.Le)
    assert abs(0.8 * np.sqrt(72e9) / 0.22e6 - 1) < 0.03

    # a small upward tip force, for which buckling and not yield limits the upper skin
    P                 = 1.0e3
    stresses          = recover_stresses(wing, nodes, beam, solve_beam(beam, tip_load(beam, 2, P)), zeros, zeros, zeros, zeros)
    buckling          = compute_buckling_margins(wing, nodes, beam, stresses, factor_of_safety=1.5, panel_efficiency=F)
    sigma_cr          = buckling.upper_skin_buckling_stress[0]
    assert abs(sigma_cr - F**2 * E * t / L_r) < 1e-12 * sigma_cr
    # at that stress the panel carries P_w = sigma_cr t, and Torenbeek's design stress for that load is the same stress
    assert abs(F * np.sqrt(sigma_cr * t * E / L_r) - sigma_cr) < 1e-12 * sigma_cr

    # margin of the upper skin at ultimate load, by hand; the lower skin is in tension and does not buckle
    compression       = P * semi_span * beam.section.upper_skin.distance[0] / beam.Ixx[0]
    allowable         = min(sigma_cr, material.yield_compressive_strength)
    assert abs(buckling.upper_skin_margin[0] - (allowable / (1.5 * compression) - 1)) < 1e-9 * abs(buckling.upper_skin_margin[0])
    assert np.all(buckling.lower_skin_margin > 1e6)

    # the compressive yield takes over where the panel is thick enough: sigma_cr = F_cy at t = F_cy L_r / (F^2 E)
    t_cross                      = material.yield_compressive_strength * L_r / (F**2 * E)
    structure.top_skin.thickness = 1.01 * t_cross - structure.top_skin.stringer_smeared_thickness
    thick                        = assemble_beam(wing, nodes, Data(spar_cutouts=False))
    stresses                     = recover_stresses(wing, nodes, thick, solve_beam(thick, tip_load(thick, 2, P)), zeros, zeros, zeros, zeros)
    buckling                     = compute_buckling_margins(wing, nodes, thick, stresses, factor_of_safety=1.5, panel_efficiency=F)
    assert buckling.upper_skin_buckling_stress[0] > material.yield_compressive_strength
    assert abs(buckling.upper_skin_margin[0] - (material.yield_compressive_strength / (1.5 * stresses.upper_skin_compression[0]) - 1)) < 1e-9 * abs(buckling.upper_skin_margin[0])
    return


def check_web_buckling():
    # a web between two ribs is a plate that buckles in shear at k_s pi^2 E / (12 (1 - nu^2)) (t / b)^2, with b its
    # shorter side and k_s = 5.35 for a long simply supported plate (NACA TN 3781, Table 7)
    wing, nodes, beam = build_beam()
    structure         = wing.structural
    material          = structure.material
    E, nu             = material.youngs_modulus, material.poissons_ratio
    zeros             = np.zeros_like(nodes.Le)
    V                 = 1.0e4
    stresses          = recover_stresses(wing, nodes, beam, solve_beam(beam, tip_load(beam, 2, V)), zeros, zeros, zeros, zeros)
    buckling          = compute_buckling_margins(wing, nodes, beam, stresses, factor_of_safety=1.5)
    h                 = beam.section.front_spar.web_height[0]
    b                 = min(h, structure.rib.spacing)
    expected          = 5.35 * np.pi**2 * E / (12 * (1 - nu**2)) * (structure.front_spar.web_thickness / b)**2
    assert abs(buckling.front_web_buckling_stress[0] - expected) < 1e-12 * expected
    assert abs(buckling.front_web_margin[0] - (expected / (1.5 * stresses.front_web_shear[0]) - 1)) < 1e-9 * abs(buckling.front_web_margin[0])

    # clamped edges raise the coefficient to 8.98 (NACA TN 3781, Table 7), and the margins of safety follow it
    clamped           = compute_margins_of_safety(wing, nodes, beam, stresses, factor_of_safety=1.5, shear_buckling_coefficient=8.98)
    assert abs(clamped.buckling.front_web_buckling_stress[0] / expected - 8.98 / 5.35) < 1e-12

    # ribs closer together than the web is deep make the rib spacing the shorter side
    structure.rib.spacing = 0.5 * h
    close                 = compute_buckling_margins(wing, nodes, beam, stresses, factor_of_safety=1.5)
    assert abs(close.front_web_buckling_stress[0] / expected - 4.0) < 1e-9
    return


def check_swept_beam():
    # a beam swept by Lambda is a cantilever of length L / cos(Lambda): a tip force P bends it by
    # P L_b^3 / (3 E I), and its tip slope P L_b^2 / (2 E I) is a rotation about the in-plane normal to the beam,
    # with components cos(Lambda) about x and sin(Lambda) about y. The y component is the nose-down wash-out.
    sweep             = 30.0 * Units.degrees
    wing, nodes, beam = build_beam(sweep=sweep)
    semi_span         = wing.spans.projected / 2
    EI, _, _          = stiffnesses(wing, beam)
    P                 = 1.0e4
    L_b               = semi_span / np.cos(sweep)
    assert abs(nodes.y_local[-1] - L_b) < 1e-9 * L_b
    u                 = solve_beam(beam, tip_load(beam, 2, P))
    slope             = P * L_b**2 / (2 * EI)
    assert abs(u[-4] - P * L_b**3 / (3 * EI)) < 1e-9 * P * L_b**3 / (3 * EI)
    assert abs(abs(u[-3]) - slope * np.cos(sweep)) < 1e-9 * slope
    assert abs(abs(u[-2]) - slope * np.sin(sweep)) < 1e-9 * slope
    assert u[-2] < 0.0                            # an upward load twists a swept-back wing nose down
    return


def check_swept_section():
    # the section of a swept beam is the one normal to its axis: as deep as the streamwise section and narrower by
    # cos(Lambda). The skins then weigh what their surface does, which for the same planform is the weight of the
    # unswept skins (to second order in their slope), and the spars are longer by 1 / cos(Lambda).
    sweep                   = 30.0 * Units.degrees
    wing, nodes, beam       = build_beam()
    swept, s_nodes, s_beam  = build_beam(sweep=sweep)
    assert np.allclose(s_beam.w_box, beam.w_box * np.cos(sweep), rtol=1e-12)
    assert np.allclose(s_beam.section.front_spar.web_height, beam.section.front_spar.web_height, rtol=1e-12)
    assert np.allclose(s_beam.section.rear_spar.web_height,  beam.section.rear_spar.web_height,  rtol=1e-12)
    assert np.allclose(s_beam.enclosed_area, beam.enclosed_area * np.cos(sweep), rtol=1e-12)

    mass, s_mass = compute_wingbox_mass(wing, nodes, beam), compute_wingbox_mass(swept, s_nodes, s_beam)
    assert abs(s_mass.skins / mass.skins - 1) < 5e-3 and abs(s_mass.stringers / mass.stringers - 1) < 5e-3
    assert abs(s_mass.spars * np.cos(sweep) / mass.spars - 1) < 1e-9

    # the bending inertia loses what its skins lose in width: with flat skins a distance z from the centroid, that
    # is (1 - cos) of 2 w t z^2, and the curved skins of the section are within a few percent of it
    structure = wing.structural
    t         = structure.top_skin.thickness + structure.top_skin.stringer_smeared_thickness
    z         = beam.section.upper_skin.distance[0]
    lost      = (1 - np.cos(sweep)) * 2 * beam.w_box[0] * t * z**2
    assert 0.85 * lost < beam.Ixx[0] - s_beam.Ixx[0] < 1.0 * lost, (beam.Ixx[0] - s_beam.Ixx[0], lost)
    return


def check_swept_beam_with_dihedral():
    # the beam axis follows the wing, which rises by tan(dihedral) per unit span whatever its sweep (the vortex
    # lattice lays the wing out the same way), and its length is that of the straight line to the tip
    sweep, dihedral   = 30.0 * Units.degrees, 5.0 * Units.degrees
    wing, nodes, beam = build_beam(sweep=sweep, dihedral=dihedral)
    semi_span         = wing.spans.projected / 2
    span              = nodes.Y_nodes - nodes.Y_nodes[0]
    assert abs(span[-1] - semi_span) < 1e-9 * semi_span
    assert np.allclose(nodes.Z_nodes - nodes.Z_nodes[0], span * np.tan(dihedral), rtol=1e-12, atol=1e-12)
    assert np.allclose(nodes.X_nodes - nodes.X_nodes[0], span * np.tan(sweep),    rtol=1e-12, atol=1e-12)
    length            = semi_span * np.sqrt(1 + np.tan(sweep)**2 + np.tan(dihedral)**2)
    assert abs(nodes.y_local[-1] - length) < 1e-9 * length

    # the element axis of the transformation points along the beam
    axis              = beam.T[0, 0:3, 1]
    direction         = np.array([np.tan(sweep), 1.0, np.tan(dihedral)]) / np.sqrt(1 + np.tan(sweep)**2 + np.tan(dihedral)**2)
    assert np.allclose(axis, direction, rtol=1e-12, atol=1e-12)
    return


def check_gauges_along_the_span():
    # a thickness set on a segment holds at its station and varies linearly to the next station, so it is continuous
    # across a segment; a thickness a segment leaves unset is the wing's
    wing, nodes, beam = build_beam()
    semi_span         = wing.spans.projected / 2
    middle                       = RCAIDE.Library.Components.Wings.Segments.Segment()
    middle.tag                   = 'middle'
    middle.percent_span_location = 0.4
    middle.root_chord_percent    = 1.0
    middle.thickness_to_chord    = 0.15
    wing.segments.clear()
    root, tip = RCAIDE.Library.Components.Wings.Segments.Segment(), RCAIDE.Library.Components.Wings.Segments.Segment()
    root.tag, tip.tag = 'root', 'tip'
    root.percent_span_location, tip.percent_span_location = 0.0, 1.0
    for segment in (root, middle, tip):
        wing.append_segment(segment)
    root.structural.top_skin.thickness, middle.structural.top_skin.thickness, tip.structural.top_skin.thickness = 0.008, 0.005, 0.002

    y      = np.array([0.0, 2.0, 4.0 - 1e-9, 4.0, 4.0 + 1e-9, 7.0, 10.0])
    gauges = wingbox_gauges(wing, y, semi_span)
    assert np.allclose(gauges.top_skin, [0.008, 0.0065, 0.005, 0.005, 0.005, 0.0035, 0.002], rtol=0, atol=1e-11)
    assert np.allclose(gauges.bottom_skin, wing.structural.bottom_skin.thickness)       # unset on the segments
    assert np.allclose(gauges.front_web,   wing.structural.front_spar.web_thickness)
    assert np.allclose(wingbox_gauges(wing, -y, semi_span).top_skin, gauges.top_skin)   # the other half wing
    return


def check_upper_and_lower_covers():
    # the upper and the lower cover each have their own skin and smeared stringer thickness. On a rectangular
    # section with a thicker upper cover the centroid moves up by the first moment of the two covers over the area,
    # and the buckling stress of each skin follows its own cover thickness
    wing, nodes, beam = build_beam()
    semi_span         = wing.spans.projected / 2
    structure         = wing.structural
    for segment in wing.segments:
        segment.structural.top_skin.thickness                     = 0.006
        segment.structural.top_skin.stringer_smeared_thickness    = 0.003
        segment.structural.bottom_skin.thickness                  = 0.004
        segment.structural.bottom_skin.stringer_smeared_thickness = 0.001
    gauges = wingbox_gauges(wing, np.array([0.0, 5.0, 10.0]), semi_span)
    assert np.allclose(gauges.top_stringer, 0.003) and np.allclose(gauges.bottom_stringer, 0.001)
    assert np.allclose(gauges.top_skin, 0.006) and np.allclose(gauges.bottom_skin, 0.004)

    w, h    = 1.0, 0.2
    one     = Data(top_skin=0.006, bottom_skin=0.004, top_stringer=0.003, bottom_stringer=0.001, front_web=structure.front_spar.web_thickness, rear_web=structure.rear_spar.web_thickness)
    section = section_properties(wing, np.array([0.0, w]), np.array([h / 2, h / 2]), np.array([-h / 2, -h / 2]), gauges=one)
    t_u, t_l, t_w = 0.009, 0.005, structure.front_spar.web_thickness
    area    = w * (t_u + t_l) + 2 * h * t_w
    z_c     = (w * t_u - w * t_l) * (h / 2) / area
    assert np.isclose(section.A, area, rtol=1e-12)
    assert np.isclose(section.upper_skin.distance, h / 2 - z_c, rtol=1e-12) and np.isclose(section.lower_skin.distance, h / 2 + z_c, rtol=1e-12)
    Ixx     = w * t_u**3 / 12 + w * t_u * (h / 2 - z_c)**2 + w * t_l**3 / 12 + w * t_l * (h / 2 + z_c)**2 + 2 * (t_w * h**3 / 12 + h * t_w * z_c**2)
    assert np.isclose(section.Ixx, Ixx, rtol=1e-12)
    # the torsion constant takes the skins alone: 4 (w h)^2 over w / 0.006 + w / 0.004 + 2 h / t_w
    assert np.isclose(section.J, 4 * (w * h)**2 / (w / 0.006 + w / 0.004 + 2 * h / t_w), rtol=1e-12)

    beam     = assemble_beam(wing, nodes, Data(spar_cutouts=False))
    zeros    = np.zeros_like(nodes.Le)
    stresses = recover_stresses(wing, nodes, beam, solve_beam(beam, tip_load(beam, 2, 1.0e3)), zeros, zeros, zeros, zeros)
    buckling = compute_buckling_margins(wing, nodes, beam, stresses)
    assert np.allclose(buckling.upper_skin_buckling_stress / buckling.lower_skin_buckling_stress, 0.009 / 0.005, rtol=1e-12)
    # the thinner lower cover is farther from the centroid and carries the larger stress
    assert stresses.lower_skin_tension[0] > stresses.upper_skin_compression[0]
    mass     = compute_wingbox_mass(wing, nodes, beam)
    assert np.isclose(mass.stringers / mass.skins, (0.003 + 0.001) / (0.006 + 0.004), rtol=1e-3)
    return


def check_tapered_gauge_beam():
    # every thickness falls linearly from the root to a third of it at the tip. Each element then has the section
    # of a wing with the thicknesses at its middle, and under a tip force P the tip deflects by the sum over the
    # elements of P / (E I) times the integral of (L - s)^2 over the element (unit load method)
    wing, nodes, beam = build_beam()
    semi_span         = wing.spans.projected / 2
    structure         = wing.structural
    parts             = [('top_skin', 'thickness'), ('bottom_skin', 'thickness'), ('top_skin', 'stringer_smeared_thickness'),
                         ('bottom_skin', 'stringer_smeared_thickness'), ('front_spar', 'web_thickness'), ('rear_spar', 'web_thickness')]
    root_values       = {(part, field): structure[part][field] for part, field in parts}
    for segment, factor in zip(wing.segments, (1.0, 1.0 / 3.0)):
        for (part, field), value in root_values.items():
            segment.structural[part][field] = factor * value
    nodes = discretize_wing(wing, 50)
    beam  = assemble_beam(wing, nodes, Data(spar_cutouts=False))

    # one element against a wing of uniform thickness equal to that at the element's middle
    e                 = 20
    factor            = 1.0 - (2.0 / 3.0) * nodes.Y_elems[e] / semi_span
    uniform, _, _     = build_beam()
    for (part, field), value in root_values.items():
        uniform.structural[part][field] = factor * value
    reference         = assemble_beam(uniform, discretize_wing(uniform, 50), Data(spar_cutouts=False))
    for key in ('A', 'Ixx', 'Izz', 'J', 'thinnest_wall'):
        assert np.isclose(beam[key][e], reference[key][e], rtol=1e-12), key
    assert beam.Ixx[0] > beam.Ixx[-1] and beam.thinnest_wall[0] > beam.thinnest_wall[-1]

    P, L, s  = 1.0e4, semi_span, nodes.y_local
    E        = structure.material.youngs_modulus
    expected = np.sum(P / (E * beam.Ixx) * ((L - s[:-1])**3 - (L - s[1:])**3) / 3)
    u        = solve_beam(beam, tip_load(beam, 2, P))
    assert abs(u[-4] - expected) < 1e-9 * expected, (u[-4], expected)
    return


def check_mesh_independence():
    # cubic elements carry these loads exactly, so the tip deflection does not depend on the mesh. Round-off grows
    # with the number of elements through the conditioning of the stiffness matrix (2e-6 at 400 elements).
    tips = []
    for elements in (5, 50, 400):
        wing, nodes, beam = build_beam(elements=elements)
        tips.append(solve_beam(beam, tip_load(beam, 2, 1.0e4))[-4])
    assert abs(tips[0] - tips[1]) < 1e-8 * abs(tips[1]), tips
    assert abs(tips[2] - tips[1]) < 5e-6 * abs(tips[1]), tips
    return


if __name__ == '__main__':
    main()
    print('test_beam_closed_form passed')
