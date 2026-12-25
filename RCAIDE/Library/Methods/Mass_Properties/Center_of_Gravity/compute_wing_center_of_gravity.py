# RCAIDE/Library/Methods/Mass_Properties/Center_of_Gravity/compute_wing_center_of_gravity.py 
# 
# Created:  Dec 2025, M. Clarke 
# Modified: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 
from RCAIDE.Framework.Core import array_namespace
from RCAIDE.Library.Methods.Geometry.Airfoil import compute_naca_4series
from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import airfoil_geometry

# Python Imports 
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Compute Wing Center of Gravity
# ---------------------------------------------------------------------------------------------------------------------- 
def compute_wing_center_of_gravity(wing,vehicle):
    """
    Computes the center of gravity of a wing from its wing box and its skin, and its volume and moments of inertia
    as those of a solid of constant density.

    Parameters
    ----------
    wing : RCAIDE.Library.Components.Wings.Wing
        Wing with segments; each segment's airfoil gives its section, a NACA 0012 where a segment has none. Its
        structural data give the spars and the thicknesses of the wing box at each segment.
    vehicle : RCAIDE.Vehicle
        Not used.

    Returns
    -------
    center_of_gravity : list
        [[x, 0, z]] from the wing's origin [m]. Also written to the wing with volume_properties.gross_volume [m^3]
        and mass_properties.moments_of_inertia.tensor about the center of the solid [kg-m^2].

    Notes
    -----
    Between two segments the section is the straight line between matching points of the two sections, and the
    thicknesses of the wing box vary linearly, as in the beam model of the wing (compute_wingbox_properties).

    Center of gravity: the wing box carries 1 / 1.7372 of the mass of a wing [1] and lies at the center of its
    material: the upper and lower skins with their smeared stringers, between the spars, and the two spar webs. The
    rest of the mass (leading and trailing edges, control surfaces, high-lift devices) lies at the center of the
    lofted surface of the wing, weighted by its area, without end caps. Each strip of a surface between two
    neighboring points is integrated along the span with five Gauss-Legendre points.

    Volume and moments of inertia: the area of a section is a quadratic in the spanwise position and its first and
    second moments are of degree three and four. Each is integrated along the span with three Gauss-Legendre points,
    which is exact to degree five. The area and moments of a section are those of its polygon.

    A wing with xz_plane_symmetric is both halves. The spanwise coordinate of a horizontal wing is -y and that of a
    vertical wing is z.

    **Major Assumptions**
        * The mass outside the wing box lies in the skin of the wing, of constant thickness
        * The ribs are not counted in the center of the wing box
        * Constant density [2] for the moments of inertia. The center of a solid wing is not its center of gravity:
          it weights the thick inboard sections with the square of their chord (24% of the mean aerodynamic chord
          on the Embraer 190)
        * Twist is not applied to the sections

    References
    ----------
    [1] Ardema, M. D., et al., "Analytical Fuselage and Wing Weight Estimation of Transport Aircraft," NASA
        TM-110392, 1996: ratio of wing weight to wing box weight, 1.7372.
    [2] Moulton, B. C., and Hunsaker, D. F., "Simplified Mass and Inertial Estimates for Aircraft with Components
        of Constant Density," AIAA SCITECH 2023 Forum, AIAA-2023-2432, 2023.
    """
    # imported here: the aerostructures methods import the mission pre-process, which imports this package
    from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_properties import segment_surfaces, get_spar_properties

    segments  = list(wing.segments.values())
    structure = wing.structural
    symmetric = wing.xz_plane_symmetric
    semispan  = wing.spans.projected / (1 + symmetric)
    xp        = array_namespace(wing.spans.projected, wing.chords.root, *[segment.root_chord_percent for segment in segments])

    # at each segment [m]: the outline of the section, from the lower to the upper trailing edge, closed across the
    # thickness of the trailing edge; the upper and lower skin
    # of the wing box from the front to the rear spar; and the thicknesses of the wing box, those of the wing where
    # the segment gives none
    outlines, upper_skins, lower_skins, gauges = [], [], [], []
    for segment in segments:
        geometry  = airfoil_geometry(segment.airfoil) if segment.airfoil is not None else compute_naca_4series('0012')
        chord     = wing.chords.root * segment.root_chord_percent
        offset    = segment.origin[0][1] if wing.vertical else segment.origin[0][2]
        outlines.append((xp.asarray(geometry.x_coordinates) * chord + segment.origin[0][0],
                         xp.asarray(geometry.y_coordinates) * chord + offset))

        front, rear  = segment.structural.front_spar.percent_chord_location, segment.structural.rear_spar.percent_chord_location
        fraction     = front + np.linspace(0.0, 1.0, 21) * (rear - front)
        upper, lower = segment_surfaces(wing, segment, fraction)
        upper_skins.append((fraction * chord + segment.origin[0][0], upper * chord + offset))
        lower_skins.append((fraction * chord + segment.origin[0][0], lower * chord + offset))

        gauge = {}
        for name, part, field in (('upper skin', 'top_skin', 'thickness'), ('upper stringer', 'top_skin', 'stringer_smeared_thickness'),
                                  ('lower skin', 'bottom_skin', 'thickness'), ('lower stringer', 'bottom_skin', 'stringer_smeared_thickness'),
                                  ('front web', 'front_spar', 'web_thickness'), ('rear web', 'rear_spar', 'web_thickness')):
            value       = segment.structural[part][field]
            gauge[name] = structure[part][field] if value is None else value
        gauges.append(gauge)

    # volume, first moments and second moments about the wing's origin, of one half
    points, weights = np.polynomial.legendre.leggauss(3)
    points, weights = (points + 1) / 2, weights / 2
    volume = 0.
    first  = [0., 0., 0.]              # chordwise, thickness, spanwise
    second = [0., 0., 0., 0., 0., 0.]  # chordwise^2, thickness^2, spanwise^2, chordwise thickness, chordwise spanwise, thickness spanwise
    for k in range(len(segments) - 1):
        start  = segments[k].percent_span_location * semispan
        length = (segments[k + 1].percent_span_location - segments[k].percent_span_location) * semispan
        for point, weight in zip(points, weights):
            chordwise = (1 - point) * outlines[k][0] + point * outlines[k + 1][0]
            thickness = (1 - point) * outlines[k][1] + point * outlines[k + 1][1]
            spanwise  = start + point * length
            area, moments = polygon_moments(xp, chordwise, thickness)
            slab      = weight * length
            volume    = volume + slab * area
            first[0]  = first[0]  + slab * moments[0]
            first[1]  = first[1]  + slab * moments[1]
            first[2]  = first[2]  + slab * spanwise * area
            second[0] = second[0] + slab * moments[2]
            second[1] = second[1] + slab * moments[3]
            second[2] = second[2] + slab * spanwise**2 * area
            second[3] = second[3] + slab * moments[4]
            second[4] = second[4] + slab * spanwise * moments[0]
            second[5] = second[5] + slab * spanwise * moments[1]

    # material and its moments (chordwise, thickness, spanwise) of the skin of the wing and of the wing box
    skin = [0., 0., 0., 0.]
    box  = [0., 0., 0., 0.]
    for k in range(len(segments) - 1):
        start  = segments[k].percent_span_location * semispan
        length = (segments[k + 1].percent_span_location - segments[k].percent_span_location) * semispan
        inner, outer = gauges[k], gauges[k + 1]

        # the skin of the wing, of unit thickness, around the closed outline
        skin = add_lofted_surface(xp, skin, outlines[k], outlines[k + 1], 1., 1., start, length, True)

        # the skins of the wing box with their smeared stringers
        box  = add_lofted_surface(xp, box, upper_skins[k], upper_skins[k + 1], inner['upper skin'] + inner['upper stringer'],
                                  outer['upper skin'] + outer['upper stringer'], start, length, False)
        box  = add_lofted_surface(xp, box, lower_skins[k], lower_skins[k + 1], inner['lower skin'] + inner['lower stringer'],
                                  outer['lower skin'] + outer['lower stringer'], start, length, False)

        # the spar webs: the front spar joins the first points of the two skins and the rear spar their last points
        for spar, index, name in ((structure.front_spar, 0, 'front web'), (structure.rear_spar, -1, 'rear web')):
            middles = []
            heights = []
            for station in (k, k + 1):
                middles.append(((upper_skins[station][0][index] + lower_skins[station][0][index]) / 2,
                                (upper_skins[station][1][index] + lower_skins[station][1][index]) / 2))
                heights.append(upper_skins[station][1][index] - lower_skins[station][1][index])
            # length of the spar between the two segments
            run = xp.sqrt(length**2 + (middles[1][0] - middles[0][0])**2 + (middles[1][1] - middles[0][1])**2)
            for point, weight in zip(*gauss_points(5)):
                height   = (1 - point) * heights[0] + point * heights[1]
                web      = (1 - point) * inner[name] + point * outer[name]
                material = get_spar_properties(spar.type, height, web, spar.cap_width, spar.cap_thickness)[0] * run * weight
                box      = [box[0] + material,
                            box[1] + material * ((1 - point) * middles[0][0] + point * middles[1][0]),
                            box[2] + material * ((1 - point) * middles[0][1] + point * middles[1][1]),
                            box[3] + material * (start + point * length)]

    # in the axes of the wing: x chordwise; a horizontal wing has its span along -y and its thickness along z, a
    # vertical wing its thickness along y and its span along z
    if wing.vertical:
        moment_x, moment_y, moment_z = first[0], first[1], first[2]
        xx, yy, zz, xy, xz, yz       = second[0], second[1], second[2], second[3], second[4], second[5]
    else:
        moment_x, moment_y, moment_z = first[0], -first[2], first[1]
        xx, yy, zz, xy, xz, yz       = second[0], second[2], second[1], -second[4], second[3], -second[5]
    if symmetric:
        volume, moment_x, moment_y, moment_z = 2 * volume, 2 * moment_x, 0. * moment_y, 2 * moment_z
        xx, yy, zz, xy, xz, yz               = 2 * xx, 2 * yy, 2 * zz, 0. * xy, 2 * xz, 0. * yz

    # center of the solid, and the moments of inertia about it
    x, y, z = moment_x / volume, moment_y / volume, moment_z / volume
    inertia = xp.stack([xp.stack([yy + zz - volume * (y**2 + z**2), -(xy - volume * x * y),        -(xz - volume * x * z)]),
                        xp.stack([-(xy - volume * x * y),        xx + zz - volume * (x**2 + z**2), -(yz - volume * y * z)]),
                        xp.stack([-(xz - volume * x * z),        -(yz - volume * y * z),        xx + yy - volume * (x**2 + y**2)])])

    # center of gravity: the wing box and, for the mass outside it, the skin of the wing
    box_fraction = 1 / 1.7372
    vertical     = 3 if wing.vertical else 2
    center_x     = box_fraction * box[1] / box[0]        + (1 - box_fraction) * skin[1] / skin[0]
    center_z     = box_fraction * box[vertical] / box[0] + (1 - box_fraction) * skin[vertical] / skin[0]

    wing.volume_properties.gross_volume             = volume
    wing.mass_properties.moments_of_inertia.tensor  = inertia * wing.mass_properties.mass / volume
    wing.mass_properties.center_of_gravity          = [[center_x, 0, center_z]]
    return wing.mass_properties.center_of_gravity


def gauss_points(number):
    """Gauss-Legendre points and weights on the interval from 0 to 1."""
    points, weights = np.polynomial.legendre.leggauss(number)
    return (points + 1) / 2, weights / 2


def add_lofted_surface(xp, total, inner, outer, inner_thickness, outer_thickness, start, length, closed):
    """
    Adds the material of a surface lofted between two lines, and its moments, to total.

    total is [material, chordwise moment, thickness moment, spanwise moment]. inner and outer are the lines at the
    two ends, each (chordwise, thickness) with matching points, a span of length apart from start. The thickness of
    the surface varies linearly from inner_thickness to outer_thickness. closed joins the last point of a line to
    its first.
    """
    # the middle of each strip between two neighboring points moves by this from one end to the other
    chordwise_rate = strip_middle(xp, outer[0], closed) - strip_middle(xp, inner[0], closed)
    thickness_rate = strip_middle(xp, outer[1], closed) - strip_middle(xp, inner[1], closed)
    material, chordwise_moment, thickness_moment, spanwise_moment = total
    for point, weight in zip(*gauss_points(5)):
        chordwise = (1 - point) * inner[0] + point * outer[0]
        thickness = (1 - point) * inner[1] + point * outer[1]
        edge_x    = strip_edge(xp, chordwise, closed)
        edge_t    = strip_edge(xp, thickness, closed)
        # area of a strip per unit of the spanwise fraction: its edge crossed with the rate of its middle. An airfoil
        # with a sharp trailing edge closes with a strip of no width, where the derivative of a square root of
        # exactly zero is not a number; the 1e-300 keeps it zero and changes no area
        strip     = xp.sqrt((edge_t * length)**2 + (edge_x * length)**2 + (edge_x * thickness_rate - edge_t * chordwise_rate)**2 + 1e-300)
        strip     = strip * weight * ((1 - point) * inner_thickness + point * outer_thickness)
        material         = material         + xp.sum(strip)
        chordwise_moment = chordwise_moment + xp.sum(strip * strip_middle(xp, chordwise, closed))
        thickness_moment = thickness_moment + xp.sum(strip * strip_middle(xp, thickness, closed))
        spanwise_moment  = spanwise_moment  + xp.sum(strip) * (start + point * length)
    return [material, chordwise_moment, thickness_moment, spanwise_moment]


def strip_edge(xp, values, closed):
    """The change of a coordinate of a line from each point to the next; closed adds the step from the last to the first."""
    following = xp.concatenate([values[1:], values[:1]]) if closed else values[1:]
    return following - (values if closed else values[:-1])


def strip_middle(xp, values, closed):
    """A coordinate of a line halfway between each point and the next; closed adds the step from the last to the first."""
    following = xp.concatenate([values[1:], values[:1]]) if closed else values[1:]
    return (following + (values if closed else values[:-1])) / 2


def polygon_moments(xp, x, y):
    """The area of a closed polygon and its moments about the origin: integrals of x, y, x^2, y^2 and x y over it.
    The outline may run either way around."""
    x_next = xp.concatenate([x[1:], x[:1]])
    y_next = xp.concatenate([y[1:], y[:1]])
    cross  = x * y_next - x_next * y
    area   = xp.sum(cross) / 2
    sign   = xp.sign(area)
    moments = (xp.sum((x + x_next) * cross) / 6,
               xp.sum((y + y_next) * cross) / 6,
               xp.sum((x**2 + x * x_next + x_next**2) * cross) / 12,
               xp.sum((y**2 + y * y_next + y_next**2) * cross) / 12,
               xp.sum((x * y_next + 2 * x * y + 2 * x_next * y_next + x_next * y) * cross) / 24)
    return sign * area, [sign * moment for moment in moments]
