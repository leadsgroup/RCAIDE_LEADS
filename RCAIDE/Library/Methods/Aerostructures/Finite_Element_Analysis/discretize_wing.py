# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/discretize_wing.py
# 
# Created: Mar 2026, M. Clarke, S. Sharma  

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import numpy as np
from RCAIDE.Framework.Core import Data, array_namespace, add_at, set_at
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.postprocess_vortex_distribution import compute_panel_area, compute_unit_normal
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.assign_component_masses import carried_components_of_wing

def discretize_wing(wing, num_elements, layout=None, elements_by_segment=None):
    """Nodes and elements of the beam along one semispan of a wing, distributed over its segments.

    The elements are shared among the segments in proportion to their span, and the nodes follow the wing's
    sweep, dihedral and twist from the exposed root to the tip, so a cranked wing is followed segment by segment.

    Assumptions:
    The beam lies midway between the front and rear spars of each segment

    Source:
    None

    Inputs:
    wing               wing with segments                                       [-]
    num_elements       number of elements along the semispan                    [-]
    layout             structure layout of the wing (wing_structure_layout); found from the wing if not given   [-]
    elements_by_segment  number of elements of each wing segment, by wing tag (wing_beam_layout), or None    [-]

    Outputs:
    geom           Data with, at the nodes, X_nodes, Y_nodes, Z_nodes, chord_nodes, spar_f_nodes, spar_r_nodes,
                   sweep_nodes, twist_nodes and t_c_nodes, and at the elements, Le, X_elems, Y_elems, Z_elems,
                   chord_elems, spar_f_elems, spar_r_elems, t_c_elems, t_elems, sweep_mid_elems, dihedral_elems
                   and twist_elems, with y_local along the beam and total_span the semispan [m, rad]
    """
    segments  = list(wing.segments.values())
    xp        = array_namespace(wing.spans.projected, wing.chords.root, wing.percent_span_unexposed, wing.thickness_to_chord,
                                *[value for segment in segments for value in
                                  (segment.percent_span_location, segment.root_chord_percent, segment.twist, segment.thickness_to_chord,
                                   segment.dihedral_outboard, segment.origin[0][0], segment.origin[0][1],
                                   segment.structural.front_spar.percent_chord_location, segment.structural.rear_spar.percent_chord_location)])

    # the number of elements of each segment fixes the structure of the beam
    if layout is None:
        segment_elements = wing_beam_layout(wing, num_elements, elements_by_segment)
    else:
        segment_elements = layout.segment_elements

    symmetric = wing.xz_plane_symmetric
    semi_span = wing.spans.projected / (1 + symmetric)
    wing_t_c  = wing.thickness_to_chord

    # the beam starts at the exposed root, on the line between the mid-spar points of the first two segments
    x_in, y_in   = mid_spar_point(wing, segments[0])
    x_out, y_out = mid_spar_point(wing, segments[1])
    spar_sweep_0 = xp.arctan((x_out - x_in) / (y_out - y_in))
    dih_0        = segments[0].dihedral_outboard
    del_y        = wing.percent_span_unexposed * semi_span
    X_0 = x_in + del_y * xp.tan(spar_sweep_0)
    Y_0 = y_in + del_y
    Z_0 = del_y * xp.tan(dih_0)   # the wing rises by tan(dihedral) per unit span, as in the vortex lattice

    # the nodes of each segment; a segment that is not the last leaves its outboard node to the next one
    names = ('X', 'Y', 'Z', 'spar_f', 'spar_r', 'chord', 'twist', 't_c', 'sweep', 'dihedral')
    nodes = {name: [] for name in names}
    for i in range(len(segments) - 1):
        inboard_seg  = segments[i]
        outboard_seg = segments[i + 1]
        n_nodes      = int(segment_elements[i]) + 1

        front_spar_pts = xp.linspace(inboard_seg.structural.front_spar.percent_chord_location, outboard_seg.structural.front_spar.percent_chord_location, n_nodes)
        rear_spar_pts  = xp.linspace(inboard_seg.structural.rear_spar.percent_chord_location, outboard_seg.structural.rear_spar.percent_chord_location, n_nodes)

        # sweep of the elastic axis (mid-spar), and its elevation for a wing that rises by tan(dihedral) per unit
        # span, as in the vortex lattice; the elevation equals the dihedral on an unswept axis
        x_in, y_in   = mid_spar_point(wing, inboard_seg)
        x_out, y_out = mid_spar_point(wing, outboard_seg)
        spar_sweep   = xp.arctan((x_out - x_in) / (y_out - y_in))
        dihedral     = inboard_seg.dihedral_outboard
        dihedral_rad = xp.arctan(xp.tan(dihedral) * xp.cos(spar_sweep))

        chord_in  = inboard_seg.root_chord_percent * wing.chords.root
        chord_out = outboard_seg.root_chord_percent * wing.chords.root
        twist_in  = inboard_seg.twist
        t_c_in    = xp.where(inboard_seg.thickness_to_chord  > 0, inboard_seg.thickness_to_chord,  wing_t_c)
        t_c_out   = xp.where(outboard_seg.thickness_to_chord > 0, outboard_seg.thickness_to_chord, wing_t_c)
        if i == 0:
            # the first segment starts at the exposed root
            seg_span        = (outboard_seg.percent_span_location - (inboard_seg.percent_span_location + wing.percent_span_unexposed)) * semi_span
            y_local_non_dim = wing.percent_span_unexposed * semi_span / seg_span
            chord_in        = chord_in + (chord_out - chord_in) * y_local_non_dim
            twist_in        = inboard_seg.twist + (outboard_seg.twist - inboard_seg.twist) * y_local_non_dim
            t_c_in          = t_c_in + (t_c_out - t_c_in) * y_local_non_dim
        else:
            seg_span        = (outboard_seg.percent_span_location - inboard_seg.percent_span_location) * semi_span
        L_spar  = (seg_span / xp.cos(spar_sweep)) / xp.cos(dihedral_rad)
        y_local = xp.linspace(0, L_spar, n_nodes)

        # the segment continues from where the last one ended
        segment_nodes = {'X'       : X_0 + y_local * xp.sin(spar_sweep) * xp.cos(dihedral_rad),
                         'Y'       : Y_0 + y_local * xp.cos(spar_sweep) * xp.cos(dihedral_rad),
                         'Z'       : Z_0 + y_local * xp.sin(dihedral_rad),
                         'spar_f'  : front_spar_pts,
                         'spar_r'  : rear_spar_pts,
                         'chord'   : xp.linspace(chord_in, chord_out,          n_nodes),
                         'twist'   : xp.linspace(twist_in, outboard_seg.twist, n_nodes),
                         't_c'     : xp.linspace(t_c_in,   t_c_out,            n_nodes),
                         'sweep'   : xp.ones(n_nodes) * spar_sweep,
                         'dihedral': xp.ones(n_nodes) * dihedral_rad}
        X_0, Y_0, Z_0 = segment_nodes['X'][-1], segment_nodes['Y'][-1], segment_nodes['Z'][-1]
        last          = i + 1 == len(segments) - 1
        for name in names:
            nodes[name].append(segment_nodes[name] if last else segment_nodes[name][:-1])
    nodes = {name: xp.concatenate(nodes[name]) for name in names}

    X_nodes, Y_nodes, Z_nodes = nodes['X'], nodes['Y'], nodes['Z']
    Le = xp.sqrt(xp.diff(X_nodes)**2 + xp.diff(Y_nodes)**2 + xp.diff(Z_nodes)**2)
    Le = xp.maximum(Le, 1e-6)

    geom = Data(
        X_nodes         = X_nodes,
        Y_nodes         = Y_nodes,
        Z_nodes         = Z_nodes,
        spar_f_nodes    = nodes['spar_f'],
        spar_r_nodes    = nodes['spar_r'],
        chord_nodes     = nodes['chord'],
        sweep_nodes     = nodes['sweep'],
        twist_nodes     = nodes['twist'],
        t_c_nodes       = nodes['t_c'],
        sweep_mid_elems = (nodes['sweep'][:-1]    + nodes['sweep'][1:])    / 2,
        dihedral_elems  = (nodes['dihedral'][:-1] + nodes['dihedral'][1:]) / 2,
        twist_elems     = (nodes['twist'][:-1]    + nodes['twist'][1:])    / 2,
        total_span      = semi_span)

    # element-centered arrays
    geom.Le            = Le
    geom.X_elems       = (X_nodes[:-1] + X_nodes[1:]) / 2
    geom.Y_elems       = (Y_nodes[:-1] + Y_nodes[1:]) / 2
    geom.Z_elems       = (Z_nodes[:-1] + Z_nodes[1:]) / 2
    geom.chord_elems   = (geom.chord_nodes[:-1]  + geom.chord_nodes[1:])  / 2
    geom.spar_f_elems  = (geom.spar_f_nodes[:-1] + geom.spar_f_nodes[1:]) / 2
    geom.spar_r_elems  = (geom.spar_r_nodes[:-1] + geom.spar_r_nodes[1:]) / 2
    geom.t_c_elems     = (geom.t_c_nodes[:-1]    + geom.t_c_nodes[1:])    / 2
    geom.y_local       = xp.concatenate([xp.zeros(1), xp.cumsum(Le)])
    geom.t_elems       = geom.chord_elems * geom.t_c_elems

    return geom


def mid_spar_point(wing, segment):
    """Chordwise and spanwise position of the point midway between the spars at the root of a wing segment [m]."""
    mid_spar = (segment.structural.front_spar.percent_chord_location + segment.structural.rear_spar.percent_chord_location) / 2
    return segment.origin[0][0] + mid_spar * segment.root_chord_percent * wing.chords.root, segment.origin[0][1]


def vehicle_structure_layouts(geometry, num_elements, elements_by_segment=None):
    """The structure layout of each wing with a beam model, by its tag (wing_structure_layout).

    Inputs:
    geometry           vehicle                                                  [-]
    num_elements       number of elements along the semispan                    [-]
    elements_by_segment  number of elements of each wing segment, by wing tag (wing_beam_layout), or None    [-]

    Outputs:
    layouts            structure layout of each wing that is not vertical, by its tag
    """
    layouts = {}
    for wing in geometry.wings:
        if not wing.vertical:
            layouts[wing.tag] = wing_structure_layout(geometry, wing, num_elements, elements_by_segment)
    return layouts


def wing_structure_layout(geometry, wing, num_elements, elements_by_segment=None):
    """What fixes the structure of a wing's beam model, found from the vehicle's present numbers (NumPy only).

    Inputs:
    geometry           vehicle                                                  [-]
    wing               wing with segments                                       [-]
    num_elements       number of elements along the semispan                    [-]
    elements_by_segment  number of elements of each wing segment, by wing tag (wing_beam_layout), or None    [-]

    Outputs:
    layout.segment_elements     number of elements of each wing segment (wing_beam_layout)
    layout.carried_components   which point components lie on the modeled half (carried_components_of_wing)
    """
    return Data(segment_elements   = wing_beam_layout(wing, num_elements, elements_by_segment),
                carried_components = carried_components_of_wing(geometry, wing))


def wing_beam_layout(wing, num_elements, elements_by_segment=None):
    """Number of beam elements of each wing segment (NumPy only): those given for the wing, or without them the
    elements along the semispan divided in proportion to the span of each segment.

    Assumptions:
    None

    Source:
    None

    Inputs:
    wing               wing with segments                                       [-]
    num_elements       number of elements along the semispan                    [-]
    elements_by_segment  {wing tag: number of elements of each wing segment, root to tip}, or None. A division
                       in proportion to span changes as a design changes the span of a segment; one given here
                       stays, so the beam keeps its structure over the designs of an optimization    [-]

    Outputs:
    segment_elements   number of elements of each wing segment; they sum to num_elements   [-]
    """
    segments     = list(wing.segments.values())
    if elements_by_segment is not None and wing.tag in elements_by_segment:
        seg_elements = np.array(elements_by_segment[wing.tag], dtype=int)
        if len(seg_elements) != len(segments) - 1 or int(np.sum(seg_elements)) != num_elements or np.any(seg_elements < 1):
            raise ValueError(f"wing '{wing.tag}': the elements given by segment, {seg_elements.tolist()}, must be one number of at least 1 "
                             f'for each of its {len(segments) - 1} spans between segments and sum to the {num_elements} elements along the semispan.')
        return seg_elements

    semi_span    = wing.spans.projected / (1 + wing.xz_plane_symmetric)
    seg_elements = np.zeros(len(segments) - 1)
    for seg_i in range(len(segments) - 1):
        inboard_seg  = segments[seg_i]
        outboard_seg = segments[seg_i + 1]
        if outboard_seg.origin[0][1] == inboard_seg.origin[0][1]:
            raise ValueError(f"wing '{wing.tag}': two of its segments are at the same spanwise position, so it has no beam. Its "
                             'geometry may not have been preprocessed (geometry_preprocess_routine), or the wing is vertical.')

        if seg_i == 0:
            seg_span = (outboard_seg.percent_span_location - (inboard_seg.percent_span_location + wing.percent_span_unexposed)) * semi_span
        else:
            seg_span = (outboard_seg.percent_span_location - inboard_seg.percent_span_location) * semi_span
        seg_elements[seg_i] = (seg_span / semi_span) * num_elements

    seg_elements      = np.round(seg_elements).astype(int)
    # the rounding is corrected so that the total is exactly num_elements
    seg_elements[-1] += num_elements - int(np.sum(seg_elements))
    if np.any(seg_elements < 1):
        raise ValueError(f"wing '{wing.tag}': {num_elements} elements leave a wing segment without one ({seg_elements.tolist()} by "
                         'segment), so the beam would stop short of the tip. Use a finer discretization.')
    return seg_elements

 
def map_panel_forces_to_fea(vlm_pts, vlm_F, fea_pts):
    """
    Translates 3D VLM panel forces onto 1D FEA beam elements using
    Rigid Link Equivalent Force/Moment transfer.
    Forces are distributed linearly between the two FEA nodes that bracket
    each VLM panel in the spanwise (Y) direction.
    """
    xp      = array_namespace(vlm_pts, vlm_F, fea_pts)
    vlm_pts, fea_pts = xp.asarray(vlm_pts), xp.asarray(fea_pts)
    num_fea = len(fea_pts)
    Y_fea   = fea_pts[:, 1]
    y_p     = vlm_pts[:, 1]

    # the two nodes that bracket each panel along the span, clamped so there is always a valid pair
    right  = xp.clip(xp.searchsorted(Y_fea, y_p), 1, num_fea - 1)
    left   = right - 1

    # linear interpolation weights
    dy      = Y_fea[right] - Y_fea[left]
    spaced  = dy > 1e-12
    w_right = xp.where(spaced, (y_p - Y_fea[left]) / xp.where(spaced, dy, 1.0), 0.5)
    w_left  = 1.0 - w_right

    # each panel force goes to its two nodes, with the moment of its arm from each node
    fea_forces  = add_at(xp.zeros((num_fea, 3)), left,  w_left[:, None]  * vlm_F)
    fea_forces  = add_at(fea_forces,             right, w_right[:, None] * vlm_F)
    fea_moments = add_at(xp.zeros((num_fea, 3)), left,  w_left[:, None]  * xp.cross(vlm_pts - fea_pts[left],  vlm_F))
    fea_moments = add_at(fea_moments,            right, w_right[:, None] * xp.cross(vlm_pts - fea_pts[right], vlm_F))

    return fea_forces, fea_moments


def prepare_deflection_row_mapping(row_Y, fea_pts):
    """
    One-time (per jig shape) half of the structure-to-aero kinematic transfer:
    for a set of spanwise station Y-values, bracket each between the two nearest
    FEA nodes and cache everything that depends only on the undeformed geometry
    (bracket indices, interpolation weights, the elastic-axis position, and the
    beam's local tangent direction). None of this changes between aeroelastic
    iterations -- only the FEA deflection/twist values looked up through it do --
    so it is computed once and reused every iteration via apply_deflection_row_mapping.

    Args:
        row_Y   : (R,) spanwise Y-value of each station (e.g. one per VLM mesh row)
        fea_pts : (M,3) undeformed FEA node positions, ordered along the beam
                  (Y must be monotonic in the array's own order)

    Returns:
        Data(idx_l, idx_r, w_l, w_r, a0, tangent), each length R (a0/tangent (R,3))
    """
    xp      = array_namespace(row_Y, fea_pts)
    row_Y   = xp.asarray(row_Y)
    num_fea = len(fea_pts)
    Y_fea   = fea_pts[:, 1]

    idx_r = xp.searchsorted(Y_fea, row_Y)
    idx_r = xp.clip(idx_r, 1, num_fea - 1)
    idx_l = idx_r - 1

    dy  = Y_fea[idx_r] - Y_fea[idx_l]
    w_r = xp.where(dy > 1e-12, (row_Y - Y_fea[idx_l]) / xp.where(dy > 1e-12, dy, 1.0), 0.5)
    w_l = 1.0 - w_r

    a0      = w_l[:, None] * fea_pts[idx_l] + w_r[:, None] * fea_pts[idx_r]
    tangent = fea_pts[idx_r] - fea_pts[idx_l]
    tangent = tangent / xp.linalg.norm(tangent, axis=1, keepdims=True)

    return Data(idx_l=idx_l, idx_r=idx_r, w_l=w_l, w_r=w_r, a0=a0, tangent=tangent)


def apply_deflection_row_mapping(mapping, pts_grid, deflection, rotation):
    """
    Cheap, per-iteration half of the structure-to-aero kinematic transfer: apply a
    mapping already prepared by prepare_deflection_row_mapping to actual 3D points,
    given the current iteration's FEA deflection/rotation. Every point sharing
    a row (e.g. all chordwise points of a VLM strip, which share the same spanwise
    Y in the rigid mesh) reuses that row's cached bracket/weights.

    Each row's cross-section is rotated rigidly (Rodrigues) by the full nodal
    rotation vector in the global frame, not just its component about the beam
    tangent (the elastic twist). The components normal to the tangent are the
    bending slopes; on a swept wing they tilt streamwise sections, which is the
    bend-twist coupling (wash-out) the aerodynamics must see.

    Args:
        mapping    : Data from prepare_deflection_row_mapping, length R
        pts_grid   : (R, C, 3) undeformed point positions, C points per row
        deflection : (M,3) FEA nodal translation (dx,dy,dz)
        rotation   : (M,3) FEA nodal rotation vector (rx,ry,rz) about the global axes

    Returns:
        (R, C, 3) deformed point positions
    """
    xp           = array_namespace(pts_grid, deflection, rotation)
    idx_l, idx_r = mapping.idx_l, mapping.idx_r
    w_l, w_r     = mapping.w_l[:, None], mapping.w_r[:, None]

    trans = w_l * deflection[idx_l] + w_r * deflection[idx_r]    # (R,3)
    omega = w_l * rotation[idx_l]   + w_r * rotation[idx_r]      # (R,3)

    # Rodrigues' formula written with sin(theta)/theta and (1 - cos(theta))/theta^2, which are smooth functions of
    # theta^2: their series are used at small angles, so the rotation and its derivative hold at zero rotation
    theta_2 = xp.sum(omega**2, axis=1)                                         # (R,)
    small   = theta_2 < 1e-12
    theta   = xp.sqrt(xp.where(small, 1.0, theta_2))
    cos_t   = xp.where(small, 1.0 - theta_2 / 2.0,  xp.cos(theta))[:, None, None]
    sinc    = xp.where(small, 1.0 - theta_2 / 6.0,  xp.sin(theta) / theta)[:, None, None]
    cosc    = xp.where(small, 0.5 - theta_2 / 24.0, (1.0 - xp.cos(theta)) / xp.where(small, 1.0, theta_2))[:, None, None]

    a0    = mapping.a0[:, None, :]        # (R,1,3), broadcasts over C
    omega = omega[:, None, :]             # (R,1,3)
    trans = trans[:, None, :]             # (R,1,3)

    r     = pts_grid - a0                                    # (R,C,3)
    dot   = xp.sum(omega * r, axis=-1, keepdims=True)        # (R,C,1)
    r_rot = r * cos_t + xp.cross(omega, r) * sinc + omega * dot * cosc

    return a0 + trans + r_rot


def mirror_fea_reference(fea_pts, deflection, rotation):
    """
    Build the FEA reference arrays for an xz-symmetric wing's mirrored half from
    the solved (positive) half.
    """
    fea_pts_m    = fea_pts[::-1]    * np.array([ 1.0, -1.0,  1.0])
    deflection_m = deflection[::-1] * np.array([ 1.0, -1.0,  1.0])
    rotation_m   = rotation[::-1]   * np.array([-1.0,  1.0, -1.0])
    return fea_pts_m, deflection_m, rotation_m


def deform_vortex_distribution(VD, geometry, structural_results, ti=0):
    """
    Apply each wing's current FEA deflection/rotation to every point-set in a
    rigid vortex distribution, returning a deformed copy. This is the
    structure-to-aero half of the two-way aeroelastic coupling loop: it does not
    recompute the mesh from wing geometry (that stays fixed), it
    only rigidly displaces/rotates the existing points - see
    prepare_/apply_deflection_row_mapping for the per-point transform.

    Every point-set is reshaped into spanwise rows and each row is moved rigidly
    with the FEA solution interpolated at that row's own Y:
      - "A" family (n_sw rows):      XA1, XA2, XAH, XAC
      - "B" family (n_sw rows):      XB1, XB2, XBH, XBC
      - "center" family (n_sw rows): XC,  XCH
      - the raw grid (n_sw+1 rows):  X, Y, Z

    Args:
        VD                  : jig-shape vortex distribution (unmodified; a deformed copy is returned)
        geometry            : vehicle (wings iterated in the same order used to build VD)
        structural_results  : Data keyed by wing.tag, each holding .structural_node_data
                               (from discretize_wing) and .deflection / .rotation
        ti                  : control-point row to use from .deflection / .rotation

    Returns:
        deformed copy of VD
    """
    A_FAMILY  = [('XA1','YA1','ZA1'), ('XA2','YA2','ZA2'), ('XAH','YAH','ZAH'), ('XAC','YAC','ZAC')]
    B_FAMILY  = [('XB1','YB1','ZB1'), ('XB2','YB2','ZB2'), ('XBH','YBH','ZBH'), ('XBC','YBC','ZBC')]
    C_FAMILY  = [('XC','YC','ZC'), ('XCH','YCH','ZCH')]
    RAW_GRID  = ('X','Y','Z')

    # generate_vortex_distribution() (unlike generate_aircraft_vortex_distribution())
    # wraps every field with a leading condition-batch dimension, e.g. XAH is
    # shape (n_conditions, N) not (N,). This function is only ever called with a
    # single-condition VD (one row at a time, matching how call_VLM uses it),
    # so we work on the flat [0] row and re-wrap into that same (1,N) convention
    # for whatever VLM()'s downstream code expects.
    assert VD.XAH.shape[0] == 1, "deform_vortex_distribution expects a single-condition VD"

    VD_new = Data(VD)
    flat = {}  # flat (N,) working copies, indexed by field name
    for prefix_tuple in [RAW_GRID] + A_FAMILY + B_FAMILY + C_FAMILY:
        for key in prefix_tuple:
            flat[key] = VD[key][0].copy()

    n_sw_flat = VD.n_sw[0]
    n_cw_flat = VD.n_cw[0]
    panel_sizes = n_sw_flat * n_cw_flat
    panel_offsets = np.concatenate(([0], np.cumsum(panel_sizes)))
    grid_sizes = (n_sw_flat + 1) * (n_cw_flat + 1)
    grid_offsets = np.concatenate(([0], np.cumsum(grid_sizes)))

    def stack(prefix_tuple, sl):
        x, y, z = prefix_tuple
        return array_namespace(VD[x], VD[y], VD[z]).stack((VD[x][0][sl], VD[y][0][sl], VD[z][0][sl]), axis=1)

    def unstack_into(prefix_tuple, sl, pts):
        for column, key in enumerate(prefix_tuple):
            flat[key] = set_at(flat[key], sl, pts[:, column])

    vd_idx = 0
    for wing in geometry.wings.values():
        if wing.tag not in structural_results:
            # a wing without structural results (a vertical wing) keeps its jig shape
            vd_idx += 2 if wing.xz_plane_symmetric else 1
            continue
        sr = structural_results[wing.tag]
        node = sr.structural_node_data
        # discretize_wing nodes are relative to the wing origin
        xp            = array_namespace(node.X_nodes, *wing.origin[0])
        fea_pts_jig   = xp.stack((node.X_nodes, node.Y_nodes, node.Z_nodes), axis=1) + xp.asarray(wing.origin[0])
        deflection    = sr.deflection[ti]        # (n_nodes, 3)
        rotation      = sr.rotation[ti]          # (n_nodes, 3)

        reference_pos = (fea_pts_jig, deflection, rotation)
        reference_neg = mirror_fea_reference(fea_pts_jig, deflection, rotation) if wing.xz_plane_symmetric else reference_pos

        # the rows and their brackets are those of the jig mesh, which the deflections do not change
        def deform_point_set(prefix, sl, n_rows, n_cols, mirrored):
            pts     = stack(prefix, sl).reshape(n_rows, n_cols, 3)
            row_Y   = pts[:, :, 1].mean(axis=1)
            fea_pts, defl, rot = reference_neg if mirrored else reference_pos
            mapping = prepare_deflection_row_mapping(row_Y, fea_pts)
            unstack_into(prefix, sl, apply_deflection_row_mapping(mapping, pts, defl, rot).reshape(-1, 3))

        for g_idx in ([vd_idx, vd_idx + 1] if wing.xz_plane_symmetric else [vd_idx]):
            n_sw = int(n_sw_flat[g_idx])
            n_cw = int(n_cw_flat[g_idx])

            panel_sl = slice(int(panel_offsets[g_idx]), int(panel_offsets[g_idx + 1]))
            grid_sl  = slice(int(grid_offsets[g_idx]),  int(grid_offsets[g_idx + 1]))

            # the lattice of a symmetric wing is its modeled half followed by the mirrored half
            mirrored = g_idx != vd_idx
            deform_point_set(RAW_GRID, grid_sl, n_sw + 1, n_cw + 1, mirrored)
            for prefix in A_FAMILY + B_FAMILY + C_FAMILY:
                deform_point_set(prefix, panel_sl, n_sw, n_cw, mirrored)

        vd_idx += 2 if wing.xz_plane_symmetric else 1

    # normals/panel_areas from the deformed point sets (corners and strip-edge points), on flat arrays not the (1,N) form
    flat_points        = Data(flat)
    flat_points.leading_edge_indices = VD.leading_edge_indices    # strip connectivity, which deformation does not change
    flat_points.panels_per_strip     = VD.panels_per_strip
    VD_new.panel_areas = compute_panel_area(flat_points)[None, :]
    VD_new.normals     = compute_unit_normal(flat_points)[None, :, :]

    # re-wrap into the (1,N) condition-batch convention generate_vortex_distribution uses
    for prefix_tuple in [RAW_GRID] + A_FAMILY + B_FAMILY + C_FAMILY:
        for key in prefix_tuple:
            VD_new[key] = flat[key][None, :]

    return VD_new