# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/FEA.py
# 
# Created: Mar 2026, M. Clarke, S. Sharma  

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
# Import Supporting Functions
from RCAIDE.Framework.Core                                                                              import Data, array_namespace, add_at
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_properties           import compute_wingbox_properties 
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_3d_transformation_matrix     import compute_3d_transformation_matrix
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_element_stiffness_arrays     import compute_element_stiffness_arrays
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_force_vector                 import compute_force_vector, compute_local_force_vector
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing                      import discretize_wing
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing                      import map_panel_forces_to_fea
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.assign_component_masses              import assign_component_masses
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_buckling_margins             import compute_buckling_margins
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_structural_utilization         import compute_structural_utilization
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_rib_layout                   import compute_rib_masses

# Python Imports
import numpy as np
from scipy.sparse         import coo_matrix
from scipy.sparse.linalg  import splu


# ----------------------------------------------------------------------
#  Finite Element Analysis
# ----------------------------------------------------------------------
def FEA(conditions,VLM_results,VD,settings,geometry,layouts=None):
    """Static response of each wing's beam to the vortex lattice loads and the inertial loads at each control point.

    For each wing that is not vertical, the beam is discretized along the semispan, the lattice panel forces are
    moved to the beam axis, the weight of the structure, ribs, fuel, batteries and other components is added at
    the load factor, and the cantilever beam is solved. Stresses and margins of safety in strength and in buckling
    are then recovered at every element.

    Assumptions:
    Linear static analysis of a cantilever beam clamped at the wing root. Vertical wings are left out: the beam
    discretization measures span along y, which is zero on a vertical wing, so they have no entry in the results.

    Source:
    Przemieniecki, J. S., Theory of Matrix Structural Analysis, McGraw-Hill, 1968

    Inputs:
    conditions     flight conditions: freestream.dynamic_pressure and gravity, weights.components.mass
    VLM_results    vortex lattice results at each control point
    VD             vortex distribution the results were computed on
    settings       aerostructures settings (discretization, load_factor, factor_of_safety, ...)
    geometry       vehicle
    layouts        structure layout of each wing by its tag (wing_structure_layout), needed on JAX

    Outputs:
    structural_results   conditions.aerostructures, one Data per wing tag with, at each control point, the nodal
                         deflection and rotation (rotation about y is the streamwise twist), elastic_twist (the twist about the
                         elastic axis), element loads, normal and shear stresses, the
                         margin_of_safety and its strength and buckling parts, compliance, and structural_node_data
    """
    q_dyn         = conditions.freestream.dynamic_pressure
    n             = settings.load_factor

    n_cpts = len(VLM_results.CLift)

    # Discretize Geometry
    num_elements       = settings.discretization
    num_nodes          = num_elements + 1

    # structural node distribution, beam model and component masses of each wing's half-wing model
    structural_results = conditions.aerostructures
    beams              = Data()
    component_masses   = Data()
    for wing in geometry.wings.values():
        if wing.vertical:
            continue
        layout                                            = None if layouts is None else layouts[wing.tag]
        node_data                                         = discretize_wing(wing, num_elements, layout)
        structural_results[wing.tag]                      = Data()
        structural_results[wing.tag].structural_node_data = node_data
        beams[wing.tag]                                   = assemble_beam(wing, node_data, settings)
        component_masses[wing.tag]                        = assign_component_masses(geometry, wing, node_data, None if layout is None else layout.carried_components)

    # response of each wing at each control point
    responses = {tag: [] for tag in beams.keys()}
    for ti in range(n_cpts):
        g_n = conditions.freestream.gravity[ti, 0] * n

        vd_ti           = min(ti, len(VD.n_sw) - 1)   # n_sw/n_cw stored once when mesh is fixed
        panels_per_wing = VD.n_sw[vd_ti] * VD.n_cw[vd_ti]
        b_pts = np.concatenate(([0], np.cumsum(panels_per_wing)))
        vd_idx = 0

        for wing in geometry.wings.values():
            if wing.vertical:
                # its panels are stepped over
                vd_idx += 2 if wing.xz_plane_symmetric else 1
                continue

            # Aerodynamic panel forces of this wing, and the fuel in each tank at this control point
            start_idx = int(b_pts[vd_idx])
            end_idx   = int(b_pts[vd_idx+1])
            aero_pts, aero_loads = panel_forces(VLM_results, VD, ti, vd_ti, start_idx, end_idx, q_dyn[ti,0])
            masses      = component_masses[wing.tag]
            fuel_masses = {fuel_tag: conditions.weights.components.mass[fuel_tag][ti, 0]
                           for fuel_tag in [entry[1] for entry in masses.fuel_points] + [entry[0] for entry in masses.fuel_spread]}
            strips      = (int(VD.n_sw[vd_ti][vd_idx]), int(VD.n_cw[vd_ti][vd_idx]))

            responses[wing.tag].append(wing_response(wing, structural_results[wing.tag].structural_node_data, beams[wing.tag], masses,
                                                     aero_pts, aero_loads, strips, fuel_masses, g_n, settings))

            vd_idx += 1
            if wing.xz_plane_symmetric:
                vd_idx += 1

    # results of each wing, one row per control point
    for tag, rows in responses.items():
        xp = array_namespace(*[row.deflection for row in rows])
        for name in rows[0].keys():
            structural_results[tag][name] = xp.stack([row[name] for row in rows])

    return structural_results


def wing_response(wing, node_data, beam, masses, aero_pts, aero_loads, strips, fuel_masses, g_n, settings):
    """
    Response of one wing's beam at one control point, on NumPy or JAX.

    Inputs:
    wing          wing
    node_data     discretized wing of discretize_wing
    beam          beam of assemble_beam
    masses        component masses of assign_component_masses
    aero_pts      points the panel forces act at                              [m]
    aero_loads    panel forces                                                 [N]
    strips        (spanwise strips, chordwise panels) of the wing's lattice
    fuel_masses   {fuel tag: fuel mass at this control point}                 [kg]
    g_n           gravity times the load factor                               [m/s^2]
    settings      aerostructures settings

    Outputs:
    response      load (num_nodes, 3), deflection (num_nodes, 3), elastic_twist (num_nodes, 1), rotation
                  (num_nodes, 3), compliance (1,), and per element the normal and shear stresses, the margin of
                  safety with its strength and buckling parts, the corner stresses and the wall shear stresses,
                  and utilization (1,) with largest_utilization (1,) (see compute_structural_utilization)
    """
    xp = array_namespace(aero_loads, aero_pts, beam.K_local, g_n, *fuel_masses.values())

    # Point masses on this wing: constant components, then fuel tanks at this control point
    mass_pts   = [masses.point_pts]
    no_load    = xp.zeros(len(masses.point_masses))
    mass_loads = [xp.stack((no_load, no_load, -xp.asarray(masses.point_masses) * g_n), axis=1)]
    for (point, fuel_tag, tank_mass, share, tank_tag) in masses.fuel_points:
        fuel_mass = (fuel_masses[fuel_tag] + tank_mass) * share
        mass_pts.append(point.reshape(1, 3))
        mass_loads.append(xp.stack((0.0 * fuel_mass, 0.0 * fuel_mass, -fuel_mass * g_n)).reshape(1, 3))

    total_loads = xp.concatenate([aero_loads] + mass_loads, axis=0)
    total_pts   = xp.concatenate([aero_pts]   + mass_pts,   axis=0)

    # Point loads moved to the beam axis as distributed loads (N/m) and torque (N m/m)
    w_x, w_y, w_z, t_y = point_loads_to_element_loads(wing, node_data, total_pts, total_loads)

    # Verification-only: override the aero load with a uniform pressure.
    if getattr(settings, 'verification_pressure', None) is not None:
        w_x = xp.zeros_like(beam.w_box)
        w_y = xp.zeros_like(beam.w_box)
        w_z = settings.verification_pressure * beam.w_box
        t_y = xp.zeros_like(beam.w_box)

    # Structure, ribs, masses spread along the wing box, and fuel spread along integral tanks at this control point
    w_z_distributed = self_weight_load(wing, node_data, beam, g_n)
    for (mass, element_fraction) in masses.spread_masses:
        w_z_distributed = w_z_distributed - mass * element_fraction / node_data.Le * g_n
    for (fuel_tag, tank_mass, share, element_fraction, tank_tag) in masses.fuel_spread:
        fuel_mass       = (fuel_masses[fuel_tag] + tank_mass) * share
        w_z_distributed = w_z_distributed - fuel_mass * element_fraction / node_data.Le * g_n
    w_z = w_z + w_z_distributed

    # Solve the beam and recover the stresses
    F_global = nodal_force_vector(beam, node_data, w_x, w_y, w_z, t_y)
    u_full   = solve_beam(beam, F_global)
    stresses = recover_stresses(wing, node_data, beam, u_full, w_x, w_y, w_z, t_y)
    margins  = compute_margins_of_safety(wing, node_data, beam, stresses, settings.factor_of_safety, settings.stiffened_panel_efficiency,
                                         settings.web_shear_buckling_coefficient)

    # spanwise aerodynamic loading from the lattice strips (sum over the chordwise panels of each strip)
    n_sw_wing, n_cw_wing = strips
    vlm_strip_Fz    = aero_loads[:, 2].reshape(n_sw_wing, n_cw_wing).sum(axis=1)
    vlm_strip_Y     = aero_pts[:, 1].reshape(n_sw_wing, n_cw_wing).mean(axis=1)
    vlm_dy          = xp.concatenate((vlm_strip_Y[1:2] - vlm_strip_Y[0:1], (vlm_strip_Y[2:] - vlm_strip_Y[:-2]) / 2.0, vlm_strip_Y[-1:] - vlm_strip_Y[-2:-1]))
    vlm_strip_wz    = vlm_strip_Fz / xp.maximum(vlm_dy, 1e-6)
    node_aero_loads = xp.interp(node_data.y_local, vlm_strip_Y, vlm_strip_wz)
    zeros           = xp.zeros(len(node_data.y_local))

    response                  = Data()
    response.load             = xp.stack((zeros, zeros, node_aero_loads), axis=1)
    response.elastic_twist    = (u_full[3::6] * xp.sin(node_data.sweep_nodes) + u_full[4::6] * xp.cos(node_data.sweep_nodes))[:, None]
    response.deflection       = xp.stack((u_full[0::6], u_full[1::6], u_full[2::6]), axis=1)   # chordwise, spanwise, vertical
    response.rotation         = xp.stack((u_full[3::6], u_full[4::6], u_full[5::6]), axis=1)   # about x, y, z; about y is the streamwise twist
    response.compliance       = xp.dot(F_global, u_full)[None]                                  # F . u over the half wing [N m]
    response.normal_stress    = stresses.normal_stress                                         # largest corner stress in magnitude
    response.shear_stress     = stresses.shear_stress                                          # largest wall shear stress
    response.margin_of_safety = margins.margin_of_safety                                       # smallest margin in strength and buckling at ultimate load
    response.strength_margin  = margins.strength_margin
    response.buckling_margin  = margins.buckling.margin_of_safety
    response.corner_stress    = stresses.corner_stress                                         # upper front, upper rear, lower front, lower rear; tension positive
    response.front_web_shear  = stresses.front_web_shear
    response.rear_web_shear   = stresses.rear_web_shear
    response.upper_skin_shear = stresses.upper_skin_shear
    response.lower_skin_shear = stresses.lower_skin_shear

    # one smooth measure of all the margins, for an optimizer
    utilization                  = compute_structural_utilization(wing, beam, stresses, margins.buckling, settings.factor_of_safety, settings.utilization_aggregation_sharpness)
    response.utilization         = utilization.utilization
    response.largest_utilization = utilization.largest_utilization
    return response


# ----------------------------------------------------------------------
#  Beam model
# ----------------------------------------------------------------------
def assemble_beam(wing, node_data, settings):
    """
    Section properties, element matrices and factorized stiffness of one wing's cantilever beam.
    """
    section = compute_wingbox_properties(wing, node_data, settings.spar_cutouts)
    return assemble_beam_from_section(section, wing.structural.material.youngs_modulus, wing.structural.material.shear_modulus, node_data)


def assemble_beam_from_section(section, E, G, node_data):
    """
    Element matrices and stiffness of a cantilever beam from its section properties, on NumPy or JAX.

    Inputs:
    section     section properties of each element, with A, Ixx, Izz and J    [m^2, m^4]
    E, G        Young's and shear moduli                                       [Pa]
    node_data   discretized wing of discretize_wing

    Outputs:
    beam        element matrices, degree-of-freedom indices and the stiffness of the free degrees of freedom:
                sparse with its factorization on NumPy, dense on JAX
    """
    num_elements = len(node_data.Le)
    A_arr, Ixx_arr, Izz_arr, J_arr = section.A, section.Ixx, section.Izz, section.J

    T_all         = compute_3d_transformation_matrix(node_data.sweep_mid_elems, node_data.dihedral_elems, node_data.twist_elems, num_elements)
    K_local       = compute_element_stiffness_arrays(E, G, A_arr, J_arr, Ixx_arr, Izz_arr, node_data.Le, num_elements)
    xp            = array_namespace(K_local, T_all)

    # K_global = T @ K_local @ T^T, consistent with u_global = T @ u_local.
    K_temp        = xp.matmul(K_local, xp.transpose(T_all, (0, 2, 1)))
    K_global_elem = xp.matmul(T_all, K_temp)

    num_nodes     = num_elements + 1
    dofs_per_node = 6
    total_dof     = dofs_per_node * num_nodes

    global_indices        = np.zeros((num_elements, 12), dtype=int)
    node_indices          = np.arange(num_nodes)
    dof_indices           = np.arange(dofs_per_node)
    global_indices[:, :6] = dofs_per_node * node_indices[:-1, np.newaxis] + dof_indices
    global_indices[:, 6:] = dofs_per_node * node_indices[1:, np.newaxis] + dof_indices

    rows = np.repeat(global_indices, 12, axis=1).ravel()
    cols = np.tile(global_indices, 12).ravel()

    # Cantilever: node 0's 6 DOFs are the fixed root, so the free block is a contiguous slice.
    if xp is np:
        # the stiffness of a beam chain is banded; COO sums duplicate (row, col) entries on conversion to CSC
        K_global      = coo_matrix((K_global_elem.ravel(), (rows, cols)), shape=(total_dof, total_dof)).tocsc()
        K_reduced     = K_global[6:, 6:].tocsc()
        factorization = splu(K_reduced)
    else:
        K_reduced     = add_at(xp.zeros((total_dof, total_dof)), (rows, cols), K_global_elem.ravel())[6:, 6:]
        factorization = None

    beam                = Data()
    beam.A              = A_arr
    beam.Ixx            = Ixx_arr
    beam.Izz            = Izz_arr
    beam.J              = J_arr
    beam.w_box          = section.w_box
    beam.fiber_distance = section.fiber_distance
    beam.fiber_distance_chordwise = section.fiber_distance_chordwise
    beam.section        = section
    beam.enclosed_area  = section.enclosed_area
    beam.thinnest_wall  = section.thinnest_wall
    beam.T              = T_all
    beam.K_local        = K_local
    beam.global_indices = global_indices
    beam.total_dof      = total_dof
    beam.K_reduced      = K_reduced
    beam.factorization  = factorization
    return beam


def panel_forces(VLM_results, VD, ti, vd_ti, start_idx, end_idx, q_dyn):
    """
    Force [N] on each vortex lattice panel of one wing and the point it acts at.
    """
    Delta_CP    = VLM_results.CP[ti, start_idx:end_idx]
    xp          = array_namespace(Delta_CP, q_dyn, VD.XA1, VD.normals, VD.panel_areas)
    Normals     = VD.normals[vd_ti, start_idx:end_idx]
    Panel_Areas = VD.panel_areas[vd_ti, start_idx:end_idx]

    # Force (N) = Cp * Normal_Vector * q_dyn * Area
    aero_loads  = xp.tile(Delta_CP[:, None], (1, 3)) * Normals * q_dyn * Panel_Areas[:, None]

    # Kutta-Joukowski panel forces act on the bound vortex at 1/4 of the panel
    def corners(A, B):
        return xp.stack(((VD['X' + A][vd_ti, start_idx:end_idx] + VD['X' + B][vd_ti, start_idx:end_idx]) / 2,
                                (VD['Y' + A][vd_ti, start_idx:end_idx] + VD['Y' + B][vd_ti, start_idx:end_idx]) / 2,
                                (VD['Z' + A][vd_ti, start_idx:end_idx] + VD['Z' + B][vd_ti, start_idx:end_idx]) / 2), axis=1)
    panel_LE   = corners('A1', 'B1')
    panel_TE   = corners('A2', 'B2')
    aero_pts   = panel_LE + 0.25 * (panel_TE - panel_LE)
    return aero_pts, aero_loads


def point_loads_to_element_loads(wing, node_data, pts, loads):
    """
    Point loads [N] at pts (vehicle frame) moved to the beam axis through rigid links, as distributed loads
    w_x, w_y, w_z [N/m] and torque about the beam axis t_y [N m/m] on each element.
    """
    xp      = array_namespace(pts, loads, node_data.X_elems, *wing.origin[0])
    fea_pts = xp.stack((node_data.X_elems, node_data.Y_elems, node_data.Z_elems), axis=1) + xp.asarray(wing.origin[0])

    fea_forces, fea_moments = map_panel_forces_to_fea(pts, loads, fea_pts)
    w_x = fea_forces[:, 0] / node_data.Le
    w_y = fea_forces[:, 1] / node_data.Le
    w_z = fea_forces[:, 2] / node_data.Le

    # Project eccentricity moments onto the elastic axis for torsion
    M_x = fea_moments[:, 0] / node_data.Le
    M_y = fea_moments[:, 1] / node_data.Le
    M_z = fea_moments[:, 2] / node_data.Le
    t_y = (M_x * xp.sin(node_data.sweep_mid_elems) * xp.cos(node_data.dihedral_elems) +
           M_y * xp.cos(node_data.sweep_mid_elems) * xp.cos(node_data.dihedral_elems) +
           M_z * xp.sin(node_data.dihedral_elems))
    return w_x, w_y, w_z, t_y


def self_weight_load(wing, node_data, beam, gravity):
    """
    Vertical load [N/m] of the wingbox structure and ribs on each element under the given gravity [m/s^2], which
    includes the load factor. Each rib of compute_rib_layout is carried by the element it stands in.
    """
    Rho                = wing.structural.material.density
    w_z_struct         = -beam.A * Rho * gravity
    layout, rib_masses = compute_rib_masses(wing, node_data)
    number_of_elements = len(node_data.Le)
    xp                 = array_namespace(node_data.Le, rib_masses)
    nodes              = xp.concatenate([xp.zeros(1), xp.cumsum(node_data.Le)])
    element            = xp.clip(xp.searchsorted(nodes, layout.positions, side='right') - 1, 0, number_of_elements - 1)
    w_z_ribs           = -add_at(xp.zeros(number_of_elements), element, rib_masses) * gravity / node_data.Le
    return w_z_struct + w_z_ribs


def nodal_force_vector(beam, node_data, w_x, w_y, w_z, t_y):
    """
    Global nodal force vector from the distributed element loads. All loads are routed through T for correct
    bending-torsion coupling.
    """
    num_elements  = len(node_data.Le)
    F_global_elem = compute_force_vector(w_x=w_x, w_y=w_y, w_z=w_z, t_y=t_y, Le=node_data.Le, num_elem=num_elements, T=beam.T)
    xp            = array_namespace(F_global_elem)
    return add_at(xp.zeros(beam.total_dof), beam.global_indices, F_global_elem)


def solve_beam(beam, F_global):
    """
    Nodal displacements and rotations of the cantilever beam under F_global.
    """
    xp = array_namespace(F_global, beam.K_local)
    if xp is np:
        free = beam.factorization.solve(F_global[6:])
    else:
        # dense solve, which JAX differentiates; a stiffness assembled on NumPy is made dense for traced loads
        stiffness = beam.K_reduced if beam.factorization is None else xp.asarray(beam.K_reduced.toarray())
        free      = xp.linalg.solve(stiffness, F_global[6:])
    return xp.concatenate((xp.zeros(6), free))


def recover_stresses(wing, node_data, beam, u_full, w_x, w_y, w_z, t_y):
    """
    Stresses of each element at its inboard end, from its member-end forces and moments.

    The normal stress at a point of the section, x aft and z up from its centroid, is
    sigma = N / A + M_x z / I_xx - M_z x / I_zz, positive in tension, where N is the axial force and M_x, M_z are
    the end moments about the element's chordwise and vertical axes. It is taken at the four corners of the wing box:
    the farthest point of each skin, at the front and at the rear spar.

    The shear flow of the torsion moment T is T / (2 A_m) (Bredt-Batho) and is carried by the skins and the webs;
    the stringers do not carry it. The vertical shear force is carried by the two webs in proportion to their
    areas, and the chordwise shear force by the two skins.

    Returns:
        Data with, for each element,
          corner_stress          : normal stress at the upper front, upper rear, lower front and lower rear corners [Pa]
          tension_stress         : largest tensile stress of the corners, zero if none is in tension [Pa]
          upper_skin_tension, lower_skin_tension         : largest tensile stress of each skin, zero if none [Pa]
          upper_skin_compression, lower_skin_compression : largest compressive stress of each skin, positive, zero if none [Pa]
          normal_stress          : largest magnitude of the corner stresses [Pa]
          front_web_shear, rear_web_shear                : shear stress in each web [Pa]
          upper_skin_shear, lower_skin_shear, skin_shear : shear stress in each skin and the larger of the two [Pa]
          shear_stress           : largest shear stress of the walls [Pa]
          torsion_shear_flow     : shear flow of the torsion moment, with its sign [N/m]
          vertical_web_shear, chordwise_skin_shear : shear stress of the vertical force in the webs and of the
                                   chordwise force in the skins, with their signs [Pa]
    """
    num_elements = len(node_data.Le)
    T_all        = beam.T
    section      = beam.section
    gauges       = section.gauges

    # Member-end actions (local) = K_local @ u_local - F_local (fixed-end load vector).
    xp               = array_namespace(u_full, w_x, w_y, w_z, t_y, beam.K_local)
    F_local_fe       = compute_local_force_vector(w_x, w_y, w_z, t_y, node_data.Le, T_all)
    u_elem_global    = u_full[beam.global_indices]
    u_elem_local     = xp.einsum('eij,ej->ei', xp.transpose(T_all, (0, 2, 1)), u_elem_global)
    q_local          = xp.einsum('eij,ej->ei', beam.K_local, u_elem_local) - F_local_fe

    # Actions on the inboard face of the element, whose outward normal points inboard: the force along the beam is
    # minus the axial force, and the moments about x and z are the integrals of z sigma and of -x sigma.
    V_chordwise = q_local[:, 0]
    N_axial     = -q_local[:, 1]
    V_vertical  = q_local[:, 2]
    M_bend_x    = q_local[:, 3]
    M_torsion   = q_local[:, 4]
    M_bend_z    = q_local[:, 5]

    z_corner = xp.stack(( section.upper_skin.distance,  section.upper_skin.distance, -section.lower_skin.distance, -section.lower_skin.distance), axis=1)
    x_corner = xp.stack((-section.front_spar.distance,  section.rear_spar.distance,  -section.front_spar.distance,  section.rear_spar.distance), axis=1)
    corner_stress = (N_axial / beam.A)[:, None] + (M_bend_x / beam.Ixx)[:, None] * z_corner - (M_bend_z / beam.Izz)[:, None] * x_corner

    shear_flow      = xp.abs(M_torsion) / (2.0 * beam.enclosed_area)
    web_area        = section.front_spar.web_height * gauges.front_web + section.rear_spar.web_height * gauges.rear_web
    skin_area       = section.upper_skin.length * gauges.top_skin + section.lower_skin.length * gauges.bottom_skin
    web_shear       = xp.abs(V_vertical) / web_area
    front_web_shear = shear_flow / gauges.front_web + web_shear
    rear_web_shear  = shear_flow / gauges.rear_web + web_shear
    upper_skin_shear = shear_flow / gauges.top_skin    + xp.abs(V_chordwise) / skin_area
    lower_skin_shear = shear_flow / gauges.bottom_skin + xp.abs(V_chordwise) / skin_area
    skin_shear       = xp.maximum(upper_skin_shear, lower_skin_shear)

    stresses = Data()
    stresses.corner_stress          = corner_stress
    stresses.tension_stress         = xp.maximum(xp.max(corner_stress, axis=1), 0.0)
    stresses.upper_skin_tension     = xp.maximum(xp.max(corner_stress[:, 0:2], axis=1), 0.0)
    stresses.lower_skin_tension     = xp.maximum(xp.max(corner_stress[:, 2:4], axis=1), 0.0)
    stresses.upper_skin_compression = xp.maximum(-xp.min(corner_stress[:, 0:2], axis=1), 0.0)
    stresses.lower_skin_compression = xp.maximum(-xp.min(corner_stress[:, 2:4], axis=1), 0.0)
    stresses.normal_stress          = xp.max(xp.abs(corner_stress), axis=1)
    stresses.front_web_shear        = front_web_shear
    stresses.rear_web_shear         = rear_web_shear
    stresses.upper_skin_shear       = upper_skin_shear
    stresses.lower_skin_shear       = lower_skin_shear
    stresses.skin_shear             = skin_shear
    stresses.torsion_shear_flow     = M_torsion / (2.0 * beam.enclosed_area)
    stresses.vertical_web_shear     = V_vertical / web_area
    stresses.chordwise_skin_shear   = V_chordwise / skin_area
    stresses.shear_stress           = xp.maximum(xp.maximum(front_web_shear, rear_web_shear), skin_shear)
    return stresses


def compute_margins_of_safety(wing, node_data, beam, stresses, factor_of_safety=1.5, panel_efficiency=0.8, shear_buckling_coefficient=5.35):
    """
    Margins of safety of each element in material strength and in buckling, and the smallest of them.

    Strength, with the stresses at limit load (14 CFR 25.305): no yielding at limit load, and no failure at ultimate
    load, which is limit load times the factor of safety (14 CFR 25.303). A margin is allowable over stress minus one.

    Returns:
        Data with, for each element,
          tension_margin  : ultimate tensile strength against the tension at ultimate load, and tensile yield at limit load
          shear_margin    : ultimate shear strength against the shear at ultimate load, and shear yield at limit load
          strength_margin : smaller of the two
          buckling        : Data of compute_buckling_margins
          margin_of_safety: smallest margin in strength and in buckling
    """
    material = wing.structural.material
    xp       = array_namespace(stresses.tension_stress, stresses.shear_stress)
    tension  = xp.maximum(stresses.tension_stress, 1e-6)
    shear    = xp.maximum(stresses.shear_stress, 1e-6)

    margins                 = Data()
    margins.tension_margin  = xp.minimum(material.ultimate_tensile_strength / (factor_of_safety * tension), material.yield_tensile_strength / tension) - 1.0
    margins.shear_margin    = xp.minimum(material.ultimate_shear_strength / (factor_of_safety * shear), material.yield_shear_strength / shear) - 1.0
    margins.strength_margin = xp.minimum(margins.tension_margin, margins.shear_margin)
    margins.buckling        = compute_buckling_margins(wing, node_data, beam, stresses, factor_of_safety, panel_efficiency, shear_buckling_coefficient)
    margins.margin_of_safety = xp.minimum(margins.strength_margin, margins.buckling.margin_of_safety)
    return margins
