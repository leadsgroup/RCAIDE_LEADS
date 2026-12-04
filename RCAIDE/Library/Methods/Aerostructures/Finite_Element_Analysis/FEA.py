# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/FEA.py
# 
# Created: Mar 2026, M. Clarke, S. Sharma  

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
# Import Supporting Functions
import RCAIDE
from RCAIDE.Framework.Core                                                                              import Data
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_properties           import compute_wingbox_properties 
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_3d_transformation_matrix     import compute_3d_transformation_matrix
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_element_stiffness_arrays     import compute_element_stiffness_arrays
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_force_vector                 import compute_force_vector
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing                      import discretize_wing
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing                      import map_panel_forces_to_fea
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.assign_component_masses              import assign_component_masses

# Python Imports
import numpy as np
import pyvista as pv
from scipy.sparse         import coo_matrix
from scipy.sparse.linalg  import splu

# --- Global PyVista Theme ---
pv.global_theme.font.family             = 'times'
pv.global_theme.font.label_size         = 14
pv.global_theme.font.title_size         = 16

# ----------------------------------------------------------------------
#  Finite Element Analysis
# ----------------------------------------------------------------------
def FEA(conditions,VLM_results,VD,settings,geometry):
    """
    Main Aero-Structural integration bridge.

    Vertical wings are left out: the beam discretization measures span along y, which is zero on a vertical wing,
    so they have no entry in the results.
    """
    q_dyn         = conditions.freestream.dynamic_pressure
    n             = settings.load_factor

    n_cpts = len(VLM_results.CLift)

    # Discretize Geometry
    num_elements       = settings.discretization
    num_nodes          = num_elements + 1

    # generate structural node distribution
    structural_results = conditions.aerostructures
    for wing in geometry.wings.values():
        if wing.vertical:
            continue
        structural_results[wing.tag]                      = Data()
        structural_results[wing.tag].structural_node_data = discretize_wing(wing, num_elements)
        structural_results[wing.tag].load                 = np.zeros((n_cpts,num_nodes,3))   # load x,y,z (formally w_z_load)
        structural_results[wing.tag].deflection           = np.zeros((n_cpts,num_nodes,3))   # deflection x,y,z
        structural_results[wing.tag].elastic_twist        = np.zeros((n_cpts,num_nodes,1))   # twist x,y,z
        structural_results[wing.tag].rotation             = np.zeros((n_cpts,num_nodes,3))   # global nodal rotations about x,y,z (rotation about y = streamwise twist)
        structural_results[wing.tag].compliance           = np.zeros((n_cpts,1))             # F . u over the whole (half) wing [N m]
        structural_results[wing.tag].normal_stress        = np.zeros((n_cpts,num_elements))  # combined axial + bending, per element
        structural_results[wing.tag].shear_stress         = np.zeros((n_cpts,num_elements))  # torsional shear (thinnest wall), per element
        structural_results[wing.tag].margin_of_safety     = np.zeros((n_cpts,num_elements))  # min(yield/normal, yield_shear/shear) - 1

    # Beam model and component masses of each wing's half-wing model; fuel masses are read per control point
    beams            = Data()
    component_masses = Data()
    for wing in geometry.wings.values():
        if wing.vertical:
            continue
        node_data                  = structural_results[wing.tag].structural_node_data
        beams[wing.tag]            = assemble_beam(wing, node_data, settings)
        component_masses[wing.tag] = assign_component_masses(geometry, wing, node_data)

    # Loop over control points
    for ti in range(n_cpts):
        g_n = float(conditions.freestream.gravitational_acceleration[ti, 0]) * n

        vd_ti           = min(ti, len(VD.n_sw) - 1)   # n_sw/n_cw stored once when mesh is fixed
        panels_per_wing = VD.n_sw[vd_ti] * VD.n_cw[vd_ti]
        b_pts = np.concatenate(([0], np.cumsum(panels_per_wing)))
        vd_idx = 0

        for wing in geometry.wings.values():
            if wing.vertical:
                # its panels are stepped over
                vd_idx += 2 if wing.xz_plane_symmetric else 1
                continue
            node_data = structural_results[wing.tag].structural_node_data
            beam      = beams[wing.tag]
            masses    = component_masses[wing.tag]

            # Aerodynamic panel forces of this wing
            start_idx = int(b_pts[vd_idx])
            end_idx   = int(b_pts[vd_idx+1])
            aero_pts, aero_loads = panel_forces(VLM_results, VD, ti, vd_ti, start_idx, end_idx, q_dyn[ti,0])

            # Point masses on this wing: constant components, then fuel tanks at this control point
            mass_pts   = [masses.point_pts]
            mass_loads = [np.column_stack((np.zeros((len(masses.point_masses), 2)), -masses.point_masses * g_n))]
            for (point, fuel_tag, tank_mass, share, tank_tag) in masses.fuel_points:
                fuel_mass = (conditions.weights.components.mass[fuel_tag][ti, 0] + tank_mass) * share
                mass_pts.append(point.reshape(1, 3))
                mass_loads.append(np.array([[0.0, 0.0, -fuel_mass * g_n]]))

            total_loads = np.concatenate([aero_loads] + mass_loads, axis=0)
            total_pts   = np.concatenate([aero_pts]   + mass_pts,   axis=0)

            # Point loads moved to the beam axis as distributed loads (N/m) and torque (N m/m)
            w_x, w_y, w_z, t_y = point_loads_to_element_loads(wing, node_data, total_pts, total_loads)

            # Verification-only: override the aero load with a uniform pressure.
            if getattr(settings, 'verification_pressure', None) is not None:
                w_x = np.zeros_like(beam.w_box)
                w_y = np.zeros_like(beam.w_box)
                w_z = settings.verification_pressure * beam.w_box * np.cos(node_data.sweep_mid_elems)
                t_y = np.zeros_like(beam.w_box)

            # Structure, ribs, masses spread along the wing box, and fuel spread along integral tanks at this control point
            w_z_distributed = self_weight_load(wing, node_data, beam) * n
            for (mass, element_fraction) in masses.spread_masses:
                w_z_distributed -= mass * element_fraction / node_data.Le * g_n
            for (fuel_tag, tank_mass, share, element_fraction, tank_tag) in masses.fuel_spread:
                fuel_mass = (conditions.weights.components.mass[fuel_tag][ti, 0] + tank_mass) * share
                w_z_distributed -= fuel_mass * element_fraction / node_data.Le * g_n
            w_z = w_z + w_z_distributed

            # Solve the beam and recover the stresses
            F_global = nodal_force_vector(beam, node_data, w_x, w_y, w_z, t_y)
            u_full   = solve_beam(beam, F_global)
            normal_stress, shear_stress, margin_of_safety = recover_stresses(wing, node_data, beam, u_full, w_x, w_y, w_z, t_y)

            # store results
            # Build spanwise loading directly from VLM strips (sum over chordwise panels per strip)
            n_sw_wing     = int(VD.n_sw[vd_ti][vd_idx])
            n_cw_wing     = int(VD.n_cw[vd_ti][vd_idx])
            aero_Fz_2d    = aero_loads[:, 2].reshape(n_sw_wing, n_cw_wing)
            aero_Y_2d     = aero_pts[:, 1].reshape(n_sw_wing, n_cw_wing)
            vlm_strip_Fz  = aero_Fz_2d.sum(axis=1)
            vlm_strip_Y   = aero_Y_2d.mean(axis=1)
            vlm_dy        = np.empty(n_sw_wing)
            vlm_dy[1:-1]  = (vlm_strip_Y[2:] - vlm_strip_Y[:-2]) / 2.0
            vlm_dy[0]     =  vlm_strip_Y[1]  - vlm_strip_Y[0]
            vlm_dy[-1]    =  vlm_strip_Y[-1] - vlm_strip_Y[-2]
            vlm_strip_wz  = vlm_strip_Fz / np.maximum(vlm_dy, 1e-6)
            node_aero_loads = np.interp(node_data.y_local, vlm_strip_Y, vlm_strip_wz)

            structural_results[wing.tag].load[ti,:,2]           = node_aero_loads
            structural_results[wing.tag].elastic_twist[ti,:,0]  = u_full[3::6] * np.sin(node_data.sweep_nodes) + u_full[4::6] * np.cos(node_data.sweep_nodes)
            structural_results[wing.tag].deflection[ti,:,0]     = u_full[0::6]  # X deflection (Chordwise)
            structural_results[wing.tag].deflection[ti,:,1]     = u_full[1::6]  # Y deflection (Spanwise)
            structural_results[wing.tag].deflection[ti,:,2]     = u_full[2::6]  # Z deflection (Vertical)
            structural_results[wing.tag].rotation[ti,:,0]       = u_full[3::6]
            structural_results[wing.tag].rotation[ti,:,1]       = u_full[4::6]
            structural_results[wing.tag].rotation[ti,:,2]       = u_full[5::6]
            structural_results[wing.tag].compliance[ti,0]       = np.dot(F_global, u_full)
            structural_results[wing.tag].normal_stress[ti,:]    = normal_stress
            structural_results[wing.tag].shear_stress[ti,:]     = shear_stress
            structural_results[wing.tag].margin_of_safety[ti,:] = margin_of_safety

            vd_idx += 1
            if wing.xz_plane_symmetric:
                vd_idx += 1

    return structural_results


# ----------------------------------------------------------------------
#  Beam model
# ----------------------------------------------------------------------
def assemble_beam(wing, node_data, settings):
    """
    Section properties, element matrices and factorized stiffness of one wing's cantilever beam.
    """
    num_elements = len(node_data.Le)
    E            = wing.structural.material.youngs_modulus
    G            = wing.structural.material.shear_modulus

    section = compute_wingbox_properties(wing, node_data, settings.spar_cutouts)
    A_arr, Ixx_arr, Izz_arr, J_arr = section.A, section.Ixx, section.Izz, section.J

    T_all         = compute_3d_transformation_matrix(node_data.sweep_mid_elems, node_data.dihedral_elems, node_data.twist_elems, num_elements)
    K_local       = compute_element_stiffness_arrays(E, G, A_arr, J_arr, Ixx_arr, Izz_arr, node_data.Le, num_elements)

    # K_global = T @ K_local @ T^T, consistent with u_global = T @ u_local.
    K_temp        = np.matmul(K_local, np.transpose(T_all, (0, 2, 1)))
    K_global_elem = np.matmul(T_all, K_temp)

    # Sparse assembly: this beam-chain stiffness matrix is banded. COO sums duplicate (row,col) entries on conversion to CSC.
    num_nodes     = num_elements + 1
    dofs_per_node = 6
    total_dof     = dofs_per_node * num_nodes

    global_indices        = np.zeros((num_elements, 12), dtype=int)
    node_indices          = np.arange(num_nodes)
    dof_indices           = np.arange(dofs_per_node)
    global_indices[:, :6] = dofs_per_node * node_indices[:-1, np.newaxis] + dof_indices
    global_indices[:, 6:] = dofs_per_node * node_indices[1:, np.newaxis] + dof_indices

    rows     = np.repeat(global_indices, 12, axis=1).ravel()
    cols     = np.tile(global_indices, 12).ravel()
    K_global = coo_matrix((K_global_elem.ravel(), (rows, cols)), shape=(total_dof, total_dof)).tocsc()

    # Cantilever: node 0's 6 DOFs are the fixed root, so the free block is a contiguous slice.
    K_reduced = K_global[6:, 6:].tocsc()

    beam                = Data()
    beam.A              = A_arr
    beam.Ixx            = Ixx_arr
    beam.Izz            = Izz_arr
    beam.J              = J_arr
    beam.w_box          = section.w_box
    beam.fiber_distance = section.fiber_distance
    beam.fiber_distance_chordwise = section.fiber_distance_chordwise
    beam.enclosed_area  = section.enclosed_area
    beam.T              = T_all
    beam.K_local        = K_local
    beam.global_indices = global_indices
    beam.total_dof      = total_dof
    beam.K_reduced      = K_reduced
    beam.factorization  = splu(K_reduced)
    return beam


def panel_forces(VLM_results, VD, ti, vd_ti, start_idx, end_idx, q_dyn):
    """
    Force [N] on each vortex lattice panel of one wing and the point it acts at.
    """
    Delta_CP    = VLM_results.CP[ti, start_idx:end_idx]
    Normals     = VD.normals[vd_ti, start_idx:end_idx]
    Panel_Areas = VD.panel_areas[vd_ti, start_idx:end_idx]

    # Force (N) = Cp * Normal_Vector * q_dyn * Area
    aero_loads  = np.tile(Delta_CP[:, np.newaxis], (1, 3)) * Normals * q_dyn * Panel_Areas[:, np.newaxis]

    # Kutta-Joukowski panel forces act on the bound vortex at 1/4 of the panel
    def corners(A, B):
        return np.column_stack(((VD['X' + A][vd_ti, start_idx:end_idx] + VD['X' + B][vd_ti, start_idx:end_idx]) / 2,
                                (VD['Y' + A][vd_ti, start_idx:end_idx] + VD['Y' + B][vd_ti, start_idx:end_idx]) / 2,
                                (VD['Z' + A][vd_ti, start_idx:end_idx] + VD['Z' + B][vd_ti, start_idx:end_idx]) / 2))
    panel_LE   = corners('A1', 'B1')
    panel_TE   = corners('A2', 'B2')
    aero_pts   = panel_LE + 0.25 * (panel_TE - panel_LE)
    return aero_pts, aero_loads


def point_loads_to_element_loads(wing, node_data, pts, loads):
    """
    Point loads [N] at pts (vehicle frame) moved to the beam axis through rigid links, as distributed loads
    w_x, w_y, w_z [N/m] and torque about the beam axis t_y [N m/m] on each element.
    """
    fea_pts = np.column_stack((node_data.X_elems, node_data.Y_elems, node_data.Z_elems)) + np.array(wing.origin[0])

    fea_forces, fea_moments = map_panel_forces_to_fea(pts, loads, fea_pts)
    w_x = fea_forces[:, 0] / node_data.Le
    w_y = fea_forces[:, 1] / node_data.Le
    w_z = fea_forces[:, 2] / node_data.Le

    # Project eccentricity moments onto the elastic axis for torsion
    M_x = fea_moments[:, 0] / node_data.Le
    M_y = fea_moments[:, 1] / node_data.Le
    M_z = fea_moments[:, 2] / node_data.Le
    t_y = (M_x * np.sin(node_data.sweep_mid_elems) * np.cos(node_data.dihedral_elems) +
           M_y * np.cos(node_data.sweep_mid_elems) * np.cos(node_data.dihedral_elems) +
           M_z * np.sin(node_data.dihedral_elems))
    return w_x, w_y, w_z, t_y


def self_weight_load(wing, node_data, beam):
    """
    Vertical load [N/m] of the wingbox structure and ribs on each element at a load factor of one. A rib is a
    plate that fills the wingbox section, so its mass is its volume, the enclosed area of the section times its
    thickness, times the density of the material.
    """
    Rho                = wing.structural.material.density
    w_z_struct         = -beam.A * Rho * 9.81
    Rib_Mass_Per_Meter = (beam.enclosed_area * wing.structural.rib_thickness * Rho) / wing.structural.rib_spacing
    w_z_ribs           = -Rib_Mass_Per_Meter * 9.81
    return w_z_struct + w_z_ribs


def nodal_force_vector(beam, node_data, w_x, w_y, w_z, t_y):
    """
    Global nodal force vector from the distributed element loads. All loads are routed through T for correct
    bending-torsion coupling.
    """
    num_elements  = len(node_data.Le)
    F_global_elem = compute_force_vector(w_x=w_x, w_y=w_y, w_z=w_z, t_y=t_y, Le=node_data.Le, num_elem=num_elements, T=beam.T)
    F_global      = np.zeros(beam.total_dof)
    np.add.at(F_global, beam.global_indices, F_global_elem)
    return F_global


def solve_beam(beam, F_global):
    """
    Nodal displacements and rotations of the cantilever beam under F_global.
    """
    u_full     = np.zeros(beam.total_dof)
    u_full[6:] = beam.factorization.solve(F_global[6:])
    return u_full


def recover_stresses(wing, node_data, beam, u_full, w_x, w_y, w_z, t_y):
    """
    Normal stress, torsional shear stress and margin of safety of each element.
    """
    num_elements = len(node_data.Le)
    T_all        = beam.T

    # Member-end actions (local) = K_local @ u_local - F_local (fixed-end load vector).
    Le               = node_data.Le
    loads_global_e   = np.column_stack((w_x, w_y, w_z))
    R_blocks         = T_all[:, 0:3, 0:3]
    loads_local_e    = np.einsum('eji,ej->ei', R_blocks, loads_global_e)
    w_u_l, w_v_l, w_w_l = loads_local_e[:, 0], loads_local_e[:, 1], loads_local_e[:, 2]

    F_local_fe        = np.zeros((num_elements, 12))
    F_local_fe[:, 0]  = w_u_l * Le / 2;         F_local_fe[:, 6]  = w_u_l * Le / 2
    F_local_fe[:, 5]  = -w_u_l * Le**2 / 12;    F_local_fe[:, 11] = w_u_l * Le**2 / 12
    F_local_fe[:, 1]  = w_v_l * Le / 2;         F_local_fe[:, 7]  = w_v_l * Le / 2
    F_local_fe[:, 2]  = w_w_l * Le / 2;         F_local_fe[:, 8]  = w_w_l * Le / 2
    F_local_fe[:, 3]  = w_w_l * Le**2 / 12;     F_local_fe[:, 9]  = -w_w_l * Le**2 / 12
    F_local_fe[:, 4]  = t_y * Le / 2;           F_local_fe[:, 10] = t_y * Le / 2

    u_elem_global    = u_full[beam.global_indices]
    u_elem_local     = np.einsum('eij,ej->ei', np.transpose(T_all, (0, 2, 1)), u_elem_global)
    q_local          = np.einsum('eij,ej->ei', beam.K_local, u_elem_local) - F_local_fe

    N_axial   = q_local[:, 1]  # axial force, local spanwise axis
    M_bend_x  = q_local[:, 3]  # bending moment about local x -> vertical (Ixx) bending
    M_bend_z  = q_local[:, 5]  # bending moment about local z -> chordwise (Izz) bending
    M_torsion = q_local[:, 4]  # torsion moment about local spanwise axis

    sigma_axial  = N_axial / beam.A
    sigma_bend_x = np.abs(M_bend_x) * beam.fiber_distance / beam.Ixx
    sigma_bend_z = np.abs(M_bend_z) * beam.fiber_distance_chordwise / beam.Izz
    # Conservative: assumes the worst bending corner coincides with peak axial stress.
    normal_stress = np.abs(sigma_axial) + sigma_bend_x + sigma_bend_z

    # Bredt-Batho: uniform shear flow, so peak stress is at the thinnest wall. The stringers do not carry it.
    t_min = np.minimum(np.minimum(wing.structural.top_skin_thickness, wing.structural.bottom_skin_thickness),
                        np.minimum(wing.structural.front_spar.t_web, wing.structural.rear_spar.t_web))
    shear_stress = np.abs(M_torsion) / (2.0 * beam.enclosed_area * t_min)

    margin_normal = wing.structural.material.yield_tensile_strength / np.maximum(normal_stress, 1e-6) - 1.0
    margin_shear  = wing.structural.material.yield_shear_strength   / np.maximum(shear_stress,  1e-6) - 1.0
    margin_of_safety = np.minimum(margin_normal, margin_shear)
    return normal_stress, shear_stress, margin_of_safety
