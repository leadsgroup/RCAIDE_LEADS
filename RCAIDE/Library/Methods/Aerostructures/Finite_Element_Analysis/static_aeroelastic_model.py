# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/static_aeroelastic_model.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                                      import Data
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM                              import VLM, compute_trefftz_plane_induced_drag
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution     import generate_vortex_distribution
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA                          import assemble_beam, panel_forces, point_loads_to_element_loads, self_weight_load, nodal_force_vector, solve_beam, recover_stresses, compute_margins_of_safety
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing              import discretize_wing, deform_vortex_distribution
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.assign_component_masses      import assign_component_masses

import numpy as np
from scipy.optimize import brentq

# ----------------------------------------------------------------------
#  build_static_aeroelastic_model
# ----------------------------------------------------------------------
def build_static_aeroelastic_model(vehicle, aerodynamics_settings, structural_settings, mach_numbers,
                                   angles_of_attack=np.linspace(-8.0, 12.0, 6)*np.pi/180, number_of_stations=16,
                                   feedback_components=(0, 1, 2, 3, 4, 5), feedback_angles_of_attack=np.array([0.0, 4.0, 8.0])*np.pi/180,
                                   rotation_step=0.5*np.pi/180, translation_step=0.05, reference_gravity=9.81, reference_deformation=None):
    """
    Static aeroelastic model of the vehicle's wings,

        (K - q Q(alpha)) u = q f(alpha) + P,

    the form of the static aeroelastic equations of motion in the MSC Nastran Aeroelastic Analysis User's Guide
    (2023.1, Eq. 2-109), with K the beam stiffness, Q the aerodynamic forces due to structural deformation, f the
    rigid-wing aerodynamic forces per unit dynamic pressure q, and P the inertial loads.

    Q is built from the vortex lattice method by displacing the wing at a set of spanwise stations, one degree of
    freedom at a time, and taking the change in the forces on the structure. Only feedback_components are fed back
    to the aerodynamics. Vertical wings are not modeled: the beam discretization lays a wing along y, so their
    beams are not valid, and no results are returned for them. The force on a panel is its pressure, which grows with
    angle of attack, along its rotated normal. The lift this gives varies linearly with angle of attack, and the
    in-plane forces, which set part of the pitching moment of a deflected wing, with its square. Q is built at the
    feedback_angles_of_attack and interpolated by the polynomial through them: a parabola through the three default
    angles, a line through two.

    The rigid-wing forces f are stored at each of mach_numbers and angles_of_attack. Dynamic pressure, load
    factor and fuel masses enter solve_static_aeroelastic_model directly.

    The aerodynamic forces are linear in the deformation about a reference shape. Without reference_deformation that
    shape is the undeformed wing, and the error of the model grows with the deflection. With reference_deformation,
    a flight shape, the forces are those of the lattice on that shape plus Q times the departure from it,

        K u = q [f_ref(alpha) + Q_ref(alpha) S (u - u_ref)] + P,

    so the model is exact at the reference shape and its error grows only with the departure from it. The one-way
    response (coupled False) and the rigid-wing coefficients always come from the undeformed wing.

    Args:
        vehicle               : vehicle, with its geometry already preprocessed
        aerodynamics_settings : vortex lattice settings
        structural_settings   : aerostructures settings (discretization, spar_cutouts)
        mach_numbers          : 1D array of Mach numbers, increasing
        angles_of_attack      : 1D array of angles of attack [rad], increasing
        number_of_stations    : spanwise stations on each wing
        feedback_components   : nodal degrees of freedom fed back to the aerodynamics at each station
                                (0, 1, 2 translations in x, y, z; 3, 4, 5 rotations about x, y, z)
        reference_gravity     : gravity of the stored one-g inertial responses [m/s^2]
        reference_deformation : Data by wing tag with deflection and rotation (nodes, 3) of the shape to linearize
                                about, as returned for each wing by solve_static_aeroelastic_model or by the coupled
                                iteration; None for the undeformed wing

    Returns:
        model : Data used by solve_static_aeroelastic_model
    """
    mach_numbers              = np.atleast_1d(np.array(mach_numbers, dtype=float))
    angles_of_attack          = np.atleast_1d(np.array(angles_of_attack, dtype=float))
    feedback_angles_of_attack = np.atleast_1d(np.array(feedback_angles_of_attack, dtype=float))
    if np.any(np.diff(mach_numbers) <= 0) or np.any(np.diff(angles_of_attack) <= 0):
        raise ValueError('mach_numbers and angles_of_attack must be increasing')
    if len(feedback_angles_of_attack) < 2 or len(np.unique(feedback_angles_of_attack)) != len(feedback_angles_of_attack):
        raise ValueError('feedback_angles_of_attack must be two or more different angles')
    n_feedback       = len(feedback_angles_of_attack)
    n_mach           = len(mach_numbers)
    n_alpha          = len(angles_of_attack)

    # beam, component masses and inertial responses of each wing
    wings = Data()
    for wing in vehicle.wings.values():
        # vertical wings have no beam (see FEA)
        if wing.vertical:
            continue
        node_data = discretize_wing(wing, structural_settings.discretization, elements_by_segment=structural_settings.discretization_by_segment)
        beam      = assemble_beam(wing, node_data, structural_settings)
        masses    = assign_component_masses(vehicle, wing, node_data)

        w               = Data()
        w.wing          = wing
        w.node_data     = node_data
        w.beam          = beam
        w.station_nodes = np.zeros(0, dtype=int)
        w.u_fixed, w.u_fuel, w.load_fixed, w.load_fuel = inertial_responses(wing, node_data, beam, masses, reference_gravity)
        wings[wing.tag] = w

    # stations: (wing tag, station, degree of freedom), and the shape of each station's unit displacement along its wing
    stations = []
    for wing in vehicle.wings.values():
        if wing.vertical:
            continue
        n_nodes = len(wings[wing.tag].node_data.Y_nodes)
        nodes   = np.round(np.linspace(0, n_nodes - 1, number_of_stations + 1)).astype(int)[1:]   # the root is clamped
        wings[wing.tag].station_nodes  = nodes
        wings[wing.tag].station_shapes = station_shapes(wings[wing.tag].node_data.y_local, nodes)
        for k in range(number_of_stations):
            for component in feedback_components:
                stations.append((wing.tag, k, component))
    n_stations = len(stations)

    # shape the aerodynamic forces are linearized about, and its displacements at the stations
    reference = Data()
    for tag, w in wings.items():
        n_nodes                   = len(w.node_data.Y_nodes)
        reference[tag]            = Data()
        reference[tag].deflection = np.zeros((n_nodes, 3))
        reference[tag].rotation   = np.zeros((n_nodes, 3))
        if reference_deformation is not None:
            reference[tag].deflection = np.array(reference_deformation[tag].deflection, dtype=float).reshape(n_nodes, 3)
            reference[tag].rotation   = np.array(reference_deformation[tag].rotation, dtype=float).reshape(n_nodes, 3)
    reference_eta = np.zeros(n_stations)
    for k, (station_tag, station_k, component) in enumerate(stations):
        node = wings[station_tag].station_nodes[station_k]
        if component < 3:
            reference_eta[k] = reference[station_tag].deflection[node, component]
        else:
            reference_eta[k] = reference[station_tag].rotation[node, component - 3]

    # element loads (w_x, w_y, w_z, t_y) per unit dynamic pressure, and the beam's response to them
    for w in wings.values():
        n_elements   = len(w.node_data.Le)
        w.load_rigid = np.zeros((n_mach, n_alpha, 4, n_elements))          # rigid wing
        w.u_rigid    = np.zeros((n_mach, n_alpha, w.beam.total_dof))
        w.load_reference  = np.zeros((n_mach, n_alpha, 4, n_elements))     # wing at the reference shape
        w.u_reference     = np.zeros((n_mach, n_alpha, w.beam.total_dof))
        w.CLift_reference = np.zeros((n_mach, n_alpha))
        w.load_G     = np.zeros((n_mach, n_feedback, 4, n_elements, n_stations))    # unit displacement of each station
        w.G          = np.zeros((n_mach, n_feedback, w.beam.total_dof, n_stations))
        w.CLift_rigid = np.zeros((n_mach, n_alpha))                        # this wing's lift, on the reference area
        w.dCLift_deta = np.zeros((n_mach, n_feedback, n_stations))

    dCLift_deta = np.zeros((n_mach, n_feedback, n_stations))
    dCM_deta    = np.zeros((n_mach, n_feedback, n_stations))
    CLift_rigid = np.zeros((n_mach, n_alpha))
    CM_rigid    = np.zeros((n_mach, n_alpha))
    CLift_reference = np.zeros((n_mach, n_alpha))
    CM_reference    = np.zeros((n_mach, n_alpha))
    strips      = Data()                    # lift and side force coefficient of each lattice strip, for the induced drag

    for m, mach in enumerate(mach_numbers):
        # rigid wing at each angle of attack
        jig_VD = generate_vortex_distribution(aerodynamic_conditions(mach, angles_of_attack[0]), aerodynamics_settings, vehicle)
        for a, alpha in enumerate(angles_of_attack):
            loads, results = aerodynamic_loads(mach, alpha, jig_VD, aerodynamics_settings, vehicle, wings)
            for tag, w in wings.items():
                w.load_rigid[m, a] = loads[tag]
                w.u_rigid[m, a]    = beam_response(w, loads[tag])
                w.CLift_rigid[m, a] = wing_lift_coefficient(results, vehicle, tag)
            CLift_rigid[m, a] = results.CLift[0, 0]
            CM_rigid[m, a]    = results.CM[0, 0]
            if m == 0 and a == 0:
                n_strips          = results.sectional_CLift.shape[1]
                strips.cl_rigid   = np.zeros((n_mach, n_alpha, n_strips))
                strips.cy_rigid   = np.zeros((n_mach, n_alpha, n_strips))
                strips.cl_reference = np.zeros((n_mach, n_alpha, n_strips))
                strips.cy_reference = np.zeros((n_mach, n_alpha, n_strips))
                strips.dcl_deta   = np.zeros((n_mach, n_feedback, n_strips, n_stations))
                strips.dcy_deta   = np.zeros((n_mach, n_feedback, n_strips, n_stations))
                strips.chord      = results.strip_chord[0]
                strips.jig_VD     = jig_VD
            strips.cl_rigid[m, a] = results.sectional_CLift[0]
            strips.cy_rigid[m, a] = results.sectional_CY[0]

        # wing at the reference shape at each angle of attack; with no reference shape this is the rigid wing again
        for a, alpha in enumerate(angles_of_attack):
            if reference_deformation is not None:
                loads, results = aerodynamic_loads(mach, alpha, deformed_mesh(jig_VD, vehicle, wings, reference, stations[0][0], 0, 0, 0.0), aerodynamics_settings, vehicle, wings)
                for tag, w in wings.items():
                    w.load_reference[m, a]  = loads[tag]
                    w.u_reference[m, a]     = beam_response(w, loads[tag])
                    w.CLift_reference[m, a] = wing_lift_coefficient(results, vehicle, tag)
                CLift_reference[m, a]        = results.CLift[0, 0]
                CM_reference[m, a]           = results.CM[0, 0]
                strips.cl_reference[m, a]    = results.sectional_CLift[0]
                strips.cy_reference[m, a]    = results.sectional_CY[0]
            else:
                for tag, w in wings.items():
                    w.load_reference[m, a]  = w.load_rigid[m, a]
                    w.u_reference[m, a]     = w.u_rigid[m, a]
                    w.CLift_reference[m, a] = w.CLift_rigid[m, a]
                CLift_reference[m, a]        = CLift_rigid[m, a]
                CM_reference[m, a]           = CM_rigid[m, a]
                strips.cl_reference[m, a]    = strips.cl_rigid[m, a]
                strips.cy_reference[m, a]    = strips.cy_rigid[m, a]

        # unit displacement of each station, by central difference about the reference shape, at the feedback angles of attack
        for r, alpha in enumerate(feedback_angles_of_attack):
            for k, (station_tag, station_k, component) in enumerate(stations):
                step                   = translation_step if component < 3 else rotation_step
                loads_plus,  results_plus  = aerodynamic_loads(mach, alpha, deformed_mesh(jig_VD, vehicle, wings, reference, station_tag, station_k, component,  step), aerodynamics_settings, vehicle, wings)
                loads_minus, results_minus = aerodynamic_loads(mach, alpha, deformed_mesh(jig_VD, vehicle, wings, reference, station_tag, station_k, component, -step), aerodynamics_settings, vehicle, wings)
                for tag, w in wings.items():
                    w.load_G[m, r, :, :, k] = (loads_plus[tag] - loads_minus[tag]) / (2 * step)
                    w.G[m, r, :, k]         = beam_response(w, w.load_G[m, r, :, :, k])
                    w.dCLift_deta[m, r, k]  = (wing_lift_coefficient(results_plus, vehicle, tag) - wing_lift_coefficient(results_minus, vehicle, tag)) / (2 * step)
                dCLift_deta[m, r, k] = (results_plus.CLift[0, 0] - results_minus.CLift[0, 0]) / (2 * step)
                dCM_deta[m, r, k]    = (results_plus.CM[0, 0]    - results_minus.CM[0, 0])    / (2 * step)
                strips.dcl_deta[m, r, :, k] = (results_plus.sectional_CLift[0] - results_minus.sectional_CLift[0]) / (2 * step)
                strips.dcy_deta[m, r, :, k] = (results_plus.sectional_CY[0]    - results_minus.sectional_CY[0])    / (2 * step)

    model             = Data()
    model.mach        = mach_numbers
    model.reference_gravity = reference_gravity
    model.alpha       = angles_of_attack
    model.feedback_alpha = np.array(feedback_angles_of_attack, dtype=float)
    model.wings       = wings
    model.stations    = stations
    model.CLift_rigid = CLift_rigid
    model.CM_rigid    = CM_rigid
    model.CLift_reference = CLift_reference
    model.CM_reference    = CM_reference
    model.reference_eta   = reference_eta
    model.reference       = reference
    model.linearized_about_undeformed_wing = reference_deformation is None
    model.dCLift_deta = dCLift_deta
    model.dCM_deta    = dCM_deta
    model.strips      = strips
    model.vehicle     = vehicle
    return model


# ----------------------------------------------------------------------
#  update_static_aeroelastic_model_structure
# ----------------------------------------------------------------------
def update_static_aeroelastic_model_structure(model, vehicle, structural_settings):
    """
    Brings a static aeroelastic model up to date with the wing box thicknesses, materials and masses that the
    vehicle's wings now have, without solving the vortex lattice again.

    The aerodynamic loads of the model, those of the rigid wing and those caused by a unit displacement of each
    station, depend on the shape of the wings and not on their structure. Only the beams, the inertial loads and the
    beams' responses to the stored loads are computed again. The result is the model that
    build_static_aeroelastic_model would give for the vehicle as it is now.

    Assumptions:
        The planform, the discretization and the stations of the wings are those the model was built with.

    Source:
        None

    Args:
        model               : Data from build_static_aeroelastic_model, updated in place
        vehicle             : vehicle the model was built for
        structural_settings : aerostructures settings (spar_cutouts)

    Returns:
        model
    """
    for w in model.wings.values():
        w.beam  = assemble_beam(w.wing, w.node_data, structural_settings)
        masses  = assign_component_masses(vehicle, w.wing, w.node_data)
        w.u_fixed, w.u_fuel, w.load_fixed, w.load_fuel = inertial_responses(w.wing, w.node_data, w.beam, masses, model.reference_gravity)

        n_mach, n_alpha = w.load_rigid.shape[0], w.load_rigid.shape[1]
        for m in range(n_mach):
            for a in range(n_alpha):
                w.u_rigid[m, a]     = beam_response(w, w.load_rigid[m, a])
                w.u_reference[m, a] = beam_response(w, w.load_reference[m, a])
            for r in range(w.load_G.shape[1]):
                for k in range(w.load_G.shape[4]):
                    w.G[m, r, :, k] = beam_response(w, w.load_G[m, r, :, :, k])
    return model


# ----------------------------------------------------------------------
#  solve_static_aeroelastic_model
# ----------------------------------------------------------------------
def solve_static_aeroelastic_model(model, mach, dynamic_pressure, alpha, load_factor=1.0, gravity=9.81, fuel_masses=None, coupled=True,
                                   validated_tip_deflection_ratio=0.15, factor_of_safety=1.5, panel_efficiency=0.8,
                                   shear_buckling_coefficient=5.35, compute_induced_drag=False, validated_tip_departure_ratio=0.10):
    """
    Deformation of the wings at one flight condition.

    The model is linear in the deformation, and it always returns the linear solution. Three measures say how far
    to trust it, and all are smooth, so an optimizer can constrain them:
      tip_deflection_ratio   : tip deflection over semi-span of each wing. For a model linearized about the
                               undeformed wing, up to validated_tip_deflection_ratio (0.15) the model's lift
                               coefficient is within 1%, its tip deflection within 2% and its tip twist within 5%
                               of the coupled iteration that rebuilds the mesh, measured on a straight wing and on
                               the uCRM wing. Twist is the first to degrade.
      tip_departure_ratio    : distance of the tip from its position at the reference shape, over semi-span. A
                               model linearized about a flight shape is exact there and meets the same three
                               limits up to validated_tip_departure_ratio (0.10), measured on the straight wing
                               about a shape deflected by 8% of the semi-span, toward larger and smaller
                               deflection. At 0.14 its lift is 1.1% and its twist 7% off.
      divergence_determinant : det(I - q S G), one at zero dynamic pressure, zero at the divergence dynamic
                               pressure and negative just above it, where the solution has no physical meaning.
    within_validated_range combines the determinant with the deflection (undeformed reference) or the departure
    (flight shape reference).

    The one-way response u_0 = K^-1 [q f(alpha) + P] is exact for the beam. The aerodynamic feedback
    is added through the displacements eta at the stations: u = u_0 + q G eta, with eta = (I - q S G)^-1 S u_0
    and S the fed-back degrees of freedom at the station nodes.

    Args:
        model            : Data from build_static_aeroelastic_model
        mach             : Mach number
        dynamic_pressure : [Pa]
        alpha            : angle of attack [rad]
        load_factor      : inertial load factor
        gravity          : [m/s^2]
        fuel_masses      : dict of fuel mass [kg] by fuel tank tag; tanks left out are empty
        coupled          : False gives the one-way response
        factor_of_safety : ultimate load over the load of this condition, for the margins of safety
        panel_efficiency : efficiency of the stiffened skin panels in compression (see compute_buckling_margins)
        shear_buckling_coefficient : shear buckling coefficient of the spar webs (see compute_buckling_margins)
        compute_induced_drag : True adds the induced drag of the deformed and of the rigid wings (see
                               flexible_wing_induced_drag)

    Returns:
        results : Data by wing tag with deflection (nodes, 3), rotation (nodes, 3; about y is the streamwise twist),
                  elastic_twist (nodes,; the twist about the elastic axis),
                  normal_stress, shear_stress, margin_of_safety, strength_margin, buckling_margin (elements,),
                  stresses (see recover_stresses), margins (see compute_margins_of_safety) and
                  tip_deflection_ratio and tip_departure_ratio, plus eta (station displacements from the undeformed wing), CLift, CM,
                  CLift_rigid, CM_rigid, divergence_determinant and within_validated_range,
                  and with compute_induced_drag, CDrag_induced and CDrag_induced_rigid, and the lift coefficient
                  of each lattice strip, sectional_CLift and sectional_CLift_rigid
    """
    q           = dynamic_pressure
    fuel_masses = fuel_masses or {}

    # linear interpolation in Mach number (held at the ends) and in angle of attack (extended past the ends)
    m_lo, m_hi, m_w = bracket(model.mach, mach, hold_ends=True)
    a_lo, a_hi, a_w = bracket(model.alpha, alpha, hold_ends=False)
    def at_mach(table):
        return (1 - m_w) * table[m_lo] + m_w * table[m_hi]
    def at_mach_and_alpha(table):
        at_m = at_mach(table)
        return (1 - a_w) * at_m[a_lo] + a_w * at_m[a_hi]
    f_w = feedback_weights(alpha, model.feedback_alpha)
    def feedback_at_mach_and_alpha(table):
        return np.tensordot(f_w, at_mach(table), axes=(0, 0))

    # one-way response of each wing
    inertial_scale = load_factor * gravity / model.reference_gravity
    u_0    = {}
    load_0 = {}
    G      = {}
    modeled = [tag for tag, w in model.wings.items() if not w.wing.vertical]
    for tag in modeled:
        w             = model.wings[tag]
        u_inertial    = w.u_fixed.copy()
        load_inertial = w.load_fixed.copy()
        for tank_tag in w.u_fuel:
            u_inertial    += fuel_masses.get(tank_tag, 0.0) * w.u_fuel[tank_tag]
            load_inertial += fuel_masses.get(tank_tag, 0.0) * w.load_fuel[tank_tag]
        # coupled, the loads are those at the reference shape, to which the feedback adds the departure from it;
        # one-way, they are those of the rigid wing
        if coupled:
            u_0[tag]    = q * at_mach_and_alpha(w.u_reference)    + inertial_scale * u_inertial
            load_0[tag] = q * at_mach_and_alpha(w.load_reference) + inertial_scale * load_inertial
        else:
            u_0[tag]    = q * at_mach_and_alpha(w.u_rigid)    + inertial_scale * u_inertial
            load_0[tag] = q * at_mach_and_alpha(w.load_rigid) + inertial_scale * load_inertial
        G[tag]      = feedback_at_mach_and_alpha(w.G)

    # displacements at the stations, with the aerodynamic feedback
    n_stations = len(model.stations)
    eta_0      = np.zeros(n_stations)
    S_G        = np.zeros((n_stations, n_stations))
    for k, (tag, station_k, component) in enumerate(model.stations):
        dof        = 6 * model.wings[tag].station_nodes[station_k] + component
        eta_0[k]   = u_0[tag][dof]
        S_G[k, :]  = G[tag][dof, :]
    # eta is the departure of the stations from the reference shape: (I - q S G) eta = S u_0 - S u_ref
    system = np.eye(n_stations) - q * S_G
    if coupled and n_stations > 0:
        eta = np.linalg.solve(system, eta_0 - model.reference_eta)
    else:
        eta = np.zeros(n_stations)

    # displacements of the stations from the undeformed wing
    results     = Data()
    results.eta = eta + model.reference_eta if coupled else eta_0
    for tag in modeled:
        w                             = model.wings[tag]
        u                             = u_0[tag] + q * G[tag] @ eta
        w_x, w_y, w_z, t_y            = load_0[tag] + q * feedback_at_mach_and_alpha(w.load_G) @ eta
        stresses                      = recover_stresses(w.wing, w.node_data, w.beam, u, w_x, w_y, w_z, t_y)
        margins                       = compute_margins_of_safety(w.wing, w.node_data, w.beam, stresses, factor_of_safety, panel_efficiency, shear_buckling_coefficient)

        results[tag]                  = Data()
        results[tag].deflection       = np.column_stack((u[0::6], u[1::6], u[2::6]))
        results[tag].rotation         = np.column_stack((u[3::6], u[4::6], u[5::6]))
        results[tag].elastic_twist    = u[3::6] * np.sin(w.node_data.sweep_nodes) + u[4::6] * np.cos(w.node_data.sweep_nodes)
        results[tag].normal_stress    = stresses.normal_stress
        results[tag].shear_stress     = stresses.shear_stress
        results[tag].margin_of_safety = margins.margin_of_safety
        results[tag].strength_margin  = margins.strength_margin
        results[tag].buckling_margin  = margins.buckling.margin_of_safety
        results[tag].stresses         = stresses
        results[tag].margins          = margins
        results[tag].tip_deflection_ratio = np.linalg.norm(results[tag].deflection[-1]) / w.node_data.total_span
        results[tag].tip_departure_ratio  = np.linalg.norm(results[tag].deflection[-1] - model.reference[tag].deflection[-1]) / w.node_data.total_span
        if coupled:
            results[tag].CLift        = at_mach_and_alpha(w.CLift_reference) + feedback_at_mach_and_alpha(w.dCLift_deta) @ eta
        else:
            results[tag].CLift        = at_mach_and_alpha(w.CLift_rigid)
    results.divergence_determinant = np.linalg.det(system) if coupled else 1.0
    if model.linearized_about_undeformed_wing:
        within_shape_range         = max(results[tag].tip_deflection_ratio for tag in modeled) <= validated_tip_deflection_ratio
    else:
        within_shape_range         = max(results[tag].tip_departure_ratio for tag in modeled) <= validated_tip_departure_ratio
    results.within_validated_range = bool((results.divergence_determinant > 0) & within_shape_range)
    results.CLift_rigid = at_mach_and_alpha(model.CLift_rigid)
    results.CM_rigid    = at_mach_and_alpha(model.CM_rigid)
    if coupled:
        results.CLift   = at_mach_and_alpha(model.CLift_reference) + feedback_at_mach_and_alpha(model.dCLift_deta) @ eta
        results.CM      = at_mach_and_alpha(model.CM_reference)    + feedback_at_mach_and_alpha(model.dCM_deta)    @ eta
    else:
        results.CLift   = results.CLift_rigid
        results.CM      = results.CM_rigid

    if compute_induced_drag:
        # lift and side force coefficient of each lattice strip: rigid, and with the change due to the deformation
        cl_rigid = at_mach_and_alpha(model.strips.cl_rigid)
        cy_rigid = at_mach_and_alpha(model.strips.cy_rigid)
        results.CDrag_induced_rigid   = flexible_wing_induced_drag(model, None, cl_rigid, cy_rigid)
        results.sectional_CLift_rigid = cl_rigid
        results.sectional_CLift       = cl_rigid
        if coupled:
            cl = at_mach_and_alpha(model.strips.cl_reference) + feedback_at_mach_and_alpha(model.strips.dcl_deta) @ eta
            cy = at_mach_and_alpha(model.strips.cy_reference) + feedback_at_mach_and_alpha(model.strips.dcy_deta) @ eta
            results.CDrag_induced   = flexible_wing_induced_drag(model, results, cl, cy)
            results.sectional_CLift = cl
        else:
            results.CDrag_induced = results.CDrag_induced_rigid
    return results


def flexible_wing_induced_drag(model, results, strip_cl, strip_cy):
    """
    Induced drag coefficient of the vehicle from the Trefftz plane, with the strip loads of the model and the wake
    trace of the deformed lattice.

    Induced drag is quadratic in the circulation, so it is not a linear term in the station displacements as the
    lift is. The Trefftz-plane routine of the vortex lattice method is evaluated instead: its strip loads are those
    of the model, linear in the displacements, and its wake leaves from the stations of the lattice moved with the
    beams. With results None the lattice is the undeformed one, which with the rigid strip loads is the induced
    drag of the vortex lattice method itself.

    Assumptions:
    Those of compute_trefftz_plane_induced_drag. The strip loads are linear in the deformation.

    Source:
    Drela, M. and Youngren, H., "AVL 3.36 User Primer," MIT, 2017 (Trefftz plane)

    Inputs:
    model       static aeroelastic model of build_static_aeroelastic_model
    results     solution of solve_static_aeroelastic_model, with the deflection and rotation of each wing, or None
    strip_cl    lift coefficient of each lattice strip, on its chord times its width          [-]
    strip_cy    side force coefficient of each lattice strip                                  [-]

    Outputs:
    CDrag_induced   induced drag coefficient on the vehicle reference area                   [-]
    """
    VD = model.strips.jig_VD
    if results is not None:
        deformation = Data()
        for tag, w in model.wings.items():
            deformation[tag]                      = Data()
            deformation[tag].structural_node_data = w.node_data
            deformation[tag].deflection           = results[tag].deflection[None, :, :]
            deformation[tag].rotation             = results[tag].rotation[None, :, :]
        VD = deform_vortex_distribution(VD, model.vehicle, deformation, ti=0)
    trefftz = compute_trefftz_plane_induced_drag(VD, strip_cl[None, :], strip_cy[None, :], model.strips.chord[None, :], model.vehicle.reference_area)
    return trefftz.CDrag_induced[0, 0]


# ----------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------
def trim_static_aeroelastic_model(model, mach, dynamic_pressure, lift_coefficient, wing_tag='main_wing', load_factor=1.0, gravity=9.81,
                                  fuel_masses=None, coupled=True, minimum_angle_of_attack=-12.0*np.pi/180, maximum_angle_of_attack=30.0*np.pi/180,
                                  tolerance=1e-7, factor_of_safety=1.5, panel_efficiency=0.8, shear_buckling_coefficient=5.35):
    """
    Angle of attack at which the deformed wing carries a given lift coefficient, and the solution there.

    The wing carries the whole lift: the lift of the fuselage and the load of the tail are not included. The angle
    is found by Brent's method between the two bounds.

    Assumptions:
    The lift coefficient of the wing is monotonic in angle of attack between the bounds

    Source:
    Brent, R. P., Algorithms for Minimization without Derivatives, Prentice-Hall, 1973

    Inputs:
    model                   static aeroelastic model of build_static_aeroelastic_model
    mach, dynamic_pressure  flight condition                                                    [-, Pa]
    lift_coefficient        lift coefficient the wing carries, on the vehicle reference area    [-]
    wing_tag                wing that carries it                                                [-]
    load_factor, gravity, fuel_masses, coupled, factor_of_safety, panel_efficiency, shear_buckling_coefficient
                            as in solve_static_aeroelastic_model
    minimum_angle_of_attack, maximum_angle_of_attack   bounds of the search                     [rad]
    tolerance               tolerance on the angle of attack                                    [rad]

    Outputs:
    alpha                   angle of attack                                                     [rad]
    results                 solve_static_aeroelastic_model at alpha
    """
    def solve(alpha):
        return solve_static_aeroelastic_model(model, mach, dynamic_pressure, alpha, load_factor=load_factor, gravity=gravity, fuel_masses=fuel_masses,
                                              coupled=coupled, factor_of_safety=factor_of_safety, panel_efficiency=panel_efficiency,
                                              shear_buckling_coefficient=shear_buckling_coefficient)

    alpha = brentq(lambda a: solve(a)[wing_tag].CLift - lift_coefficient, minimum_angle_of_attack, maximum_angle_of_attack, xtol=tolerance)
    return alpha, solve(alpha)


def divergence_dynamic_pressure(model, mach, alpha=0.0):
    """
    Lowest dynamic pressure [Pa] at which the wings diverge, where (I - q S G) becomes singular, or infinity if
    there is none. This is the divergence eigenvalue problem of the MSC Nastran Aeroelastic Analysis User's Guide
    (2023.1, Eq. 2-145) on the station degrees of freedom.

    Inputs:
    model    static aeroelastic model of build_static_aeroelastic_model
    mach     Mach number, interpolated in the model's Mach table           [-]
    alpha    angle of attack of the aerodynamic feedback                    [rad]

    Outputs:
    q_D      divergence dynamic pressure                                    [Pa]
    """
    m_lo, m_hi, m_w = bracket(model.mach, mach, hold_ends=True)
    f_w             = feedback_weights(alpha, model.feedback_alpha)
    n_stations      = len(model.stations)
    S_G             = np.zeros((n_stations, n_stations))
    for k, (tag, station_k, component) in enumerate(model.stations):
        G_table   = model.wings[tag].G
        G_at_mach = (1 - m_w) * G_table[m_lo] + m_w * G_table[m_hi]
        dof       = 6 * model.wings[tag].station_nodes[station_k] + component
        S_G[k, :] = f_w @ G_at_mach[:, dof, :]
    eigenvalues = np.linalg.eigvals(S_G)
    positive    = eigenvalues.real[(np.abs(eigenvalues.imag) < 1e-9 * np.max(np.abs(eigenvalues))) & (eigenvalues.real > 0)]
    if len(positive) == 0:
        return np.inf
    return 1.0 / np.max(positive)


def feedback_weights(alpha, feedback_alpha):
    """Weights of the tables at each feedback angle of attack that give the Lagrange polynomial through them at
    alpha: linear interpolation with two angles, a parabola with three."""
    weights = np.ones(len(feedback_alpha))
    for i in range(len(feedback_alpha)):
        for j in range(len(feedback_alpha)):
            if j != i:
                weights[i] *= (alpha - feedback_alpha[j]) / (feedback_alpha[i] - feedback_alpha[j])
    return weights


def bracket(table, value, hold_ends):
    """Indices of the two table entries around value and the weight of the upper one."""
    if len(table) == 1:
        return 0, 0, 0.0
    hi     = int(np.clip(np.searchsorted(table, value), 1, len(table) - 1))
    lo     = hi - 1
    weight = float((value - table[lo]) / (table[hi] - table[lo]))
    if hold_ends:
        weight = float(np.clip(weight, 0.0, 1.0))
    return lo, hi, weight


def inertial_responses(wing, node_data, beam, masses, gravity):
    """
    Beam response at one g to the masses that do not change in flight (structure, ribs, point masses, masses
    spread along the wing box, empty tanks), and to one kilogram of fuel in each tank.
    """
    g = gravity

    def element_loads(w_z, point_pts, point_masses):
        zeros = np.zeros_like(node_data.Le)
        w_x, w_y, t_y = zeros, zeros, zeros
        if len(point_masses) > 0:
            loads               = np.column_stack((np.zeros((len(point_masses), 2)), -np.array(point_masses) * g))
            w_x, w_y, w_zp, t_y = point_loads_to_element_loads(wing, node_data, np.array(point_pts).reshape(-1, 3), loads)
            w_z                 = w_z + w_zp
        return np.array([w_x, w_y, w_z, t_y])

    # one kilogram of contents in each tank, on this half wing
    load_fuel  = {}
    tank_mass  = {}
    for (point, fuel_tag, mass, share, tank_tag) in masses.fuel_points:
        load_fuel[tank_tag] = element_loads(np.zeros_like(node_data.Le), [point], [share])
        tank_mass[tank_tag] = mass
    for (fuel_tag, mass, share, element_fraction, tank_tag) in masses.fuel_spread:
        load_fuel[tank_tag] = element_loads(-share * element_fraction / node_data.Le * g, [], [])
        tank_mass[tank_tag] = mass

    w_z_fixed = self_weight_load(wing, node_data, beam, g)
    for (mass, element_fraction) in masses.spread_masses:
        w_z_fixed = w_z_fixed - mass * element_fraction / node_data.Le * g
    load_fixed = element_loads(w_z_fixed, masses.point_pts, masses.point_masses)
    for tank_tag in load_fuel:
        load_fixed += tank_mass[tank_tag] * load_fuel[tank_tag]

    w_beam  = Data(beam=beam, node_data=node_data)
    u_fixed = beam_response(w_beam, load_fixed)
    u_fuel  = {tank_tag: beam_response(w_beam, load_fuel[tank_tag]) for tank_tag in load_fuel}
    return u_fixed, u_fuel, load_fixed, load_fuel


def beam_response(w, loads):
    """Nodal displacements of a wing's beam under element loads (w_x, w_y, w_z, t_y)."""
    return solve_beam(w.beam, nodal_force_vector(w.beam, w.node_data, loads[0], loads[1], loads[2], loads[3]))


def station_shapes(y_local, station_nodes):
    """
    Piecewise-linear shape of a unit twist at each station along the beam: one at its own station node, zero at
    its neighbours (and at the root), held constant outboard of the last station.
    """
    y_stations = np.concatenate(([y_local[0]], y_local[station_nodes]))
    shapes     = np.zeros((len(station_nodes), len(y_local)))
    for k in range(len(station_nodes)):
        values        = np.zeros(len(y_stations))
        values[k + 1] = 1.0
        shapes[k]     = np.interp(y_local, y_stations, values)
    return shapes


def deformed_mesh(jig_VD, vehicle, wings, reference, station_tag, station_k, component, step):
    """Vortex lattice mesh of the wings at the reference shape, with one degree of freedom at one station of one
    wing displaced from it by step."""
    deformation = Data()
    for tag, w in wings.items():
        deformation[tag]                      = Data()
        deformation[tag].structural_node_data = w.node_data
        deformation[tag].deflection           = reference[tag].deflection[None, :, :].copy()
        deformation[tag].rotation             = reference[tag].rotation[None, :, :].copy()
    shape = step * wings[station_tag].station_shapes[station_k]
    if component < 3:
        deformation[station_tag].deflection[0, :, component]   += shape
    else:
        deformation[station_tag].rotation[0, :, component - 3] += shape
    return deform_vortex_distribution(jig_VD, vehicle, deformation, ti=0)


def wing_lift_coefficient(results, vehicle, tag):
    """Lift coefficient of one wing on the vehicle's reference area. The vortex lattice method reports it on the
    wing's own reference area."""
    return results.CLift_wings[tag][0, 0] * vehicle.wings[tag].areas.reference / vehicle.reference_area


def aerodynamic_conditions(mach, alpha):
    """One symmetric flight condition for the vortex lattice method."""
    conditions                                 = RCAIDE.Framework.Mission.Common.Results()
    conditions.freestream.mach_number          = np.array([[mach]])
    conditions.freestream.velocity             = np.array([[mach * 340.0]])   # the loads are per unit dynamic pressure
    conditions.aerodynamics.angles.alpha       = np.array([[alpha]])
    conditions.aerodynamics.angles.beta        = np.array([[0.0]])
    conditions.static_stability.pitch_rate     = np.array([[0.0]])
    conditions.static_stability.roll_rate      = np.array([[0.0]])
    conditions.static_stability.yaw_rate       = np.array([[0.0]])
    return conditions


def aerodynamic_loads(mach, alpha, VD, aerodynamics_settings, vehicle, wings):
    """Element loads (w_x, w_y, w_z, t_y) on each wing's beam per unit dynamic pressure, from a vortex lattice solve
    on the mesh VD."""
    results = VLM(aerodynamic_conditions(mach, alpha), aerodynamics_settings, vehicle, VD=VD)
    VD      = results.VD

    panels_per_wing = VD.n_sw[0] * VD.n_cw[0]
    breaks          = np.concatenate(([0], np.cumsum(panels_per_wing)))
    vd_idx          = 0
    loads           = {}
    for wing in vehicle.wings.values():
        if wing.tag in wings:
            aero_pts, aero_loads = panel_forces(results, VD, 0, 0, int(breaks[vd_idx]), int(breaks[vd_idx + 1]), 1.0)
            loads[wing.tag]      = np.array(point_loads_to_element_loads(wing, wings[wing.tag].node_data, aero_pts, aero_loads))
        vd_idx += 2 if wing.xz_plane_symmetric else 1
    return loads, results
