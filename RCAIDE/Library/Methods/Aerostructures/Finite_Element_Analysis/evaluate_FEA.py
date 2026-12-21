# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/evaluate_FEA.py
#
# Created: Mar 2026, M. Clarke, S. Sharma

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORTS
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core                                                          import Data, array_namespace
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA              import FEA
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model import solve_static_aeroelastic_model, trim_static_aeroelastic_model
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM                  import VLM
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.control_surface_registry import CONTROL_SURFACE_TYPES
from RCAIDE.Library.Methods.Utilities                                                import Cubic_Spline_Blender

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  evaluate_surrogate
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_surrogate(state, settings, vehicle):
    """Query FEA surrogates to obtain wing deflections and aerodynamic coefficients.

    Args:
        state    : mission segment state (holds conditions and analyses)
        settings : analysis settings
        vehicle  : vehicle configuration

    Returns:
        None — results written directly to state.conditions
    """
    conditions     = state.conditions
    aerostructures = state.analyses.aerostructures

    sub_sur   = aerostructures.surrogates.subsonic
    sup_sur   = aerostructures.surrogates.supersonic
    trans_sur = aerostructures.surrogates.transonic

    AoA    = np.atleast_2d(conditions.aerodynamics.angles.alpha)
    Mach   = np.atleast_2d(conditions.freestream.mach_number)
    n_cpts = len(AoA)

    hsub_min = aerostructures.hsub_min
    hsub_max = aerostructures.hsub_max
    hsup_min = aerostructures.hsup_min
    hsup_max = aerostructures.hsup_max

    sub_trans_spline = Cubic_Spline_Blender(hsub_min, hsub_max)
    sup_trans_spline = Cubic_Spline_Blender(hsup_max, hsup_min)
    h_sub = lambda M: sub_trans_spline.compute(M)
    h_sup = lambda M: sup_trans_spline.compute(M)

    # Per-wing structural deflection and twist surrogates (3D: AoA × Mach × node_idx)
    for wing in vehicle.wings:
        if wing.tag not in sub_sur.deflection_w:
            continue
        n_nodes = sub_sur.deflection_w[wing.tag].grid[2].shape[0]

        conditions.aerostructures[wing.tag]               = Data()
        conditions.aerostructures[wing.tag].deflection    = np.zeros((n_cpts, n_nodes, 3))
        conditions.aerostructures[wing.tag].elastic_twist = np.zeros((n_cpts, n_nodes, 1))   # twist about the elastic axis (torsion)
        conditions.aerostructures[wing.tag].rotation      = np.zeros((n_cpts, n_nodes, 3))   # about global x, y, z; about y is the streamwise twist

        for ti in range(n_cpts):
            aoa_ti  = AoA[ti]
            mach_ti = Mach[ti]

            # Mission dynamic pressure for de-normalisation (surrogate stores δ/q_dyn)
            rho_ti = conditions.freestream.density[ti]
            V_ti   = conditions.freestream.velocity[ti]
            q_dyn_ti = 0.5 * rho_ti * V_ti**2

            # Build query array: one row per node, columns = (AoA, Mach, node_idx)
            node_pts = np.column_stack([
                np.full(n_nodes, aoa_ti),
                np.full(n_nodes, mach_ti),
                np.arange(n_nodes, dtype=float)
            ])

            conditions.aerostructures[wing.tag].deflection[ti, :, 0] = q_dyn_ti * blend_structural(
                sub_sur.deflection_u[wing.tag], trans_sur.deflection_u[wing.tag],
                sup_sur.deflection_u[wing.tag], h_sub, h_sup, mach_ti, node_pts)
            conditions.aerostructures[wing.tag].deflection[ti, :, 1] = q_dyn_ti * blend_structural(
                sub_sur.deflection_v[wing.tag], trans_sur.deflection_v[wing.tag],
                sup_sur.deflection_v[wing.tag], h_sub, h_sup, mach_ti, node_pts)
            conditions.aerostructures[wing.tag].deflection[ti, :, 2] = q_dyn_ti * blend_structural(
                sub_sur.deflection_w[wing.tag], trans_sur.deflection_w[wing.tag],
                sup_sur.deflection_w[wing.tag], h_sub, h_sup, mach_ti, node_pts)
            conditions.aerostructures[wing.tag].elastic_twist[ti, :, 0] = q_dyn_ti * blend_structural(
                sub_sur.elastic_twist[wing.tag], trans_sur.elastic_twist[wing.tag],
                sup_sur.elastic_twist[wing.tag], h_sub, h_sup, mach_ti, node_pts)

            for axis, field in ((0, 'rotation_x'), (1, 'rotation_y'), (2, 'rotation_z')):
                conditions.aerostructures[wing.tag].rotation[ti, :, axis] = q_dyn_ti * blend_structural(
                    sub_sur[field][wing.tag], trans_sur[field][wing.tag],
                    sup_sur[field][wing.tag], h_sub, h_sup, mach_ti, node_pts)

            # Control-surface correction, same pattern as evaluate_VLM.py.
            mach_node_pts = node_pts[:, 1:]  # (Mach, node_idx), no AoA axis
            for cls, letter, name, channel, flag, deflection_attr in CONTROL_SURFACE_TYPES:
                cs_conditions = getattr(conditions.control_surfaces, name, None)
                if cs_conditions is None:
                    continue
                deflection = float(getattr(cs_conditions, deflection_attr)[ti, 0])
                if deflection == 0.0:
                    continue

                for axis, field in ((0, 'ddeflection_u_ddelta_'), (1, 'ddeflection_v_ddelta_'), (2, 'ddeflection_w_ddelta_')):
                    key   = field + letter
                    sub_d = getattr(sub_sur, key, None)
                    if sub_d is None or wing.tag not in sub_d:
                        continue
                    trans_d = getattr(trans_sur, key, None)
                    sup_d   = getattr(sup_sur,   key, None)
                    conditions.aerostructures[wing.tag].deflection[ti, :, axis] += q_dyn_ti * deflection * blend_structural(
                        sub_d[wing.tag],
                        trans_d[wing.tag] if trans_d is not None and wing.tag in trans_d else None,
                        sup_d[wing.tag]   if sup_d   is not None and wing.tag in sup_d   else None,
                        h_sub, h_sup, mach_ti, mach_node_pts)

                for axis, field in ((0, 'drotation_x_ddelta_'), (1, 'drotation_y_ddelta_'), (2, 'drotation_z_ddelta_')):
                    key   = field + letter
                    sub_d = getattr(sub_sur, key, None)
                    if sub_d is None or wing.tag not in sub_d:
                        continue
                    trans_d = getattr(trans_sur, key, None)
                    sup_d   = getattr(sup_sur,   key, None)
                    conditions.aerostructures[wing.tag].rotation[ti, :, axis] += q_dyn_ti * deflection * blend_structural(
                        sub_d[wing.tag],
                        trans_d[wing.tag] if trans_d is not None and wing.tag in trans_d else None,
                        sup_d[wing.tag]   if sup_d   is not None and wing.tag in sup_d   else None,
                        h_sub, h_sup, mach_ti, mach_node_pts)

                key_twist   = 'delastic_twist_ddelta_' + letter
                sub_twist   = getattr(sub_sur, key_twist, None)
                if sub_twist is not None and wing.tag in sub_twist:
                    trans_twist = getattr(trans_sur, key_twist, None)
                    sup_twist   = getattr(sup_sur,   key_twist, None)
                    conditions.aerostructures[wing.tag].elastic_twist[ti, :, 0] += q_dyn_ti * deflection * blend_structural(
                        sub_twist[wing.tag],
                        trans_twist[wing.tag] if trans_twist is not None and wing.tag in trans_twist else None,
                        sup_twist[wing.tag]   if sup_twist   is not None and wing.tag in sup_twist   else None,
                        h_sub, h_sup, mach_ti, mach_node_pts)
    return


# ----------------------------------------------------------------------------------------------------------------------
#  evaluate_no_surrogate
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_no_surrogate(state, settings, vehicle):
    """Evaluate aerostructural response directly by calling VLM then FEA.

    The vortex lattice is solved with the settings of the aerodynamics analysis of the segment, and the beam
    with the loads on that lattice.

    Args:
        state    : mission segment state
        settings : aerostructures analysis settings
        vehicle  : vehicle configuration

    Returns:
        None — results written directly to state.conditions
    """
    conditions = state.conditions

    # on NumPy the lattice and the beam model find their structure from the vehicle as it is now; on JAX they take
    # the layouts of the analyses
    aerodynamics = state.analyses.aerodynamics
    xp           = array_namespace(conditions.aerodynamics.angles.alpha, conditions.freestream.velocity)
    traced       = xp is not np
    VLM_results  = VLM(conditions, aerodynamics.settings, vehicle, layouts=aerodynamics.lattice_layouts if traced else None)

    conditions.aerostructures = FEA(conditions, VLM_results, VLM_results.VD, settings, vehicle, state.analyses.aerostructures.structure_layouts if traced else None)
    return


# ----------------------------------------------------------------------------------------------------------------------
#  evaluate_reduced_order_model
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_reduced_order_model(state, settings, vehicle):
    """Structural response at each control point of a mission segment from the static aeroelastic reduced-order model.

    The model built at initialization is solved at each control point with its Mach number, dynamic pressure and
    gravity, the fuel in each tank, and the coupling of the settings. With settings.reduced_order_model
    trim_to_mission_lift, the angle of attack is the one at which the deformed main wing carries the lift coefficient
    of the mission (see trim_static_aeroelastic_model); otherwise it is the mission's. With attitude_load_factor,
    the inertial load factor is the cosine of the pitch attitude, cos(gamma + alpha), with the flight path angle
    gamma of the inertial velocity and the mission's angle of attack; otherwise it is settings.load_factor.

    When the mission flies the flexible wing ('coupled' with use_flexible_wing_aerodynamics), the model is solved at
    the mission's angle of attack, since the mission then trims the flexible aircraft itself, and the increments of
    the deformed wing over the rigid wing are stored for the aerodynamic evaluation: lift, pitching moment and
    induced drag, and their slopes with the angle of attack from a central difference at fixed load factor.

    Assumptions:
    With trim_to_mission_lift the main wing carries the whole lift of the mission; the model is linear in the
    deformation (see solve_static_aeroelastic_model for the range in which it is validated)

    Source:
    MSC Nastran Aeroelastic Analysis User's Guide, 2023.1, Eq. 2-109

    Inputs:
    state      mission segment state, with conditions and analyses.aerostructures.static_aeroelastic_model
    settings   aerostructures settings (load_factor, aeroelastic_coupling, factor_of_safety, ...)
    vehicle    vehicle configuration

    Outputs:
    conditions.aerostructures, one Data by wing tag with, at each control point, deflection and rotation
    (n_cpts, n_nodes, 3; rotation about y is the streamwise twist), elastic_twist (n_cpts, n_nodes, 1; the twist about
    the elastic axis), normal_stress, shear_stress, margin_of_safety,
    strength_margin and buckling_margin (n_cpts, n_elements), tip_deflection_ratio (n_cpts, 1) and
    structural_node_data, and angle_of_attack, load_factor, divergence_determinant and within_validated_range
    (n_cpts, 1) of the model, and when the mission flies the flexible wing, flexible_wing with lift, moment,
    induced_drag, lift_alpha, moment_alpha and induced_drag_alpha (n_cpts, 1) and spanwise_lift (n_cpts, n_strips),
    deformed minus rigid
    """
    conditions = state.conditions
    model      = state.analyses.aerostructures.static_aeroelastic_model
    coupled    = settings.aeroelastic_coupling == 'coupled'
    flexible   = coupled and settings.use_flexible_wing_aerodynamics
    n_cpts     = len(conditions.aerodynamics.angles.alpha)

    # the fuel in each tank at each control point
    fuel_tanks = [tag for tag in conditions.energy.sources.keys() if 'fuel_mass' in conditions.energy.sources[tag]] if 'energy' in conditions and 'sources' in conditions.energy else []

    results = Data()
    for tag, wing in model.wings.items():
        n_nodes, n_elements                    = len(wing.node_data.Y_nodes), len(wing.node_data.Le)
        results[tag]                           = Data()
        results[tag].structural_node_data      = wing.node_data
        results[tag].deflection                = np.zeros((n_cpts, n_nodes, 3))
        results[tag].rotation                  = np.zeros((n_cpts, n_nodes, 3))
        results[tag].elastic_twist             = np.zeros((n_cpts, n_nodes, 1))
        results[tag].tip_deflection_ratio      = np.zeros((n_cpts, 1))
        for field in ('normal_stress', 'shear_stress', 'margin_of_safety', 'strength_margin', 'buckling_margin'):
            results[tag][field]                = np.zeros((n_cpts, n_elements))
    results.angle_of_attack                    = np.zeros((n_cpts, 1))
    results.load_factor                        = np.zeros((n_cpts, 1))
    results.divergence_determinant             = np.zeros((n_cpts, 1))
    results.within_validated_range             = np.zeros((n_cpts, 1), dtype=bool)
    if flexible:
        step                                   = state.analyses.aerodynamics.training.reference_angle_perturbation
        results.flexible_wing                  = Data()
        for field in ('lift', 'moment', 'induced_drag', 'lift_alpha', 'moment_alpha', 'induced_drag_alpha'):
            results.flexible_wing[field]       = np.zeros((n_cpts, 1))
        results.flexible_wing.spanwise_lift    = np.zeros((n_cpts, len(model.strips.chord)))

    rom = settings.reduced_order_model
    for i in range(n_cpts):
        fuel_masses = {tank: conditions.energy.sources[tank].fuel_mass[i, 0] for tank in fuel_tanks}
        mach, q, g  = conditions.freestream.mach_number[i, 0], conditions.freestream.dynamic_pressure[i, 0], conditions.freestream.gravity[i, 0]
        alpha       = conditions.aerodynamics.angles.alpha[i, 0]
        load_factor = settings.load_factor
        if rom.attitude_load_factor:
            velocity    = conditions.frames.inertial.velocity_vector[i]                 # z is down
            load_factor = np.cos(np.arctan2(-velocity[2], velocity[0]) + alpha)
        condition   = dict(load_factor=load_factor, gravity=g, fuel_masses=fuel_masses, coupled=coupled, factor_of_safety=settings.factor_of_safety,
                           panel_efficiency=settings.stiffened_panel_efficiency, shear_buckling_coefficient=settings.web_shear_buckling_coefficient)
        if flexible:
            solution = solve_static_aeroelastic_model(model, mach, q, alpha, compute_induced_drag=True, **condition)
            above    = solve_static_aeroelastic_model(model, mach, q, alpha + step, compute_induced_drag=True, **condition)
            below    = solve_static_aeroelastic_model(model, mach, q, alpha - step, compute_induced_drag=True, **condition)
            for field, deformed, rigid in (('lift', 'CLift', 'CLift_rigid'), ('moment', 'CM', 'CM_rigid'), ('induced_drag', 'CDrag_induced', 'CDrag_induced_rigid')):
                results.flexible_wing[field][i]            = solution[deformed] - solution[rigid]
                results.flexible_wing[field + '_alpha'][i] = ((above[deformed] - above[rigid]) - (below[deformed] - below[rigid])) / (2 * step)
            results.flexible_wing.spanwise_lift[i]         = solution.sectional_CLift - solution.sectional_CLift_rigid
        elif rom.trim_to_mission_lift:
            alpha, solution = trim_static_aeroelastic_model(model, mach, q, conditions.aerodynamics.coefficients.lift.total[i, 0], **condition)
        else:
            solution = solve_static_aeroelastic_model(model, mach, q, alpha, **condition)
        results.angle_of_attack[i] = alpha
        results.load_factor[i]     = load_factor
        for tag in model.wings.keys():
            results[tag].deflection[i]           = solution[tag].deflection
            results[tag].rotation[i]             = solution[tag].rotation
            results[tag].elastic_twist[i, :, 0]  = solution[tag].elastic_twist
            results[tag].tip_deflection_ratio[i] = solution[tag].tip_deflection_ratio
            for field in ('normal_stress', 'shear_stress', 'margin_of_safety', 'strength_margin', 'buckling_margin'):
                results[tag][field][i]           = solution[tag][field]
        results.divergence_determinant[i]        = solution.divergence_determinant
        results.within_validated_range[i]        = solution.within_validated_range

    conditions.aerostructures = results
    return


# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def blend(sub_sur, trans_sur, sup_sur, h_sub, h_sup, Mach, pts):
    """Cubic-spline Mach blending for a scalar 2D surrogate (AoA × Mach)."""
    sub_val = np.atleast_1d(sub_sur(pts))
    if trans_sur is None and sup_sur is None:
        return h_sub(Mach) * sub_val
    trans_val = np.atleast_1d(trans_sur(pts))
    sup_val   = np.atleast_1d(sup_sur(pts))
    return (h_sub(Mach) * sub_val
            + (1 - h_sub(Mach) - h_sup(Mach)) * trans_val
            + h_sup(Mach) * sup_val)


def blend_structural(sub_sur, trans_sur, sup_sur, h_sub, h_sup, mach_scalar, pts):
    """Cubic-spline Mach blending for a 3D structural surrogate (AoA × Mach × node)."""
    sub_val = sub_sur(pts)
    if trans_sur is None and sup_sur is None:
        return h_sub(mach_scalar) * sub_val
    trans_val = trans_sur(pts)
    sup_val   = sup_sur(pts)
    return (h_sub(mach_scalar) * sub_val
            + (1 - h_sub(mach_scalar) - h_sup(mach_scalar)) * trans_val
            + h_sup(mach_scalar) * sup_val)
