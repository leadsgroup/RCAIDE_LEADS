# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/converge_aeroelastic.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core                                                    import Data
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM            import VLM
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA        import FEA
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing import deform_vortex_distribution
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution import generate_vortex_distribution

import numpy as np
import warnings

# ----------------------------------------------------------------------------------------------------------------------
#  converge_aeroelastic
# ----------------------------------------------------------------------------------------------------------------------
def converge_aeroelastic(conditions, settings, vehicle, aerostructural_analyses, jig_vd, tol, max_iter, initial_structural_results=None):
    """Iterates the VLM and FEA at one angle of attack and Mach number until the deflection converges.

    The iteration is a fixed point: the lattice is solved on the mesh moved with the beams, the beams under the
    loads of that lattice, until the deflection stops changing. Its solution does not depend on where it starts, so
    it may start from the deformed shape of a nearby condition (initial_structural_results), which takes fewer
    iterations than starting from the rigid wing.

    Assumptions:
    The starting solve is not part of the history

    Source:
    N/A

    Inputs:
    conditions               flight conditions of one case                 [-]
    settings                 VLM settings                                  [-]
    vehicle                  vehicle                                       [-]
    aerostructural_analyses  aerostructures analysis                       [-]
    jig_vd                   vortex distribution of the undeformed wing    [-]
    tol, max_iter            convergence tolerance and iteration limit     [-]
    initial_structural_results  FEA results of a nearby condition to start from, or None to start from the rigid wing

    Outputs:
    VLM_results              converged VLM results
    structural_results       converged FEA results, keyed by wing tag
    history                  largest deflection change over span at each iteration [-]
    """
    span = vehicle.reference_span

    # FEA returns conditions.aerostructures itself, so each result is copied to keep the previous iterate
    if initial_structural_results is None:
        VLM_results    = VLM(conditions, settings, vehicle, precomputed_VD=jig_vd)
    else:
        VLM_results    = VLM(conditions, settings, vehicle, precomputed_VD=deform_vortex_distribution(jig_vd, vehicle, initial_structural_results, ti=0))
    structural_results = Data(FEA(conditions, VLM_results, VLM_results.VD,
                                   aerostructural_analyses.settings, vehicle))

    history = []
    for it in range(max_iter):
        VD_deformed             = deform_vortex_distribution(jig_vd, vehicle, structural_results, ti=0)
        VLM_results_new         = VLM(conditions, settings, vehicle, precomputed_VD=VD_deformed)
        structural_results_new  = Data(FEA(conditions, VLM_results_new, VLM_results_new.VD,
                                            aerostructural_analyses.settings, vehicle))

        delta = 0.0
        for wing_tag in structural_results_new.keys():
            d_old = structural_results[wing_tag].deflection
            d_new = structural_results_new[wing_tag].deflection
            delta = max(delta, float(np.max(np.abs(d_new - d_old))) / span)
        history.append(delta)

        VLM_results, structural_results = VLM_results_new, structural_results_new
        if delta < tol:
            break
    else:
        if max_iter > 0:
            warnings.warn(f'the coupled aeroelastic iteration stopped at its limit of {max_iter} iterations without converging: '
                          f'the last change in deflection over span is {delta:.1e}, above the tolerance of {tol:.0e}')

    return VLM_results, structural_results, np.array(history)


# ----------------------------------------------------------------------------------------------------------------------
#  converge_aeroelastic_at_control_points
# ----------------------------------------------------------------------------------------------------------------------
def converge_aeroelastic_at_control_points(aerodynamic_conditions, settings, vehicle, aerostructural_analyses, mass_conditions,
                                           tolerance=1e-8, maximum_iterations=100):
    """Vortex lattice and beam results on the converged deformed wings at each control point.

    Each control point is converged on its own with converge_aeroelastic, since each has its own deformed mesh.
    The beams carry the masses of mass_conditions, which may differ from aerodynamic_conditions when those are a
    perturbation of the flight condition (a stability derivative) that holds no masses.

    Assumptions:
    A control point that does not converge within maximum_iterations returns its last iterate and is flagged in
    convergence.converged; nothing is raised

    Source:
    N/A

    Inputs:
    aerodynamic_conditions   conditions of the lattice at n control points: freestream, angles, rates, energy    [-]
    settings                 vortex lattice settings                                                             [-]
    vehicle                  vehicle, with the control surface deflections to solve at                           [-]
    aerostructural_analyses  aerostructures analysis                                                             [-]
    mass_conditions          conditions holding weights.components.mass at the same n control points             [-]
    tolerance                largest change of deflection over span between iterations                           [-]
    maximum_iterations       iteration limit                                                                     [-]

    Outputs:
    VLM_results              vortex lattice results on the deformed wings, stacked over the control points
    structural_results       beam results by wing tag, stacked over the control points
    convergence.converged    True where the iteration converged                                 (n_cpts, 1)
    convergence.iterations   iterations taken                                                    (n_cpts, 1)
    convergence.delta        change of deflection over span at each iteration, NaN-padded        (n_cpts, maximum_iterations)
    """
    number_of_control_points = len(aerodynamic_conditions.aerodynamics.angles.alpha)
    convergence              = Data()
    convergence.converged    = np.zeros((number_of_control_points, 1), dtype=bool)
    convergence.iterations   = np.zeros((number_of_control_points, 1), dtype=int)
    convergence.delta        = np.full((number_of_control_points, maximum_iterations), np.nan)

    lattice_rows   = []
    structure_rows = []
    jig_VD         = None
    for i in range(number_of_control_points):
        conditions = control_point_conditions(aerodynamic_conditions, i, number_of_control_points)

        # the beams carry the masses on board
        conditions.weights        = control_point_conditions(mass_conditions.weights, i, number_of_control_points)
        conditions.aerostructures = Data()

        # the undeformed mesh does not depend on the control point
        if jig_VD is None:
            jig_VD = generate_vortex_distribution(conditions, settings, vehicle)

        lattice, structure, history = converge_aeroelastic(conditions, settings, vehicle, aerostructural_analyses, jig_VD, tolerance, maximum_iterations)
        convergence.converged[i, 0]         = history[-1] < tolerance
        convergence.iterations[i, 0]        = len(history)
        convergence.delta[i, :len(history)] = history
        lattice_rows.append(lattice)
        structure_rows.append(structure)

    return stack_control_points(lattice_rows), stack_control_points(structure_rows), convergence


# ----------------------------------------------------------------------------------------------------------------------
#  control_point_conditions
# ----------------------------------------------------------------------------------------------------------------------
def control_point_conditions(conditions, i, number_of_control_points):
    """The conditions of control point i alone: every array with one row for each control point keeps row i, and
    everything else is kept as it is."""
    single = Data()
    for key, value in conditions.items():
        if isinstance(value, dict):
            single[key] = control_point_conditions(value, i, number_of_control_points)
        elif isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == number_of_control_points:
            single[key] = value[i:i + 1]
        else:
            single[key] = value
    return single


# ----------------------------------------------------------------------------------------------------------------------
#  stack_control_points
# ----------------------------------------------------------------------------------------------------------------------
def stack_control_points(rows):
    """Results of single control points joined into one set with a row for each: arrays with one row are stacked,
    and everything else (the mesh, the beam nodes) is that of the first control point."""
    stacked = Data()
    for key, value in rows[0].items():
        if isinstance(value, dict):
            stacked[key] = stack_control_points([row[key] for row in rows])
        elif isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == 1:
            stacked[key] = np.concatenate([row[key] for row in rows], axis=0)
        else:
            stacked[key] = value
    return stacked

