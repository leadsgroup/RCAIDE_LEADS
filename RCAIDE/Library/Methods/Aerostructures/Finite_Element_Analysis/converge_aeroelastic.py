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

import numpy as np
import warnings

# ----------------------------------------------------------------------------------------------------------------------
#  converge_aeroelastic
# ----------------------------------------------------------------------------------------------------------------------
def converge_aeroelastic(conditions, settings, vehicle, aerostructural_analyses, jig_vd, tol, max_iter):
    """Iterates the VLM and FEA at one angle of attack and Mach number until the deflection converges.

    Assumptions:
    The rigid-wing solve is the starting point and is not part of the history

    Source:
    N/A

    Inputs:
    conditions               flight conditions of one case                 [-]
    settings                 VLM settings                                  [-]
    vehicle                  vehicle                                       [-]
    aerostructural_analyses  aerostructures analysis                       [-]
    jig_vd                   vortex distribution of the undeformed wing    [-]
    tol, max_iter            convergence tolerance and iteration limit     [-]

    Outputs:
    VLM_results              converged VLM results
    structural_results       converged FEA results, keyed by wing tag
    history                  largest deflection change over span at each iteration [-]
    """
    span = vehicle.reference_span

    # FEA returns conditions.aerostructures itself, so each result is copied to keep the previous iterate
    VLM_results        = VLM(conditions, settings, vehicle, precomputed_VD=jig_vd)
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
