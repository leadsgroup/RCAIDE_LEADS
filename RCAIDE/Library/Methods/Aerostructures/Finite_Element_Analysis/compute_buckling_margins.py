# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_buckling_margins.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core import Data, array_namespace
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_rib_layout import compute_rib_layout

import numpy as np

# ----------------------------------------------------------------------
#  compute_buckling_margins
# ----------------------------------------------------------------------
def compute_buckling_margins(wing, node_data, beam, stresses, factor_of_safety=1.5, panel_efficiency=0.8, shear_buckling_coefficient=5.35):
    """
    Buckling stresses and margins of safety of the skins in compression and of the spar webs in shear, for each
    element of a wing's beam model. The margins are taken at ultimate load, which is the load of the stresses
    times the factor of safety.

    Skins. A skin and its stringers form a stiffened panel that spans the rib pitch L. The stress such a panel can
    carry under a compressive load per unit width P is F sqrt(P E / L), with F the efficiency of the panel. Since
    P = sigma t, with t the thickness of the skin and the smeared stringers together, the panel buckles at the stress

        sigma_cr = F^2 E t / L .

    The stress in a skin is also kept at or below the compressive yield strength of the material.

    Webs. Each web is a flat plate between two ribs and the two skins, with simply supported edges, which buckles
    in shear at

        tau_cr = k_s pi^2 E / (12 (1 - nu^2)) (t / b)^2 ,

    with b its shorter side and k_s the coefficient of a long plate. A plate that is not long buckles at a higher
    stress, so this is conservative.

    Assumptions:
        The stringers are proportioned so that the panel reaches the efficiency F, which is close to the best that
        practical panels achieve; no stringer dimensions are needed. The largest compressive stress of a skin is
        taken over its whole width. The fall of the buckling stress as the material approaches yield is replaced
        by the limit at the compressive yield strength. The webs carry no stiffeners between the ribs.

    Source:
        Torenbeek, E., "Development and Application of a Comprehensive, Design-Sensitive Weight Prediction Method
        for Wing Structures of Transport Category Aircraft," Delft University of Technology, Report LR-693, 1992,
        Eq. 72: efficiency of about 0.8 for Z-stringers and 0.9 for hat-stringers.

        Gerard, G., and Becker, H., "Handbook of Structural Stability, Part I: Buckling of Flat Plates," NACA TN
        3781, 1957, Eq. 28 and Fig. 23: k_s = 5.35 for a long plate with simply supported edges.

    Args:
        wing                       : wing, with structural.material and structural.rib.spacing (see compute_rib_layout)
        node_data                  : discretization of the wing (see discretize_wing)
        beam                       : beam model of the wing (see assemble_beam)
        stresses                   : stresses of the elements (see recover_stresses)
        factor_of_safety           : ultimate load over the load of the stresses
        panel_efficiency           : efficiency F of the stiffened skin panels
        shear_buckling_coefficient : k_s of the webs

    Returns:
        Data with, for each element,
          upper_skin_buckling_stress, lower_skin_buckling_stress : stress at which each stiffened skin buckles [Pa]
          front_web_buckling_stress, rear_web_buckling_stress     : shear stress at which each web buckles [Pa]
          upper_skin_margin, lower_skin_margin                   : compression allowable over compression at ultimate load, minus one
          upper_skin_margin_in_buckling, lower_skin_margin_in_buckling : the same against the buckling stress alone
          front_web_margin, rear_web_margin                      : buckling stress over shear at ultimate load, minus one
          margin_of_safety                                       : smallest of the four
    """
    structure = wing.structural
    material  = structure.material
    section   = beam.section
    gauges    = section.gauges
    E         = material.youngs_modulus
    nu        = material.poissons_ratio
    rib_pitch = compute_rib_layout(wing, node_data).pitch

    compressive_yield = material.yield_compressive_strength
    if compressive_yield is None:
        compressive_yield = material.yield_tensile_strength

    xp       = array_namespace(stresses.upper_skin_compression, stresses.front_web_shear, gauges.top_skin, gauges.front_web)
    buckling = Data()

    # stiffened skin panels between ribs
    buckling.upper_skin_buckling_stress = panel_efficiency**2 * E * (gauges.top_skin + gauges.top_stringer) / rib_pitch
    buckling.lower_skin_buckling_stress = panel_efficiency**2 * E * (gauges.bottom_skin + gauges.bottom_stringer) / rib_pitch
    upper_allowable = xp.minimum(buckling.upper_skin_buckling_stress, compressive_yield)
    lower_allowable = xp.minimum(buckling.lower_skin_buckling_stress, compressive_yield)
    upper_compression = factor_of_safety * xp.maximum(stresses.upper_skin_compression, 1e-6)
    lower_compression = factor_of_safety * xp.maximum(stresses.lower_skin_compression, 1e-6)
    buckling.upper_skin_margin = upper_allowable / upper_compression - 1.0
    buckling.lower_skin_margin = lower_allowable / lower_compression - 1.0
    buckling.upper_skin_margin_in_buckling = buckling.upper_skin_buckling_stress / upper_compression - 1.0
    buckling.lower_skin_margin_in_buckling = buckling.lower_skin_buckling_stress / lower_compression - 1.0

    # web panels between ribs
    plate_stiffness = shear_buckling_coefficient * np.pi**2 * E / (12.0 * (1.0 - nu**2))
    buckling.front_web_buckling_stress = plate_stiffness * (gauges.front_web / xp.minimum(section.front_spar.web_height, rib_pitch))**2
    buckling.rear_web_buckling_stress  = plate_stiffness * (gauges.rear_web  / xp.minimum(section.rear_spar.web_height,  rib_pitch))**2
    buckling.front_web_margin = buckling.front_web_buckling_stress / (factor_of_safety * xp.maximum(stresses.front_web_shear, 1e-6)) - 1.0
    buckling.rear_web_margin  = buckling.rear_web_buckling_stress  / (factor_of_safety * xp.maximum(stresses.rear_web_shear,  1e-6)) - 1.0

    buckling.margin_of_safety = xp.minimum(xp.minimum(buckling.upper_skin_margin, buckling.lower_skin_margin),
                                           xp.minimum(buckling.front_web_margin, buckling.rear_web_margin))
    return buckling
