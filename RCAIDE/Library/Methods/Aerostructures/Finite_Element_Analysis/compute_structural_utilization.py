# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_structural_utilization.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Data, array_namespace

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  compute_structural_utilization
# ----------------------------------------------------------------------------------------------------------------------
def compute_structural_utilization(wing, beam, stresses, buckling, factor_of_safety=1.5, sharpness=100.):
    """
    One smooth measure of how close a wing box is to its strength and buckling limits, for a gradient-based
    optimizer: the structure is within its limits where the utilization is at or below one.

    A utilization is a stress over its allowable. Every strength and buckling criterion of
    compute_margins_of_safety and compute_buckling_margins is written as utilizations that are linear in the
    stresses, at every element:

        tension      sigma f / F_tu  and  sigma / F_ty                        at the four corners
        compression  -sigma f / sigma_cr  and  -sigma f / F_cy                at the corners of each skin
        shear        tau f / F_su  and  tau / F_sy                            in the two webs and the two skins
        web buckling tau f / tau_cr                                           in the two webs

    with f the factor of safety. A stress of the other sign gives a negative utilization, which never governs, so no
    maximum with zero is taken. The shear stress of a wall is the sum of the magnitudes of its torsion and shear-force
    parts; each of the four sign combinations of the two parts is a utilization, and the largest is that sum.

    The largest of them all is 1 / (1 + smallest margin of safety). It has a kink wherever the governing criterion
    or element changes, so they are aggregated with the Kreisselmeier-Steinhauser function

        KS(u) = u_max + ln( sum exp( rho (u_i - u_max) ) ) / rho ,

    which is smooth and lies between u_max and u_max + ln(N) / rho for N utilizations: it never reports a structure
    as safer than it is.

    Assumptions:
        The sharpness rho = 100 is a convention, the default of the aggregation functions of OpenMDAO and GEMSEO; it
        is not derived for this problem. A larger value follows the maximum more closely and is harder for an
        optimizer.

    Source:
        Kreisselmeier, G., and Steinhauser, R., "Systematic Control Design by Optimizing a Vector Performance
        Index," IFAC Proceedings Volumes, Vol. 12, No. 7, 1979, pp. 113-117.

    Args:
        wing             : wing, with structural.material
        beam             : beam model of the wing (see assemble_beam)
        stresses         : stresses of the elements (see recover_stresses)
        buckling         : buckling stresses of the elements (see compute_buckling_margins)
        factor_of_safety : ultimate load over the load of the stresses
        sharpness        : rho of the aggregation

    Returns:
        Data with
          utilization         : aggregate of every criterion at every element, shape (1,)
          largest_utilization : the largest of them, which the aggregate bounds from above, shape (1,)
    """
    material = wing.structural.material
    gauges   = beam.section.gauges
    corner   = stresses.corner_stress
    xp       = array_namespace(corner, stresses.torsion_shear_flow, gauges.top_skin, gauges.front_web)
    f        = factor_of_safety

    compressive_yield = material.yield_compressive_strength
    if compressive_yield is None:
        compressive_yield = material.yield_tensile_strength

    # normal stress at the four corners: upper front, upper rear, lower front, lower rear
    skin_buckling = xp.stack((buckling.upper_skin_buckling_stress, buckling.upper_skin_buckling_stress,
                              buckling.lower_skin_buckling_stress, buckling.lower_skin_buckling_stress), axis=1)
    utilizations  = [corner * f / material.ultimate_tensile_strength,
                     corner / material.yield_tensile_strength,
                     -corner * f / skin_buckling,
                     -corner * f / compressive_yield]

    # shear in each wall: its torsion part with either sign, plus its shear-force part with either sign
    walls = [(gauges.front_web,   stresses.vertical_web_shear,   buckling.front_web_buckling_stress),
             (gauges.rear_web,    stresses.vertical_web_shear,   buckling.rear_web_buckling_stress),
             (gauges.top_skin,    stresses.chordwise_skin_shear, None),
             (gauges.bottom_skin, stresses.chordwise_skin_shear, None)]
    for thickness, force_shear, buckling_stress in walls:
        torsion_shear = stresses.torsion_shear_flow / thickness
        shear         = xp.stack((torsion_shear + force_shear, torsion_shear - force_shear, -torsion_shear + force_shear, -torsion_shear - force_shear), axis=1)
        utilizations.append(shear * f / material.ultimate_shear_strength)
        utilizations.append(shear / material.yield_shear_strength)
        if buckling_stress is not None:
            utilizations.append(shear * f / buckling_stress[:, None])

    every   = xp.concatenate([xp.ravel(utilization) for utilization in utilizations])
    largest = xp.max(every)

    result                     = Data()
    result.utilization         = (largest + xp.log(xp.sum(xp.exp(sharpness * (every - largest)))) / sharpness)[None]
    result.largest_utilization = largest[None]
    return result
