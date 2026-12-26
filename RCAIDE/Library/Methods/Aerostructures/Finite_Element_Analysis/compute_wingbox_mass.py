# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_wingbox_mass.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core import Data, array_namespace
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_rib_layout import compute_rib_mass_distribution
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_properties import compute_wingbox_properties
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing import discretize_wing

import numpy as np

# ----------------------------------------------------------------------
#  compute_wingbox_mass
# ----------------------------------------------------------------------
def compute_wingbox_mass(wing, node_data, beam):
    """
    Mass of the wing box of a wing's beam model, by part. A wing that is symmetric about the xz plane is counted
    on both sides.

    The skins, the stringers smeared into them and the spars are the material of the beam's cross-section. A rib is
    a plate that fills the wing box section where it stands; the ribs are smeared along the beam at the rib spacing
    (see compute_rib_mass_distribution).

    Assumptions:
        The ribs have one thickness and one spacing, with one at the root and one at the tip. Joints, fasteners and everything outside the
        wing box (leading and trailing edges, control surfaces, high-lift devices) are not part of the wing box.

    Source:
        None

    Args:
        wing      : wing, with structural.material, structural.rib.thickness and structural.rib.spacing
        node_data : discretization of the wing (see discretize_wing)
        beam      : beam model of the wing (see assemble_beam)

    Returns:
        Data with the mass [kg] of the skins, stringers, spars and ribs, and their total
    """
    structure = wing.structural
    density   = structure.material.density
    section   = beam.section
    gauges    = section.gauges
    length    = node_data.Le
    sides     = 2.0 if wing.xz_plane_symmetric else 1.0

    skin_area     = section.upper_skin.length * gauges.top_skin + section.lower_skin.length * gauges.bottom_skin
    stringer_area = section.upper_skin.length * gauges.top_stringer + section.lower_skin.length * gauges.bottom_stringer
    spar_area     = beam.A - skin_area - stringer_area
    rib_masses    = compute_rib_mass_distribution(wing, node_data, beam.enclosed_area)

    mass           = Data()
    xp             = array_namespace(skin_area, stringer_area, spar_area, length, rib_masses)
    mass.skins     = sides * density * xp.sum(skin_area * length)
    mass.stringers = sides * density * xp.sum(stringer_area * length)
    mass.spars     = sides * density * xp.sum(spar_area * length)
    mass.ribs      = sides * xp.sum(rib_masses)
    mass.total     = mass.skins + mass.stringers + mass.spars + mass.ribs
    return mass


# ----------------------------------------------------------------------
#  compute_wing_mass_from_wing_box
# ----------------------------------------------------------------------
def compute_wing_mass_from_wing_box(wing, number_of_elements, wing_to_wing_box_mass_ratio, layout=None):
    """
    Mass of a wing from the thicknesses of its wing box: the mass of the box (compute_wingbox_mass) times the ratio of
    wing mass to wing box mass, which adds what lies outside the box (leading and trailing edges, control surfaces,
    high-lift devices, joints and fasteners).

    Assumptions:
        The spars have no cutouts.

    Source:
        Ardema, M. D., et al., "Analytical Fuselage and Wing Weight Estimation of Transport Aircraft", NASA TM-110392,
        1996: the ratio of wing to wing box weight regressed from transport aircraft is 1.7372.

    Args:
        wing                        : wing with its geometry set up (geometry_preprocess_routine) and structural thicknesses
        number_of_elements          : beam elements along the semispan over which the box is summed
        wing_to_wing_box_mass_ratio : mass of the wing over that of its wing box
        layout                      : number of elements of each wing segment (wing_beam_layout), needed when the
                                      wing holds JAX values

    Returns:
        mass of the wing [kg]
    """
    node_data = discretize_wing(wing, number_of_elements, layout)
    section   = compute_wingbox_properties(wing, node_data, False)
    box       = compute_wingbox_mass(wing, node_data, Data(section=section, A=section.A, enclosed_area=section.enclosed_area))
    return wing_to_wing_box_mass_ratio * box.total
