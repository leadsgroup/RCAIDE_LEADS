# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_wingbox_mass.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core import Data

import numpy as np

# ----------------------------------------------------------------------
#  compute_wingbox_mass
# ----------------------------------------------------------------------
def compute_wingbox_mass(wing, node_data, beam):
    """
    Mass of the wing box of a wing's beam model, by part. A wing that is symmetric about the xz plane is counted
    on both sides.

    The skins, the stringers smeared into them and the spars are the material of the beam's cross-section. A rib is
    a plate that fills the wing box section, one every rib spacing, as in self_weight_load.

    Assumptions:
        The ribs have one thickness and one spacing along the span. Joints, fasteners and everything outside the
        wing box (leading and trailing edges, control surfaces, high-lift devices) are not part of the wing box.

    Source:
        None

    Args:
        wing      : wing, with structural.material, structural.rib_thickness and structural.rib_spacing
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

    skin_area     = section.upper_skin_length * gauges.top_skin + section.lower_skin_length * gauges.bottom_skin
    stringer_area = section.upper_skin_length * gauges.top_stringer + section.lower_skin_length * gauges.bottom_stringer
    spar_area     = beam.A - skin_area - stringer_area
    rib_area      = beam.enclosed_area * structure.rib_thickness / structure.rib_spacing

    mass           = Data()
    mass.skins     = sides * density * float(np.sum(skin_area * length))
    mass.stringers = sides * density * float(np.sum(stringer_area * length))
    mass.spars     = sides * density * float(np.sum(spar_area * length))
    mass.ribs      = sides * density * float(np.sum(rib_area * length))
    mass.total     = mass.skins + mass.stringers + mass.spars + mass.ribs
    return mass
