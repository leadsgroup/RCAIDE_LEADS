# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_rib_layout.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core import Data

import numpy as np

# ----------------------------------------------------------------------
#  compute_rib_layout
# ----------------------------------------------------------------------
def compute_rib_layout(wing, node_data):
    """
    Positions of the ribs of a wing box along its beam. The box is closed by a rib at the root and a rib at the
    tip, and the ribs between them are equally spaced. The number of bays is the smallest for which the pitch does
    not exceed the rib spacing of the wing, so the pitch grows with the length of the beam until a rib is added.

    Assumptions:
        The ribs are equally spaced along the beam, with one at each end.

    Source:
        None

    Args:
        wing      : wing, with structural.rib_spacing, the largest rib pitch allowed [m]
        node_data : discretization of the wing (see discretize_wing)

    Returns:
        Data with
          positions      : distance of each rib from the root along the beam, the sum of the element lengths [m]
          pitch          : distance between two ribs [m]
          number_of_ribs : number of ribs on one side of the wing
    """
    length = float(np.sum(node_data.Le))
    bays   = max(int(np.ceil(length / wing.structural.rib_spacing - 1e-9)), 1)

    layout                = Data()
    layout.positions      = np.linspace(0.0, length, bays + 1)
    layout.pitch          = length / bays
    layout.number_of_ribs = bays + 1
    return layout


def compute_rib_masses(wing, node_data, beam):
    """
    Mass of each rib of one side of a wing [kg]. A rib is a plate that fills the wing box section where it stands,
    so its mass is the enclosed area of the section times its thickness times the density of the material.
    """
    layout   = compute_rib_layout(wing, node_data)
    midpoint = np.cumsum(node_data.Le) - 0.5 * node_data.Le
    area     = np.interp(layout.positions, midpoint, beam.enclosed_area)
    return layout, wing.structural.material.density * area * wing.structural.rib_thickness
