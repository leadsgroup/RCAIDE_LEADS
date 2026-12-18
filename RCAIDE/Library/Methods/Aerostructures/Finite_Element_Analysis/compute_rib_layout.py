# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_rib_layout.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core import Data, array_namespace, add_at
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_properties import wingbox_shape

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
        wing      : wing, with structural.rib.spacing, the largest rib pitch allowed [m]
        node_data : discretization of the wing (see discretize_wing)

    Returns:
        Data with
          positions      : distance of each rib from the root along the beam, the sum of the element lengths [m]
          pitch          : distance between two ribs [m]
          number_of_ribs : number of ribs on one side of the wing

    On JAX the number of bays is node_data.rib_bays, which discretize_wing takes from the wing's structure layout.
    """
    xp     = array_namespace(node_data.Le, wing.structural.rib.spacing)
    length = xp.sum(node_data.Le)
    if xp is np:
        if not wing.structural.rib.spacing > 0:
            raise ValueError(f"wing '{wing.tag}' needs a rib spacing above zero, not {wing.structural.rib.spacing}")
        length = float(length)
        bays   = max(int(np.ceil(length / wing.structural.rib.spacing - 1e-9)), 1)
    else:
        # the number of bays fixes the structure: on JAX it is that of the wing's structure layout
        bays   = node_data.rib_bays

    layout                = Data()
    layout.positions      = xp.linspace(0.0, length, bays + 1)
    layout.pitch          = length / bays
    layout.number_of_ribs = bays + 1
    return layout


def compute_rib_masses(wing, node_data):
    """
    Mass of each rib of one side of a wing [kg]. A rib is a plate that fills the wing box section where it stands,
    so its mass is the area between the skins and the spars there times its thickness times the density of the
    material. The section is the one normal to the beam axis, as for the beam (see compute_wingbox_properties).

    Assumptions:
        The ribs stand normal to the beam axis. Holes in the ribs are not taken out.

    Source:
        None

    Inputs:
        wing        wing whose structural data give the rib spacing, rib thickness and material
        node_data   beam discretization of the wing (see discretize_wing)

    Outputs:
        layout      rib positions along the beam (see compute_rib_layout)
        masses      mass of each rib [kg]
    """
    layout   = compute_rib_layout(wing, node_data)
    xp       = array_namespace(node_data.Le, layout.positions)
    nodes    = xp.concatenate([xp.zeros(1), xp.cumsum(node_data.Le)])
    at_ribs  = lambda values: xp.interp(layout.positions, nodes, values)
    x, z_upper, z_lower = wingbox_shape(wing, at_ribs(node_data.Y_nodes), at_ribs(node_data.chord_nodes),
                                        at_ribs(node_data.spar_f_nodes), at_ribs(node_data.spar_r_nodes), node_data.total_span)
    element  = xp.clip(xp.searchsorted(nodes, layout.positions, side='right') - 1, 0, len(node_data.Le) - 1)
    x        = x * xp.cos(node_data.sweep_mid_elems[element])[:, None]
    height   = z_upper - z_lower
    area     = xp.sum(0.5 * (height[:, 1:] + height[:, :-1]) * xp.diff(x, axis=1), axis=1)
    return layout, wing.structural.material.density * area * wing.structural.rib.thickness
