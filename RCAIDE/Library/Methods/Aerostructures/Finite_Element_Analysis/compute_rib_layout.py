# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_rib_layout.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core import Data, array_namespace
import numpy as np

# ----------------------------------------------------------------------
#  compute_rib_layout
# ----------------------------------------------------------------------
def compute_rib_layout(wing, node_data):
    """
    Positions of the ribs of a wing box along its beam, for drawings and for the bay of a spar cutout. The box is
    closed by a rib at the root and a rib at the tip, and the ribs between them are equally spaced. The number of
    bays is the smallest for which the pitch does not exceed the rib spacing of the wing.

    The beam solve does not use these whole ribs: it carries the rib mass smeared along the beam (see
    compute_rib_mass_distribution) and buckles its panels over the rib spacing, so that neither jumps when a rib
    is added.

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
    """
    if not wing.structural.rib.spacing > 0:
        raise ValueError(f"wing '{wing.tag}' needs a rib spacing above zero, not {wing.structural.rib.spacing}")
    length = float(np.sum(node_data.Le))
    bays   = max(int(np.ceil(length / wing.structural.rib.spacing - 1e-9)), 1)

    layout                = Data()
    layout.positions      = np.linspace(0.0, length, bays + 1)
    layout.pitch          = length / bays
    layout.number_of_ribs = bays + 1
    return layout


def compute_rib_mass_distribution(wing, node_data, enclosed_area):
    """
    Mass of the ribs carried by each element of one side of a wing [kg], with the ribs smeared along the beam.

    A rib is a plate that fills the wing box section where it stands, of mass density x enclosed area x thickness.
    Ribs at the rib spacing give that mass per spacing along the beam, and the ribs that close the box at the root
    and at the tip add half a rib each to the first and the last element: the sum of ribs at equal pitch is the
    integral of the rib mass over the pitch plus half of each end rib (trapezoidal rule).

    Assumptions:
        The ribs stand normal to the beam axis. Holes in the ribs are not taken out. The number of ribs is not
        rounded to whole ribs, so the mass varies smoothly with the span and with the rib spacing; it is that of
        the whole ribs of compute_rib_layout where the beam is a whole number of spacings long.

    Source:
        None

    Inputs:
        wing            wing whose structural data give the rib spacing, rib thickness and material
        node_data       beam discretization of the wing (see discretize_wing)
        enclosed_area   area enclosed by the skins and the webs at each element [m^2]

    Outputs:
        rib_mass        mass of the ribs carried by each element [kg]
    """
    rib      = wing.structural.rib
    xp       = array_namespace(node_data.Le, enclosed_area, rib.spacing, rib.thickness)
    if xp is np and not rib.spacing > 0:
        raise ValueError(f"wing '{wing.tag}' needs a rib spacing above zero, not {rib.spacing}")
    one_rib  = wing.structural.material.density * enclosed_area * rib.thickness
    end_ribs = xp.concatenate([0.5 * one_rib[:1], xp.zeros(len(node_data.Le) - 2), 0.5 * one_rib[-1:]])
    return one_rib * node_data.Le / rib.spacing + end_ribs
