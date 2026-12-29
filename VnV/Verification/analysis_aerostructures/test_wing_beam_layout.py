# VnV/Verification/analysis_aerostructures/test_wing_beam_layout.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing import discretize_wing, wing_beam_layout
from RCAIDE.Library.Methods.Geometry.Planform import wing_planform
import numpy as np
import sys
import os

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The beam elements of a wing are divided among its segments in proportion to their span, so the division changes
    # when a design moves a segment break. Elements given for each segment stay, which keeps the structure of the beam
    # over the designs of an optimization.
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Vehicles")))
    check_division_in_proportion_to_span_follows_the_wing()
    check_given_division_stays_when_the_wing_changes()
    check_given_division_equal_to_the_proportional_one_gives_the_same_beam()
    check_given_division_that_does_not_fit_is_refused()
    print('test_wing_beam_layout passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_division_in_proportion_to_span_follows_the_wing():
    wing = main_wing()
    assert wing_beam_layout(wing, 40).tolist() == stored_division(), wing_beam_layout(wing, 40).tolist()

    # the second segment break moved outboard: the division is another
    moved = main_wing(break_move=0.1)
    assert wing_beam_layout(moved, 40).tolist() != stored_division()
    return

def check_given_division_stays_when_the_wing_changes():
    moved = main_wing(break_move=0.1)
    given = {'main_wing': stored_division()}
    assert wing_beam_layout(moved, 40, given).tolist() == stored_division()

    # the nodes of the first segment end on the moved break
    node_data = discretize_wing(moved, 40, elements_by_segment=given)
    segments  = list(moved.segments.values())
    break_y   = segments[1].percent_span_location * moved.spans.projected / 2
    assert abs(node_data.Y_nodes[stored_division()[0]] - break_y) < 1e-12 * break_y, (node_data.Y_nodes[stored_division()[0]], break_y)

    # a wing that is not named is divided in proportion to span
    assert wing_beam_layout(moved, 40, {'another_wing': [40]}).tolist() == wing_beam_layout(moved, 40).tolist()
    return

def check_given_division_equal_to_the_proportional_one_gives_the_same_beam():
    wing     = main_wing()
    plain    = discretize_wing(wing, 40)
    by_given = discretize_wing(wing, 40, elements_by_segment={'main_wing': stored_division()})
    for name in ('X_nodes', 'Y_nodes', 'Z_nodes', 'chord_nodes', 'Le'):
        assert np.array_equal(np.asarray(plain[name]), np.asarray(by_given[name])), name
    return

def check_given_division_that_does_not_fit_is_refused():
    wing    = main_wing()
    n_spans = len(wing.segments) - 1
    for division in ([40], [1] * n_spans, [0] + [40] + [0] * (n_spans - 2)):
        refused = False
        try:
            wing_beam_layout(wing, 40, {'main_wing': division})
        except ValueError:
            refused = True
        assert refused, division
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def main_wing(break_move=0.0):
    """Main wing of the Boeing 737 with its segments placed along the span, the second segment break moved outboard
    by a fraction of the semispan."""
    from Boeing_737 import vehicle_setup
    wing     = vehicle_setup().wings.main_wing
    segments = list(wing.segments.values())
    segments[1].percent_span_location = segments[1].percent_span_location + break_move
    wing_planform(wing)
    return wing

def stored_division():
    # elements of each span between two segments of the Boeing 737 main wing, 40 along the semispan
    return [13, 26, 1]


if __name__ == '__main__':
    main()
