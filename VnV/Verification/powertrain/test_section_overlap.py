# VnV/Verification/powertrain/test_section_overlap.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from shapely import Polygon
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Common import section_overlap

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The overlap of two tank cross sections, which the transverse wing tanks take section by section. Each case is
    # checked against the area of the overlap worked out by hand from the rectangles.
    check_overlapping_sections()
    check_sections_sharing_an_edge()
    check_overlap_in_two_pieces()
    check_tank_after_an_edge_overlap()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def rectangle(x0, x1, z0, z1):
    return Polygon([(x0, z0), (x1, z0), (x1, z1), (x0, z1)])


def check_overlapping_sections():
    # [0, 2] x [0, 1] and [1, 3] x [0, 1] share [1, 2] x [0, 1], an area of 1
    overlap = section_overlap(rectangle(0, 2, 0, 1), rectangle(1, 3, 0, 1))
    assert abs(overlap.area - 1.0) < 1e-14, overlap
    print('overlapping sections: area 1')
    return


def check_sections_sharing_an_edge():
    # sections that meet along the edge x = 1 share a line, no area: the overlap is an empty polygon
    overlap = section_overlap(rectangle(0, 1, 0, 1), rectangle(1, 2, 0, 1))
    assert isinstance(overlap, Polygon) and overlap.is_empty, overlap
    print('sections sharing an edge: empty polygon')
    return


def check_overlap_in_two_pieces():
    # a U-shaped section [0, 3] x [0, 2] less [1, 2] x [1, 2], against the strip [0, 3] x [1, 2], overlaps it in the
    # two arms: [0, 1] x [1, 2] and [2, 3] x [1, 2], each an area of 1; the arms are equal, so the largest is area 1
    u_shape = Polygon([(0, 0), (3, 0), (3, 2), (2, 2), (2, 1), (1, 1), (1, 2), (0, 2)])
    overlap = section_overlap(u_shape, rectangle(0, 3, 1, 2))
    assert isinstance(overlap, Polygon) and abs(overlap.area - 1.0) < 1e-14, overlap
    print('overlap in two pieces: the largest piece, area 1')
    return


def check_tank_after_an_edge_overlap():
    # three sections where the first two meet along an edge: the tank stops there, and the third section, which
    # overlaps the first, still overlaps nothing (the overlap carried forward is empty, not None)
    tank = section_overlap(rectangle(0, 1, 0, 1), rectangle(1, 2, 0, 1))
    tank = section_overlap(tank, rectangle(0, 1, 0, 1))
    assert isinstance(tank, Polygon) and tank.is_empty, tank
    print('sections after an edge overlap: empty polygon')
    return


if __name__ == '__main__':
    main()
