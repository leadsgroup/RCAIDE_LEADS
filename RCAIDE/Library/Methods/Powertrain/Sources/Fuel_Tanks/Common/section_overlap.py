# RCAIDE/Library/Methods/Powertrain/Sources/Fuel_Tanks/Common/section_overlap.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from shapely import Polygon

# ----------------------------------------------------------------------------------------------------------------------
#  section_overlap
# ----------------------------------------------------------------------------------------------------------------------
def section_overlap(inner_polygon, outer_polygon):
    """The largest polygon of the overlap of two tank cross sections; an empty polygon where they share no area
    (sections that only touch along an edge or at a point), so the sections after it overlap nothing either."""
    overlap = inner_polygon.intersection(outer_polygon)
    if isinstance(overlap, Polygon):
        return overlap
    polygons = [part for part in getattr(overlap, 'geoms', []) if isinstance(part, Polygon)]
    return max(polygons, key=lambda part: part.area) if polygons else Polygon()
