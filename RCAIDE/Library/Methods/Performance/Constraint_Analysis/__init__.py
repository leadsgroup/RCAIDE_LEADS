# RCAIDE/Library/Methods/Performance/Constraint_Analysis/__init__.py
#

"""
Constraint analysis (sizing matrix plot) for conceptual aircraft sizing.

Gives the wing loading limits and power to weight curves for a set of performance requirements,
and the design point at the highest allowed wing loading.
"""

from .compute_stall_wing_loading            import compute_stall_wing_loading
from .compute_landing_wing_loading          import compute_landing_wing_loading
from .compute_takeoff_power_to_weight       import compute_takeoff_power_to_weight
from .compute_climb_power_to_weight         import compute_climb_power_to_weight
from .compute_maximum_speed_power_to_weight import compute_maximum_speed_power_to_weight
from .compute_constraint_diagram            import compute_constraint_diagram
