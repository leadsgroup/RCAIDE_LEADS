# RCAIDE/Methods/Performance/__init__.py
# 

"""
Methods for analyzing vehicle performance characteristics including aerodynamics, propulsion, 
and flight mechanics. 
 
This module provides functions for estimating key performance metrics 
such as take-off and landing distances, stall speeds, payload-range capabilities, and flight 
envelope characteristics.
 
See Also
--------
RCAIDE.Library.Mission
RCAIDE.Library.Methods.Aerodynamics
"""

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from .compute_airport_conditions                    import compute_airport_conditions
from .compute_aircraft_aerodynamic_polars           import compute_aircraft_aerodynamic_polars
from .compute_aircraft_aerostructural_polars        import compute_aircraft_aerostructural_polars
from .compute_load_and_trim_diagram                 import compute_load_and_trim_diagram
from .compute_noise_certification_metrics           import compute_noise_certification_metrics
from .compute_payload_range_diagram                 import compute_payload_range_diagram
from .compute_V_n_diagram                           import compute_V_n_diagram
from .compute_full_throttle_thrust                  import compute_full_throttle_thrust
from .compute_balanced_field_length                import compute_balanced_field_length
from .compute_maximum_lift_coefficient              import compute_maximum_lift_coefficient
from .compute_landing_field_length                 import compute_landing_field_length
from .compute_rate_of_climb                         import compute_rate_of_climb
from .compute_stall_speed                           import compute_stall_speed
from .compute_take_off_field_length                import compute_take_off_field_length
from .compute_take_off_weight_from_field_length    import compute_take_off_weight_from_field_length
from .compute_cruise_drag_buildup_table             import compute_cruise_drag_buildup_table
from .compute_rotor_performance                     import compute_rotor_performance
