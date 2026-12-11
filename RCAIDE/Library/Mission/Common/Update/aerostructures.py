# RCAIDE/Library/Missions/Common/Update/aerostructures.py
#
#
# Created:  Mar 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  Update Aerostructures
# ----------------------------------------------------------------------------------------------------------------------
def aerostructures(segment):
    """Evaluates the aerostructural analysis for the current segment.

    Calls the aerostructures surrogate (or direct FEA) and writes deflections
    and elastic twist into segment.state.conditions.aerostructures[wing_tag].

    Inputs:
        segment.analyses.aerostructures   [Analysis]
        segment.analyses.vehicle          [Vehicle]
        segment.state.conditions          [Conditions]

    Outputs:
        conditions.aerostructures[wing_tag].deflection    (n_cpt × n_nodes × 3)
        conditions.aerostructures[wing_tag].elastic_twist (n_cpt × n_nodes × 1)
        conditions.aerostructures[wing_tag].rotation      (n_cpt × n_nodes × 3)
    """

    aerostructures_model = segment.analyses.aerostructures
    if aerostructures_model is None:
        return
    if aerostructures_model.process.compute.structural is None:
        return

    # with the exact flexible wing the aerodynamics already converged the lattice and the beams at these control
    # points, and conditions.aerostructures holds that structure
    if exact_flexible_wing_is_flown(segment.analyses):
        return

    _ = aerostructures_model(segment, segment.analyses.vehicle)

    return


# ----------------------------------------------------------------------------------------------------------------------
#  exact_flexible_wing_is_flown
# ----------------------------------------------------------------------------------------------------------------------
def exact_flexible_wing_is_flown(analyses):
    """True when a mission flies the aerodynamics of the deformed wing from the coupled iteration at each control
    point: the aerostructures analysis is coupled, feeds the flexible wing to the mission and does not use its
    reduced-order model, and the aerodynamics are evaluated directly, without a surrogate."""
    aerostructures = analyses.aerostructures if 'aerostructures' in analyses else None
    if aerostructures is None:
        return False
    settings = aerostructures.settings
    return bool(settings.aeroelastic_coupling == 'coupled' and settings.use_flexible_wing_aerodynamics
                and not settings.get('use_reduced_order_model', False)
                and not analyses.aerodynamics.settings.get('use_surrogate', True))
