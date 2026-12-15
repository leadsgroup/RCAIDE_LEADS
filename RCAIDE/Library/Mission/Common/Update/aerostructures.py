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

    # with the flexible wing the aerodynamics already solved the structure at these control points (the coupled
    # iteration or the reduced-order model), and conditions.aerostructures holds it
    if exact_flexible_wing_is_flown(segment.analyses) or reduced_order_flexible_wing_is_flown(segment.analyses):
        return

    _ = aerostructures_model(segment, segment.analyses.vehicle)

    return


# ----------------------------------------------------------------------------------------------------------------------
#  exact_flexible_wing_is_flown
# ----------------------------------------------------------------------------------------------------------------------
def exact_flexible_wing_is_selected(analyses):
    """True when the settings select the aerodynamics of the deformed wing from the coupled iteration at each
    control point: the aerostructures analysis is coupled, feeds the flexible wing to the mission and does not use
    its reduced-order model. The mission then evaluates the aerodynamics and the structure directly, without their
    surrogates (see the aerodynamics pre-process)."""
    aerostructures = analyses.aerostructures if 'aerostructures' in analyses else None
    if aerostructures is None or analyses.aerodynamics is None:
        return False
    settings = aerostructures.settings
    return bool(settings.aeroelastic_coupling == 'coupled' and settings.use_flexible_wing_aerodynamics
                and not settings.get('use_reduced_order_model', False))


# ----------------------------------------------------------------------------------------------------------------------
#  exact_flexible_wing_is_flown
# ----------------------------------------------------------------------------------------------------------------------
def exact_flexible_wing_is_flown(analyses):
    """True when the exact flexible wing is selected and the aerodynamics are evaluated directly, as the mission
    pre-process sets them."""
    return bool(exact_flexible_wing_is_selected(analyses) and not analyses.aerodynamics.settings.get('use_surrogate', True))



# ----------------------------------------------------------------------------------------------------------------------
#  reduced_order_flexible_wing_is_flown
# ----------------------------------------------------------------------------------------------------------------------
def reduced_order_flexible_wing_is_flown(analyses):
    """True when a mission flies the aerodynamics of the deformed wing from the static aeroelastic reduced-order
    model: the aerostructures analysis is coupled, feeds the flexible wing to the mission and uses its
    reduced-order model. The rigid aerodynamics may come from the surrogate or from the direct evaluation."""
    aerostructures = analyses.aerostructures if 'aerostructures' in analyses else None
    if aerostructures is None:
        return False
    settings = aerostructures.settings
    return bool(settings.aeroelastic_coupling == 'coupled' and settings.use_flexible_wing_aerodynamics
                and settings.get('use_reduced_order_model', False))
