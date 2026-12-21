# RCAIDE/Library/Missions/Common/Pre_Process/aerostructures.py
#
#
# Created:  Jul 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Library.Mission.Common.Pre_Process.configurations import apply_configuration
from RCAIDE.Library.Mission.Common.Update.aerostructures      import exact_flexible_wing_is_selected, reduced_order_flexible_wing_is_flown

# ----------------------------------------------------------------------------------------------------------------------
#  aerostructures
# ----------------------------------------------------------------------------------------------------------------------
def aerostructures(mission):
    """Initializes the aerostructures analysis of each mission segment.

    Runs after the aerodynamics pre-process. Each segment's configuration is applied to the vehicle first. With
    use_reduced_order_model, one static aeroelastic model is built for each configuration and shared by the
    segments that fly it, since a configuration with deflected flaps has a different lattice. Otherwise the first segment builds the surrogate from the structural data of
    the vortex lattice training (or selects the direct solve), and the later segments reuse it.

    Parameters
    ----------
    mission : Mission
        Mission whose segments contain analyses.aerostructures and
        analyses.aerodynamics.
    """
    initialized = {}
    built       = {}
    reported    = set()

    for tag, segment in mission.segments.items():
        apply_configuration(segment.analyses.vehicle, segment.configuration)

        # Skip pure vertical-flight segments
        if type(segment) in (RCAIDE.Framework.Mission.Segments.Vertical_Flight.Climb,
                             RCAIDE.Framework.Mission.Segments.Vertical_Flight.Hover,
                             RCAIDE.Framework.Mission.Segments.Vertical_Flight.Descent):
            continue

        aerostructures = segment.analyses.aerostructures
        if aerostructures is None:
            continue

        # one line for each way the mission flies the flexible wing
        if exact_flexible_wing_is_selected(segment.analyses) and 'exact' not in reported:
            print("\n Aerostructures: flying the exact flexible wing, with the vortex lattice and the beams re-solved at every control point and no surrogates.")
            reported.add('exact')
        if reduced_order_flexible_wing_is_flown(segment.analyses) and 'reduced' not in reported:
            print("\n Aerostructures: flying the flexible wing of the reduced-order model.")
            reported.add('reduced')

        if aerostructures.settings.use_reduced_order_model:
            # one reduced-order model for each configuration, shared by the segments that fly it. Every segment flies
            # the same vehicle with its configuration applied, so a configuration is identified by the control
            # surface deflections it writes, which set the vortex lattice
            configuration = control_surface_deflections(segment.analyses.vehicle)
            if configuration in built:
                aerostructures.static_aeroelastic_model   = built[configuration].static_aeroelastic_model
                aerostructures.process.compute.structural = built[configuration].process.compute.structural
            else:
                aerostructures.initialize(segment.analyses.vehicle, segment.analyses.aerodynamics)
                built[configuration] = aerostructures

        elif aerostructures.settings.use_surrogate in initialized:
            # reuse the surrogate (or the direct solve) of the first segment that makes the same surrogate choice
            prev_fea = initialized[aerostructures.settings.use_surrogate]
            aerostructures.process.compute.structural = prev_fea.process.compute.structural
            aerostructures.surrogates                 = prev_fea.surrogates
            aerostructures.training                   = prev_fea.training
            # the structure layouts of the direct solve are those of this segment's vehicle, with its configuration applied
            if not aerostructures.settings.use_surrogate:
                wing_structure_layout                 = RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.wing_structure_layout
                aerostructures.structure_layouts      = {wing.tag: wing_structure_layout(segment.analyses.vehicle, wing, aerostructures.settings.discretization)
                                                         for wing in segment.analyses.vehicle.wings if not wing.vertical}

        else:
            # first segment with this surrogate choice: the vortex lattice has already been trained (structural data included)
            aerostructures.initialize(segment.analyses.vehicle, segment.analyses.aerodynamics)
            initialized[aerostructures.settings.use_surrogate] = aerostructures

    return


# ----------------------------------------------------------------------------------------------------------------------
#  control_surface_deflections
# ----------------------------------------------------------------------------------------------------------------------
def control_surface_deflections(vehicle):
    """Deflection of every control surface of the vehicle's wings, as a tuple of (wing tag, surface tag, deflection),
    which identifies the vehicle configuration for the reduced-order model."""
    return tuple((wing.tag, surface.tag, float(surface.deflection)) for wing in vehicle.wings for surface in wing.control_surfaces)
