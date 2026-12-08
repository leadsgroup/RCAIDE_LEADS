# RCAIDE/Library/Missions/Common/Pre_Process/aerostructures.py
#
#
# Created:  Jul 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE

# ----------------------------------------------------------------------------------------------------------------------
#  aerostructures
# ----------------------------------------------------------------------------------------------------------------------
def aerostructures(mission):
    """Initializes the aerostructures analysis of each mission segment.

    Runs after the aerodynamics pre-process. With use_reduced_order_model, one static aeroelastic model is built
    for each vehicle configuration and shared by the segments that fly it, since a configuration with deflected
    flaps has a different lattice. Otherwise the first segment builds the surrogate from the structural data of
    the vortex lattice training (or selects the direct solve), and the later segments reuse it.

    Parameters
    ----------
    mission : Mission
        Mission whose segments contain analyses.aerostructures and
        analyses.aerodynamics.
    """
    last_tag = None
    built    = {}

    for tag, segment in mission.segments.items():

        # Skip pure vertical-flight segments
        if type(segment) in (RCAIDE.Framework.Mission.Segments.Vertical_Flight.Climb,
                             RCAIDE.Framework.Mission.Segments.Vertical_Flight.Hover,
                             RCAIDE.Framework.Mission.Segments.Vertical_Flight.Descent):
            continue

        aerostructures = segment.analyses.aerostructures
        if aerostructures is None:
            continue

        if aerostructures.settings.use_reduced_order_model:
            # one reduced-order model for each vehicle configuration, shared by the segments that fly it. A
            # configuration is identified by its control surface deflections, which set the vortex lattice; the
            # segments' vehicles are separate copies (see the geometry pre-process)
            configuration = control_surface_deflections(segment.analyses.vehicle)
            if configuration in built:
                aerostructures.static_aeroelastic_model   = built[configuration].static_aeroelastic_model
                aerostructures.process.compute.structural = built[configuration].process.compute.structural
            else:
                aerostructures.initialize(segment.analyses.vehicle, segment.analyses.aerodynamics)
                built[configuration] = aerostructures

        elif last_tag is not None and 'compute' in mission.segments[last_tag].analyses.aerostructures.process.keys():
            # Reuse surrogate already built for the first segment
            prev_fea = mission.segments[last_tag].analyses.aerostructures
            aerostructures.process.compute.structural = prev_fea.process.compute.structural
            aerostructures.surrogates                 = prev_fea.surrogates
            aerostructures.training                   = prev_fea.training

        else:
            # First segment: VLM has already been trained (including FEA data)
            aerostructures.initialize(segment.analyses.vehicle, segment.analyses.aerodynamics)
            last_tag = tag

    return


# ----------------------------------------------------------------------------------------------------------------------
#  control_surface_deflections
# ----------------------------------------------------------------------------------------------------------------------
def control_surface_deflections(vehicle):
    """Deflection of every control surface of the vehicle's wings, as a tuple of (wing tag, surface tag, deflection),
    which identifies the vehicle configuration for the reduced-order model."""
    return tuple((wing.tag, surface.tag, float(surface.deflection)) for wing in vehicle.wings for surface in wing.control_surfaces)
