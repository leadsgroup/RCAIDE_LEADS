# VnV/Verification/analysis_weights/test_wing_weight_method.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing       import discretize_wing
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA                   import assemble_beam
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_mass  import compute_wingbox_mass, compute_wing_mass_from_wing_box

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # weights.settings.wing_weight_method: 'statistical' keeps the wing weight of the weight buildup, and 'wing_box'
    # gives the main wing the mass of its wing box, from its structural thicknesses, times the ratio of wing to wing
    # box mass. The Cessna 172 is set up for a cruise both ways, without solving the mission. With 'wing_box' the wing
    # mass must be that of the wing box by the beam model times the ratio, the operating empty weight must change by
    # the change of the wing mass alone, and both must equal stored values. Another method name is refused.
    vnv_folder = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    sys.path.insert(0, os.path.join(vnv_folder, "Vehicles"))

    statistical = set_up_mission('statistical')
    wing_box    = set_up_mission('wing_box')
    check_statistical_wing_weight(statistical)
    check_wing_box_wing_weight(statistical, wing_box)
    check_other_method_is_refused()

    print('test_wing_weight_method passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_statistical_wing_weight(statistical):
    wing = statistical.wings.main_wing
    assert wing.mass_properties.calculated_flag
    stored = np.array([145.96266965224035, 822.5882638075577])
    values = np.array([wing.mass_properties.mass, statistical.mass_properties.operating_empty])
    assert np.max(np.abs(values - stored) / np.abs(stored)) <= 1e-9, list(values)
    return


def check_wing_box_wing_weight(statistical, wing_box):
    wing     = wing_box.wings.main_wing
    settings = RCAIDE.Framework.Analyses.Aerostructures.Finite_Element_Analysis().settings
    nodes    = discretize_wing(wing, 40)
    expected = 1.74 * compute_wingbox_mass(wing, nodes, assemble_beam(wing, nodes, settings)).total
    assert abs(wing.mass_properties.mass - expected) <= 1e-12 * expected, (wing.mass_properties.mass, expected)
    assert abs(compute_wing_mass_from_wing_box(wing, 40, 1.74) - expected) <= 1e-12 * expected
    assert not wing.mass_properties.calculated_flag

    # the rest of the aircraft weighs what it did
    change_of_wing  = wing.mass_properties.mass - statistical.wings.main_wing.mass_properties.mass
    change_of_empty = wing_box.mass_properties.operating_empty - statistical.mass_properties.operating_empty
    assert abs(change_of_empty - change_of_wing) <= 1e-9 * abs(change_of_wing), (change_of_empty, change_of_wing)

    stored = np.array([95.08128057057432, 771.7068747258917])
    values = np.array([wing.mass_properties.mass, wing_box.mass_properties.operating_empty])
    assert np.max(np.abs(values - stored) / np.abs(stored)) <= 1e-9, list(values)
    return


def check_other_method_is_refused():
    try:
        set_up_mission('finite_element')
    except ValueError as error:
        assert 'wing weight method' in str(error)
    else:
        raise AssertionError("an unsupported wing weight method was not refused")
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def set_up_mission(wing_weight_method):
    """The Cessna 172 set up, not solved, for a 10 nmi cruise with the given wing weight method. Returns the vehicle."""
    from Cessna_172 import vehicle_setup

    vehicle           = vehicle_setup()

    # a wing box of 0.5 mm skins and webs without stringers, as in test_flexible_wing_cruise; the thicknesses a wing
    # has by default are those of a transport wing
    structure                                        = vehicle.wings.main_wing.structural
    structure.top_skin.thickness                     = 0.0005
    structure.bottom_skin.thickness                  = 0.0005
    structure.top_skin.stringer_smeared_thickness    = 0.0
    structure.bottom_skin.stringer_smeared_thickness = 0.0
    structure.front_spar.web_thickness               = 0.0005
    structure.rear_spar.web_thickness                = 0.0005
    configuration     = RCAIDE.Library.Components.Configs.Config(vehicle)
    configuration.tag = 'base'

    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = configuration
    analyses.append(RCAIDE.Framework.Analyses.Geometry.Geometry())
    weights          = RCAIDE.Framework.Analyses.Weights.Conventional_General_Aviation()
    weights.method   = 'Raymer'
    weights.print_weight_analysis_report = False
    weights.settings.wing_weight_method  = wing_weight_method
    analyses.append(weights)
    aerodynamics     = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings.number_of_spanwise_vortices  = 6
    aerodynamics.settings.number_of_chordwise_vortices = 2
    analyses.append(aerodynamics)
    analyses.append(RCAIDE.Framework.Analyses.Energy.Energy())
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())

    mission      = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag  = 'mission'
    Segments     = RCAIDE.Framework.Mission.Segments
    segment      = Segments.Cruise.Constant_Speed_Constant_Altitude(Segments.Segment())
    segment.tag  = 'cruise'
    segment.analyses.extend(analyses)
    segment.altitude                                                = 8000. * Units.feet
    segment.air_speed                                               = 119.  * Units.knots
    segment.distance                                                = 10.   * Units.nautical_mile
    segment.flight_dynamics.force_x                                 = True
    segment.flight_dynamics.force_z                                 = True
    segment.assigned_control_variables.throttle.active              = True
    segment.assigned_control_variables.throttle.assigned_propulsors = [[propulsor.tag for network in vehicle.networks for propulsor in network.propulsors]]
    segment.assigned_control_variables.pitch_angle.active           = True
    mission.append_segment(segment)
    mission.process.initialize(mission)
    return segment.analyses.vehicle


if __name__ == '__main__':
    main()
