# VnV/Verification/analysis_aerostructures/test_size_wingbox.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                                      import Data, Units
from RCAIDE.Library.Methods.Geometry.Planform                                                   import wing_planform
from RCAIDE.Library.Mission.Common.Pre_Process                                                  import geometry_preprocess_routine
from RCAIDE.Library.Methods.Aerostructures.Common.compute_maneuver_load_cases                   import compute_maneuver_load_cases
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing              import discretize_wing
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA                          import assemble_beam, solve_beam, recover_stresses, compute_margins_of_safety
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_mass         import compute_wingbox_mass
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model     import build_static_aeroelastic_model, update_static_aeroelastic_model_structure, solve_static_aeroelastic_model
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.size_wingbox_to_limit_loads  import size_wingbox_to_limit_loads, required_gauge_ratio, set_station_gauges, solve_case
import numpy as np

SEMI_SPAN = 10.0
CHORD     = 2.0

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    check_required_gauge_ratio()
    check_updated_model_equals_a_new_one()
    check_sized_wing()
    print('test_size_wingbox passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def build_analyses():
    """A rectangular, unswept wing of three segment stations, with its vortex lattice and beam analyses."""
    vehicle                             = RCAIDE.Vehicle()
    vehicle.tag                         = 'straight_wing'
    vehicle.reference_area              = 2 * SEMI_SPAN * CHORD
    vehicle.mass_properties.max_takeoff = 9000.0

    wing                         = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag                     = 'main_wing'
    wing.spans.projected         = 2 * SEMI_SPAN
    wing.chords.root             = CHORD
    wing.chords.tip              = CHORD
    wing.chords.mean_aerodynamic = CHORD
    wing.taper                   = 1.0
    wing.areas.reference         = 2 * SEMI_SPAN * CHORD
    wing.aspect_ratio            = 2 * SEMI_SPAN / CHORD
    wing.thickness_to_chord      = 0.15
    wing.sweeps.quarter_chord    = 0.0
    wing.xz_plane_symmetric      = True
    for tag, span_location in [('root', 0.0), ('middle', 0.5), ('tip', 1.0)]:
        segment                       = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag                   = tag
        segment.percent_span_location = span_location
        segment.root_chord_percent    = 1.0
        segment.thickness_to_chord    = 0.15
        segment.sweeps.quarter_chord  = 0.0
        segment.dihedral_outboard     = 0.0
        wing.append_segment(segment)
    wing_planform(wing)
    vehicle.append_component(wing)

    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = vehicle
    geometry         = RCAIDE.Framework.Analyses.Geometry.Geometry()
    geometry.settings.compute_fuel_volume = False
    analyses.append(geometry)
    analyses.append(RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method())
    aerostructures   = RCAIDE.Framework.Analyses.Aerostructures.Finite_Element_Analysis()
    aerostructures.settings.discretization       = 40
    aerostructures.settings.aeroelastic_coupling = 'coupled'
    analyses.append(aerostructures)
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())
    geometry_preprocess_routine(analyses)
    return analyses

# ----------------------------------------------------------------------------------------------------------------------
#  Tests
# ----------------------------------------------------------------------------------------------------------------------
def check_required_gauge_ratio():
    # a cantilever under a tip force is statically determinate, so its moments and shear force do not change with the
    # thicknesses. Scaling the covers and the webs by their required ratios then brings the smallest margin of each
    # to zero. The stresses do not fall exactly as one over the thickness (the webs add a little bending stiffness
    # and the skins bend about their own middle), so a few passes close it.
    analyses = build_analyses()
    wing     = analyses.vehicle.wings.main_wing
    settings = analyses.aerostructures.settings
    nodes    = discretize_wing(wing, 40)
    zeros    = np.zeros_like(nodes.Le)
    base     = Data(top_skin=np.full(3, wing.structural.top_skin_thickness), bottom_skin=np.full(3, wing.structural.bottom_skin_thickness),
                    stringer=np.full(3, wing.structural.stringer_smeared_thickness), front_web=np.full(3, wing.structural.front_spar.t_web),
                    rear_web=np.full(3, wing.structural.rear_spar.t_web))

    for tip_force, cover_mode in [(4.0e5, 'compressive yield'), (2.0e4, 'skin buckling')]:
        cover, web = 1.0, 1.0
        for trial in range(12):
            set_station_gauges(wing, base, np.full(3, cover), np.full(3, web))
            beam     = assemble_beam(wing, nodes, settings)
            F        = np.zeros(beam.total_dof)
            F[-4]    = tip_force
            stresses = recover_stresses(wing, nodes, beam, solve_beam(beam, F), zeros, zeros, zeros, zeros)
            margins  = compute_margins_of_safety(wing, nodes, beam, stresses, settings.factor_of_safety, settings.stiffened_panel_efficiency)
            required = required_gauge_ratio(wing, stresses, margins, settings.factor_of_safety)
            cover   *= np.max(required.cover_ratio)
            web     *= np.max(required.web_ratio)
        assert abs(np.max(required.cover_ratio) - 1) < 1e-6 and abs(np.max(required.web_ratio) - 1) < 1e-6, (tip_force, np.max(required.cover_ratio), np.max(required.web_ratio))
        assert abs(np.min(margins.margin_of_safety)) < 1e-5, (tip_force, np.min(margins.margin_of_safety))
        # the moment of a tip force is largest at the root, which governs the covers there in the expected mode
        assert int(np.argmax(required.cover_ratio)) == 0 and required.cover_mode[0] == cover_mode, (tip_force, required.cover_mode[0])
        # the shear force is the same along the beam and the section is uniform, so every web element is at its limit
        assert np.allclose(required.web_ratio, 1.0, atol=1e-6)
        # at zero margin the webs are at their buckling stress or their shear strength, the covers at theirs
        assert abs(min(np.min(margins.buckling.front_web_margin), np.min(margins.shear_margin))) < 1e-5
    return


def check_updated_model_equals_a_new_one():
    # a static aeroelastic model built for one set of thicknesses and brought up to date for another is the model
    # built for the second set: the aerodynamic loads are the same, and the beams and their responses are new
    analyses = build_analyses()
    vehicle  = analyses.vehicle
    wing     = vehicle.wings.main_wing
    settings = analyses.aerostructures.settings
    base     = Data(top_skin=np.full(3, wing.structural.top_skin_thickness), bottom_skin=np.full(3, wing.structural.bottom_skin_thickness),
                    stringer=np.full(3, wing.structural.stringer_smeared_thickness), front_web=np.full(3, wing.structural.front_spar.t_web),
                    rear_web=np.full(3, wing.structural.rear_spar.t_web))
    build    = lambda: build_static_aeroelastic_model(vehicle, analyses.aerodynamics.settings, settings, [0.2, 0.3],
                                                      angles_of_attack=np.linspace(-4.0, 12.0, 5) * Units.degrees, number_of_stations=6)

    set_station_gauges(wing, base, np.array([1.0, 1.0, 1.0]), np.array([1.0, 1.0, 1.0]))
    updated  = build()
    set_station_gauges(wing, base, np.array([0.9, 0.5, 0.2]), np.array([0.7, 0.6, 0.3]))
    update_static_aeroelastic_model_structure(updated, vehicle, settings)
    new      = build()

    a, b = updated.wings.main_wing, new.wings.main_wing
    for key in ('load_rigid', 'load_G', 'u_rigid', 'G', 'u_fixed', 'load_fixed', 'CLift_rigid', 'dCLift_deta'):
        assert np.allclose(a[key], b[key], rtol=1e-10, atol=1e-14), key
    for key in ('A', 'Ixx', 'Izz', 'J'):
        assert np.allclose(a.beam[key], b.beam[key], rtol=1e-13), key
    assert not np.allclose(a.beam.Ixx, assemble_beam_at(wing, base, settings).Ixx)       # the thicknesses did change the beam

    q        = 0.5 * 1.225 * (0.25 * 340.294)**2
    first    = solve_static_aeroelastic_model(updated, 0.25, q, 4.0 * Units.degrees, load_factor=2.5)
    second   = solve_static_aeroelastic_model(new,     0.25, q, 4.0 * Units.degrees, load_factor=2.5)
    assert np.allclose(first.main_wing.deflection, second.main_wing.deflection, rtol=1e-10, atol=1e-14)
    assert np.allclose(first.main_wing.margin_of_safety, second.main_wing.margin_of_safety, rtol=1e-9)
    assert abs(first.CLift - second.CLift) < 1e-12
    return


def assemble_beam_at(wing, base, settings):
    """Beam of the wing at its base thicknesses; the wing is left with the thicknesses it had."""
    kept = [dict(segment.structural) for segment in wing.segments]
    set_station_gauges(wing, base, np.ones(3), np.ones(3))
    beam = assemble_beam(wing, discretize_wing(wing, settings.discretization), settings)
    for segment, values in zip(wing.segments, kept):
        segment.structural.update(values)
    return beam


def check_sized_wing():
    # the wing is sized for the corners of a maneuvering envelope at two mass states. Afterwards the static
    # aeroelastic model is rebuilt here on the sized wing and each case solved again: near every station the
    # largest required change of the covers and of the webs over the cases, with the correction of the coupled
    # iteration, is zero, or the station is at the minimum thickness and needs less.
    analyses = build_analyses()
    vehicle  = analyses.vehicle
    wing     = vehicle.wings.main_wing
    settings = analyses.aerostructures.settings
    states   = [Data(tag='heavy', mass=9000.0, fuel_masses={}), Data(tag='light', mass=7000.0, fuel_masses={})]
    cases    = compute_maneuver_load_cases(vehicle, 70.0, 90.0, 112.5, states, positive_limit_load=2.5)

    nodes    = discretize_wing(wing, 40)
    before   = compute_wingbox_mass(wing, nodes, assemble_beam(wing, nodes, settings)).total
    sizing   = size_wingbox_to_limit_loads(analyses, cases, number_of_stations=6)
    assert sizing.converged
    assert len(sizing.cover_gauge_factor) == 3 and np.all(sizing.cover_gauge_factor > 0) and np.all(sizing.web_gauge_factor > 0)
    thinnest = np.minimum(np.minimum(sizing.gauges.top_skin, sizing.gauges.bottom_skin), np.minimum(sizing.gauges.front_web, sizing.gauges.rear_web))
    assert np.all(thinnest >= settings.minimum_gauge_thickness * (1 - 1e-9))
    # the bending moment falls to the tip, so the covers thin toward it
    assert sizing.gauges.top_skin[0] > sizing.gauges.top_skin[1] >= sizing.gauges.top_skin[2]
    assert sizing.mass.total < before

    # independent pass over the sized wing
    model    = build_static_aeroelastic_model(vehicle, analyses.aerodynamics.settings, settings, np.unique([c.mach_number for c in cases]),
                                              angles_of_attack=np.linspace(-12.0, 20.0, 9) * Units.degrees, number_of_stations=6)
    w        = model.wings.main_wing
    nearest  = np.argmin(np.abs(np.abs(w.node_data.Y_elems)[:, None] / SEMI_SPAN - sizing.station_span_fraction[None, :]), axis=1)
    largest  = np.zeros((2, 3))
    for case in cases:
        solution = solve_case(model, case, 'main_wing', settings)
        result   = solution.results.main_wing
        assert abs(result.CLift - case.lift_coefficient) < 1e-6 * abs(case.lift_coefficient)
        required = required_gauge_ratio(wing, result.stresses, result.margins, settings.factor_of_safety)
        check    = [c for c in sizing.coupled if c.tag == case.tag]
        for g, ratio in enumerate((required.cover_ratio, required.web_ratio)):
            for k in range(3):
                correction    = check[0].coupled_required_ratio[g, k] / check[0].model_required_ratio[g, k] if check else 1.0
                largest[g, k] = max(largest[g, k], np.max(ratio[nearest == k]) * correction)
    for g, group in enumerate((sizing.covers, sizing.webs)):
        for k in range(3):
            if group.at_minimum_gauge[k]:
                assert largest[g, k] < 1.005, (g, k, largest[g, k])
            else:
                assert abs(largest[g, k] - 1) < 0.01, (g, k, largest[g, k])

    # the governing cases were solved with the coupled iteration, which agrees with the model on this stiff wing
    assert len(sizing.coupled) >= 1
    for check in sizing.coupled:
        assert check.iteration_converged
        assert abs(check.lift_coefficient / [c for c in cases if c.tag == check.tag][0].lift_coefficient - 1) < 1e-3
        assert abs(check.model_largest_normal_stress / check.coupled_largest_normal_stress - 1) < 0.03, (check.model_largest_normal_stress, check.coupled_largest_normal_stress)
    print(f'  sized in {sizing.iterations} trials: skins {np.round(1e3 * sizing.gauges.top_skin, 2).tolist()} mm, webs {np.round(1e3 * sizing.gauges.front_web, 2).tolist()} mm, '
          f'wing box {before:.0f} -> {sizing.mass.total:.0f} kg, covers {sizing.covers.governing_mode}, webs {sizing.webs.governing_mode}, coupled checks {len(sizing.coupled)}')
    return


if __name__ == '__main__':
    main()
