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
from RCAIDE.Library.Methods.Aerostructures.Common.compute_flap_load_cases                       import compute_flap_load_cases
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing              import discretize_wing
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA                          import assemble_beam, solve_beam, recover_stresses, compute_margins_of_safety
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_mass         import compute_wingbox_mass
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model     import build_static_aeroelastic_model, update_static_aeroelastic_model_structure, solve_static_aeroelastic_model
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.size_wingbox_to_limit_loads  import size_wingbox_to_limit_loads, required_gauge_ratio, set_station_gauges, solve_case, solve_case_coupled
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    check_required_gauge_ratio()
    check_updated_model_equals_a_new_one()
    check_sized_wing()
    check_result_without_convergence_is_one_wing()
    check_inputs_are_checked()
    check_flapped_cases()
    print('test_size_wingbox passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def base_gauges(wing):
    """The wing's own thicknesses at each of its three segment stations."""
    structure = wing.structural
    return Data(top_skin=np.full(3, structure.top_skin.thickness), bottom_skin=np.full(3, structure.bottom_skin.thickness),
                top_stringer=np.full(3, structure.top_skin.stringer_smeared_thickness), bottom_stringer=np.full(3, structure.bottom_skin.stringer_smeared_thickness),
                front_web=np.full(3, structure.front_spar.web_thickness), rear_web=np.full(3, structure.rear_spar.web_thickness))


def build_analyses(with_flap=False, span=20.0):
    """A rectangular, unswept wing of three segment stations, with its vortex lattice and beam analyses, and, if
    with_flap, a flap of 25% of the chord from 10% to 60% of the semispan, not deflected. Span 20 m unless given,
    chord 2 m. The reference area of the vehicle is that of the 20 m wing."""
    vehicle                             = RCAIDE.Vehicle()
    vehicle.tag                         = 'straight_wing'
    vehicle.reference_area              = 40.0
    vehicle.mass_properties.max_takeoff = 9000.0

    wing                         = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag                     = 'main_wing'
    wing.spans.projected         = span
    wing.chords.root             = 2.0
    wing.chords.tip              = 2.0
    wing.chords.mean_aerodynamic = 2.0
    wing.taper                   = 1.0
    wing.areas.reference         = 2.0 * span
    wing.aspect_ratio            = span / 2.0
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
    if with_flap:
        flap                     = RCAIDE.Library.Components.Wings.Control_Surfaces.Flap()
        flap.tag                 = 'flap'
        flap.span_fraction_start = 0.1
        flap.span_fraction_end   = 0.6
        flap.chord_fraction      = 0.25
        wing.append_control_surface(flap)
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
    base     = base_gauges(wing)

    for tip_force, upper_mode in [(4.0e5, 'compressive yield'), (2.0e4, 'skin buckling')]:
        upper, lower, web = 1.0, 1.0, 1.0
        for trial in range(40):
            set_station_gauges(wing, base, np.full(3, upper), np.full(3, lower), np.full(3, web))
            beam     = assemble_beam(wing, nodes, settings)
            F        = np.zeros(beam.total_dof)
            F[-4]    = tip_force
            stresses = recover_stresses(wing, nodes, beam, solve_beam(beam, F), zeros, zeros, zeros, zeros)
            margins  = compute_margins_of_safety(wing, nodes, beam, stresses, settings.factor_of_safety, settings.stiffened_panel_efficiency)
            required = required_gauge_ratio(wing, stresses, margins, settings.factor_of_safety)
            upper   *= np.max(required.upper_cover_ratio)
            lower   *= np.max(required.lower_cover_ratio)
            web     *= np.max(required.web_ratio)
        for ratio in (required.upper_cover_ratio, required.lower_cover_ratio, required.web_ratio):
            assert abs(np.max(ratio) - 1) < 1e-6, (tip_force, np.max(ratio))
        assert abs(np.min(margins.margin_of_safety)) < 1e-5, (tip_force, np.min(margins.margin_of_safety))
        # the moment of an upward tip force is largest at the root: the upper cover is in compression there, in the
        # expected mode, and the lower cover in tension, at its own limit
        assert int(np.argmax(required.upper_cover_ratio)) == 0 and required.upper_cover_mode[0] == upper_mode, (tip_force, required.upper_cover_mode[0])
        assert int(np.argmax(required.lower_cover_ratio)) == 0 and required.lower_cover_mode[0] == 'tension'
        assert abs(margins.tension_margin[0]) < 1e-5 and abs(margins.buckling.upper_skin_margin[0]) < 1e-5
        # the lower cover in tension needs less material than the upper cover in compression
        assert lower < upper
        # the shear force is the same along the beam and the section is uniform, so every web element is at its limit
        assert np.allclose(required.web_ratio, 1.0, atol=1e-6)
    return


def check_updated_model_equals_a_new_one():
    # a static aeroelastic model built for one set of thicknesses and brought up to date for another is the model
    # built for the second set: the aerodynamic loads are the same, and the beams and their responses are new
    analyses = build_analyses()
    vehicle  = analyses.vehicle
    wing     = vehicle.wings.main_wing
    settings = analyses.aerostructures.settings
    base     = base_gauges(wing)
    build    = lambda: build_static_aeroelastic_model(vehicle, analyses.aerodynamics.settings, settings, [0.2, 0.3],
                                                      angles_of_attack=np.linspace(-4.0, 12.0, 5) * Units.degrees, number_of_stations=6)

    set_station_gauges(wing, base, np.ones(3), np.ones(3), np.ones(3))
    updated  = build()
    set_station_gauges(wing, base, np.array([0.9, 0.5, 0.2]), np.array([0.8, 0.4, 0.15]), np.array([0.7, 0.6, 0.3]))
    update_static_aeroelastic_model_structure(updated, vehicle, settings)
    new      = build()

    a, b = updated.wings.main_wing, new.wings.main_wing
    for key in ('load_rigid', 'load_G', 'u_rigid', 'load_reference', 'u_reference', 'G', 'u_fixed', 'load_fixed', 'CLift_rigid', 'dCLift_deta'):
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
    set_station_gauges(wing, base, np.ones(3), np.ones(3), np.ones(3))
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
    # the main wing is given 1.74 times the sized wing box mass, marked as given for the weight build-ups
    assert abs(sizing.wing_mass - 1.74 * sizing.mass.total) < 1e-9 * sizing.wing_mass
    assert wing.mass_properties.mass == sizing.wing_mass and not wing.mass_properties.calculated_flag
    for factor in (sizing.upper_cover_gauge_factor, sizing.lower_cover_gauge_factor, sizing.web_gauge_factor):
        assert len(factor) == 3 and np.all(factor > 0)
    thinnest = np.minimum(np.minimum(sizing.gauges.top_skin, sizing.gauges.bottom_skin), np.minimum(sizing.gauges.front_web, sizing.gauges.rear_web))
    assert np.all(thinnest >= settings.minimum_gauge_thickness * (1 - 1e-9))
    # the bending moment falls to the tip, so the covers thin toward it
    assert sizing.gauges.top_skin[0] > sizing.gauges.top_skin[1] >= sizing.gauges.top_skin[2]
    assert sizing.mass.total < before

    # independent pass over the sized wing
    model    = build_static_aeroelastic_model(vehicle, analyses.aerodynamics.settings, settings, np.unique([c.mach_number for c in cases]),
                                              angles_of_attack=np.linspace(-12.0, 20.0, 9) * Units.degrees, number_of_stations=6)
    w        = model.wings.main_wing
    nearest  = np.argmin(np.abs(np.abs(w.node_data.Y_elems)[:, None] / w.node_data.total_span - sizing.station_span_fraction[None, :]), axis=1)
    largest  = np.zeros((3, 3))
    for case in cases:
        solution = solve_case(model, case, 'main_wing', settings)
        result   = solution.results.main_wing
        assert abs(result.CLift - case.lift_coefficient) < 1e-6 * abs(case.lift_coefficient)
        required = required_gauge_ratio(wing, result.stresses, result.margins, settings.factor_of_safety)
        check    = [c for c in sizing.coupled if c.tag == case.tag]
        for g, ratio in enumerate((required.upper_cover_ratio, required.lower_cover_ratio, required.web_ratio)):
            for k in range(3):
                correction    = check[0].coupled_required_ratio[g, k] / check[0].model_required_ratio[g, k] if check else 1.0
                largest[g, k] = max(largest[g, k], np.max(ratio[nearest == k]) * correction)
    for g, group in enumerate((sizing.upper_cover, sizing.lower_cover, sizing.webs)):
        for k in range(3):
            if group.at_minimum_gauge[k]:
                assert largest[g, k] < 1.005, (g, k, largest[g, k])
            else:
                assert abs(largest[g, k] - 1) < 0.01, (g, k, largest[g, k])

    # every case was solved with the coupled iteration, which agrees with the model on this stiff wing, and no case
    # needs more thickness than the tolerance once its correction is applied
    assert len(sizing.coupled) == len(cases)
    for summary in sizing.cases:
        assert summary.required_thickness_ratio < 1.005 and summary.largest_coupled_correction < 1.05, (summary.tag, summary.required_thickness_ratio)
    for check in sizing.coupled:
        assert check.iteration_converged and check.lift_converged
        assert abs(check.lift_coefficient / [c for c in cases if c.tag == check.tag][0].lift_coefficient - 1) < 1e-3
        assert abs(check.model_largest_normal_stress / check.coupled_largest_normal_stress - 1) < 0.03, (check.model_largest_normal_stress, check.coupled_largest_normal_stress)
    print(f'  sized in {sizing.iterations} trials: upper skin {np.round(1e3 * sizing.gauges.top_skin, 2).tolist()} mm, lower skin {np.round(1e3 * sizing.gauges.bottom_skin, 2).tolist()} mm, webs {np.round(1e3 * sizing.gauges.front_web, 2).tolist()} mm, '
          f'wing box {before:.0f} -> {sizing.mass.total:.0f} kg, upper cover {sizing.upper_cover.governing_mode}, lower cover {sizing.lower_cover.governing_mode}, webs {sizing.webs.governing_mode}, coupled checks {len(sizing.coupled)}')
    return


def check_result_without_convergence_is_one_wing():
    # stopped after three trials, the sizing has not converged, and what it returns describes one wing: the factors,
    # the thicknesses, the wing as it is left and the mass all belong to the last wing analyzed
    analyses = build_analyses()
    vehicle  = analyses.vehicle
    wing     = vehicle.wings.main_wing
    settings = analyses.aerostructures.settings
    base     = base_gauges(wing)
    states   = [Data(tag='heavy', mass=9000.0, fuel_masses={})]
    cases    = compute_maneuver_load_cases(vehicle, 70.0, 90.0, 112.5, states, positive_limit_load=2.5)
    sizing   = size_wingbox_to_limit_loads(analyses, cases, number_of_stations=6, maximum_iterations=3, confirm_with_coupled_iteration=False,
                                           wing_to_wing_box_mass_ratio=1.5)
    assert not sizing.converged and sizing.iterations == 3
    # the wing mass follows a given ratio, not only the default
    assert abs(sizing.wing_mass - 1.5 * sizing.mass.total) < 1e-9 * sizing.wing_mass
    assert wing.mass_properties.mass == sizing.wing_mass and not wing.mass_properties.calculated_flag
    assert np.allclose(sizing.upper_cover_gauge_factor * base.top_skin,    sizing.gauges.top_skin,    rtol=1e-12)
    assert np.allclose(sizing.lower_cover_gauge_factor * base.bottom_skin, sizing.gauges.bottom_skin, rtol=1e-12)
    assert np.allclose(sizing.web_gauge_factor * base.front_web,           sizing.gauges.front_web,   rtol=1e-12)
    assert np.allclose([segment.structural.top_skin.thickness for segment in wing.segments], sizing.gauges.top_skin, rtol=1e-12)
    nodes    = discretize_wing(wing, settings.discretization)
    assert abs(compute_wingbox_mass(wing, nodes, assemble_beam(wing, nodes, settings)).total - sizing.mass.total) < 1e-9 * sizing.mass.total

    # no ratio: the wing's mass and its flag are left as they were
    wing.mass_properties.mass            = 1234.0
    wing.mass_properties.calculated_flag = True
    sizing   = size_wingbox_to_limit_loads(analyses, cases, number_of_stations=6, maximum_iterations=1, confirm_with_coupled_iteration=False,
                                           wing_to_wing_box_mass_ratio=None)
    assert sizing.wing_mass is None
    assert wing.mass_properties.mass == 1234.0 and wing.mass_properties.calculated_flag
    return


def check_inputs_are_checked():
    # what cannot be sized is refused with a reason, before any model is built, and the wing is given back as it came
    analyses = build_analyses()
    vehicle  = analyses.vehicle
    wing     = vehicle.wings.main_wing
    settings = analyses.aerostructures.settings
    states   = [Data(tag='heavy', mass=9000.0, fuel_masses={})]
    cases    = compute_maneuver_load_cases(vehicle, 70.0, 90.0, 112.5, states, positive_limit_load=2.5)

    def refused(**changes):
        try:
            size_wingbox_to_limit_loads(analyses, changes.pop('cases', cases), number_of_stations=6, confirm_with_coupled_iteration=False, **changes)
        except ValueError:
            return True
        return False

    # no load case
    assert refused(cases=[])
    # three stations on two elements: one station has no element of its own
    elements, settings.discretization = settings.discretization, 2
    assert refused()
    settings.discretization = elements
    # a lift that no angle of attack carries
    impossible = Data(cases[0])
    impossible.lift_coefficient = 50.0
    assert refused(cases=[impossible])
    for segment in wing.segments:
        assert abs(segment.structural.top_skin.thickness - wing.structural.top_skin.thickness) < 1e-15
        assert abs(segment.structural.front_spar.web_thickness - wing.structural.front_spar.web_thickness) < 1e-15
    # a deflection of a control surface that the wing does not have
    unknown = Data(cases[0])
    unknown.control_surface_deflections = {'slat': 0.1}
    assert refused(cases=[unknown])
    # a rib spacing of zero
    wing.structural.rib.spacing = 0.0
    assert refused()
    return


def check_flapped_cases():
    # a flap case is solved on a model of the wing with its flap deflected, which the sizing builds on the vehicle it
    # sizes and then gives back undeflected. Here the sizing stops after its first trial, so the wing keeps its
    # thicknesses, and its result for the flap case is compared with a model built here on the vehicle with the flap
    # deflected throughout
    analyses = build_analyses(with_flap=True)
    vehicle  = analyses.vehicle
    flap     = vehicle.wings.main_wing.control_surfaces.flap
    settings = analyses.aerostructures.settings
    flapped  = compute_flap_load_cases(vehicle, [Data(tag='takeoff', mass=9000.0, fuel_masses={}, control_surface_deflections={'flap': 20.0 * Units.degrees},
                                                      maximum_lift_coefficient=1.8, stall_speed_factor=1.6)])[0]
    clean    = Data(flapped)
    clean.tag, clean.control_surface_deflections = 'same case without flaps', {}
    sizing   = size_wingbox_to_limit_loads(analyses, [clean, flapped], number_of_stations=6, maximum_iterations=1, confirm_with_coupled_iteration=False)
    assert flap.deflection == 0.0

    flap.deflection = 20.0 * Units.degrees
    model    = build_static_aeroelastic_model(vehicle, analyses.aerodynamics.settings, settings, [flapped.mach_number],
                                              angles_of_attack=np.linspace(-12.0, 20.0, 9) * Units.degrees, number_of_stations=6)
    solution = solve_case(model, flapped, 'main_wing', settings)
    flap.deflection = 0.0
    summary  = sizing.cases[1]
    assert abs(summary.alpha - solution.alpha) < 1e-9 and abs(summary.tip_deflection / float(solution.results.main_wing.deflection[-1, 2]) - 1) < 1e-9

    # at the same lift the flap carries it inboard, at a lower angle of attack, and the tip deflects less
    assert summary.alpha < sizing.cases[0].alpha and summary.tip_deflection < sizing.cases[0].tip_deflection

    # the coupled iteration of the flap case deflects the flap while it runs, agrees with the flapped model, and
    # gives the flap back undeflected
    check = solve_case_coupled(analyses, flapped, solution, 'main_wing', 1e-6, 200)
    assert flap.deflection == 0.0 and check.iteration_converged and check.lift_converged
    assert abs(check.model_tip_deflection / check.coupled_tip_deflection - 1) < 0.01, (check.model_tip_deflection, check.coupled_tip_deflection)
    assert abs(check.model_largest_normal_stress / check.coupled_largest_normal_stress - 1) < 0.01
    return


if __name__ == '__main__':
    main()
