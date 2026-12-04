# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/size_wingbox_to_limit_loads.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core                                                                      import Data
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution     import generate_vortex_distribution
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA                          import compute_margins_of_safety, assemble_beam
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing              import discretize_wing
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.assign_component_masses      import assign_component_masses
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_mass         import compute_wingbox_mass
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_wingbox_properties   import wingbox_gauges
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model     import build_static_aeroelastic_model, update_static_aeroelastic_model_structure, solve_static_aeroelastic_model, aerodynamic_conditions, wing_lift_coefficient

import numpy as np
from scipy.optimize import brentq

# ----------------------------------------------------------------------
#  size_wingbox_to_limit_loads
# ----------------------------------------------------------------------
def size_wingbox_to_limit_loads(analyses, load_cases, wing_tag='main_wing', angles_of_attack=np.linspace(-12.0, 20.0, 9)*np.pi/180,
                                number_of_stations=16, tolerance=0.005, maximum_iterations=60, confirm_with_coupled_iteration=True,
                                coupled_tolerance=1e-6, coupled_maximum_iterations=200):
    """
    Sizes the skin, stringer and spar web thicknesses of a wing's box so that its smallest margin of safety over a
    set of limit load cases is zero near each of its segment stations. The margins are those of
    compute_margins_of_safety: material strength and buckling at ultimate load.

    At each segment station three factors are found, starting from the thicknesses the wing has when the function
    is called: one for the upper cover (the upper skin and the stringers smeared into it), one for the lower cover,
    and one for the two spar webs. The thicknesses vary linearly between stations (see wingbox_gauges). Each cover
    answers to its own tension, compression (buckling of the stiffened skin and compressive yield) and shear; the
    webs answer to shear and to shear buckling. The stress near a station is taken on the elements closer to it
    than to any other station. No skin or web is made thinner than minimum_gauge_thickness of the aerostructures
    settings. The wing is left with the sized thicknesses on its segments.

    In each case the angle of attack is the one at which the wing carries the whole lift of the case. The loads come
    from the static aeroelastic model. Its aerodynamic part does not depend on the thicknesses and is built once;
    its structural part is brought up to date for each trial (update_static_aeroelastic_model_structure). Once the sizing has
    converged, the cases that govern are solved with the coupled iteration of the vortex lattice and the beam, which
    moves the lattice, at the same wing lift. The ratio of the two is applied to the model's result for that case,
    and the sizing is converged again.

    A thickness that must change is scaled by the ratio that brings the governing margin to zero if the loads do not
    change: the stress in a cover falls as one over its thickness and that in the webs as one over theirs, the
    buckling stress of a stiffened skin grows as its thickness, and that of a web as the square of its thickness.
    Thickening one cover also moves the neutral axis and changes the stress in the other, which the trials resolve.

    Assumptions:
        The wing carries the whole lift: the tail load and the lift of the fuselage are neglected. Fuel tanks that
        share one fuel are given the same fuel mass in the coupled iteration.

    Source:
        None

    Args:
        analyses          : analyses of the vehicle, with vehicle, aerodynamics (vortex lattice) and aerostructures
        load_cases        : list of Data with tag, load_factor, mach_number, dynamic_pressure [Pa], lift_coefficient (on
                            the vehicle's reference area) and fuel_masses (see compute_maneuver_load_cases)
        wing_tag          : wing to size
        angles_of_attack  : angles of attack of the static aeroelastic model's tables [rad]
        number_of_stations: stations of the static aeroelastic model on each wing
        tolerance         : a station is sized when its required change of thickness is below this fraction
        maximum_iterations: trials of the thicknesses, over all passes
        confirm_with_coupled_iteration : False sizes on the static aeroelastic model alone
        coupled_tolerance, coupled_maximum_iterations : convergence of the coupled iteration (change in deflection over span)

    Returns:
        Data with
          converged             : True if every station is sized
          station_span_fraction : spanwise position of each segment station, fraction of the semispan
          upper_cover_gauge_factor, lower_cover_gauge_factor, web_gauge_factor : thickness at each station over the
                                  thickness it had at the call
          gauges                : Data of the sized thicknesses at each station (see wingbox_gauges) [m]
          upper_cover, lower_cover, webs : Data for each group with, at each station, at_minimum_gauge, required_ratio
                                  (last required change of thickness, one when sized), governing_case and governing_mode
          mass                  : Data of compute_wingbox_mass for the sized wing box
          cases                 : list of Data for each load case on the sized wing (angle of attack, tip deflection over
                                  semispan, smallest margin, whether the model is within its validated range)
          coupled               : list of Data for each case solved with the coupled iteration: tip deflection, tip twist,
                                  largest normal stress, and the required ratios of each group at each station
                                  from the model and from the iteration
          iterations            : number of trials of the thicknesses
          history               : required ratio of the covers and webs at each station in each trial (trials, 2, stations)
    """
    vehicle       = analyses.vehicle
    wing          = vehicle.wings[wing_tag]
    settings      = analyses.aerostructures.settings
    segments      = list(wing.segments)
    semi_span     = wing.spans.projected / (1 + wing.xz_plane_symmetric)
    stations      = np.array([segment.percent_span_location for segment in segments])
    base          = wingbox_gauges(wing, stations * semi_span, semi_span)
    groups        = ('upper_cover', 'lower_cover', 'webs')
    minimum       = np.array([settings.minimum_gauge_thickness / base.top_skin,
                              settings.minimum_gauge_thickness / base.bottom_skin,
                              settings.minimum_gauge_thickness / np.minimum(base.front_web, base.rear_web)])
    mach_numbers  = np.unique([case.mach_number for case in load_cases])
    n_stations    = len(segments)
    columns       = np.arange(n_stations)

    # one row for each group: upper cover, lower cover, webs
    factor        = np.maximum(np.ones((3, n_stations)), minimum)
    correction    = np.ones((len(load_cases), 3, n_stations))
    coupled       = []
    converged     = False
    confirmed     = not confirm_with_coupled_iteration

    set_station_gauges(wing, base, factor[0], factor[1], factor[2])
    model   = build_static_aeroelastic_model(vehicle, analyses.aerodynamics.settings, settings, mach_numbers,
                                             angles_of_attack=angles_of_attack, number_of_stations=number_of_stations)
    w       = model.wings[wing_tag]
    nearest = np.argmin(np.abs(np.abs(w.node_data.Y_elems)[:, None] / semi_span - stations[None, :]), axis=1)
    history = []

    for iteration in range(maximum_iterations):
        set_station_gauges(wing, base, factor[0], factor[1], factor[2])
        update_static_aeroelastic_model_structure(model, vehicle, settings)

        # each case on the static aeroelastic model, at the angle of attack at which the wing carries its lift
        cases, ratios, modes = [], [], []
        for case in load_cases:
            solution = solve_case(model, case, wing_tag, settings)
            required = required_gauge_ratio(wing, solution.results[wing_tag].stresses, solution.results[wing_tag].margins, settings.factor_of_safety)
            cases.append(solution)
            ratios.append(station_maximum(required, nearest, n_stations))
            modes.append(station_modes(required, nearest, n_stations))
        ratios = np.array(ratios)

        # the governing case of each station and group, with the correction of the coupled iteration where there is one
        corrected      = ratios * correction
        governing      = np.argmax(corrected, axis=0)
        station_ratio  = np.array([corrected[governing[g], g, columns] for g in range(3)])
        at_minimum     = factor <= minimum * (1 + 1e-9)
        history.append(station_ratio)
        sized          = (np.abs(station_ratio - 1) < tolerance) | (at_minimum & (station_ratio < 1 + tolerance))

        if np.all(sized):
            converged = True
            if confirmed:
                break
            # the cases that govern, solved with the coupled iteration at the same wing lift
            coupled    = []
            new        = correction.copy()
            for c in np.unique(governing):
                check  = solve_case_coupled(analyses, load_cases[c], cases[c], wing_tag, coupled_tolerance, coupled_maximum_iterations)
                check.model_required_ratio   = ratios[c]
                check.coupled_required_ratio = station_maximum(check.required, nearest, n_stations)
                new[c] = check.coupled_required_ratio / ratios[c]
                coupled.append(check)
            governed   = governing[None, :, :] == np.arange(len(load_cases))[:, None, None]
            confirmed  = np.all(np.abs(new - correction)[governed] < tolerance)
            correction = np.where(governed, new, correction)
            if confirmed:
                break
            converged  = False
            continue

        factor = np.maximum(factor * station_ratio, minimum)

    sizing                       = Data()
    sizing.converged             = bool(converged and confirmed)
    sizing.station_span_fraction = stations
    sizing.upper_cover_gauge_factor = factor[0]
    sizing.lower_cover_gauge_factor = factor[1]
    sizing.web_gauge_factor         = factor[2]
    sizing.gauges                = wingbox_gauges(wing, stations * semi_span, semi_span)
    for g, group in enumerate(groups):
        sizing[group]                  = Data()
        sizing[group].at_minimum_gauge = at_minimum[g]
        sizing[group].required_ratio   = station_ratio[g]
        sizing[group].governing_case   = [load_cases[c].tag for c in governing[g]]
        sizing[group].governing_mode   = [modes[c][g][k] for k, c in enumerate(governing[g])]
    sizing.mass                  = compute_wingbox_mass(wing, w.node_data, w.beam)
    sizing.cases                 = [case_summary(case, solution, wing_tag) for case, solution in zip(load_cases, cases)]
    sizing.coupled               = coupled
    sizing.iterations            = iteration + 1
    sizing.history               = np.array(history)
    return sizing


# ----------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------
def set_station_gauges(wing, base, upper_cover_factor, lower_cover_factor, web_factor):
    """Sets the thicknesses of each segment station of the wing: the upper cover, the lower cover and the webs to
    their factor times the base thicknesses."""
    for k, segment in enumerate(wing.segments):
        segment.structural.top_skin_thickness                = upper_cover_factor[k] * base.top_skin[k]
        segment.structural.top_stringer_smeared_thickness    = upper_cover_factor[k] * base.top_stringer[k]
        segment.structural.bottom_skin_thickness             = lower_cover_factor[k] * base.bottom_skin[k]
        segment.structural.bottom_stringer_smeared_thickness = lower_cover_factor[k] * base.bottom_stringer[k]
        segment.structural.front_spar_web_thickness          = web_factor[k] * base.front_web[k]
        segment.structural.rear_spar_web_thickness           = web_factor[k] * base.rear_web[k]
    return


def required_gauge_ratio(wing, stresses, margins, factor_of_safety):
    """
    Ratio by which the thicknesses of the upper cover, of the lower cover and of the webs of each element must
    change for the smallest margin of each to be zero under the same loads, and the failure mode that sets it.

    The normal stress and the shear stress in a cover fall as one over its thickness, while the buckling stress of
    a stiffened skin grows as that thickness. The shear in a web falls as one over the web thickness and its
    buckling stress grows as the square of it.

    Returns:
        Data with upper_cover_ratio, lower_cover_ratio, web_ratio (elements,) and upper_cover_mode,
        lower_cover_mode, web_mode (lists of names)
    """
    material = wing.structural.material
    compressive_yield = material.yield_compressive_strength
    if compressive_yield is None:
        compressive_yield = material.yield_tensile_strength
    buckling = margins.buckling
    j        = factor_of_safety

    cover_names = ['tension', 'compressive yield', 'skin buckling', 'skin shear']
    required    = Data()
    for cover, tension, compression, buckling_stress, shear in (
            ('upper_cover', stresses.upper_skin_tension, stresses.upper_skin_compression, buckling.upper_skin_buckling_stress, stresses.upper_skin_shear),
            ('lower_cover', stresses.lower_skin_tension, stresses.lower_skin_compression, buckling.lower_skin_buckling_stress, stresses.lower_skin_shear)):
        ratios = np.array([np.maximum(j * tension / material.ultimate_tensile_strength, tension / material.yield_tensile_strength),
                           j * compression / compressive_yield,
                           np.sqrt(j * compression / buckling_stress),
                           np.maximum(j * shear / material.ultimate_shear_strength, shear / material.yield_shear_strength)])
        required[cover + '_ratio'] = np.max(ratios, axis=0)
        required[cover + '_mode']  = [cover_names[i] for i in np.argmax(ratios, axis=0)]

    web_names  = ['web shear', 'web buckling']
    web_shear  = np.maximum(stresses.front_web_shear, stresses.rear_web_shear)
    web_ratios = np.array([np.maximum(j * web_shear / material.ultimate_shear_strength, web_shear / material.yield_shear_strength),
                           np.cbrt(np.maximum(j * stresses.front_web_shear / buckling.front_web_buckling_stress, j * stresses.rear_web_shear / buckling.rear_web_buckling_stress))])
    required.web_ratio = np.max(web_ratios, axis=0)
    required.web_mode  = [web_names[i] for i in np.argmax(web_ratios, axis=0)]
    return required


def station_maximum(required, nearest, number_of_stations):
    """Largest required ratio of the upper cover, the lower cover and the webs (one row each) over the elements
    nearest to each station."""
    return np.array([[np.max(ratio[nearest == k]) for k in range(number_of_stations)]
                     for ratio in (required.upper_cover_ratio, required.lower_cover_ratio, required.web_ratio)])


def station_modes(required, nearest, number_of_stations):
    """Failure mode of the element that needs the largest thickness near each station, for each group."""
    modes = []
    for ratio, mode in ((required.upper_cover_ratio, required.upper_cover_mode), (required.lower_cover_ratio, required.lower_cover_mode),
                        (required.web_ratio, required.web_mode)):
        row = []
        for k in range(number_of_stations):
            elements = np.where(nearest == k)[0]
            row.append(mode[elements[np.argmax(ratio[elements])]])
        modes.append(row)
    return modes


def solve_case(model, case, wing_tag, settings):
    """A load case on the static aeroelastic model, at the angle of attack at which the wing carries the case's lift."""
    def solve(alpha):
        return solve_static_aeroelastic_model(model, case.mach_number, case.dynamic_pressure, alpha, load_factor=case.load_factor,
                                              fuel_masses=case.fuel_masses, factor_of_safety=settings.factor_of_safety,
                                              panel_efficiency=settings.stiffened_panel_efficiency)
    def lift_error(alpha):
        return solve(alpha)[wing_tag].CLift - case.lift_coefficient

    solution         = Data()
    solution.alpha   = brentq(lift_error, -40.0 * np.pi / 180, 40.0 * np.pi / 180, xtol=1e-8)
    solution.results = solve(solution.alpha)
    solution.lift_curve_slope = (solve(solution.alpha + 1e-3)[wing_tag].CLift - solution.results[wing_tag].CLift) / 1e-3
    return solution


def solve_case_coupled(analyses, case, solution, wing_tag, tolerance, maximum_iterations):
    """
    A load case with the coupled iteration of the vortex lattice and the beam, at the angle of attack at which the
    wing carries the case's lift, found by the secant method from the static aeroelastic model's angle of attack.
    """
    # imported here: the vortex lattice training imports the finite element package, which holds this file
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import _converge_aeroelastic

    vehicle  = analyses.vehicle
    wing     = vehicle.wings[wing_tag]
    settings = analyses.aerostructures.settings
    load_factor_before   = settings.load_factor
    settings.load_factor = case.load_factor

    def solve(alpha):
        conditions                                       = aerodynamic_conditions(case.mach_number, alpha)
        conditions.freestream.dynamic_pressure           = np.array([[case.dynamic_pressure]])
        conditions.freestream.density                    = np.array([[1.225]])
        conditions.freestream.gravitational_acceleration = np.array([[9.81]])
        conditions.aerostructures                        = Data()
        conditions.control_surfaces                      = Data()
        conditions.weights                               = Data(components=Data(mass=Data()))
        for lifting_surface in vehicle.wings.values():
            if lifting_surface.vertical:
                continue
            masses = assign_component_masses(vehicle, lifting_surface, discretize_wing(lifting_surface, settings.discretization))
            for entry in masses.fuel_points:
                conditions.weights.components.mass[entry[1]] = np.array([[case.fuel_masses.get(entry[4], 0.0)]])
            for entry in masses.fuel_spread:
                conditions.weights.components.mass[entry[0]] = np.array([[case.fuel_masses.get(entry[4], 0.0)]])
        jig_VD = generate_vortex_distribution(conditions, analyses.aerodynamics.settings, vehicle)
        VLM_results, structural, history = _converge_aeroelastic(conditions, analyses.aerodynamics.settings, vehicle, analyses.aerostructures, jig_VD, tolerance, maximum_iterations)
        return VLM_results, structural, len(history) < maximum_iterations

    # secant on the angle of attack, starting from the model's angle and lift-curve slope
    alpha_1                 = solution.alpha
    VLM_1, structural, done = solve(alpha_1)
    lift_1                  = wing_lift_coefficient(VLM_1, vehicle, wing_tag)
    alpha_2                 = alpha_1 + (case.lift_coefficient - lift_1) / solution.lift_curve_slope
    for trial in range(6):
        if abs(lift_1 - case.lift_coefficient) < 1e-4 * abs(case.lift_coefficient):
            break
        VLM_2, structural, done = solve(alpha_2)
        lift_2                  = wing_lift_coefficient(VLM_2, vehicle, wing_tag)
        slope                   = (lift_2 - lift_1) / (alpha_2 - alpha_1)
        alpha_1, lift_1         = alpha_2, lift_2
        alpha_2                 = alpha_1 + (case.lift_coefficient - lift_1) / slope
    settings.load_factor = load_factor_before

    # stresses and margins of the iteration's solution, as for the model
    r        = structural[wing_tag]
    stresses = Data()
    stresses.corner_stress          = r.corner_stress[0]
    stresses.tension_stress         = np.maximum(np.max(r.corner_stress[0], axis=1), 0.0)
    stresses.upper_skin_tension     = np.maximum(np.max(r.corner_stress[0][:, 0:2], axis=1), 0.0)
    stresses.lower_skin_tension     = np.maximum(np.max(r.corner_stress[0][:, 2:4], axis=1), 0.0)
    stresses.upper_skin_compression = np.maximum(-np.min(r.corner_stress[0][:, 0:2], axis=1), 0.0)
    stresses.lower_skin_compression = np.maximum(-np.min(r.corner_stress[0][:, 2:4], axis=1), 0.0)
    stresses.normal_stress          = r.normal_stress[0]
    stresses.front_web_shear        = r.front_web_shear[0]
    stresses.rear_web_shear         = r.rear_web_shear[0]
    stresses.upper_skin_shear       = r.upper_skin_shear[0]
    stresses.lower_skin_shear       = r.lower_skin_shear[0]
    stresses.skin_shear             = np.maximum(r.upper_skin_shear[0], r.lower_skin_shear[0])
    stresses.shear_stress           = r.shear_stress[0]
    node_data = r.structural_node_data
    beam      = assemble_beam(wing, node_data, settings)
    margins   = compute_margins_of_safety(wing, node_data, beam, stresses, settings.factor_of_safety, settings.stiffened_panel_efficiency)
    required  = required_gauge_ratio(wing, stresses, margins, settings.factor_of_safety)

    model_wing = solution.results[wing_tag]
    check      = Data()
    check.tag                          = case.tag
    check.iteration_converged          = bool(done)
    check.alpha                        = alpha_1
    check.model_alpha                  = solution.alpha
    check.lift_coefficient             = lift_1
    check.coupled_tip_deflection       = float(r.deflection[0, -1, 2])
    check.model_tip_deflection         = float(model_wing.deflection[-1, 2])
    check.coupled_tip_twist            = float(r.rotation[0, -1, 1])
    check.model_tip_twist              = float(model_wing.rotation[-1, 1])
    check.coupled_largest_normal_stress = float(np.max(r.normal_stress[0]))
    check.model_largest_normal_stress  = float(np.max(model_wing.normal_stress))
    check.required                     = required
    return check


def case_summary(case, solution, wing_tag):
    """Angle of attack, tip deflection, smallest margins and validity of one solved case."""
    wing    = solution.results[wing_tag]
    summary = Data()
    summary.tag                    = case.tag
    summary.alpha                  = solution.alpha
    summary.tip_deflection         = float(wing.deflection[-1, 2])
    summary.tip_deflection_ratio   = float(wing.tip_deflection_ratio)
    summary.largest_normal_stress  = float(np.max(wing.normal_stress))
    summary.margin_of_safety       = float(np.min(wing.margin_of_safety))
    summary.strength_margin        = float(np.min(wing.strength_margin))
    summary.buckling_margin        = float(np.min(wing.buckling_margin))
    summary.within_validated_range = bool(solution.results.within_validated_range)
    return summary
