# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/size_wingbox_to_limit_loads.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
from RCAIDE.Framework.Core                                                                      import Data
from RCAIDE.Library.Components.Wings                                                            import Main_Wing, Blended_Wing_Body
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution     import generate_vortex_distribution
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA                          import compute_margins_of_safety, assemble_beam
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing              import discretize_wing
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.converge_aeroelastic import converge_aeroelastic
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
                                coupled_tolerance=1e-6, coupled_maximum_iterations=200, wing_to_wing_box_mass_ratio=1.74):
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

    A main wing is also given the mass of the sized wing box times wing_to_wing_box_mass_ratio, which adds what lies
    outside the box (leading and trailing edges, control surfaces, high-lift devices, joints and fasteners). The mass
    is marked as given (mass_properties.calculated_flag False), so the weight buildups and their correction factors
    keep it instead of estimating the wing. The ratio is 1.74, the 1.7372 that Ardema et al. regressed from the wing
    and wing box weights of transport aircraft.

    In each case the angle of attack is the one at which the wing carries the whole lift of the case. The loads come
    from the static aeroelastic model. Its aerodynamic part does not depend on the thicknesses and is built once;
    its structural part is brought up to date for each trial (update_static_aeroelastic_model_structure). Once the sizing has
    converged, every case is solved with the coupled iteration of the vortex lattice and the beam, which moves the
    lattice, at the same wing lift. The ratio of the two is applied to the model's result for that case, and the
    sizing is converged again, until the ratios no longer change.

    A load case may deflect control surfaces, such as the flaps of compute_flap_load_cases. One static aeroelastic
    model is built for each set of deflections, on the vehicle being sized with those deflections applied while it
    is built, and the coupled iteration of such a case applies them while it runs. The vehicle's deflections are
    given back as they were.

    A thickness that must change is scaled by the ratio that brings the governing margin to zero if the loads do not
    change: the stress in a cover falls as one over its thickness and that in the webs as one over theirs, the
    buckling stress of a stiffened skin grows as its thickness, and that of a web as the square of its thickness.
    Thickening one cover also moves the neutral axis and changes the stress in the other, which the trials resolve.

    Assumptions:
        The wing carries the whole lift: the tail load and the lift of the fuselage are neglected. The coupled
        iteration holds one fuel mass for each fuel, so tanks that share a fuel must be given the same mass.
        A station is sized when its required change of thickness is within the tolerance, so a margin of the sized
        wing can be below zero by about that tolerance times the power of its failure mode (one for stress, two
        for skin buckling, three for web buckling).

    Source:
        Ardema, M. D., Chambers, M. C., Patron, A. P., Hahn, A. S., Miura, H., and Moore, M. D., "Analytical Fuselage
        and Wing Weight Estimation of Transport Aircraft," NASA TM-110392, 1996 (wing to wing box mass ratio)

    Args:
        analyses          : analyses of the vehicle, with vehicle, aerodynamics (vortex lattice) and aerostructures
        load_cases        : list of Data with tag, load_factor, mach_number, dynamic_pressure [Pa], lift_coefficient (on
                            the vehicle's reference area), fuel_masses, gravity, density and, optionally,
                            control_surface_deflections and reference_area [m^2], the area lift_coefficient is on (see
                            compute_maneuver_load_cases and compute_flap_load_cases). A case with reference_area has
                            its lift coefficient moved onto the reference area of analyses.vehicle, so that the wing
                            carries the same lift when geometry preprocessing has changed the area
        wing_tag          : wing to size
        angles_of_attack  : angles of attack of the static aeroelastic model's tables [rad]
        number_of_stations: stations of the static aeroelastic model on each wing
        tolerance         : a station is sized when its required change of thickness is below this fraction
        maximum_iterations: trials of the thicknesses, over all passes
        confirm_with_coupled_iteration : False sizes on the static aeroelastic model alone
        coupled_tolerance, coupled_maximum_iterations : convergence of the coupled iteration (change in deflection over span)
        wing_to_wing_box_mass_ratio : mass of the wing over that of its wing box, given to a main wing (not a blended
                                  wing body); None leaves the wing's mass as it is

    Returns:
        Data with
          converged             : True if every station is sized and the coupled iteration confirms it
          station_span_fraction : spanwise position of each segment station, fraction of the semispan
          upper_cover_gauge_factor, lower_cover_gauge_factor, web_gauge_factor : thickness at each station over the
                                  thickness it had at the call
          gauges                : Data of the sized thicknesses at each station (see wingbox_gauges) [m]
          upper_cover, lower_cover, webs : Data for each group with, at each station, at_minimum_gauge, required_ratio
                                  (required change of thickness of the returned wing: within the tolerance of one, or
                                  below one at the minimum thickness), governing_case and governing_mode (the mode of
                                  the static aeroelastic model)
          mass                  : Data of compute_wingbox_mass for the sized wing box
          wing_mass             : mass given to the wing, wing_to_wing_box_mass_ratio times the wing box mass [kg], or
                                  None if the wing was not given a mass
          cases                 : list of Data for each load case on the sized wing (see case_summary)
          coupled               : list of Data for each case solved with the coupled iteration: tip deflection, tip twist,
                                  largest normal stress, whether the iteration and its lift converged, and the required
                                  ratios of each group at each station from the model and from the iteration
          iterations            : number of passes over the load cases, trials of the thicknesses and confirmations
          history               : required ratio of each group at each station in each pass (passes, 3, stations)

        The thicknesses, the mass and the cases returned are those of one wing, the last one analyzed, whether or
        not the sizing converged.
    """
    if len(load_cases) == 0:
        raise ValueError('size_wingbox_to_limit_loads needs at least one load case')
    vehicle       = analyses.vehicle
    wing          = vehicle.wings[wing_tag]

    # geometry preprocessing sets the reference area from the planform
    load_cases    = [Data(case) for case in load_cases]
    for case in load_cases:
        if 'reference_area' in case:
            case.lift_coefficient = case.lift_coefficient * case.reference_area / vehicle.reference_area
            case.reference_area   = vehicle.reference_area
    if wing.vertical:
        raise ValueError(f"wing '{wing_tag}' is vertical and has no beam model")
    settings      = analyses.aerostructures.settings
    segments      = list(wing.segments)
    semi_span     = wing.spans.projected / (1 + wing.xz_plane_symmetric)
    stations      = np.array([segment.percent_span_location for segment in segments])
    base          = wingbox_gauges(wing, stations * semi_span, semi_span)
    groups        = ('upper_cover', 'lower_cover', 'webs')
    minimum       = np.array([settings.minimum_gauge_thickness / base.top_skin,
                              settings.minimum_gauge_thickness / base.bottom_skin,
                              settings.minimum_gauge_thickness / np.minimum(base.front_web, base.rear_web)])
    n_stations    = len(segments)
    n_cases       = len(load_cases)
    columns       = np.arange(n_stations)

    # the elements that answer to each station: those nearer to it than to any other
    node_data     = discretize_wing(wing, settings.discretization, elements_by_segment=settings.discretization_by_segment)
    nearest       = np.argmin(np.abs(np.abs(node_data.Y_elems)[:, None] / semi_span - stations[None, :]), axis=1)
    without       = [segments[k].tag for k in range(n_stations) if not np.any(nearest == k)]
    if len(without) > 0:
        raise ValueError(f"segment stations {without} of wing '{wing_tag}' have no beam element nearest to them: they are closer to "
                         'another station than the length of an element. Use more elements or fewer stations.')

    # one static aeroelastic model for each set of control surface deflections among the cases
    deflection_sets = []
    case_model      = []
    for case in load_cases:
        deflections = case.control_surface_deflections if 'control_surface_deflections' in case else {}
        for surface_tag in deflections:
            if not any(surface_tag in lifting_surface.control_surfaces for lifting_surface in vehicle.wings.values()):
                raise ValueError(f"load case '{case.tag}' deflects a control surface '{surface_tag}' that no wing of the vehicle has")
        key = tuple(sorted(deflections.items()))
        if key not in deflection_sets:
            deflection_sets.append(key)
        case_model.append(deflection_sets.index(key))

    # one row for each group: upper cover, lower cover, webs
    factor        = np.maximum(np.ones((3, n_stations)), minimum)
    correction    = np.ones((n_cases, 3, n_stations))
    coupled       = []
    converged     = False
    history       = []

    try:
        set_station_gauges(wing, base, factor[0], factor[1], factor[2])
        models = []
        for m, key in enumerate(deflection_sets):
            mach_numbers = np.unique([case.mach_number for c, case in enumerate(load_cases) if case_model[c] == m])
            previous     = set_control_surface_deflections(vehicle, dict(key))
            try:
                models.append(build_static_aeroelastic_model(vehicle, analyses.aerodynamics.settings, settings, mach_numbers,
                                                             angles_of_attack=angles_of_attack, number_of_stations=number_of_stations))
            finally:
                restore_control_surface_deflections(vehicle, previous)
        w = models[0].wings[wing_tag]

        for iteration in range(maximum_iterations):
            set_station_gauges(wing, base, factor[0], factor[1], factor[2])
            for model in models:
                update_static_aeroelastic_model_structure(model, vehicle, settings)

            # each case on the static aeroelastic model of its deflections, at the angle of attack at which the wing
            # carries its lift
            cases, ratios, modes = [], [], []
            for c, case in enumerate(load_cases):
                solution = solve_case(models[case_model[c]], case, wing_tag, settings)
                required = required_gauge_ratio(wing, solution.results[wing_tag].stresses, solution.results[wing_tag].margins, settings.factor_of_safety)
                cases.append(solution)
                ratios.append(station_maximum(required, nearest, n_stations))
                modes.append(station_modes(required, nearest, n_stations))
            ratios = np.array(ratios)

            # the governing case of each station and group, with the correction of the coupled iteration
            corrected      = ratios * correction
            governing      = np.argmax(corrected, axis=0)
            station_ratio  = np.array([corrected[governing[g], g, columns] for g in range(3)])
            at_minimum     = factor <= minimum * (1 + 1e-9)
            history.append(station_ratio)
            sized          = (np.abs(station_ratio - 1) < tolerance) | (at_minimum & (station_ratio < 1 + tolerance))

            if np.all(sized):
                if not confirm_with_coupled_iteration:
                    converged = True
                    break
                # every case solved with the coupled iteration at the same wing lift: the sizing stands if the
                # corrections it was converged with have not changed
                coupled = []
                new     = np.ones_like(correction)
                for c, case in enumerate(load_cases):
                    check  = solve_case_coupled(analyses, case, cases[c], wing_tag, coupled_tolerance, coupled_maximum_iterations)
                    check.model_required_ratio   = ratios[c]
                    check.coupled_required_ratio = station_maximum(check.required, nearest, n_stations)
                    new[c] = np.where(ratios[c] > 0, check.coupled_required_ratio / np.where(ratios[c] > 0, ratios[c], 1.0), 1.0)
                    coupled.append(check)
                unchanged  = np.all(np.abs(new - correction) < tolerance)
                correction = new
                if unchanged:
                    converged = True
                    break
            elif iteration < maximum_iterations - 1:
                factor = np.maximum(factor * station_ratio, minimum)
    except Exception:
        # the wing is given back as it came
        set_station_gauges(wing, base, np.ones(n_stations), np.ones(n_stations), np.ones(n_stations))
        raise

    corrected                    = ratios * correction
    sizing                       = Data()
    sizing.converged             = bool(converged)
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
    sizing.wing_mass             = None
    if wing_to_wing_box_mass_ratio is not None and isinstance(wing, Main_Wing) and not isinstance(wing, Blended_Wing_Body):
        sizing.wing_mass                     = wing_to_wing_box_mass_ratio * sizing.mass.total
        wing.mass_properties.mass            = sizing.wing_mass
        wing.mass_properties.calculated_flag = False
    sizing.cases                 = [case_summary(case, solution, wing_tag, corrected[c], correction[c], angles_of_attack)
                                    for c, (case, solution) in enumerate(zip(load_cases, cases))]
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
        segment.structural.top_skin.thickness                     = upper_cover_factor[k] * base.top_skin[k]
        segment.structural.top_skin.stringer_smeared_thickness    = upper_cover_factor[k] * base.top_stringer[k]
        segment.structural.bottom_skin.thickness                  = lower_cover_factor[k] * base.bottom_skin[k]
        segment.structural.bottom_skin.stringer_smeared_thickness = lower_cover_factor[k] * base.bottom_stringer[k]
        segment.structural.front_spar.web_thickness               = web_factor[k] * base.front_web[k]
        segment.structural.rear_spar.web_thickness                = web_factor[k] * base.rear_web[k]
    return


def set_control_surface_deflections(vehicle, deflections):
    """Sets the deflection [rad] of each control surface named in deflections, by tag, on every wing that has it,
    and returns the deflections it replaced, by wing and control surface tag."""
    previous = {}
    for lifting_surface in vehicle.wings.values():
        for surface_tag, deflection in deflections.items():
            if surface_tag in lifting_surface.control_surfaces:
                previous[(lifting_surface.tag, surface_tag)]          = lifting_surface.control_surfaces[surface_tag].deflection
                lifting_surface.control_surfaces[surface_tag].deflection = deflection
    return previous


def restore_control_surface_deflections(vehicle, previous):
    """Gives back the deflections that set_control_surface_deflections replaced."""
    for (wing_tag, surface_tag), deflection in previous.items():
        vehicle.wings[wing_tag].control_surfaces[surface_tag].deflection = deflection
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
        return solve_static_aeroelastic_model(model, case.mach_number, case.dynamic_pressure, alpha, load_factor=case.load_factor, gravity=case.gravity,
                                              fuel_masses=case.fuel_masses, factor_of_safety=settings.factor_of_safety,
                                              panel_efficiency=settings.stiffened_panel_efficiency,
                                              shear_buckling_coefficient=settings.web_shear_buckling_coefficient)
    def lift_error(alpha):
        return solve(alpha)[wing_tag].CLift - case.lift_coefficient

    solution         = Data()
    lower, upper     = -40.0 * np.pi / 180, 40.0 * np.pi / 180
    if lift_error(lower) * lift_error(upper) > 0:
        raise ValueError(f"load case '{case.tag}': no angle of attack within 40 degrees carries its wing lift coefficient of {case.lift_coefficient:.3f}")
    solution.alpha   = brentq(lift_error, lower, upper, xtol=1e-8)
    solution.results = solve(solution.alpha)
    solution.lift_curve_slope = (solve(solution.alpha + 1e-3)[wing_tag].CLift - solution.results[wing_tag].CLift) / 1e-3
    return solution


def solve_case_coupled(analyses, case, solution, wing_tag, tolerance, maximum_iterations):
    """
    A load case with the coupled iteration of the vortex lattice and the beam, at the angle of attack at which the
    wing carries the case's lift, found by the secant method from the static aeroelastic model's angle of attack.
    """

    vehicle  = analyses.vehicle
    wing     = vehicle.wings[wing_tag]
    settings = analyses.aerostructures.settings

    # the flight conditions hold one mass for each fuel
    fuel_of_each = {}
    for lifting_surface in vehicle.wings.values():
        if lifting_surface.vertical:
            continue
        masses = assign_component_masses(vehicle, lifting_surface, discretize_wing(lifting_surface, settings.discretization, elements_by_segment=settings.discretization_by_segment))
        for fuel_tag, tank_tag in [(entry[1], entry[4]) for entry in masses.fuel_points] + [(entry[0], entry[4]) for entry in masses.fuel_spread]:
            mass = case.fuel_masses.get(tank_tag, 0.0)
            if abs(fuel_of_each.setdefault(fuel_tag, mass) - mass) > 1e-9 * max(abs(mass), 1.0):
                raise ValueError(f"load case '{case.tag}': the tanks that hold '{fuel_tag}' are given different fuel masses, which the "
                                 'coupled iteration cannot hold. Give them the same mass or size without the coupled iteration.')

    def solve(alpha):
        conditions                                       = aerodynamic_conditions(case.mach_number, alpha)
        conditions.freestream.dynamic_pressure           = np.array([[case.dynamic_pressure]])
        conditions.freestream.density                    = np.array([[case.density]])
        conditions.freestream.gravity = np.array([[case.gravity]])
        conditions.aerostructures                        = Data()
        conditions.control_surfaces                      = Data()
        conditions.weights                               = Data(components=Data(mass=Data()))
        for fuel_tag, mass in fuel_of_each.items():
            conditions.weights.components.mass[fuel_tag] = np.array([[mass]])
        jig_VD = generate_vortex_distribution(conditions, analyses.aerodynamics.settings, vehicle)
        VLM_results, structural, history = converge_aeroelastic(conditions, analyses.aerodynamics.settings, vehicle, analyses.aerostructures, jig_VD, tolerance, maximum_iterations)
        return VLM_results, structural, len(history) < maximum_iterations

    # secant on the angle of attack, starting from the model's angle and lift-curve slope. The load factor of the
    # analysis and the control surface deflections are the case's while it is solved, and are put back whatever happens.
    load_factor_before   = settings.load_factor
    settings.load_factor = case.load_factor
    previous             = set_control_surface_deflections(vehicle, case.control_surface_deflections if 'control_surface_deflections' in case else {})
    try:
        alpha_1                 = solution.alpha
        VLM_1, structural, done = solve(alpha_1)
        lift_1                  = wing_lift_coefficient(VLM_1, vehicle, wing_tag)
        alpha_2                 = alpha_1 + (case.lift_coefficient - lift_1) / solution.lift_curve_slope
        for trial in range(6):
            if abs(lift_1 - case.lift_coefficient) < 1e-4 * abs(case.lift_coefficient):
                break
            VLM_2, structural, done = solve(alpha_2)
            lift_2                  = wing_lift_coefficient(VLM_2, vehicle, wing_tag)
            if lift_2 == lift_1:
                break
            slope                   = (lift_2 - lift_1) / (alpha_2 - alpha_1)
            alpha_1, lift_1         = alpha_2, lift_2
            alpha_2                 = alpha_1 + (case.lift_coefficient - lift_1) / slope
    finally:
        settings.load_factor = load_factor_before
        restore_control_surface_deflections(vehicle, previous)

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
    margins   = compute_margins_of_safety(wing, node_data, beam, stresses, settings.factor_of_safety, settings.stiffened_panel_efficiency,
                                          settings.web_shear_buckling_coefficient)
    required  = required_gauge_ratio(wing, stresses, margins, settings.factor_of_safety)

    model_wing = solution.results[wing_tag]
    check      = Data()
    check.tag                          = case.tag
    check.iteration_converged          = bool(done)
    check.alpha                        = alpha_1
    check.model_alpha                  = solution.alpha
    check.lift_coefficient             = lift_1
    check.lift_converged               = bool(abs(lift_1 - case.lift_coefficient) < 1e-4 * abs(case.lift_coefficient))
    check.coupled_tip_deflection       = float(r.deflection[0, -1, 2])
    check.model_tip_deflection         = float(model_wing.deflection[-1, 2])
    check.coupled_tip_twist            = float(r.rotation[0, -1, 1])
    check.model_tip_twist              = float(model_wing.rotation[-1, 1])
    check.coupled_largest_normal_stress = float(np.max(r.normal_stress[0]))
    check.model_largest_normal_stress  = float(np.max(model_wing.normal_stress))
    check.required                     = required
    return check


def case_summary(case, solution, wing_tag, corrected_ratio, correction, angles_of_attack):
    """
    One solved load case on the wing as sized.

    Returns:
        Data with
          tag, alpha [rad], tip_deflection [m], tip_deflection_ratio (over the semispan), largest_normal_stress [Pa]
          margin_of_safety, strength_margin, buckling_margin : smallest margins of the static aeroelastic model
          required_thickness_ratio : largest required change of thickness over the wing with the correction of the
                                     coupled iteration, which is what the sizing is judged on (one or less when sized)
          largest_coupled_correction : largest ratio of the coupled iteration's required thickness to the model's
          within_validated_range   : the model's tip deflection is within its validated range
          alpha_within_table       : the angle of attack is within the angles of the model's tables
    """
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
    summary.required_thickness_ratio   = float(np.max(corrected_ratio))
    summary.largest_coupled_correction = float(np.max(correction))
    summary.within_validated_range = bool(solution.results.within_validated_range)
    summary.alpha_within_table     = bool(np.min(angles_of_attack) <= solution.alpha <= np.max(angles_of_attack))
    return summary
