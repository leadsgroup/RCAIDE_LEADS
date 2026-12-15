# VnV/Verification/derivatives/test_vortex_lattice_jax.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import copy
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Data, set_at
from RCAIDE.Library.Mission.Common.Pre_Process.geometry import geometry_preprocess_routine
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Geometry.Planform import wing_planform
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method import VLM, generate_vortex_distribution, compute_wing_induced_velocity
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method import wing_lattice_layout
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import LATTICE_FIELDS
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution import generate_aircraft_vortex_distribution, assemble_vortex_distribution
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.postprocess_vortex_distribution import postprocess_vortex_distribution, PANEL_FIELDS
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import control_surface_conditions, train_model
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.compiled_lattice_cases import Compiled_Lattice_Cases

# lattice coordinates the influence matrix is computed from
COORDINATES = ('XAH', 'YAH', 'ZAH', 'XBH', 'YBH', 'ZBH', 'XC', 'YC', 'ZC')

# lattice fields the force and moment coefficients do not depend on: the aft corners of the panels, which only
# place the trailing edge, and the wing areas, which only scale the lift coefficient of each wing
NOT_IN_THE_COEFFICIENTS = ('XA2', 'XB2', 'YA2', 'YB2', 'ZA2', 'ZB2', 'wing_areas')

# what the generator of the lattice produces: the panel corners, the bound vortex and control points, the points
# where the loads act and the corner nodes; chords, slopes, normals and incidences are derived from them
GENERATED_FIELDS = PANEL_FIELDS + ('XCH', 'YCH', 'ZCH', 'X', 'Y', 'Z')

# generated fields the coefficients do not depend on (the longitudinal position of the nodes is only plotted)
GENERATED_NOT_IN_THE_COEFFICIENTS = ('XAC', 'XBC', 'X')

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The vortex lattice method is written once for NumPy and JAX, so that the aerodynamic coefficients can be
    # differentiated with respect to the geometry. Each stage is checked on a conventional transport (wing, tails) and
    # on a blended wing body: JAX values against NumPy, the compiled function, the forward-mode derivative against
    # central differences of the NumPy path, forward against reverse mode, and that every input reaches an output.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Vehicles")))

    for name in ('Embraer_190', 'BWB'):
        vehicle, settings, lattice = coarse_lattice(name)
        check_influence_matrix(name, lattice)
        check_two_mach_influence(name, vehicle, settings)
        check_solve(name, vehicle, settings, lattice)
        check_derived_lattice(name, vehicle, settings)
        check_wing_lattice(name, vehicle, settings)
        for wing in vehicle.wings:
            check_wing_planform(name, vehicle, settings, wing)
        check_control_surfaces(name, vehicle, settings)
        check_layout_on_copied_vehicle(name, vehicle, settings)
        check_airfoil_thickness(name, vehicle)
        check_compiled_lattice(name, vehicle, settings)
        check_surrogate_tables(name, vehicle, settings)
    check_weighted_tables('Embraer_190')
    check_blocked_influence('Embraer_190')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_influence_matrix(name, lattice):
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    mach  = np.array([[0.6]])
    phi   = np.arctan((lattice.ZBC - lattice.ZAC) / (lattice.YBC - lattice.YAC))
    delta = np.arctan((lattice.ZC - lattice.ZCH) / (lattice.XC - lattice.XCH))

    # The two ends of a horseshoe vortex on a vertical surface have the same lateral coordinate, and which end is
    # taken first follows from which is larger. Moving one end sideways alone flips that order, a jump no change of
    # the geometry produces, so the lateral coordinates of those panels are held and the others are inputs.
    vertical = np.isclose(lattice.YAH, lattice.YBH)[0]
    free     = np.flatnonzero(~vertical)

    def influence(*arrays):
        moved = Data()
        for key in lattice.keys():
            moved[key] = lattice[key]
        for key, value in zip(COORDINATES, arrays):
            if key in ('YAH', 'YBH'):
                value = set_at(np.array(lattice[key], dtype=float), (slice(None), free), value)
            moved[key] = value
        A, s, RFLAG, EW = compute_wing_induced_velocity(moved, mach, compute_EW=True, delta=arrays[-2], phi=arrays[-1])
        return A, s, EW

    inputs  = tuple(np.array(lattice[key], dtype=float)[:, free] if key in ('YAH', 'YBH') else np.array(lattice[key], dtype=float)
                    for key in COORDINATES) + (np.array(delta, dtype=float), np.array(phi, dtype=float))
    report  = check_derivatives(influence, inputs, steps=(1e-5, 1e-6, 1e-7), n_directions=2)
    reached = [float(np.max(np.abs(sensitivity))) for sensitivity in report.input_sensitivity]
    print(f"  {name} influence matrix, {len(vertical)} panels ({int(np.sum(vertical))} on vertical surfaces): values {report.value_error:.1e}, "
          f"derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}, weakest input {min(reached):.1e}")
    assert report.passed, f"{name}: influence matrix JAX check failed, {report}"
    assert min(reached) > 0, f"{name}: an input does not reach the influence matrix, {dict(zip(COORDINATES + ('delta', 'phi'), reached))}"
    return

def check_two_mach_influence(name, vehicle, settings):
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    # The influence matrix is computed one Mach number at a time and the pieces are joined, so a lattice at two
    # Mach numbers checks that joining step on JAX, compiled and differentiated, against the NumPy path.
    lattice = generate_vortex_distribution(control_surface_conditions(np.array([0.5, 0.8])), settings, vehicle)
    mach    = np.array([[0.5], [0.8]])

    def influence(XC):
        moved = Data()
        for key in lattice.keys():
            moved[key] = lattice[key]
        moved.XC = XC
        A, s, RFLAG, EW = compute_wing_induced_velocity(moved, mach, compute_EW=True)
        return A, EW

    report = check_derivatives(influence, (np.array(lattice.XC, dtype=float),), steps=(1e-5, 1e-6, 1e-7), n_directions=2)
    print(f"  {name} influence matrix at two Mach numbers: values {report.value_error:.1e}, "
          f"derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
    assert report.passed, f"{name}: influence matrix at two Mach numbers JAX check failed, {report}"
    return

def check_blocked_influence(name):
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.compute_wing_induced_velocity import ROW_BLOCK_ENTRIES
    # The receiving points are taken in blocks of rows, padded on JAX to whole blocks, so a lattice of more panels than
    # one block holds checks the blocks are joined and the padding cut off, compiled and differentiated
    vehicle, settings, lattice = coarse_lattice(name)
    settings.number_of_spanwise_vortices  = 41
    settings.number_of_chordwise_vortices = 8
    lattice  = generate_vortex_distribution(control_surface_conditions(np.array([0.6])), settings, vehicle)
    n_panels = np.shape(lattice.XC)[1]
    n_blocks = int(np.ceil(n_panels**2 / ROW_BLOCK_ENTRIES))
    mach     = np.array([[0.6]])
    phi      = np.arctan((lattice.ZBC - lattice.ZAC) / (lattice.YBC - lattice.YAC))
    delta    = np.arctan((lattice.ZC - lattice.ZCH) / (lattice.XC - lattice.XCH))

    def influence(XC):
        moved = Data()
        for key in lattice.keys():
            moved[key] = lattice[key]
        moved.XC = XC
        A, s, RFLAG, EW = compute_wing_induced_velocity(moved, mach, compute_EW=True, delta=delta, phi=phi)
        return A, EW

    report = check_derivatives(influence, (np.array(lattice.XC, dtype=float),), steps=(1e-5, 1e-6, 1e-7), n_directions=1)
    print(f"  {name} influence matrix in {n_blocks} blocks of rows, {n_panels} panels: values {report.value_error:.1e}, "
          f"compiled {report.compiled_error:.1e}, derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
    assert n_blocks > 1, f"{name}: the lattice fits one block, so the blocks are not checked"
    assert report.passed, f"{name}: blocked influence matrix JAX check failed, {report}"
    return

def check_solve(name, vehicle, settings, lattice):
    # lift, induced drag, the three moments, side force and the vortex strengths, with sideslip and body rates,
    # differentiated with respect to every field of the lattice the solve reads
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    free = free_entries(lattice)

    def solve(*arrays):
        moved = Data()
        for key in lattice.keys():
            moved[key] = lattice[key]
        for key, value in zip(LATTICE_FIELDS, arrays):
            if key in free:
                value = set_at(np.array(lattice[key], dtype=float), (slice(None), free[key]), value)
            moved[key] = value
        results = VLM(flow_conditions(), settings, vehicle, VD=moved)
        return results.CLift, results.CDrag_induced, results.CM, results.CY, results.CL, results.CN, results.gamma

    inputs  = tuple(np.array(lattice[key], dtype=float)[:, free[key]] if key in free else np.array(lattice[key], dtype=float)
                    for key in LATTICE_FIELDS)
    report  = check_derivatives(solve, inputs, steps=(1e-5, 1e-6, 1e-7), n_directions=2)
    reached = {key: float(np.max(np.abs(sensitivity))) for key, sensitivity in zip(LATTICE_FIELDS, report.input_sensitivity)}
    missing = sorted(key for key, value in reached.items() if value == 0 and key not in NOT_IN_THE_COEFFICIENTS)
    print(f"  {name} solve and forces, {len(LATTICE_FIELDS)} lattice fields: values {report.value_error:.1e}, derivatives {report.jvp_error:.1e}, "
          f"reverse {report.vjp_consistency_error:.1e}")
    assert report.passed, f"{name}: solve JAX check failed, {report}"
    assert len(missing) == 0, f"{name}: lattice fields that do not reach the coefficients: {missing}"
    return

def check_derived_lattice(name, vehicle, settings):
    # the same coefficients, differentiated with respect to what the generator of the lattice produces, through the
    # chords, slopes, normals and incidences derived from it
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    generated = generate_aircraft_vortex_distribution(vehicle, settings)
    free      = free_entries(assemble_vortex_distribution(generated, 1))

    def coefficients(*arrays):
        moved = Data()
        for key in generated.keys():
            moved[key] = generated[key]
        for key, value in zip(GENERATED_FIELDS, arrays):
            if key in free:
                value = set_at(np.array(generated[key], dtype=float), free[key], value)
            moved[key] = value
        lattice = assemble_vortex_distribution(postprocess_vortex_distribution(moved, settings), 1)
        results = VLM(flow_conditions(), settings, vehicle, VD=lattice)
        return results.CLift, results.CDrag_induced, results.CM, results.CY, results.CL, results.CN

    inputs  = tuple(np.array(generated[key], dtype=float)[free[key]] if key in free else np.array(generated[key], dtype=float)
                    for key in GENERATED_FIELDS)
    report  = check_derivatives(coefficients, inputs, steps=(1e-5, 1e-6, 1e-7), n_directions=2)
    reached = {key: float(np.max(np.abs(sensitivity))) for key, sensitivity in zip(GENERATED_FIELDS, report.input_sensitivity)}
    missing = sorted(key for key, value in reached.items() if value == 0 and key not in GENERATED_NOT_IN_THE_COEFFICIENTS)
    print(f"  {name} derived lattice, {len(GENERATED_FIELDS)} generated fields: values {report.value_error:.1e}, derivatives {report.jvp_error:.1e}, "
          f"reverse {report.vjp_consistency_error:.1e}")
    assert report.passed, f"{name}: derived lattice JAX check failed, {report}"
    assert len(missing) == 0, f"{name}: generated fields that do not reach the coefficients: {missing}"
    return

def check_wing_lattice(name, vehicle, settings):
    # the same coefficients, differentiated with respect to the numbers of the main wing its lattice is generated
    # from: span, root chord, and the chord fraction, twist, dihedral, leading-edge sweep and origin of each segment
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    wing     = vehicle.wings.main_wing
    segments = list(wing.segments.values())
    layouts  = {surface.tag: wing_lattice_layout(surface, settings.number_of_chordwise_vortices, settings.number_of_spanwise_vortices,
                                                 settings.spanwise_cosine_spacing) for surface in vehicle.wings}
    names    = ('span', 'root chord', 'chord fractions', 'twists', 'dihedrals', 'leading-edge sweeps', 'origins x', 'origins z')

    def read():
        return (np.array([wing.spans.projected], dtype=float), np.array([wing.chords.root], dtype=float),
                np.array([segment.root_chord_percent for segment in segments], dtype=float),
                np.array([segment.twist for segment in segments], dtype=float),
                np.array([segment.dihedral_outboard for segment in segments], dtype=float),
                np.array([segment.sweeps.leading_edge for segment in segments], dtype=float),
                np.array([segment.origin[0][0] for segment in segments], dtype=float),
                np.array([segment.origin[0][2] for segment in segments], dtype=float))

    def write(span, root_chord, chord_fractions, twists, dihedrals, sweeps, origins_x, origins_z):
        wing.spans.projected = span[0]
        wing.chords.root     = root_chord[0]
        for i, segment in enumerate(segments):
            segment.root_chord_percent  = chord_fractions[i]
            segment.twist               = twists[i]
            segment.dihedral_outboard   = dihedrals[i]
            segment.sweeps.leading_edge = sweeps[i]
            segment.origin              = [[origins_x[i], segment.origin[0][1], origins_z[i]]]

    original = read()

    def coefficients(*arrays):
        try:
            write(*arrays)
            lattice = generate_vortex_distribution(flow_conditions(), settings, vehicle, layouts)
            results = VLM(flow_conditions(), settings, vehicle, VD=lattice)
            return results.CLift, results.CDrag_induced, results.CM, results.CY, results.CL, results.CN
        finally:
            write(*original)

    report  = check_derivatives(coefficients, original, steps=(1e-5, 1e-6, 1e-7), n_directions=2)
    reached = {key: float(np.max(np.abs(sensitivity))) for key, sensitivity in zip(names, report.input_sensitivity)}
    print(f"  {name} wing lattice, {sum(value.size for value in original)} numbers of the main wing: values {report.value_error:.1e}, "
          f"derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
    assert report.passed, f"{name}: wing lattice JAX check failed, {report}"
    assert min(reached.values()) > 0, f"{name}: numbers of the wing that do not reach the coefficients: {reached}"
    return


def check_wing_planform(name, vehicle, settings, wing):
    # the planform values and the coefficients, differentiated with respect to the numbers that define one wing. The
    # segment origins and leading-edge sweeps of the lattice follow from them in wing_planform.
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    layouts = {surface.tag: wing_lattice_layout(surface, settings.number_of_chordwise_vortices, settings.number_of_spanwise_vortices,
                                                settings.spanwise_cosine_spacing) for surface in vehicle.wings}
    names, read, write = defining_numbers(wing)
    original = read()

    def planform_and_coefficients(*arrays):
        try:
            write(*arrays)
            wing_planform(wing)
            lattice = generate_vortex_distribution(flow_conditions(), settings, vehicle, layouts)
            results = VLM(flow_conditions(), settings, vehicle, VD=lattice)
            return (wing.areas.reference, wing.areas.wetted, wing.chords.mean_aerodynamic, wing.aspect_ratio, wing.spans.total,
                    wing.aerodynamic_center, wing.LEMAC, results.CLift, results.CDrag_induced, results.CM, results.CY, results.CL, results.CN)
        finally:
            write(*original)
            wing_planform(wing)

    report  = check_derivatives(planform_and_coefficients, original, steps=(1e-5, 1e-6, 1e-7), n_directions=2)
    reached = {key: float(np.max(np.abs(sensitivity))) for key, sensitivity in zip(names, report.input_sensitivity)}
    print(f"  {name} {wing.tag} planform, {sum(value.size for value in original)} numbers that define it ({', '.join(names)}): "
          f"values {report.value_error:.1e}, derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
    assert report.passed, f"{name} {wing.tag}: wing planform JAX check failed, {report}"
    assert min(reached.values()) > 0, f"{name} {wing.tag}: numbers of the wing that do not reach the planform or the coefficients: {reached}"
    return

def check_control_surfaces(name, vehicle, settings):
    # the coefficients, differentiated with respect to the deflection, the chord fraction and the two span fractions of
    # every control surface that moves panels of the lattice. Each surface is deflected so that its size has an effect,
    # and its ends are moved inboard of the root and the tip, where a surface can only shrink.
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    surfaces = [surface for wing in vehicle.wings for surface in wing.control_surfaces
                if not isinstance(surface, RCAIDE.Library.Components.Wings.Control_Surfaces.Spoiler)]
    layouts  = {wing.tag: wing_lattice_layout(wing, settings.number_of_chordwise_vortices, settings.number_of_spanwise_vortices,
                                              settings.spanwise_cosine_spacing) for wing in vehicle.wings}
    names    = ('deflections', 'chord fractions', 'span fraction starts', 'span fraction ends')
    stored   = (np.array([surface.deflection for surface in surfaces], dtype=float), np.array([surface.chord_fraction for surface in surfaces], dtype=float),
                np.array([surface.span_fraction_start for surface in surfaces], dtype=float), np.array([surface.span_fraction_end for surface in surfaces], dtype=float))
    original = (stored[0] + 5.0 * Units.deg, stored[1], stored[2] + 0.013, stored[3] - 0.017)

    def write(deflections, chord_fractions, span_fraction_starts, span_fraction_ends):
        for i, surface in enumerate(surfaces):
            surface.deflection          = deflections[i]
            surface.chord_fraction      = chord_fractions[i]
            surface.span_fraction_start = span_fraction_starts[i]
            surface.span_fraction_end   = span_fraction_ends[i]

    def coefficients(*arrays):
        try:
            write(*arrays)
            lattice = generate_vortex_distribution(flow_conditions(), settings, vehicle, layouts)
            results = VLM(flow_conditions(), settings, vehicle, VD=lattice)
            return results.CLift, results.CDrag_induced, results.CM, results.CY, results.CL, results.CN
        finally:
            write(*stored)

    report  = check_derivatives(coefficients, original, steps=(1e-5, 1e-6, 1e-7), n_directions=2)
    # every surface is checked on its own: each of its numbers must reach the coefficients
    unreached = [f"{surface.tag} {key}" for key, sensitivity in zip(names, report.input_sensitivity)
                 for surface, value in zip(surfaces, sensitivity) if value == 0]
    print(f"  {name} control surfaces, {len(surfaces)} surfaces ({', '.join(surface.tag for surface in surfaces)}): "
          f"values {report.value_error:.1e}, derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
    assert report.passed, f"{name}: control surface JAX check failed, {report}"
    assert len(unreached) == 0, f"{name}: control surface numbers that do not reach the coefficients: {unreached}"
    return

def check_layout_on_copied_vehicle(name, vehicle, settings):
    # A lattice layout fixes the structure of a wing's lattice and is made once; the numbers are read from the vehicle
    # the lattice is generated for. The surrogate training of the reverse derivatives runs on a copy of the vehicle
    # with the layouts of the original: a control surface deflected on the copy must move the lattice as it does with
    # the copy's own layouts.
    import copy
    layouts   = {wing.tag: wing_lattice_layout(wing, settings.number_of_chordwise_vortices, settings.number_of_spanwise_vortices,
                                               settings.spanwise_cosine_spacing) for wing in vehicle.wings}
    duplicate = copy.deepcopy(vehicle)
    surfaces  = [surface for wing in duplicate.wings for surface in wing.control_surfaces
                 if not isinstance(surface, RCAIDE.Library.Components.Wings.Control_Surfaces.Spoiler)]
    clean     = generate_vortex_distribution(flow_conditions(), settings, duplicate, layouts)
    for surface in surfaces:
        surface.deflection = 10.0 * Units.deg
    given     = generate_vortex_distribution(flow_conditions(), settings, duplicate, layouts)
    own       = generate_vortex_distribution(flow_conditions(), settings, duplicate)
    moved     = max(float(np.max(np.abs(given[key] - clean[key]))) for key in COORDINATES)
    error     = max(float(np.max(np.abs(given[key] - own[key]))) for key in COORDINATES)
    print(f"  {name} lattice of a copied vehicle with the layouts of the original, {len(surfaces)} control surfaces deflected on the copy: "
          f"lattice moved by {moved:.1e} m, difference from the copy's own layouts {error:.1e} m")
    assert moved > 1e-4, f"{name}: a deflection on a copied vehicle does not reach the lattice"
    assert error == 0, f"{name}: the lattice of a copied vehicle depends on whose layouts it is given: {error}"
    return

def check_airfoil_thickness(name, vehicle):
    # the thickness ratios and the wetted area of every wing, differentiated with respect to the thickness multiplier
    # of each of its airfoils. The multiplier scales the thickness about the camber line, so the lattice does not see it.
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    for wing in vehicle.wings:
        if wing.segments_from_planform:
            airfoils = [wing.airfoil] if wing.airfoil is not None else []
        else:
            airfoils = [segment.airfoil for segment in wing.segments if segment.airfoil is not None]
        if len(airfoils) == 0:
            continue
        stored = np.array([airfoil.thickness_multiplier for airfoil in airfoils], dtype=float)

        def write(multipliers):
            for i, airfoil in enumerate(airfoils):
                airfoil.thickness_multiplier = multipliers[i]

        def thickness_and_wetted_area(multipliers):
            try:
                write(multipliers)
                wing_planform(wing)
                section_thickness = [segment.thickness_to_chord for segment in wing.segments]
                upper_surfaces    = [airfoil.geometry.y_upper_surface for airfoil in airfoils]
                return (wing.thickness_to_chord, wing.areas.wetted, *section_thickness, *upper_surfaces)
            finally:
                write(stored)
                wing_planform(wing)

        report = check_derivatives(thickness_and_wetted_area, (1.1 * stored,), steps=(1e-5, 1e-6, 1e-7), n_directions=2)
        print(f"  {name} {wing.tag} airfoil thickness, {len(airfoils)} multipliers: "
              f"values {report.value_error:.1e}, derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
        assert report.passed, f"{name} {wing.tag}: airfoil thickness JAX check failed, {report}"
        assert np.min(np.abs(report.input_sensitivity[0])) > 0, f"{name} {wing.tag}: a thickness multiplier does not reach the wing: {report.input_sensitivity[0]}"

        # a multiplier of 1.2 on every airfoil gives 1.2 times the thickness ratio of each section
        before = np.array([airfoil.geometry.thickness_to_chord for airfoil in airfoils], dtype=float)
        write(1.2 * stored)
        wing_planform(wing)
        after  = np.array([airfoil.geometry.thickness_to_chord for airfoil in airfoils], dtype=float)
        write(stored)
        wing_planform(wing)
        assert np.allclose(after, 1.2 * before, rtol=1e-12), f"{name} {wing.tag}: thickness ratios {after} are not 1.2 times {before}"
    return

def check_compiled_lattice(name, vehicle, settings):
    # The surrogate training generates its lattice with a compiled function of the numbers of the wings
    # (wing_lattice_inputs), traced on a copy of the vehicle made when the function is built. Its fields are compared
    # with the NumPy generator on the vehicle as built and on a vehicle moved afterwards: every wing recomputed from
    # moved defining numbers and every control surface deflected. A value the generator read that is not among the
    # numbers would stay at the copy's value and show here.
    aerodynamics          = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings = settings
    compiled              = Compiled_Lattice_Cases(aerodynamics, vehicle)
    surfaces              = [surface for wing in vehicle.wings for surface in wing.control_surfaces]
    stored                = [(defining_numbers(wing)[1](), defining_numbers(wing)[2]) for wing in vehicle.wings]
    deflections           = [surface.deflection for surface in surfaces]

    def difference():
        from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_wing_vortex_distribution import wing_lattice_inputs
        numbers  = np.array([number for wing in vehicle.wings for number in wing_lattice_inputs(wing)], dtype=float)
        expected = generate_vortex_distribution(control_surface_conditions(np.ones(1)), settings, vehicle, compiled.layouts)
        fields   = compiled.lattice(numbers)
        scale    = max(float(np.max(np.abs(expected[key]))) for key in LATTICE_FIELDS)
        return max(float(np.max(np.abs(np.asarray(field) - np.asarray(expected[key], dtype=float)))) for key, field in zip(LATTICE_FIELDS, fields)) / scale

    as_built = difference()
    try:
        for wing, (numbers, write) in zip(vehicle.wings, stored):
            write(*[number * 1.03 + 0.002 for number in numbers])
            wing_planform(wing)
        for surface in surfaces:
            surface.deflection = 7.0 * Units.deg
        moved = difference()
    finally:
        for wing, (numbers, write) in zip(vehicle.wings, stored):
            write(*numbers)
            wing_planform(wing)
        for surface, deflection in zip(surfaces, deflections):
            surface.deflection = deflection
    print(f"  {name} compiled lattice against the NumPy generator: as built {as_built:.1e}, with every wing moved and every control surface deflected {moved:.1e}")
    assert as_built < 1e-12 and moved < 1e-12, f"{name}: the compiled lattice differs from the generated one: {as_built}, {moved}"
    return

def check_surrogate_tables(name, vehicle, settings):
    # The tables that the aerodynamic surrogate is built from (coefficients against angle of attack and Mach, sideslip
    # and rate derivatives, control surface derivatives, high-lift induced drag), differentiated with respect to the
    # numbers that define the main wing and to the center of gravity, which the moments are taken about. The flow cases
    # run as compiled functions of the values the lattice reads (Compiled_Lattice_Cases): one for the clean aircraft
    # and one for a deflected control surface, each compiled once and used for every Mach number and every surface.
    # The tables hold differences of cases a small step apart, which carry the round-off of the two cases, so their
    # values are compared to 1e-9.
    import time
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    wing                       = vehicle.wings.main_wing
    aerodynamics               = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings      = settings
    aerodynamics.training.Mach = np.array([0.3, 0.7])
    Mach                       = aerodynamics.training.Mach
    names, read, write = defining_numbers(wing)
    names    = names + ('center of gravity (x, z)',)
    center   = vehicle.mass_properties.center_of_gravity
    original = read() + (np.array([center[0][0], center[0][2]], dtype=float),)
    tables   = []

    # the compiled tables against the tables of the NumPy path, and the time of the first build, which compiles
    expected = train_model(aerodynamics, Mach, vehicle)
    start    = time.time()
    compiled = Compiled_Lattice_Cases(aerodynamics, vehicle)
    built    = train_model(aerodynamics, Mach, vehicle, compiled=compiled)
    seconds  = time.time() - start
    keys     = [key for key in expected.keys() if key != 'Mach']
    scale    = max(float(np.max(np.abs(expected[key]))) for key in keys)
    error    = max(float(np.max(np.abs(np.asarray(built[key]) - np.asarray(expected[key])))) for key in keys) / scale
    assert error < 1e-9, f"{name}: the compiled surrogate tables differ from the NumPy tables by {error}"

    def surrogate_tables(*arrays):
        try:
            write(*arrays[:-1])
            vehicle.mass_properties.center_of_gravity = [[arrays[-1][0], center[0][1], arrays[-1][1]]]
            wing_planform(wing)
            training  = train_model(aerodynamics, Mach, vehicle, compiled=compiled)
            tables[:] = [key for key in training.keys() if key != 'Mach']
            return tuple(training[key] for key in tables)
        finally:
            write(*original[:-1])
            vehicle.mass_properties.center_of_gravity = center
            wing_planform(wing)

    # the compiled functions are differentiated as they stand; the table algebra around them is not compiled again
    start   = time.time()
    report  = check_derivatives(surrogate_tables, original, steps=(1e-4, 1e-5, 1e-6), n_directions=2, value_tolerance=1e-9, compiled=False)
    reached = {key: float(np.max(np.abs(sensitivity))) for key, sensitivity in zip(names, report.input_sensitivity)}
    print(f"  {name} surrogate tables, {len(tables)} tables against {sum(value.size for value in original)} numbers of the main wing and the center of gravity: "
          f"compiled against NumPy {error:.1e}, derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}; "
          f"first build {seconds:.0f} s with the compilation, derivative check {time.time() - start:.0f} s; compiled {compiled.compilations}")
    assert report.passed, f"{name}: surrogate table JAX check failed, {report}"
    assert min(reached.values()) > 0, f"{name}: numbers that do not reach the surrogate tables: {reached}"
    assert compiled.compilations['clean'] <= 3 and compiled.compilations['deflected'] <= 3, f"{name}: a set of cases was traced more than once per mode: {compiled.compilations}"
    return

def check_weighted_tables(name):
    # The reverse pass of the surrogate training gives the weights of an output on the tables times the derivative of
    # the tables with respect to the numbers they are trained from, and differentiates only the tables that carry a
    # weight. Checked against the forward derivative of those tables along a direction of the numbers, which must give
    # the same number once contracted; with the other tables given zero weights or left out; and with no weight at all.
    import jax
    import jax.numpy as jnp
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.surrogate_table_derivatives import (training_numbers, write_training_numbers,
                                                                                                         table_number_cotangents)
    vehicle, settings, lattice    = coarse_lattice(name)
    aerodynamics                  = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings         = settings
    aerodynamics.training.Mach    = np.array([0.3, 0.7])
    aerodynamics.training_vehicle = vehicle
    Mach     = aerodynamics.training.Mach
    compiled = Compiled_Lattice_Cases(aerodynamics, vehicle)
    tables   = train_model(aerodynamics, Mach, copy.deepcopy(vehicle), compiled=compiled)
    weighted = ('Clift_alpha', 'Cdrag_induced_alpha', 'CM_alpha')
    random   = np.random.default_rng(0)
    weights  = {key: random.standard_normal(np.shape(tables[key])) for key in weighted}
    zeros    = {key: np.zeros(np.shape(tables[key])) for key in tables.keys() if key not in weighted and key != 'Mach' and np.ndim(tables[key]) > 0}

    given, padded = table_number_cotangents(aerodynamics, compiled, [weights, {**weights, **zeros}])
    none,         = table_number_cotangents(aerodynamics, compiled, [zeros])
    scale         = max(float(np.max(np.abs(value))) for value in given)
    error         = max(float(np.max(np.abs(a - b))) for a, b in zip(given, padded)) / scale
    assert error < 1e-12, f"{name}: zero weights on the other tables change the reverse pass by {error}"
    assert all(np.all(value == 0) for value in none), f"{name}: tables without weight give a derivative"

    # forward: the weighted tables along a direction of the numbers
    duplicate = copy.deepcopy(vehicle)
    original  = [jnp.asarray(value) for value in training_numbers(aerodynamics)]
    direction = [jnp.asarray(random.standard_normal(np.shape(value))) for value in original]
    def weighted_tables(numbers):
        write_training_numbers(duplicate, numbers)
        training = train_model(aerodynamics, Mach, duplicate, compiled=compiled)
        return tuple(training[key] for key in weighted)
    tangents = jax.jvp(weighted_tables, (original,), (direction,))[1]
    forward  = sum(float(np.sum(weights[key] * np.asarray(tangent))) for key, tangent in zip(weighted, tangents))
    reverse  = sum(float(np.sum(np.asarray(a) * np.asarray(b))) for a, b in zip(given, direction))
    difference = abs(forward - reverse) / abs(forward)
    print(f"  {name} reverse pass of the training, {len(weighted)} weighted tables of {len(weighted) + len(zeros)}: zero weights on the others {error:.1e}, "
          f"against the forward derivative {difference:.1e}")
    assert difference < 1e-9, f"{name}: reverse {reverse} against forward {forward}"
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def defining_numbers(wing):
    """The names of the numbers that define a wing, and functions that read them from the wing and write them to it."""
    segments = list(wing.segments.values())

    # a wing given without segments: wing_planform sets its span, root chord and two segments from these
    if wing.segments_from_planform:
        names = ('area', 'aspect ratio', 'taper', 'quarter-chord sweep', 'twists', 'dihedral')
        def read():
            return (np.array([wing.areas.reference], dtype=float), np.array([wing.aspect_ratio], dtype=float),
                    np.array([wing.taper], dtype=float), np.array([wing.sweeps.quarter_chord], dtype=float),
                    np.array([wing.twists.root, wing.twists.tip], dtype=float), np.array([wing.dihedral], dtype=float))
        def write(area, aspect_ratio, taper, sweep, twists, dihedral):
            wing.areas.reference      = area[0]
            wing.aspect_ratio         = aspect_ratio[0]
            wing.taper                = taper[0]
            wing.sweeps.quarter_chord = sweep[0]
            wing.twists.root          = twists[0]
            wing.twists.tip           = twists[1]
            wing.dihedral             = dihedral[0]

        return names, read, write

    # a wing given by segments; the last one is the tip, with no panel outboard of it, so no dihedral or sweep of its own
    names = ('span', 'root chord', 'chord fractions', 'twists', 'dihedrals', 'quarter-chord sweeps')
    def read():
        return (np.array([wing.spans.projected], dtype=float), np.array([wing.chords.root], dtype=float),
                np.array([segment.root_chord_percent for segment in segments], dtype=float),
                np.array([segment.twist for segment in segments], dtype=float),
                np.array([segment.dihedral_outboard for segment in segments[:-1]], dtype=float),
                np.array([segment.sweeps.quarter_chord for segment in segments[:-1]], dtype=float))
    def write(span, root_chord, chord_fractions, twists, dihedrals, sweeps):
        wing.spans.projected = span[0]
        wing.chords.root     = root_chord[0]
        for i, segment in enumerate(segments):
            segment.root_chord_percent = chord_fractions[i]
            segment.twist              = twists[i]
        for i, segment in enumerate(segments[:-1]):
            segment.dihedral_outboard    = dihedrals[i]
            segment.sweeps.quarter_chord = sweeps[i]
    return names, read, write


def free_entries(lattice):
    """The entries of the lateral coordinates that are inputs of a derivative check: all but those on a vertical
    surface, where a sideways move of one point alone changes which end of a vortex comes first."""
    vertical_panel = np.isclose(lattice.YAH, lattice.YBH)[0]
    node_sizes     = (lattice.n_sw[0] + 1) * (lattice.n_cw[0] + 1)
    vertical_node  = np.concatenate([np.full(len(nodes), np.ptp(nodes) < 1e-9)
                                     for nodes in np.split(np.asarray(lattice.Y)[0], np.cumsum(node_sizes)[:-1])])
    free = {key: np.flatnonzero(~vertical_panel)
            for key in ('YA1', 'YA2', 'YAC', 'YAH', 'YA_TE', 'YB1', 'YB2', 'YBC', 'YBH', 'YB_TE', 'YC', 'YCH')}
    free['Y'] = np.flatnonzero(~vertical_node)
    return free


def flow_conditions():
    conditions = control_surface_conditions(np.array([0.5]))
    conditions.aerodynamics.angles.alpha[:]   = 3.0 * Units.deg
    conditions.aerodynamics.angles.beta[:]    = 2.0 * Units.deg
    conditions.freestream.velocity[:]         = 170.0
    conditions.static_stability.pitch_rate[:] = 0.02
    conditions.static_stability.roll_rate[:]  = 0.03
    conditions.static_stability.yaw_rate[:]   = 0.01
    return conditions


def coarse_lattice(name):
    """A VnV vehicle, vortex lattice settings with 8 spanwise and 3 chordwise panels per surface, and its lattice."""
    vehicle          = __import__(name).vehicle_setup()
    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = vehicle
    analyses.append(RCAIDE.Framework.Analyses.Geometry.Geometry())
    geometry_preprocess_routine(analyses)
    settings = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method().settings
    settings.number_of_spanwise_vortices  = 8
    settings.number_of_chordwise_vortices = 3
    return vehicle, settings, generate_vortex_distribution(control_surface_conditions(np.array([0.6])), settings, vehicle)


if __name__ == '__main__':
    main()
