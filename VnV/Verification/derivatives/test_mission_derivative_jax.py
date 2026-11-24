# VnV/Verification/derivatives/test_mission_derivative_jax.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # mission_derivative gives the derivative of a solved mission along a design change without solving it again: one
    # linear solve per segment with the compiled Jacobian, passed from segment to segment. Here the fuel burned by a
    # Cessna 172 over a climb, a cruise and a descent is differentiated with respect to a segment setting, a vehicle
    # value and a geometry value that passes through the aerodynamic surrogate, and each is compared with central
    # differences of missions solved again. The range flown is differentiated with respect to the cruise distance, which
    # passes through the position update after each segment. The structure of a segment, which decides whether two
    # designs share a compiled residual, must not change with data the compiled residual does not read.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    vnv_folder   = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    start_folder = os.getcwd()
    sys.path.insert(0, os.path.join(vnv_folder, "Vehicles"))
    os.chdir(os.path.join(vnv_folder, "Verification", "network_internal_combustion_engine"))
    sys.path.insert(0, os.getcwd())

    mission = build_mission()
    mission.evaluate()

    # a segment setting and the takeoff mass reach the residual directly; the aspect ratio passes through the
    # aerodynamic surrogate, whose change is itself a finite difference of the setup
    check_fuel_derivative(mission, 'cruise_distance',   tolerance=1e-6)
    check_fuel_derivative(mission, 'takeoff_mass',      tolerance=1e-6)
    check_fuel_derivative(mission, 'wing_aspect_ratio', tolerance=1e-5)
    check_structure_of_inputs()

    # mission_adjoint gives the derivative of the fuel burned with respect to the inputs of every segment in one
    # backward sweep; along each design change it must equal the forward mission derivative
    check_reverse_derivative(mission, ('cruise_distance', 'takeoff_mass', 'wing_aspect_ratio'), tolerance=1e-7)

    # the reverse sweep can be asked for the inputs a design moves only, and its reverse pass is then compiled for those:
    # their derivatives must be those of the sweep over every input, and the derivative along each design change
    # must still be the forward one
    check_asked_inputs(mission, ('cruise_distance', 'takeoff_mass', 'wing_aspect_ratio'), tolerance=1e-12, forward_tolerance=1e-7)

    # the reverse sweep reads the shapes of a segment's state from a trace, and reaches only the state arrays an output
    # weighs: the shapes must be those of the state the segment computes, and the reverse product of a few weighted
    # arrays that of the whole state with zero weights on the others
    # last: evaluating the state on NumPy leaves the segments at that state
    check_compiled_state_products(mission, tolerance=1e-12)

    os.chdir(start_folder)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_fuel_derivative(mission, parameter, tolerance, relative_step=1e-4):
    from RCAIDE.Library.Mission.Solver.mission_derivative import mission_derivative

    value = parameter_value(mission, parameter)
    step  = relative_step * value

    # without solving again: the mission built at the two moved designs, not solved
    derivative = mission_derivative(mission, build_mission({parameter: value + step}), step, build_mission({parameter: value - step}))
    mass       = 'state.conditions.weights.vehicle.mass'
    distance   = 'state.conditions.frames.inertial.aircraft_range'
    computed   = float(derivative[0].state[mass][0, 0] - derivative[-1].state[mass][-1, 0])
    range_computed = float(derivative[-1].state[distance][-1, 0])

    # central differences of the mission solved at the two moved designs
    fuel         = []
    range_flown  = []
    for moved_value in (value + step, value - step):
        moved = build_mission({parameter: moved_value})
        moved.evaluate()
        fuel.append(fuel_burned(moved))
        range_flown.append(float(moved.segments.descent.conditions.frames.inertial.aircraft_range[-1, 0]))
    expected       = (fuel[0] - fuel[1]) / (2 * step)
    range_expected = (range_flown[0] - range_flown[1]) / (2 * step)

    error = abs(computed - expected) / abs(expected)
    print(f"  d(fuel burned)/d({parameter}): mission derivative {computed:.8e}, solved again {expected:.8e}, relative difference {error:.1e}")
    assert error <= tolerance, f"{parameter}: mission derivative {computed} against {expected}"

    # the range changes with the cruise distance alone: a meter of cruise is a meter of range
    if parameter == 'cruise_distance':
        range_error = abs(range_computed - range_expected) / abs(range_expected)
        print(f"  d(range)/d({parameter}): mission derivative {range_computed:.8e}, solved again {range_expected:.8e}, relative difference {range_error:.1e}")
        assert range_error <= tolerance, f"range against {parameter}: mission derivative {range_computed} against {range_expected}"
    return


def check_structure_of_inputs():
    from RCAIDE.Framework.Core import Data
    from RCAIDE.Library.Mission.Solver.compiled_residual import collect_inputs

    # two engines that differ in their float values, in their idle fallback deck (read on NumPy only) and in a map the
    # object keeps to its own container: the floats are inputs, and the structure is the same
    signatures = []
    for thrust in (1000., 2000.):
        engine                       = Data()
        engine.design_thrust         = thrust
        engine.stages                = Data()
        engine.stages.pressure_ratio = np.array([1.5, thrust])
        engine.idle_fallback         = {'deck': np.array([thrust, 2 * thrust])}
        object.__setattr__(engine, 'stage_map', {float: engine.stages})
        references, static           = [], []
        collect_inputs(engine, 'engine', references, static, set())
        signatures.append((tuple(static), [reference[3] for reference in references]))
    assert signatures[0][0] == signatures[1][0], "the structure changed with values the compiled residual does not read"
    assert signatures[0][1] == ['engine.design_thrust', 'engine.stages.pressure_ratio'], f"inputs {signatures[0][1]}"
    print(f"  structure unchanged by the idle fallback deck and the object's own map; inputs {signatures[0][1]}")
    return


def check_reverse_derivative(mission, parameters, tolerance, relative_step=1e-4):
    from RCAIDE.Library.Mission.Solver.mission_derivative import mission_derivative
    from RCAIDE.Library.Mission.Solver.mission_adjoint import mission_adjoint, output_fuel_burned, inputs_after_setup
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, unknowns_vector

    # one backward sweep for the fuel burned, for every design at once
    adjoint  = mission_adjoint(mission, output_fuel_burned(mission), build_mission())
    segments = list(mission.segments.values())
    mass     = 'state.conditions.weights.vehicle.mass'

    for parameter in parameters:
        value = parameter_value(mission, parameter)
        step  = relative_step * value
        plus  = build_mission({parameter: value + step})
        minus = build_mission({parameter: value - step})

        forward  = mission_derivative(mission, plus, step, minus)
        expected = float(forward[0].state[mass][0, 0] - forward[-1].state[mass][-1, 0])

        # the change of each segment's inputs with the design alone: each segment set up at the moved designs from
        # the end state of the solved segment before it (the first from its own initials)
        plus.process.initialize(plus)
        minus.process.initialize(minus)
        computed = 0.
        for k, segment in enumerate(segments):
            x                = unknowns_vector(segment.state.unknowns)
            compiled, inputs = compile_segment(segment)
            sides            = []
            for moved in (plus, minus):
                moved_segment = list(moved.segments.values())[k]
                initials      = segments[k-1].state if k > 0 else moved_segment.state.initials
                sides.append(inputs_after_setup(moved_segment, initials, x, compiled))
            for weight, upper, lower in zip(adjoint[k].inputs, sides[0], sides[1]):
                computed += float(np.sum(np.asarray(weight) * (upper - lower) / (2 * step)))

        error = abs(computed - expected) / abs(expected)
        print(f"  d(fuel burned)/d({parameter}): reverse {computed:.10e}, forward {expected:.10e}, relative difference {error:.1e}")
        assert error <= tolerance, f"{parameter}: reverse {computed} against forward {expected}"
    return


def check_asked_inputs(mission, parameters, tolerance, forward_tolerance, relative_step=1e-4):
    from RCAIDE.Library.Mission.Solver.mission_derivative import mission_derivative
    from RCAIDE.Library.Mission.Solver.mission_adjoint import mission_adjoint, output_fuel_burned, inputs_after_setup
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, unknowns_vector
    segments = list(mission.segments.values())
    mass     = 'state.conditions.weights.vehicle.mass'

    # the change of each segment's inputs along each design change, and the forward derivative of the fuel burned
    changes  = {}
    expected = {}
    for parameter in parameters:
        value = parameter_value(mission, parameter)
        step  = relative_step * value
        plus  = build_mission({parameter: value + step})
        minus = build_mission({parameter: value - step})
        forward             = mission_derivative(mission, plus, step, minus)
        expected[parameter] = float(forward[0].state[mass][0, 0] - forward[-1].state[mass][-1, 0])
        plus.process.initialize(plus)
        minus.process.initialize(minus)
        changes[parameter] = []
        for k, segment in enumerate(segments):
            x                = unknowns_vector(segment.state.unknowns)
            compiled, inputs = compile_segment(segment)
            sides            = []
            for moved in (plus, minus):
                moved_segment = list(moved.segments.values())[k]
                initials      = segments[k-1].state if k > 0 else moved_segment.state.initials
                sides.append(inputs_after_setup(moved_segment, initials, x, compiled))
            changes[parameter].append({path: (upper - lower) / (2 * step) for path, upper, lower in zip(compiled.paths, sides[0], sides[1]) if np.any(upper != lower)})

    # the sweep asked for the moved inputs only, against the sweep over every input
    asked    = {segment.tag: set().union(*[changes[parameter][k].keys() for parameter in parameters]) for k, segment in enumerate(segments)}
    every    = mission_adjoint(mission, output_fuel_burned(mission), build_mission())
    trimmed  = mission_adjoint(mission, output_fuel_burned(mission), build_mission(), asked)
    for k, segment in enumerate(segments):
        of_every = dict(zip(every[k].paths, every[k].inputs))
        assert set(asked[segment.tag]) <= set(trimmed[k].paths), f"{segment.tag}: an asked input is missing from the sweep"
        assert len(trimmed[k].paths) < len(every[k].paths), f"{segment.tag}: the asked sweep reaches every input"
        scale = max(float(np.max(np.abs(weight))) if np.size(weight) else 0. for weight in every[k].inputs)
        error = max(float(np.max(np.abs(np.asarray(weight) - np.asarray(of_every[path])))) if np.size(weight) else 0. for path, weight in zip(trimmed[k].paths, trimmed[k].inputs)) / scale
        print(f"  {segment.tag}: sweep asked for {len(asked[segment.tag])} inputs reaches {len(trimmed[k].paths)} of {len(every[k].paths)}; "
              f"their derivatives against the sweep over every input, relative difference {error:.1e}")
        assert error <= tolerance, f"{segment.tag}: the asked sweep differs from the sweep over every input by {error}"

    # the derivative along each design change from the asked sweep, against the forward mission derivative
    for parameter in parameters:
        computed = 0.
        for k in range(len(segments)):
            weights = dict(zip(trimmed[k].paths, trimmed[k].inputs))
            for path, change in changes[parameter][k].items():
                computed += float(np.sum(np.asarray(weights[path]) * change))
        error = abs(computed - expected[parameter]) / abs(expected[parameter])
        print(f"  d(fuel burned)/d({parameter}) from the asked sweep: reverse {computed:.10e}, forward {expected[parameter]:.10e}, relative difference {error:.1e}")
        assert error <= forward_tolerance, f"{parameter}: reverse {computed} against forward {expected[parameter]}"
    return


def check_compiled_state_products(mission, tolerance):
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, unknowns_vector, state_of_inputs
    checked = set()
    for segment in mission.segments.values():
        compiled, inputs = compile_segment(segment)
        if id(compiled) in checked:
            continue
        checked.add(id(compiled))
        x = unknowns_vector(segment.state.unknowns)

        # the traced shapes against the state of the segment evaluated on NumPy: every computed array in the same order
        # and shape; the traced state also holds as arrays the values the NumPy state keeps as plain floats (scalars)
        shapes        = compiled.state_shapes(x, inputs)
        paths, arrays = state_of_inputs(segment, x, compiled.paths, list(inputs))
        computed      = dict(zip(paths, arrays))
        traced        = [path for path, shape in shapes]
        assert [path for path in traced if path in computed] == list(paths), f"{segment.tag}: the traced state misses or reorders computed arrays"
        wrong = [path for path, shape in shapes if path in computed and tuple(shape) != np.shape(np.asarray(computed[path], dtype=float))]
        assert len(wrong) == 0, f"{segment.tag}: traced state shapes differ from the computed ones: {wrong[:5]}"
        extra = [path for path, shape in shapes if path not in computed]
        assert all(tuple(shape) == () for path, shape in shapes if path not in computed), f"{segment.tag}: traced arrays the NumPy state lacks: {extra[:5]}"

        # a few weighted arrays (mass, position, time and the first others) against the whole state with zero weights
        weighted = tuple(path for path, shape in shapes if path.endswith(('total_mass', 'position_vector', 'inertial.time')))
        weighted = weighted + tuple(path for path, shape in shapes[:3] if path not in weighted)
        shape_of = dict(shapes)
        weights  = {path: np.random.default_rng(len(path)).standard_normal(shape_of[path]) for path in weighted}
        everything        = tuple(path for path, shape in shapes)
        every_input       = tuple(compiled.paths)
        x_bar, inputs_bar = compiled.state_transpose(x, inputs, [weights[path] for path in weighted], paths=weighted, input_paths=every_input)
        x_all, inputs_all = compiled.state_transpose(x, inputs, [weights.get(path, np.zeros(shape_of[path])) for path in everything], paths=everything, input_paths=every_input)
        scale = max(float(np.max(np.abs(x_all))), max(float(np.max(np.abs(i))) if np.size(i) else 0. for i in inputs_all), 1e-300)
        error = max(float(np.max(np.abs(np.asarray(x_bar) - np.asarray(x_all)))),
                    max(float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) if np.size(a) else 0. for a, b in zip(inputs_bar, inputs_all))) / scale
        print(f"  {segment.tag}: {len(shapes)} state arrays ({len(extra)} scalars the NumPy state keeps as floats), traced shapes as computed; reverse product of {len(weighted)} "
              f"weighted arrays against the whole state, relative difference {error:.1e}")
        assert error <= tolerance, f"{segment.tag}: the weighted reverse product differs from the whole-state one by {error}"

        # the reverse product to every third input, the others held, against the one to every input
        some_inputs         = every_input[::3]
        x_some, inputs_some = compiled.state_transpose(x, inputs, [weights[path] for path in weighted], paths=weighted, input_paths=some_inputs)
        of_every            = dict(zip(every_input, inputs_bar))
        error = max(float(np.max(np.abs(np.asarray(x_some) - np.asarray(x_bar)))),
                    max(float(np.max(np.abs(np.asarray(a) - np.asarray(of_every[path])))) if np.size(a) else 0. for path, a in zip(some_inputs, inputs_some))) / scale
        print(f"  {segment.tag}: reverse product to {len(some_inputs)} of {len(every_input)} inputs against the one to every input, relative difference {error:.1e}")
        assert error <= tolerance, f"{segment.tag}: the reverse product to some inputs differs from the one to every input by {error}"
    return


def fuel_burned(mission):
    segments = list(mission.segments.values())
    return float(segments[0].state.conditions.weights.vehicle.mass[0, 0] - segments[-1].state.conditions.weights.vehicle.mass[-1, 0])


def parameter_value(mission, parameter):
    vehicle = mission.segments.cruise.analyses.vehicle
    if parameter == 'cruise_distance':
        return float(mission.segments.cruise.distance)
    if parameter == 'takeoff_mass':
        return float(vehicle.mass_properties.takeoff)
    return float(vehicle.wings.main_wing.aspect_ratio)

# ----------------------------------------------------------------------------------------------------------------------
#  Mission
# ----------------------------------------------------------------------------------------------------------------------
def build_mission(design=None):
    """Climb, cruise and descent of the Cessna 172 at a design: {parameter name: value}, the others at their base values."""
    design = {} if design is None else design
    import ICE_test as test

    vehicle = test.vehicle_setup()
    # design values are floats: an integer would be part of the structure, not an input
    vehicle.mass_properties.takeoff = float(vehicle.mass_properties.takeoff)
    if 'takeoff_mass' in design:
        vehicle.mass_properties.takeoff = design['takeoff_mass']
    if 'wing_aspect_ratio' in design:
        vehicle.wings.main_wing.aspect_ratio = design['wing_aspect_ratio']
    analyses = test.analyses_setup(test.configs_setup(vehicle))

    mission      = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag  = 'mission'
    Segments     = RCAIDE.Framework.Mission.Segments
    base_segment = Segments.Segment()

    segment                 = Segments.Climb.Constant_Speed_Constant_Rate(base_segment)
    segment.tag             = "climb"
    segment.altitude_start  = 8000. * Units.feet
    segment.altitude_end    = 10000. * Units.feet
    segment.air_speed       = 90. * Units.knots
    segment.climb_rate      = 400. * Units['ft/min']
    add_segment(mission, segment, analyses)

    segment                 = Segments.Cruise.Constant_Speed_Constant_Altitude(base_segment)
    segment.tag             = "cruise"
    segment.altitude        = 10000. * Units.feet
    segment.air_speed       = 119. * Units.knots
    segment.distance        = 10. * Units.nautical_mile
    if 'cruise_distance' in design:
        segment.distance    = design['cruise_distance']
    add_segment(mission, segment, analyses)

    segment                 = Segments.Descent.Constant_Speed_Constant_Rate(base_segment)
    segment.tag             = "descent"
    segment.altitude_end    = 8000. * Units.feet
    segment.air_speed       = 100. * Units.knots
    segment.descent_rate    = 400. * Units['ft/min']
    add_segment(mission, segment, analyses)
    return mission


def add_segment(mission, segment, analyses):
    """Force balance along and normal to the flight path, with the throttle and the pitch angle as controls."""
    segment.analyses.extend(analyses.base)
    segment.state.numerics.number_of_control_points                 = 8
    # a derivative is taken about the converged state, and the missions solved again must resolve a small change
    segment.state.numerics.mission_solver.tolerance                 = 1e-10
    segment.flight_dynamics.force_x                                 = True
    segment.flight_dynamics.force_z                                 = True
    segment.assigned_control_variables.throttle.active              = True
    segment.assigned_control_variables.throttle.assigned_propulsors = [['ice_propeller']]
    segment.assigned_control_variables.pitch_angle.active           = True
    mission.append_segment(segment)
    return


if __name__ == '__main__':
    main()
