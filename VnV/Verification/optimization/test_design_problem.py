# VnV/Verification/optimization/test_design_problem.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys

import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units, Data, base_vehicle

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A Design_Problem holds the Cessna 172, its mission (climb, cruise, descent), the variables as paths, and the
    # outputs, objective and constraints. Paths that are not declared floats are refused, the derivatives equal
    # central differences of missions built from scratch and solved again, the outputs and derivatives at the first
    # design are held to stored values, the same design evaluated after another gives the same outputs, an output
    # that is an array gives one output for each entry, and a few optimizer iterations lower the fuel burned without
    # losing range.
    vnv_folder   = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    start_folder = os.getcwd()
    sys.path.insert(0, os.path.join(vnv_folder, "Vehicles"))
    os.chdir(os.path.join(vnv_folder, "Verification", "network_internal_combustion_engine"))
    sys.path.insert(0, os.getcwd())

    check_refused_paths()
    check_computed_value_refused()
    check_refused_mission_updates()
    problem = define_problem()
    check_stored_values(problem, tolerance=1e-6)
    check_against_rebuilt_missions(problem, tolerance=1e-6)
    check_repeated_design(problem, tolerance=1e-9)
    check_array_output(problem, tolerance=1e-12)
    check_optimization(define_problem())

    os.chdir(start_folder)
    print('test_design_problem passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_refused_paths():
    # paths that are not declared floats of a component or a segment are refused before anything is solved
    from RCAIDE.Framework.Optimization.Common.Design_Problem import check_variable_path

    vehicle, missions = build_model()
    model   = Data(vehicle=vehicle, missions=missions)
    refused = ['vehicle.wings.main_wing.made_up_value',                  # does not resolve
               'vehicle.wings.main_wing.areas.made_up_area',              # does not resolve
               'missions.design.segments.cruise.analyses.aerodynamics',   # owner is an analysis
               'missions.design.segments.cruise.state.numerics.number_of_control_points',
               'vehicle.networks.fuel.propulsors.ice_propeller.engine.origin']
    vehicle.wings.main_wing.made_up_by_script = 1.0
    refused.append('vehicle.wings.main_wing.made_up_by_script')             # set by a script, declared by no class
    for path in refused:
        try:
            check_variable_path(model, path)
        except ValueError as error:
            print(f"  refused {path}: {error}")
            continue
        raise AssertionError(f"{path} was accepted as a variable")

    for path in ['vehicle.wings.main_wing.aspect_ratio', 'vehicle.mass_properties.takeoff',
                 'missions.design.segments.cruise.distance']:
        check_variable_path(model, path)
    return


def check_computed_value_refused():
    # the Cessna wing is defined by its area and aspect ratio, so the setup computes the span and a span variable is
    # refused before the mission is solved
    from RCAIDE.Framework.Optimization.Common.Design_Problem import Design_Problem, evaluate_design

    problem                           = Design_Problem()
    problem.vehicle, problem.missions = build_model()
    problem.outputs                   = mission_outputs
    span                              = float(problem.vehicle.wings.main_wing.spans.projected)
    problem.variables                 = [['vehicle.wings.main_wing.spans.projected', 1.05 * span, span, 1.1 * span, span]]
    try:
        evaluate_design(problem, {'vehicle.wings.main_wing.spans.projected': 1.05 * span})
    except ValueError as error:
        print(f"  refused: {error}")
        assert 'the setup computes this value' in str(error), str(error)
        return
    raise AssertionError('a span variable was accepted although the setup computes the span')


def check_refused_mission_updates():
    # update_missions may change declared floats of the segments, but not a variable and not a new key
    from RCAIDE.Framework.Optimization.Common.Design_Problem import check_design_problem

    def write_variable(missions):
        missions.design.segments.cruise.distance = 2. * missions.design.segments.cruise.distance

    def add_key(missions):
        missions.design.segments.climb.made_up_value = 1.0

    for update, expected in ((write_variable, 'a variable'), (add_key, 'added values to segments')):
        problem                 = define_problem(first_range=1.)
        problem.update_missions = update
        try:
            check_design_problem(problem)
        except ValueError as error:
            print(f"  refused: {error}")
            assert expected in str(error), str(error)
            continue
        raise AssertionError(f"update_missions {update.__name__} was accepted")
    return


def check_stored_values(problem, tolerance):
    # outputs and derivatives at the first design against stored values, so a change in any model shows here
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design

    truth_outputs     = {'fuel_burn': 3.9283723131836723, 'range': 47817.88059243707}
    truth_derivatives = {'fuel_burn': [8.512694507064645e-05, -0.0961407430659841, 0.0037778651133747215],
                         'range':     [0.9999999999994342, 0.0, 48.06082774346129]}

    design = {variable[0]: variable[1] for variable in problem.variables}
    result = evaluate_design(problem, design)
    for name, truth in truth_outputs.items():
        error = abs(result.outputs[name] - truth) / abs(truth)
        print(f"  {name}: {result.outputs[name]!r}, truth {truth!r}, relative difference {error:.1e}")
        assert error <= tolerance, f"{name}: {result.outputs[name]} against the truth {truth}"
    for name, truths in truth_derivatives.items():
        for index, truth in enumerate(truths):
            computed = result.derivatives[name][index]
            error    = abs(computed - truth) / max(abs(truth), 1e-300)
            print(f"  d({name})/d({problem.variables[index][0]}): {computed!r}, truth {truth!r}, relative difference {error:.1e}")
            assert error <= tolerance, f"d({name})/d({problem.variables[index][0]}): {computed} against the truth {truth}"
    return


def check_against_rebuilt_missions(problem, tolerance):
    # the moved copies the problem reuses give the derivatives of missions built from scratch at the moved designs
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design, write_value

    design = {variable[0]: variable[1] for variable in problem.variables}
    result = evaluate_design(problem, design)
    for index, (path, initial, lower, upper, scale) in enumerate(problem.variables):
        step  = problem.relative_step * scale
        moved = []
        for move in (+step, -step):
            vehicle, missions = build_model()
            model = Data(vehicle=vehicle, missions=missions)
            for other, value in design.items():
                write_value(model, other, value)
            write_value(model, path, design[path] + move)
            problem.update_missions(missions)
            missions.design.evaluate()
            moved.append(mission_outputs(vehicle, missions, Data()))
        for output in result.outputs:
            computed = result.derivatives[output][index]
            expected = (moved[0][output] - moved[1][output]) / (2 * step)
            error    = abs(computed - expected) / max(abs(expected), 1e-300)
            print(f"  d({output})/d({path}): design problem {computed:.8e}, rebuilt {expected:.8e}, relative difference {error:.1e}")
            assert error <= tolerance, f"d({output})/d({path}): {computed} against {expected}"
    return


def check_repeated_design(problem, tolerance):
    # the vehicle persists between designs, so a design evaluated after another gives its own outputs again
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design

    design = {variable[0]: variable[1] for variable in problem.variables}
    other  = {variable[0]: variable[1] + 0.1 * variable[4] for variable in problem.variables}
    first  = evaluate_design(problem, design, derivatives=False).outputs
    evaluate_design(problem, other, derivatives=False)
    again  = evaluate_design(problem, design, derivatives=False).outputs
    for name in first:
        error = abs(again[name] - first[name]) / abs(first[name])
        print(f"  {name}: {first[name]:.12g}, after another design {again[name]:.12g}, relative difference {error:.1e}")
        assert error <= tolerance, f"{name} changed after another design: {first[name]} against {again[name]}"
    return


def check_array_output(problem, tolerance):
    # the range at the end of each of the three segments as one array output: its entries are outputs of their own,
    # and the last is the range of the mission, with the same derivatives
    from RCAIDE.Framework.Optimization.Common.Design_Problem import evaluate_design

    design          = {variable[0]: variable[1] for variable in problem.variables}
    problem.outputs = mission_outputs_with_segment_ranges
    result          = evaluate_design(problem, design)
    problem.outputs = mission_outputs

    assert 'segment_ranges' not in result.outputs
    ranges = [result.outputs[f'segment_ranges[{k}]'] for k in range(3)]
    print(f"  range at the end of each segment: {ranges}")
    assert ranges[0] < ranges[1] < ranges[2]
    assert abs(ranges[2] - result.outputs['range']) <= tolerance * result.outputs['range']
    assert np.max(np.abs(result.derivatives['segment_ranges[2]'] - result.derivatives['range'])) <= tolerance * np.max(np.abs(result.derivatives['range']))
    return


def check_optimization(problem):
    from RCAIDE.Framework.Optimization.Common.Design_Problem import solve_design_problem

    solution = solve_design_problem(problem, optimizer='SLSQP', iterations=5, tolerance=1e-6)
    first    = solution.history[0].outputs
    final    = solution.outputs
    print(f"  fuel burned {first['fuel_burn']:.6f} kg to {final['fuel_burn']:.6f} kg, range {first['range']:.3f} m to {final['range']:.3f} m, "
          f"{len(solution.history)} designs evaluated")
    assert final['fuel_burn'] < first['fuel_burn'], "the optimizer did not lower the fuel burned"
    assert final['range'] >= first['range'] * (1 - 1e-6), "the optimized design lost range"
    for path, initial, lower, upper, scale in problem.variables:
        assert lower <= solution.design[path] <= upper, f"{path} left its bounds"
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Problem
# ----------------------------------------------------------------------------------------------------------------------
def build_model():
    """The Cessna 172 and its mission (climb, cruise, descent), built and not solved."""
    import ICE_test as test

    vehicle  = test.vehicle_setup()
    # design values are floats: an integer would be part of the structure, not an input
    vehicle.mass_properties.takeoff = float(vehicle.mass_properties.takeoff)
    analyses = test.analyses_setup(test.configs_setup(vehicle))

    mission      = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag  = 'design'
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
    add_segment(mission, segment, analyses)

    segment                 = Segments.Descent.Constant_Speed_Constant_Rate(base_segment)
    segment.tag             = "descent"
    segment.altitude_end    = 8000. * Units.feet
    segment.air_speed       = 100. * Units.knots
    segment.descent_rate    = 400. * Units['ft/min']
    add_segment(mission, segment, analyses)

    vehicle = base_vehicle(mission.segments.climb.analyses.vehicle)
    return vehicle, Data(design=mission)


def add_segment(mission, segment, analyses):
    """Force balance along and normal to the flight path, with the throttle and the pitch angle as controls."""
    segment.analyses.extend(analyses.base)
    segment.state.numerics.number_of_control_points                 = 8
    # the missions solved again at the moved designs must resolve a small change
    segment.state.numerics.mission_solver.tolerance                 = 1e-10
    segment.flight_dynamics.force_x                                 = True
    segment.flight_dynamics.force_z                                 = True
    segment.assigned_control_variables.throttle.active              = True
    segment.assigned_control_variables.throttle.assigned_propulsors = [['ice_propeller']]
    segment.assigned_control_variables.pitch_angle.active           = True
    mission.append_segment(segment)
    return


def define_problem(first_range=None):
    from RCAIDE.Framework.Optimization.Common.Design_Problem import Design_Problem

    problem                           = Design_Problem()
    problem.vehicle, problem.missions = build_model()
    problem.outputs                   = mission_outputs
    problem.update_missions           = climb_to_cruise_altitude

    # [path, initial, lower bound, upper bound, scale]
    aspect_ratio      = float(problem.vehicle.wings.main_wing.aspect_ratio)
    distance          = float(problem.missions.design.segments.cruise.distance)
    altitude          = float(problem.missions.design.segments.cruise.altitude)
    problem.variables = [['missions.design.segments.cruise.distance', distance,     0.5 * distance,     2. * distance,      distance],
                         ['vehicle.wings.main_wing.aspect_ratio',     aspect_ratio, 0.9 * aspect_ratio, 1.1 * aspect_ratio, aspect_ratio],
                         ['missions.design.segments.cruise.altitude', altitude,     0.9 * altitude,     1.1 * altitude,     altitude]]

    # the range of the first design is held
    if first_range is None:
        first_range = range_of_first_design()
    problem.objective   = ['fuel_burn', 1.0]
    problem.constraints = [['range', '>', first_range, 1000.]]
    return problem


def climb_to_cruise_altitude(missions):
    # the climb ends where the cruise flies
    segments                    = missions.design.segments
    segments.climb.altitude_end = segments.cruise.altitude
    return


def range_of_first_design():
    vehicle, missions = build_model()
    missions.design.evaluate()
    return mission_outputs(vehicle, missions, Data())['range']


def mission_outputs(vehicle, missions, performance):
    first = missions.design.segments.climb.conditions
    last  = missions.design.segments.descent.conditions
    return {'fuel_burn': first.weights.vehicle.mass[0, 0] - last.weights.vehicle.mass[-1, 0],
            'range':     last.frames.inertial.aircraft_range[-1, 0]}


def mission_outputs_with_segment_ranges(vehicle, missions, performance):
    outputs  = mission_outputs(vehicle, missions, performance)
    segments = missions.design.segments
    outputs['segment_ranges'] = np.array([segments.climb.conditions.frames.inertial.aircraft_range[-1, 0],
                                          segments.cruise.conditions.frames.inertial.aircraft_range[-1, 0],
                                          segments.descent.conditions.frames.inertial.aircraft_range[-1, 0]])
    return outputs


if __name__ == '__main__':
    main()
