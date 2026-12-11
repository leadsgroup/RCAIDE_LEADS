# test_compiled_program_sharing.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import io
import contextlib
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # Segments whose signatures differ only in what their residual never reads share one compiled program, so it is
    # traced and compiled once. Two segments may share only when their programs are the same in every way that decides
    # the values and derivatives: the operations, every constant (also inside loops and custom derivative rules), the
    # inputs, the state outputs, and the Python functions the program calls back to. Checked here: small functions
    # that differ only in one of these must not share, equal ones must; and on a Cessna 172 mission, a climb and a
    # descent share one program, whose residual and Jacobian for the descent equal those of the descent compiled alone.
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)
    check_traced_parts_of_functions()

    vnv_folder   = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    start_folder = os.getcwd()
    sys.path.insert(0, os.path.join(vnv_folder, "Vehicles"))
    sys.path.insert(0, os.path.join(vnv_folder, "Verification", "derivatives"))
    os.chdir(os.path.join(vnv_folder, "Verification", "network_internal_combustion_engine"))
    sys.path.insert(0, os.getcwd())
    check_segments_share_programs(tolerance=1e-12)
    os.chdir(start_folder)
    print('test_compiled_program_sharing passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_traced_parts_of_functions():
    import jax
    import jax.numpy as jnp
    from RCAIDE.Library.Mission.Solver.compiled_residual import traced_parts, same_parts

    def root_with_tangent(c):
        # c is read only by the tangent solve of a custom root, so it is absent from the program without its derivative
        def function(p):
            return jax.lax.custom_root(lambda x: x**2 - p, 1.0 + 0. * p, lambda f, guess: jnp.sqrt(p), lambda g, y: c * y / g(1.0))
        return function

    def host_call(c):
        # a host callback that captures c, with its derivative also by callback, as RCAIDE's host calls are
        def host(x):
            return np.asarray(c * x)
        @jax.custom_jvp
        def function(x):
            return jax.pure_callback(host, jax.ShapeDtypeStruct(jnp.shape(x), jnp.result_type(x)), x)
        @function.defjvp
        def function_jvp(primals, tangents):
            return function(primals[0]), jax.pure_callback(host, jax.ShapeDtypeStruct(jnp.shape(tangents[0]), jnp.result_type(tangents[0])), tangents[0])
        return function

    def loop_constant(c):
        # c is a constant of the body of a scan, not of the program around it
        factors = jnp.asarray(np.array([c, 2.0]))
        def function(p):
            return jax.lax.scan(lambda s, i: (s * factors[i], None), p, jnp.arange(2))[0]
        return function

    def plain(c):
        # c is not used: the two programs are the same
        def function(p):
            return 2.0 * jnp.sin(p)
        return function

    # stored values: whether two functions built with c = 1 and the second c share one program
    truth = [(root_with_tangent, 3.0, False),
             (host_call,         3.0, False),
             (host_call,         1.0, True),
             (loop_constant,     3.0, False),
             (plain,             3.0, True)]
    for build, c, shares in truth:
        same = same_parts(traced_parts(build(1.0), 2.0), traced_parts(build(c), 2.0))
        print(f'  {build.__name__}, c = 1 and c = {c:g}: {"one program" if same else "two programs"}')
        assert same == shares, f'{build.__name__}: functions with c = 1 and c = {c:g} should {"" if shares else "not "}share a program'
    return


def check_segments_share_programs(tolerance):
    import jax.numpy as jnp
    from RCAIDE.Library.Mission.Solver.compiled_residual import (compile_segment, Compiled_Segment, COMPILED_SEGMENTS, segment_inputs,
                                                                 unknowns_vector, residual_of_inputs)
    COMPILED_SEGMENTS.clear()
    mission = build_mission()
    with contextlib.redirect_stdout(io.StringIO()):
        mission.evaluate()

    # the climb and the descent have different signatures (a climb rate against a descent rate, read only by the
    # initialize steps) and the same residual program
    owners = {}
    for tag, segment in mission.segments.items():
        compiled, inputs = compile_segment(segment)
        owners.setdefault(id(compiled), []).append(tag)
    programs = list(owners.values())
    print(f'  {len(mission.segments)} segments, {len(COMPILED_SEGMENTS)} signatures, {len(programs)} programs: {programs}')

    # stored values: 3 signatures, 2 programs
    assert len(COMPILED_SEGMENTS) == 3, f'expected 3 signatures, found {len(COMPILED_SEGMENTS)}'
    assert programs == [['cruise'], ['climb', 'descent']], f'expected the climb and the descent to share one program: {programs}'

    # the descent through the shared program against the descent compiled alone and against its NumPy residual
    descent          = mission.segments.descent
    shared, inputs   = compile_segment(descent)
    alone            = Compiled_Segment(descent, segment_inputs(descent)[0])
    x                = jnp.asarray(unknowns_vector(descent.state.unknowns))
    residual_shared  = np.asarray(shared.residual(x, inputs))
    jacobian_shared  = np.asarray(shared.jacobian(x, inputs))
    by_path          = dict(zip(shared.paths, inputs))
    alone_inputs     = tuple(by_path[path] for path in alone.paths)
    residual_alone   = np.asarray(alone.residual(x, alone_inputs))
    jacobian_alone   = np.asarray(alone.jacobian(x, alone_inputs))
    residual_numpy   = np.asarray(residual_of_inputs(descent, np.asarray(x), shared.paths, list(inputs)))
    scale            = max(float(np.max(np.abs(jacobian_alone))), 1e-300)
    residual_error   = float(np.max(np.abs(residual_shared - residual_alone)))
    jacobian_error   = float(np.max(np.abs(jacobian_shared - jacobian_alone))) / scale
    numpy_error      = float(np.max(np.abs(residual_shared - residual_numpy)))
    print(f'  descent through the shared program: residual against compiled alone {residual_error:.1e}, against NumPy {numpy_error:.1e}; '
          f'Jacobian against compiled alone {jacobian_error:.1e} of its largest entry')
    assert alone.paths == shared.paths, 'the descent compiled alone reads other inputs than the shared program'
    assert residual_error <= tolerance and numpy_error <= tolerance, 'the shared program gives the descent another residual'
    assert jacobian_error <= tolerance, 'the shared program gives the descent another Jacobian'
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Mission
# ----------------------------------------------------------------------------------------------------------------------
def build_mission():
    """Cruise, climb and descent of the Cessna 172, with the controls of test_mission_derivative_jax."""
    import ICE_test as test
    from test_mission_derivative_jax import add_segment

    vehicle = test.vehicle_setup()
    # design values are floats: an integer would be part of the structure, not an input
    vehicle.mass_properties.takeoff = float(vehicle.mass_properties.takeoff)
    analyses = test.analyses_setup(test.configs_setup(vehicle))

    mission     = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag = 'mission'
    Segments    = RCAIDE.Framework.Mission.Segments

    # the first segment reads the takeoff mass, the others the end of the segment before, so a cruise comes first
    segment            = Segments.Cruise.Constant_Speed_Constant_Altitude(Segments.Segment())
    segment.tag        = "cruise"
    segment.altitude   = 8000. * Units.feet
    segment.air_speed  = 119. * Units.knots
    segment.distance   = 10. * Units.nautical_mile
    add_segment(mission, segment, analyses)

    segment              = Segments.Climb.Constant_Speed_Constant_Rate(Segments.Segment())
    segment.tag          = "climb"
    segment.altitude_end = 10000. * Units.feet
    segment.air_speed    = 90. * Units.knots
    segment.climb_rate   = 400. * Units['ft/min']
    add_segment(mission, segment, analyses)

    segment              = Segments.Descent.Constant_Speed_Constant_Rate(Segments.Segment())
    segment.tag          = "descent"
    segment.altitude_end = 8000. * Units.feet
    segment.air_speed    = 100. * Units.knots
    segment.descent_rate = 400. * Units['ft/min']
    add_segment(mission, segment, analyses)
    return mission


if __name__ == '__main__':
    main()
