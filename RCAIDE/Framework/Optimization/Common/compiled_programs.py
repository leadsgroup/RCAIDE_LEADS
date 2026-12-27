# RCAIDE/Framework/Optimization/Common/compiled_programs.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Data

# ----------------------------------------------------------------------------------------------------------------------
#  Compiled programs kept between sessions
# ----------------------------------------------------------------------------------------------------------------------
def set_compile_cache(folder):
    """
    Points JAX's on-disk cache of compiled programs at a folder.

    Parameters
    ----------
    folder : str
        Programs compiled from here on are written to it, and programs already in it are read instead of compiled.
    """
    import jax
    from jax.experimental.compilation_cache import compilation_cache

    # JAX opens its cache once, so a change of folder starts it again
    if jax.config.jax_compilation_cache_dir != folder:
        compilation_cache.reset_cache()
        compilation_cache.set_cache_dir(folder)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Programs traced and compiled
# ----------------------------------------------------------------------------------------------------------------------
def count_compilations():
    """
    Counts the programs JAX traces and compiles from here on.

    Returns
    -------
    compilations : Data
        traced     programs traced, each a new jax.jit program or a known one called with a new structure
        compiled   programs compiled; one read from the compile cache on disk is traced and not compiled
        seconds    time spent compiling
        The listener adds to this Data for as long as the session lasts.
    """
    import jax.monitoring

    compilations = Data(traced=0, compiled=0, seconds=0.)
    def listener(event, duration, **arguments):
        if event == '/jax/core/compile/jaxpr_trace_duration':
            compilations.traced += 1
        if event == '/jax/core/compile/backend_compile_duration':
            compilations.compiled += 1
            compilations.seconds  += duration
    jax.monitoring.register_event_duration_secs_listener(listener)
    return compilations

# ----------------------------------------------------------------------------------------------------------------------
#  Derivatives the segment solvers take
# ----------------------------------------------------------------------------------------------------------------------
def set_mission_jacobian(problem):
    """
    The derivatives the solver of each segment takes: those of the segment's compiled residual for the derivative
    methods that compile that residual anyway ('mission_derivative' and 'reverse'), and finite differences for
    'finite_difference', which then runs without JAX from end to end. A segment whose solver cannot take compiled
    derivatives (compiled_jacobian_unavailable) keeps finite differences. The moved copies take the same.
    """
    from RCAIDE.Library.Mission.Solver.solver import compiled_jacobian_unavailable

    # the problem's own missions, and those of the two moved copies once they exist
    models = [problem]
    if problem.moved_models is not None:
        models.append(problem.moved_models.plus)
        models.append(problem.moved_models.minus)

    wanted = problem.derivative_method in ('mission_derivative', 'reverse')
    for model in models:
        for mission in model.missions.values():
            for segment in mission.segments.values():
                available = compiled_jacobian_unavailable(segment) == ""
                if wanted and available:
                    segment.state.numerics.mission_solver.jacobian = 'compiled'
                else:
                    segment.state.numerics.mission_solver.jacobian = 'finite_difference'
    return
