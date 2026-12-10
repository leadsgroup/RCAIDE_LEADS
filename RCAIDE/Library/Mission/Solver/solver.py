# RCAIDE/Library/Mission/Solver/solver.py
#
#
# Created:  Jul 2023, M. Clarke  
# Modified: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core import Data, array_namespace
from RCAIDE.Framework.Optimization.Common         import minimize
from RCAIDE.Framework.Mission.Common.Segment_Layout import Segment_Layout

import scipy
import scipy.optimize
import numpy as np
import sys
import warnings
import os

# ----------------------------------------------------------------------------------------------------------------------
# converge 
# ---------------------------------------------------------------------------------------------------------------------- 
def converge(segment):
    """Interfaces the mission a root finder algorithm.

    Assumptions:
    N/A

    Source:
    N/A

    Inputs:
    segment                            [Data]
    segment.settings.root_finder       [Data]
    state.numerics.tolerance_solution  [Unitless]

    Outputs:
    state.unknowns.mission                     [Any]
    segment.state.numerics.converged   [Unitless]

    Properties Used:
    N/A
    """ 
    numerics = segment.state.numerics 
    total_unknowns = segment.state.number_of_mission_unknowns
    if segment.state.numerics.network_solver.type is None:
        total_unknowns += segment.state.number_of_network_unknowns
    if total_unknowns == 0:
        segment.process.iterate(segment)
        numerics.mission_solver.converged = True
        segment.converged = True
        return

    if numerics.mission_solver.type  == "optimize":
        segment.process.initialize.expand_state(segment)
        problem  = segment_optimization_problem(segment, Segment_Layout(segment.state))
        package  = getattr(numerics.mission_solver, 'package', 'scipy')

        # finite differences taken by the optimizer by default, or the segment's compiled derivatives
        objective_gradient = None
        if numerics.mission_solver.jacobian == "compiled":
            objective_gradient, constraint_jacobian = compiled_optimizer_derivatives(segment, problem)
            for constraint in problem.constraints:
                constraint['jac'] = constraint_jacobian
        elif numerics.mission_solver.jacobian != "finite_difference":
            raise ValueError(f"Unsupported mission_solver.jacobian '{numerics.mission_solver.jacobian}'. Supported "
                             f"values are 'finite_difference', 'compiled'.")

        # Comment suppression of console window output.  
        if numerics.mission_solver.verbose == False:
            devnull = open(os.devnull,'w')
            sys.stdout = devnull

        try:
            result = minimize(problem.objective, problem.x0, problem.bounds, problem.constraints,
                              objective_gradient = objective_gradient, package=package,
                              method     = numerics.mission_solver.method,
                              iterations = numerics.mission_solver.max_evaluations,
                              tolerance  = numerics.mission_solver.tolerance,
                              step       = numerics.mission_solver.step_size)
        finally:
            # Terminate suppression of console window output
            if numerics.mission_solver.verbose == False:
                sys.stdout = sys.__stdout__

        # leave the segment at the solution, not at the optimizer's last evaluated point
        problem.evaluate(result.x, force=True)
        residual = problem.constraints[0]['fun'](result.x) if len(problem.constraints) > 0 else np.zeros(0)
        if not result.success:
            mission_converge = False
            error_message    = result.message
        elif package == "pyopt" and residual.size > 0 and np.any(np.abs(residual) > numerics.mission_solver.tolerance):
            # pyoptsparse can report success with the scaled residuals outside the tolerance
            mission_converge = False
            error_message    = (f"pyopt ({numerics.mission_solver.method}) reported success but the equality-constraint "
                                f"residual is not within tolerance: max |residual| = {np.max(np.abs(residual)):.3e} > "
                                f"{numerics.mission_solver.tolerance:.1e}")
        else:
            mission_converge = True
            error_message    = ""

    elif numerics.mission_solver.type  == "root_finder":
        layout   = Segment_Layout(segment.state)
        unknowns = layout.buffer[solver_slices(layout, segment.state.numerics.network_solver.type is None)[0]].copy()


        if segment.state.number_of_mission_unknowns != segment.state.number_of_mission_residuals:
            raise AttributeError('\n The system of equations representing the mission is not square. The number of unknowns (' + str(segment.state.number_of_mission_unknowns) + \
                                 ') is not equal to the number of residuals (equations) (' + str(segment.state.number_of_mission_residuals) + '). Either enforce of unknowns '+\
                                 ' to be equal to the number of residuals (equations) to use fsolve or switch RCAIDE solver type to "optimize" when defining the segment.'+ \
                                 '\n i.e. numerics.mission_solver.type  = "optimize" ') 
        else:
            # scale unknowns/residuals to O(1) before fsolve -- see magnitude_scale
            unknown_scale  = magnitude_scale(unknowns)
            residual_scale = magnitude_scale(iterate_root_finder(unknowns, segment, layout))

            def scaled_iterate(x_scaled):
                return iterate_root_finder(x_scaled * unknown_scale, segment, layout) / residual_scale

            # finite differences of scaled_iterate by default; with compiled derivatives, the segment's compiled
            # residual and its exact Jacobian
            scaled_function = scaled_iterate
            scaled_jacobian = None
            if numerics.mission_solver.jacobian == "compiled":
                scaled_function, scaled_jacobian = compiled_root_finder_functions(unknowns, segment, layout, unknown_scale,
                                                                                  residual_scale, scaled_iterate,
                                                                                  numerics.mission_solver.step_size)
            elif numerics.mission_solver.jacobian != "finite_difference":
                raise ValueError(f"Unsupported mission_solver.jacobian '{numerics.mission_solver.jacobian}'. Supported "
                                 f"values are 'finite_difference', 'compiled'.")

            tolerance   = numerics.mission_solver.tolerance
            x_scaled, ier, error_message, residual, evaluations = solve_root_finder(scaled_function, scaled_jacobian,
                                                                                    unknowns / unknown_scale, 0,
                                                                                    numerics.mission_solver)
            # leaves the segment at the solution, mirrored into the bounds; a solve on the compiled residual must also
            # meet the tolerance on the NumPy residual, or it continues on the NumPy residual
            numpy_residual = np.max(np.abs(scaled_iterate(x_scaled)))
            if scaled_function is not scaled_iterate and numpy_residual > tolerance and residual <= tolerance:
                x_scaled, ier, error_message, residual, evaluations = solve_root_finder(scaled_iterate, scaled_jacobian,
                                                                                        x_scaled, evaluations,
                                                                                        numerics.mission_solver)
                scaled_iterate(x_scaled)

        if ier != 1:
            mission_converge = False
        elif residual > tolerance:
            mission_converge = False
            error_message    = f"the steps converged but the scaled residual {residual:.3e} is above the tolerance {tolerance:.1e}"
        else:
            mission_converge = True
            
    else: 
        raise Exception('undefined mission solver type')        
        
    if mission_converge == False or segment.state.numerics.network_solver.converged is False:
        print("Segment did not converge. Segment Tag: " + segment.tag)
        print("Error Message:\n" + error_message)
        numerics.mission_solver.converged = False 
        segment.converged = False
    else:
        numerics.mission_solver.converged = True
        segment.converged = True
                                
    return

# ----------------------------------------------------------------------------------------------------------------------
# scaling helper
# ----------------------------------------------------------------------------------------------------------------------
def magnitude_scale(values, floor_exponent=-6):
    """Power-of-10 scale that brings values near O(1), so unknowns and residuals of very different magnitude
    share one solver tolerance. Zero entries use a scale of 1. floor_exponent bounds the smallest scale (1e-6,
    the typical solver tolerance), so a near-zero residual is not scaled up into noise the solver has to chase.
    """
    factor = np.ceil(np.log10(np.abs(values)))
    factor[~np.isfinite(factor)] = 0
    factor = np.maximum(factor, floor_exponent)
    return 10.0 ** factor

# ----------------------------------------------------------------------------------------------------------------------
#  Helper Functions
# ----------------------------------------------------------------------------------------------------------------------
def segment_soft_max_power(segment, sharpness=30.0, spread_floor=1e-3):
    """Smooth upper bound on the segment's peak propulsive power by log-sum-exp. A hard max makes the gradient jump
    when the peak moves between control points. The bound never understates the peak and exceeds it by at most
    log(n_points)/p. sharpness is in e-foldings across the spread of the power, its standard deviation.

    Assumptions:
    spread_floor, the smallest spread as a fraction of the mean power, keeps the spread and its derivative defined
    on a segment flown at one power. Its value is chosen, not sourced.
    """
    return float(soft_max_power(segment.state.conditions.energy.outputs.power.propulsive, sharpness, spread_floor))


def soft_max_power(power, sharpness=30.0, spread_floor=1e-3):
    """segment_soft_max_power of the propulsive power array, on NumPy or JAX."""
    xp     = array_namespace(power)
    power  = xp.ravel(power)
    mean   = xp.mean(power)
    spread = (xp.mean((power - mean)**2) + spread_floor**2 * (mean**2 + 1.))**0.5    # the 1 W^2 keeps it above zero at no power
    p      = sharpness / spread
    peak   = xp.max(power)
    return peak + xp.log(xp.sum(xp.exp(p * (power - peak)))) / p


def iterate_root_finder(unknowns, segment, layout):
    """Residuals of the segment at the given unknowns, written to and read from the segment's layout.

    Assumptions:
    fsolve has no bounds, so a proposed unknown (e.g. a [0,1] power split ratio or a bounded control variable)
    can leave its declared bounds mid-iteration. It is mirrored back inside (reflect_into_bounds) before the
    residual is evaluated. Clipping it to the bound instead would make the residual flat beyond the bound, so the
    finite-difference Jacobian would lose that unknown and the solve would stall at the bound.

    Source:
    N/A

    Inputs:
    unknowns                      [array]
    segment.process.iterate       [Data]
    layout                        [Segment_Layout]

    Outputs:
    residuals                     [array]

    Properties Used:
    N/A
    """
    network      = segment.state.numerics.network_solver.type is None
    lower, upper = unknown_bounds(segment)

    unknown_slice, residual_slice = solver_slices(layout, network)
    return segment_residual(reflect_into_bounds(unknowns, lower, upper), segment, layout, unknown_slice, residual_slice)


def unknown_bounds(segment):
    """Lower and upper bounds of the solver's unknowns: the mission group, then the network group when the network is
    solved with the mission."""
    lower = segment.state.unknowns_lower_bounds.mission.pack_array()
    upper = segment.state.unknowns_upper_bounds.mission.pack_array()
    if segment.state.numerics.network_solver.type is None:
        lower = np.concatenate([lower, segment.state.unknowns_lower_bounds.network.pack_array()])
        upper = np.concatenate([upper, segment.state.unknowns_upper_bounds.network.pack_array()])
    return lower, upper


def solve_root_finder(function, jacobian, x_scaled, evaluations, mission_solver):
    """
    fsolve on the scaled residual from x_scaled, restarted from its result while the residual is above the tolerance and
    still falling: fsolve stops when its steps are small, which a stale Jacobian can reach before the residual is small.

    Outputs:
       x_scaled, ier, error_message, residual (largest scaled residual), evaluations (counted from those given)
    """
    residual = np.inf
    while evaluations < mission_solver.max_evaluations:
        x_scaled, infodict, ier, error_message = scipy.optimize.fsolve(function,
                                                                        x_scaled,
                                                                        fprime      = jacobian,
                                                                        xtol        = mission_solver.tolerance,
                                                                        maxfev      = mission_solver.max_evaluations - evaluations,
                                                                        epsfcn      = mission_solver.step_size,
                                                                        full_output = 1)
        evaluations  += infodict['nfev']
        last_residual = residual
        residual      = np.max(np.abs(infodict['fvec']))
        if residual <= mission_solver.tolerance or residual >= last_residual:
            break
    return x_scaled, ier, error_message, residual, evaluations


def compiled_root_finder_functions(unknowns, segment, layout, unknown_scale, residual_scale, scaled_iterate, step_size):
    """
    The scaled residual and its Jacobian for fsolve, from the segment's compiled residual (compile_segment): the
    residual without the NumPy segment process, and exact derivatives in place of one residual evaluation per unknown.
    The first segment of each structure compiles them; later segments and later designs with the same structure reuse
    them.

    At an iterate where the compiled residual or Jacobian is not finite (a point only NumPy evaluates, such as a
    turbofan point routed to its idle fallback deck), that evaluation is taken on NumPy: the residual from
    scaled_iterate, the Jacobian by forward differences of it as fsolve takes it on the finite-difference path, with a
    warning naming the segment. The caller checks the NumPy residual at the solution.

    Inputs:
       unknowns                         unknowns at the start of the solve
       segment, layout                  segment and its layout, as for iterate_root_finder
       unknown_scale, residual_scale    scales of the solve
       scaled_iterate(x_scaled)         the scaled NumPy residual
       step_size                        fsolve's epsfcn: relative step of the forward differences

    Outputs:
       scaled_residual(x_scaled)        residual / residual_scale
       scaled_jacobian(x_scaled)        d(residual / residual_scale) / d(x_scaled), shape (residuals, unknowns)
    """
    import jax.numpy as jnp
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, residual_of_inputs

    reason = compiled_jacobian_unavailable(segment)
    if reason:
        raise ValueError(f"{segment.tag}: the compiled Jacobian needs {reason}")
    compiled, inputs = compile_segment(segment)
    lower, upper     = unknown_bounds(segment)

    # the compiled residual takes the unknowns and returns the residuals in the solver's order: checked on NumPy for the
    # first segment of each compiled structure; the solution is checked on NumPy by the caller
    if not compiled.checked_for_root_finder:
        expected = iterate_root_finder(unknowns, segment, layout)
        computed = residual_of_inputs(segment, reflect_into_bounds(unknowns, lower, upper), compiled.paths, list(inputs))
        if computed.shape != expected.shape or not np.allclose(computed, expected, rtol=1e-9, atol=1e-12):
            raise ValueError(f"{segment.tag}: the compiled residual does not reproduce the solver's residual")
        compiled.checked_for_root_finder = True

    # the inputs move to JAX once per solve, not at every call
    inputs = tuple(jnp.asarray(value) for value in inputs)

    def scaled_residual(x_scaled):
        x      = reflect_into_bounds(x_scaled * unknown_scale, lower, upper)
        scaled = np.asarray(compiled.residual(x, inputs)) / residual_scale
        if np.all(np.isfinite(scaled)):
            return scaled
        warnings.warn(f"{segment.tag}: the compiled residual is not finite at this iterate; the NumPy residual is used")
        return scaled_iterate(x_scaled)

    def scaled_jacobian(x_scaled):
        x        = x_scaled * unknown_scale
        jacobian = np.asarray(compiled.jacobian(reflect_into_bounds(x, lower, upper), inputs))
        scaled   = jacobian * (reflection_slope(x, lower, upper) * unknown_scale)[None, :] / residual_scale[:, None]
        if np.all(np.isfinite(scaled)):
            return scaled
        warnings.warn(f"{segment.tag}: the compiled Jacobian is not finite at this iterate; forward differences are used")
        return forward_difference_jacobian(scaled_iterate, x_scaled, step_size)
    return scaled_residual, scaled_jacobian


def forward_difference_jacobian(function, x, step_size):
    """
    Forward differences of function at x with MINPACK's step (the step fsolve takes without a Jacobian):
    sqrt(max(step_size, machine epsilon)) times |x_j|, or that root itself where x_j is zero.
    """
    relative = np.sqrt(max(step_size if step_size is not None else 0., np.finfo(float).eps))
    value    = np.asarray(function(x))
    jacobian = np.empty((value.size, x.size))
    for j in range(x.size):
        step         = relative * abs(x[j]) if x[j] != 0. else relative
        shifted      = x.copy()
        shifted[j]  += step
        jacobian[:, j] = (np.asarray(function(shifted)) - value) / step
    function(x)   # leaves the segment at x
    return jacobian


def compiled_optimizer_derivatives(segment, problem):
    """
    The derivatives SLSQP takes for the segment's problem, from the segment's compiled residual in place of one
    residual evaluation per unknown: the gradient of the scaled objective and the Jacobian of the scaled residuals.

    Inputs:
       segment, problem                 segment and its problem, as built by segment_optimization_problem

    Outputs:
       objective_gradient(x_scaled)     d(objective / objective scale) / d(x_scaled), shape (unknowns)
       constraint_jacobian(x_scaled)    d(residual / residual_scale) / d(x_scaled), shape (residuals, unknowns)
    """
    from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, residual_of_inputs

    reason = compiled_jacobian_unavailable(segment)
    if reason:
        raise ValueError(f"{segment.tag}: the compiled Jacobian needs {reason}")
    compiled, inputs = compile_segment(segment)
    unknown_scale    = problem.unknown_scale
    residual_scale   = problem.residual_scale
    objective_kind   = segment.state.numerics.mission_solver.objective
    objective_scale  = problem.objective_scale

    # the compiled residual takes the unknowns and returns the residuals in the optimizer's order: checked once on NumPy
    unknowns = problem.layout.buffer[problem.unknown_slice].copy()
    expected = segment_residual(unknowns, segment, problem.layout, problem.unknown_slice, problem.residual_slice)
    computed = residual_of_inputs(segment, unknowns, compiled.paths, list(inputs))
    if computed.shape != expected.shape or not np.allclose(computed, expected, rtol=1e-9, atol=1e-12):
        raise ValueError(f"{segment.tag}: the compiled residual does not reproduce the solver's residual")

    # the objective as a function of the state arrays it reads
    power = 'state.conditions.energy.outputs.power.propulsive'
    if objective_kind == 'energy':
        function, paths = energy_consumed, ('state.numerics.dimensionless.quadrature', 'state.conditions.frames.inertial.time', power)
    elif objective_kind == 'power':
        function, paths = soft_max_power, (power,)
    else:
        function, paths = None, ()

    def objective_gradient(x_scaled):
        if function is None:
            return np.zeros(len(unknown_scale))
        gradient = np.asarray(compiled.state_gradient(x_scaled * unknown_scale, inputs, function, paths))
        return gradient * unknown_scale / objective_scale
    def constraint_jacobian(x_scaled):
        jacobian = np.asarray(compiled.jacobian(x_scaled * unknown_scale, inputs))
        return jacobian * unknown_scale[None, :] / residual_scale[:, None]
    return objective_gradient, constraint_jacobian


def compiled_jacobian_unavailable(segment):
    """What the segment's solver lacks to take compiled derivatives (mission_solver.jacobian = "compiled"), or an
    empty string when it can take them."""
    numerics = segment.state.numerics
    if numerics.network_solver.type is not None:
        return "the network solved with the mission (numerics.network_solver.type = None)"
    if numerics.mission_solver.type == "optimize":
        if getattr(numerics.mission_solver, 'package', 'scipy') != "scipy" or numerics.mission_solver.method != "SLSQP":
            return "the scipy SLSQP optimizer (mission_solver.package = 'scipy', mission_solver.method = 'SLSQP')"
        if is_single_point(segment):
            return "a segment over a time interval: a single-point segment solves its network apart"
    return ""


def reflect_into_bounds(x, lower, upper):
    """x with every entry outside [lower, upper] mirrored back inside at the bound it crossed, e.g. 0.1 below a
    lower bound becomes 0.1 above it. Entries within their bounds are returned unchanged. With both bounds finite
    the mirroring repeats, so any value maps into the interval."""
    both     = np.isfinite(lower) & np.isfinite(upper)
    width    = np.where(both, upper - lower, 1.)
    folded   = np.mod(x - np.where(both, lower, 0.), 2.*width)          # position along one mirrored period
    in_both  = np.where(both, lower, 0.) + np.where(folded <= width, folded, 2.*width - folded)
    in_lower = 2.*lower - x                                              # mirrored at a lower bound only
    in_upper = 2.*upper - x                                              # mirrored at an upper bound only
    mirrored = np.where(both, in_both, np.where(x < lower, in_lower, in_upper))
    outside  = (x < lower) | (x > upper)
    return np.where(outside, mirrored, x)


def reflection_slope(x, lower, upper):
    """Derivative of reflect_into_bounds with respect to x: -1 where x is mirrored an odd number of times, 1 elsewhere."""
    both     = np.isfinite(lower) & np.isfinite(upper)
    width    = np.where(both, upper - lower, 1.)
    folded   = np.mod(x - np.where(both, lower, 0.), 2.*width)
    mirrored = np.where(both, folded > width, (x < lower) | (x > upper))
    return np.where(mirrored, -1., 1.)


def segment_residual(unknowns, segment, layout, unknown_slice, residual_slice):
    """Residuals of the segment at the given unknowns, the one residual evaluation both solver paths use."""
    layout.buffer[unknown_slice] = unknowns
    iterate_in_layout(segment, layout)
    return layout.buffer[residual_slice].copy()


def iterate_in_layout(segment, layout):
    """One process.iterate; the solver writes unknowns to and reads residuals from the layout, so either one
    rebound to a new array instead of written in place is an error rather than a silently stale value."""
    segment.process.iterate(segment)
    rebound = layout.verify(segment.state, group="unknowns") + layout.verify(segment.state, group="residuals")
    if rebound:
        raise RuntimeError(f"{', '.join(rebound)} rebound to a new array during iterate; unknowns and residuals "
                           f"must be written in place, e.g. residual[...] = value")


def solver_slices(layout, network):
    """Slices of layout.buffer holding the solver's unknowns and residuals: the mission group, then the network
    group when the network is solved with the mission."""
    groups = ("mission", "network") if network else ("mission",)
    out    = []
    for kind in ("unknowns", "residuals"):
        parts = [layout.slices[kind + "." + g] for g in groups if kind + "." + g in layout.slices]
        if len(parts) == 2 and parts[0].stop != parts[1].start:
            raise ValueError(f"{kind}.mission and {kind}.network are not adjacent in the segment layout")
        out.append(slice(parts[0].start, parts[-1].stop) if parts else slice(0, 0))
    return out


def segment_optimization_problem(segment, layout):
    """
    A segment's converge as an optimization problem: the variables are its unknowns and the equality constraints its
    residuals, both held in the segment's layout.

    Parameters
    ----------
    segment : Segment
    layout : Segment_Layout

    Returns
    -------
    problem : Data
        problem.x0, problem.bounds    the scaled unknowns and their bounds
        problem.objective             objective(x): nothing (0), the energy consumed or the maximum power, scaled
        problem.constraints           [{'type': 'eq', 'fun': scaled residuals(x)}]
        problem.evaluate              evaluate(x, force=False): writes the unknowns and iterates the segment
        problem.unknown_scale, problem.residual_scale, problem.objective_scale, problem.layout,
        problem.unknown_slice, problem.residual_slice    for the compiled derivatives

    Notes
    -----
    Each unknown is divided by the power of ten above its initial value, each residual and the objective by their
    own (see magnitude_scale). The objective and residuals of each x are kept, since optimizers take finite
    differences of the objective and of the constraints in separate sweeps over the same points.
    """
    network = segment.state.numerics.network_solver.type is None and not is_single_point(segment)
    unknown_slice, residual_slice = solver_slices(layout, network)

    # bounds of the mission unknowns, then of the network unknowns if solved together
    lower_bounds = Data()
    upper_bounds = Data()
    groups = ("mission", "network") if network else ("mission",)
    for group in groups:
        for unknown in segment.state.unknowns[group].keys():
            if unknown == 'tag':
                continue
            lower_bounds[unknown] = np.atleast_2d(segment.state.unknowns_lower_bounds[group][unknown])
            upper_bounds[unknown] = np.atleast_2d(segment.state.unknowns_upper_bounds[group][unknown])

    # each unknown scaled by the power of ten above its initial value
    initial_values = layout.buffer[unknown_slice].copy()
    factor         = np.ceil(np.log10(abs(initial_values)))
    factor[np.isinf(factor)] = 0
    scale          = 10 ** (factor)

    # the residuals and the objective scaled at the initial unknowns
    iterate_in_layout(segment, layout)
    residual_scale = magnitude_scale(layout.buffer[residual_slice].copy())
    objective_kind = segment.state.numerics.mission_solver.objective
    if objective_kind == None:
        objective_value = lambda: 0.
        objective_scale = 1.
    elif objective_kind == "energy":
        objective_value = lambda: segment_energy_consumed(segment)
        objective_scale = magnitude_scale(np.atleast_1d(segment_energy_consumed(segment)))[0]
    elif objective_kind == "power":
        objective_value = lambda: segment_soft_max_power(segment)
        objective_scale = magnitude_scale(np.atleast_1d(segment_soft_max_power(segment)))[0]
    else:
        raise Exception('undefined objective function')

    outputs = {}
    def evaluate(x, force=False):
        key = np.array(x, dtype=float).tobytes()
        if force or key not in outputs:
            residuals    = segment_residual(np.array(x, dtype=float) * scale, segment, layout, unknown_slice, residual_slice)
            outputs[key] = (objective_value() / objective_scale, residuals / residual_scale)
            if len(outputs) > 512:
                outputs.pop(next(iter(outputs)))
        return outputs[key]

    problem                 = Data()
    problem.x0              = initial_values / scale
    problem.bounds          = list(zip(lower_bounds.pack_array() / scale, upper_bounds.pack_array() / scale))
    problem.objective       = lambda x: evaluate(x)[0]
    problem.constraints     = [{'type': 'eq', 'fun': lambda x: evaluate(x)[1]}] if residual_slice.stop > residual_slice.start else []
    problem.evaluate        = evaluate
    problem.unknown_scale   = scale
    problem.residual_scale  = residual_scale
    problem.objective_scale = objective_scale
    problem.layout          = layout
    problem.unknown_slice   = unknown_slice
    problem.residual_slice  = residual_slice
    return problem


def segment_energy_consumed(segment):
    """Total propulsive energy consumed over the segment [J], or 0 for a single-point
    segment (one control point, no time interval to integrate over).
    """
    if is_single_point(segment):
        return 0.0
    state = segment.state
    return float(energy_consumed(state.numerics.dimensionless.quadrature, state.conditions.frames.inertial.time, state.conditions.energy.outputs.power.propulsive))


def energy_consumed(quadrature, time, power):
    """The propulsive power integrated over the segment with every control point counted, on NumPy or JAX."""
    xp = array_namespace(quadrature, time, power)
    return (time[-1, 0] - time[0, 0]) * xp.sum(quadrature * power)


def is_single_point(segment):
    """True for the single-point segment types, which have no time interval and solve their network apart."""
    single_point = RCAIDE.Framework.Mission.Segments.Single_Point
    return type(segment) in (single_point.Set_Speed_Set_Altitude, single_point.Set_Speed_Set_Altitude_AVL_Trimmed,
                             single_point.Set_Speed_Set_Altitude_No_Propulsion, single_point.Set_Speed_Set_Throttle)  
