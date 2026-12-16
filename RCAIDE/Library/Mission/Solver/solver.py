# RCAIDE/Library/Mission/Solver/solver.py
#
#
# Created:  Jul 2023, M. Clarke  
# Modified: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core import Data
from RCAIDE.Framework.Optimization.Common         import minimize
from RCAIDE.Framework.Mission.Common.Segment_Layout import Segment_Layout

import scipy
import scipy.optimize
import numpy as np
import sys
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

        # Comment suppression of console window output.  
        if numerics.mission_solver.verbose == False:
            devnull = open(os.devnull,'w')
            sys.stdout = devnull

        try:
            result = minimize(problem.objective, problem.x0, problem.bounds, problem.constraints, package=package,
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

            tolerance   = numerics.mission_solver.tolerance
            x_scaled    = unknowns / unknown_scale
            evaluations = 0
            residual    = np.inf
            while evaluations < numerics.mission_solver.max_evaluations:
                x_scaled,infodict,ier,error_message = scipy.optimize.fsolve(scaled_iterate,
                                                     x_scaled,
                                                     xtol   = tolerance,
                                                     maxfev = numerics.mission_solver.max_evaluations - evaluations,
                                                     epsfcn = numerics.mission_solver.step_size,
                                                     full_output = 1)
                evaluations  += infodict['nfev']
                last_residual = residual
                residual      = np.max(np.abs(infodict['fvec']))
                if residual <= tolerance or residual >= last_residual:
                    break
            scaled_iterate(x_scaled)   # leaves the segment at the solution, mirrored into the bounds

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
    """Smooth upper bound on the segment's peak propulsive power by log-sum-exp. A hard max makes the
    finite-difference gradient jump when the peak moves between control points. The bound never understates
    the peak and exceeds it by at most log(n_points)/p. sharpness is in e-foldings across the spread of the
    power, taken as its standard deviation with a floor of spread_floor times its mean, so that the spread is
    smooth in the power and never zero when the power is constant.
    """
    power  = np.ravel(segment.state.conditions.energy.outputs.power.propulsive)
    mean   = np.mean(power)
    spread = (np.mean((power - mean)**2) + spread_floor**2 * (mean**2 + 1.))**0.5    # the 1 W^2 keeps it above zero at no power
    p      = sharpness / spread
    peak   = np.max(power)
    return float(peak + np.log(np.sum(np.exp(p * (power - peak)))) / p)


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
    network = segment.state.numerics.network_solver.type is None
    lower   = segment.state.unknowns_lower_bounds.mission.pack_array()
    upper   = segment.state.unknowns_upper_bounds.mission.pack_array()
    if network:
        lower = np.concatenate([lower, segment.state.unknowns_lower_bounds.network.pack_array()])
        upper = np.concatenate([upper, segment.state.unknowns_upper_bounds.network.pack_array()])

    unknown_slice, residual_slice = solver_slices(layout, network)
    layout.buffer[unknown_slice]  = reflect_into_bounds(unknowns, lower, upper)
    iterate_in_layout(segment, layout)
    return layout.buffer[residual_slice].copy()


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

    Notes
    -----
    Each unknown is divided by the power of ten above its initial value, each residual and the objective by their
    own (see magnitude_scale). The objective and residuals of each x are kept, since optimizers take finite
    differences of the objective and of the constraints in separate sweeps over the same points.
    """
    single_pt_seg = (type(segment) == RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Altitude) or\
                    (type(segment) == RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Altitude_AVL_Trimmed) or \
                    (type(segment) == RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Altitude_No_Propulsion) or \
                    (type(segment) == RCAIDE.Framework.Mission.Segments.Single_Point.Set_Speed_Set_Throttle)
    network = segment.state.numerics.network_solver.type is None and not single_pt_seg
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
            layout.buffer[unknown_slice] = np.array(x, dtype=float) * scale
            iterate_in_layout(segment, layout)
            outputs[key] = (objective_value() / objective_scale, layout.buffer[residual_slice] / residual_scale)
            if len(outputs) > 512:
                outputs.pop(next(iter(outputs)))
        return outputs[key]

    problem             = Data()
    problem.x0          = initial_values / scale
    problem.bounds      = list(zip(lower_bounds.pack_array() / scale, upper_bounds.pack_array() / scale))
    problem.objective   = lambda x: evaluate(x)[0]
    problem.constraints = [{'type': 'eq', 'fun': lambda x: evaluate(x)[1]}] if residual_slice.stop > residual_slice.start else []
    problem.evaluate    = evaluate
    return problem


def segment_energy_consumed(segment):
    """Total propulsive energy consumed over the segment [J], or 0 for a single-point
    segment (one control point, no time interval to integrate over).
    """
    SPS = RCAIDE.Framework.Mission.Segments.Single_Point
    single_point_types = (SPS.Set_Speed_Set_Altitude, SPS.Set_Speed_Set_Altitude_AVL_Trimmed,
                           SPS.Set_Speed_Set_Altitude_No_Propulsion, SPS.Set_Speed_Set_Throttle)
    if type(segment) in single_point_types:
        return 0.0

    # every control point counted: the integration operator gives the first point no weight
    state      = segment.state
    power      = state.conditions.energy.outputs.power.propulsive
    time       = state.conditions.frames.inertial.time
    return float((time[-1, 0] - time[0, 0]) * np.sum(state.numerics.dimensionless.quadrature * power))  