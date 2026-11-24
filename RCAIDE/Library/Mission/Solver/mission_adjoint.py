# RCAIDE/Library/Mission/Solver/mission_adjoint.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Mission.Solver.compiled_residual import (compile_segment, unknowns_vector, set_up_segment, copy_state,
                                                             state_arrays)

# relative step of the finite differences of a segment setup with respect to the end state of the segment before it
SETUP_STEP = 1e-6

# relative change of an input that marks an array as read by a setup: the arrays are moved by 1e-3 relative, and
# repeated setups differ by round-off (1e-13)
DETECTION_TOLERANCE = 1e-9

# the state paths of the previous segment that a segment setup reads, and the paths of the segment's own inputs it
# writes from them, by compiled residual and segment tag: found once per segment structure, since a state holds
# hundreds of arrays (spanwise loads, vortex strengths) a setup never reads
READ_BY_SETUP = {}

# ----------------------------------------------------------------------------------------------------------------------
#  mission_adjoint
# ----------------------------------------------------------------------------------------------------------------------
def mission_adjoint(mission, seeds, setup_mission, input_paths=None):
    """
    Derivative of one or more outputs of a solved mission with respect to the inputs of every segment, in one backward
    sweep over the segments (reverse mode), without solving the mission again.

    The converged unknowns x of a segment satisfy R(x, inputs) = 0 and its state arrays are S(x, inputs). For the
    weights s of an output on the state, the derivative with respect to the inputs is
       S_inputs^T s - R_inputs^T mu,  with  R_x^T mu = S_x^T s,
    all from the segment's compiled residual. A segment's inputs depend on the end state of the segment before it in
    two ways. Its initials are that state, and the residual reads some of them: their weights pass back exactly. The
    segment setup also writes the last row of a few arrays (position, velocity, time, mass, energy stored) into the
    segment's own inputs: that link is a finite difference of the setup, one per number of the last row, each a setup
    and one evaluation of the residual with no solve. The outputs share the sweep: one Jacobian per segment, one least
    squares solve with a right-hand side per output, and one set of link setups contracted with every output.

    Inputs:
       mission         solved mission (mission.evaluate() has run)
       seeds           {segment tag: {state path: array}}, the derivative of an output with respect to the state arrays
                       of the segments it reads (for example output_fuel_burned); or a list of these, one per output
       setup_mission   the same mission built again, not solved (the setups run on its segments)
       input_paths     {segment tag: paths of the inputs whose derivative is wanted}; None for every input. The reverse
                       passes of the residual and of the state are compiled for these paths, so asking only for the
                       inputs a design moves keeps the reverse pass to the others (the atmosphere, the fluid
                       properties) out of the programs

    Outputs:
       derivatives   one Data per segment, in order (a list of these, one per output, when seeds is a list):
                        tag        segment tag
                        paths      paths of the segment's inputs: those asked for, the initials, those an output
                                   reads directly and those the segment setup writes from the segment before
                        inputs     derivative of the output with respect to each of these inputs, one array per path
                        setups     number of setups run for the link to the segment before

    Assumptions:
       setup_mission has the same structure as mission. The end state a setup reads is the last row of each array.
    """
    single   = isinstance(seeds, dict)
    outputs  = [seeds] if single else list(seeds)
    segments = list(mission.segments.values())
    setups   = list(setup_mission.segments.values())
    setup_mission.process.initialize(setup_mission)
    # the state of each segment as set up, restored before every setup of the links
    starts   = [copy_state(segment.state, np.array) for segment in setups]

    # what each setup reads of the end state of the segment before it, and which inputs it writes from it
    links = [None] * len(segments)
    for k in range(1, len(segments)):
        compiled, inputs = compile_segment(segments[k])
        links[k]         = arrays_read_by_setup(segments[k-1].state, setups[k], starts[k], compiled, unknowns_vector(segments[k].state.unknowns))

    carried     = [{} for _ in outputs]
    derivatives = [[None] * len(segments) for _ in outputs]
    for k in reversed(range(len(segments))):
        segment          = segments[k]
        x                = unknowns_vector(segment.state.unknowns)
        compiled, inputs = compile_segment(segment)
        shapes           = compiled.state_shapes(x, inputs)
        computed         = {path for path, shape in shapes}
        jacobian         = np.asarray(compiled.jacobian(x, inputs))
        if not np.all(np.isfinite(jacobian)):
            raise ValueError(f"{segment.tag}: the Jacobian of the residual is not finite")

        # per output: weights on the state of this segment, its own and those passed back by the segment after it
        output_weights = []
        for n, output in enumerate(outputs):
            weights_by_path = dict(carried[n])
            for path, weight in output.get(segment.tag, {}).items():
                weights_by_path[path] = weights_by_path.get(path, 0.) + np.asarray(weight, dtype=float)
            output_weights.append(weights_by_path)

        # the state arrays any output weighs, in the order of the state: the reverse product reaches only these
        weighted = tuple(path for path, shape in shapes if any(path in weights_by_path for weights_by_path in output_weights))
        shape_of = dict(shapes)

        # the inputs the reverse pass reaches: those asked for, those an output reads directly, the initials and those
        # the setup writes from the segment before; every input when none are named
        if input_paths is None:
            wanted = tuple(compiled.paths)
        else:
            asked  = set(input_paths.get(segment.tag, ()))
            asked |= {path for weights_by_path in output_weights for path in weights_by_path if path not in computed}
            asked |= {path for path in compiled.paths if path.startswith('initials.')}
            if k > 0:
                asked |= links[k][1]
            wanted = tuple(path for path in compiled.paths if path in asked)
        value_of = dict(zip(compiled.paths, inputs))

        x_bars, input_bars = [], []
        for weights_by_path in output_weights:
            # weights on arrays the residual does not compute are those of inputs of this segment; any other is an error
            direct = {}
            for path, weight in weights_by_path.items():
                if path in computed:
                    continue
                if path not in compiled.paths:
                    raise ValueError(f"{segment.tag}: the output depends on {path}, neither computed by nor an input of the residual")
                direct[path] = weight

            if len(weighted) > 0:
                weights           = [np.broadcast_to(np.asarray(weights_by_path.get(path, 0.), dtype=float), shape_of[path]) for path in weighted]
                x_bar, inputs_bar = compiled.state_transpose(x, inputs, weights, paths=weighted, input_paths=wanted)
            else:
                x_bar, inputs_bar = np.zeros_like(x), [np.zeros_like(value_of[path]) for path in wanted]
            if not np.all(np.isfinite(np.asarray(x_bar))):
                raise ValueError(f"{segment.tag}: the reverse product of the state is not finite")
            x_bars.append(np.asarray(x_bar))
            input_bars.append({path: np.asarray(bar) + direct.get(path, 0.) for path, bar in zip(wanted, inputs_bar)})

        # one least squares solve for every output
        mus = np.linalg.lstsq(jacobian.T, np.stack(x_bars, axis=1), rcond=None)[0]
        for n in range(len(outputs)):
            residual_bar      = compiled.residual_transpose(x, inputs, mus[:, n], paths=wanted)[1]
            input_bars[n]     = {path: input_bars[n][path] - np.asarray(bar) for path, bar in zip(wanted, residual_bar)}
            derivatives[n][k] = Data(tag=segment.tag, paths=list(wanted), inputs=[input_bars[n][path] for path in wanted], setups=0)

        # the weights passed to the segment before, through the setup of this one, for every output at once
        carried = [{} for _ in outputs]
        if k > 0:
            carried, count = setup_transpose(segments[k-1], setups[k], starts[k], compiled, x, input_bars, links[k])
            for n in range(len(outputs)):
                derivatives[n][k].setups = count
    return derivatives[0] if single else derivatives


def setup_transpose(previous, setup_segment, start, compiled, x, input_bars, link):
    """
    The weights on the end state of the previous segment, (d inputs / d end state)^T inputs_bar, with the derivative
    of this segment's inputs with respect to the last row of each float array of the previous segment's state taken
    by central differences of the segment setup. input_bars holds one {input path: weight} per output; the setups are
    run once and contracted with each. link is what arrays_read_by_setup found for this segment.

    Outputs:
       carried   one {state path of the previous segment: array} per output, nonzero in the last row only
       count     number of setups run
    """
    base_state = previous.state
    carried    = [{} for _ in input_bars]
    read, written, count = link

    # the initials are inputs of the residual themselves: their weights pass back exactly
    for path in compiled.paths:
        if path.startswith('initials.'):
            state_path = 'state' + path[len('initials'):]
            for n, inputs_bar in enumerate(input_bars):
                carried[n][state_path] = carried[n].get(state_path, 0.) + np.asarray(inputs_bar[path], dtype=float)

    # what the setup writes into the segment's own inputs, by central differences over the last row; of the inputs
    # that carry a weight
    own = [(i, path) for i, path in enumerate(compiled.paths) if not path.startswith('initials.') and path in input_bars[0]]
    for container, key, path in state_arrays(base_state):
        if path not in read:
            continue
        array = container[key]
        for column in range(array.shape[1]):
            value = array[-1, column]
            step  = SETUP_STEP * max(1., abs(value))
            sides = []
            for move in (+step, -step):
                moved = copy_state(base_state, np.array)
                for c, k, p in state_arrays(moved):
                    if p == path:
                        c[k] = np.array(c[k], dtype=float)
                        c[k][-1, column] = value + move
                sides.append(inputs_after_setup(setup_segment, moved, x, compiled, start))
                count += 1
            if sides[0] is None or sides[1] is None:
                continue
            for n, inputs_bar in enumerate(input_bars):
                derivative = sum(float(np.sum(inputs_bar[path] * (sides[0][i] - sides[1][i]) / (2 * step))) for i, path in own)
                if derivative != 0.:
                    weight = carried[n].setdefault(path, np.zeros_like(np.asarray(array, dtype=float)))
                    weight[-1, column] += derivative
    return carried, count


def arrays_read_by_setup(state, setup_segment, start, compiled, x):
    """
    The paths of the arrays of a previous segment's state whose last row moves the inputs of this segment other than
    its initials, and the paths of the inputs they move: each array's last row is moved as a whole and the setup run
    once. Kept by compiled residual and segment tag.

    Outputs:
       read      set of state paths
       written   set of input paths
       count     number of setups run (zero when the paths are already known)
    """
    name = (id(compiled), setup_segment.tag)
    if name in READ_BY_SETUP:
        return READ_BY_SETUP[name] + (0,)
    own = [i for i, path in enumerate(compiled.paths) if not path.startswith('initials.')]
    # the base from an unchanged copy, as the moved states are copies: copying moves the inputs by round-off
    base  = inputs_after_setup(setup_segment, copy_state(state, np.array), x, compiled, start)
    read    = set()
    written = set()
    count   = 1
    for container, key, path in state_arrays(state):
        array = container[key]
        # a last row that is not finite (an open bound) is structure of the segment, not a value that moves
        if array.ndim != 2 or array.shape[0] == 0 or not np.all(np.isfinite(array[-1])):
            continue
        moved = copy_state(state, np.array)
        for c, k, p in state_arrays(moved):
            if p == path:
                c[k] = np.array(c[k], dtype=float)
                c[k][-1] = c[k][-1] + 1e-3 * np.maximum(1., np.abs(c[k][-1]))
        values = inputs_after_setup(setup_segment, moved, x, compiled, start)
        count += 1
        # a setup that gives another structure cannot be compared input by input: every input counts as written
        moved_inputs = own if values is None else [i for i in own if np.any(np.abs(values[i] - base[i]) > DETECTION_TOLERANCE * (1. + np.abs(base[i])))]
        if len(moved_inputs) > 0:
            read.add(path)
            written.update(compiled.paths[i] for i in moved_inputs)
    READ_BY_SETUP[name] = (read, written)
    return read, written, count


def inputs_after_setup(segment, initials, x, compiled, start=None):
    """The inputs of a segment set up from the given end state of the segment before it, at the unknowns x; None
    when the setup gives a segment of another structure. A setup reads values of the segment's state that the setup
    before it left there, so with start (a copy_state of the segment's state) every float array is first reset to it."""
    if start is not None:
        start_arrays = {path: container[key] for container, key, path in state_arrays(start)}
        for container, key, path in state_arrays(segment.state):
            if path in start_arrays:
                container[key] = np.array(start_arrays[path])
    segment.state.initials = initials
    set_up_segment(segment, x)
    other, values = compile_segment(segment)
    if other is not compiled:
        return None
    return [np.asarray(value, dtype=float) for value in values]


def output_fuel_burned(mission):
    """Seeds of the fuel burned over a mission: the vehicle mass at the start of the first segment less that at the
    end of the last."""
    mass     = 'state.conditions.weights.vehicle.mass'
    segments = list(mission.segments.values())
    seeds    = {}
    first    = np.zeros_like(np.asarray(segments[0].state.conditions.weights.vehicle.mass, dtype=float))
    first[0, 0] = 1.
    seeds.setdefault(segments[0].tag, {})[mass] = first
    last     = np.zeros_like(np.asarray(segments[-1].state.conditions.weights.vehicle.mass, dtype=float))
    last[-1, 0] = -1.
    seeds.setdefault(segments[-1].tag, {})
    seeds[segments[-1].tag][mass] = seeds[segments[-1].tag].get(mass, 0.) + last
    return seeds
