# RCAIDE/Library/Mission/Solver/mission_adjoint.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Mission.Solver.compiled_residual import compile_segment, unknowns_vector, set_up_segment, copy_state, moved_segment_inputs

# ----------------------------------------------------------------------------------------------------------------------
#  mission_adjoint
# ----------------------------------------------------------------------------------------------------------------------
def mission_adjoint(mission, seeds, setup_mission, input_paths=None, links=None, moved_paths=None):
    """
    Derivative of one or more outputs of a solved mission with respect to the inputs of every segment, in one backward
    sweep over the segments (reverse mode), without solving the mission again.

    The converged unknowns x of a segment satisfy R(x, inputs) = 0 and its state arrays are S(x, inputs). For the
    weights s of an output on the state, the derivative with respect to the inputs is
       S_inputs^T s - R_inputs^T mu,  with  R_x^T mu = S_x^T s,
    all from the segment's compiled residual. A segment's inputs depend on the end state of the segment before it in
    two ways. Its initials are that state, and the residual reads some of them: their weights pass back through the
    residual. The segment setup also writes from that state into the segment's own inputs (a start altitude or speed
    that is not set, and the arrays the iterate steps continue from it): their weights pass back through the setup form
    of the compiled segment (compile_segment with setup), the initialize steps followed by the iterate steps as a
    function of the initials. The outputs share the sweep: one Jacobian per segment and one least squares solve with a
    right-hand side per output.

    Inputs:
       mission         solved mission (mission.evaluate() has run)
       seeds           {segment tag: {state path: array}}, the derivative of an output with respect to the state arrays
                       of the segments it reads (for example output_fuel_burned); or a list of these, one per output
       setup_mission   the same mission built again, not solved (the setups run on its segments)
       input_paths     {segment tag: paths of the inputs whose derivative is wanted}; None for every input. The reverse
                       passes of the residual and of the state are compiled for these paths, so asking only for the
                       inputs a design moves keeps the reverse pass to the others (the atmosphere, the fluid
                       properties) out of the programs
       links           the setup of each segment (setup_links); None to make them here
       moved_paths     {segment tag: paths of the inputs of the segment's setup that a design moves}, among
                       links[k].compiled.paths. Given, the derivative with respect to those inputs is an output

    Outputs:
       derivatives   one Data per segment, in order (a list of these, one per output, when seeds is a list):
                        tag        segment tag
                        paths      paths of the segment's inputs: those asked for, the initials, those an output
                                   reads directly and those the segment setup writes from the segment before
                        inputs     derivative of the output with respect to each of these inputs, one array per path
                        setup_paths, setup_inputs   with moved_paths: the same with respect to the inputs of the
                                   segment's setup, as the mission's initialize leaves them, at moved_paths. The
                                   segment's initialize steps are assumed to write to its state only

    Assumptions:
       setup_mission has the same structure as mission.
    """
    single   = isinstance(seeds, dict)
    outputs  = [seeds] if single else list(seeds)
    segments = list(mission.segments.values())
    setups   = list(setup_mission.segments.values())
    if links is None:
        links = setup_links(mission, setup_mission, first=moved_paths is not None)

    # per segment, the inputs of its setup that the design moves and the inputs of its residual that the setup writes
    # from them or from the end state of the segment before
    moved, written = [()] * len(segments), [()] * len(segments)
    for k, link in enumerate(links):
        if link is None:
            continue
        chosen     = set(moved_paths.get(segments[k].tag, ())) if moved_paths is not None else set()
        moved[k]   = tuple(path for path in link.compiled.paths if path in chosen and not path.startswith('initials.'))
        reached    = set(link.compiled.state_paths_reached(link.x, link.inputs, link.initial_paths + moved[k]))
        written[k] = tuple(path for path in link.residual_paths if path in reached)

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
            asked |= set(written[k]) | set(moved[k])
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
            derivatives[n][k] = Data(tag=segment.tag, paths=list(wanted), inputs=[input_bars[n][path] for path in wanted])

        # the weights passed to the segment before and to the inputs of the setup that the design moves, through the
        # residual and the setup of this one
        carried = [{} for _ in outputs]
        if links[k] is not None:
            carried, setup_bars = setup_transpose(compiled, x, input_bars, links[k], written[k], moved[k])
            for n in range(len(outputs)):
                derivatives[n][k].setup_paths  = list(moved[k])
                derivatives[n][k].setup_inputs = [setup_bars[n][path] for path in moved[k]]
    return derivatives[0] if single else derivatives


def setup_links(mission, setup_mission, first=False):
    """The setup_link of each segment of a solved mission, in order, on setup_mission (the same mission built again,
    not solved), which is initialized here. The first segment has no segment before it: its link is None unless
    first is True."""
    segments = list(mission.segments.values())
    setups   = list(setup_mission.segments.values())
    setup_mission.process.initialize(setup_mission)
    links    = [None] * len(segments)
    for k in range(0 if first else 1, len(segments)):
        compiled, inputs = compile_segment(segments[k])
        links[k]         = setup_link(segments[k-1] if k > 0 else None, setups[k], compiled, unknowns_vector(segments[k].state.unknowns))
    return links


def setup_link(previous, setup_segment, compiled, x):
    """
    The setup of a segment from the end state of the segment before it: the setup form of the compiled segment
    (initialize steps, then iterate steps) and its inputs with the initials at that end state.

    Inputs:
       previous        solved segment before this one; None for the first segment, which keeps its own initials
       setup_segment   this segment as the mission's initialize left it (not solved)
       compiled        compiled residual of this segment
       x               converged unknowns of this segment

    Outputs:
       link   Data: compiled (setup form), inputs, x, initial_paths (its inputs that are the end state),
              residual_paths (paths of the inputs of the compiled residual) and written (those of them that are state
              arrays depending on the end state)
    """
    # the setup form takes a state sized by the segment's expand_state, with the end state as its initials
    setup_segment.process.initialize.expand_state(setup_segment)
    if previous is not None:
        setup_segment.state.initials = copy_state(previous.state, np.array)
    setup, inputs  = compile_segment(setup_segment, setup=True)
    initial_paths  = tuple(path for path in setup.paths if path.startswith('initials.'))
    reached        = set(setup.state_paths_reached(x, inputs, initial_paths))
    written        = tuple(path for path in compiled.paths if path in reached)
    return Data(compiled=setup, inputs=inputs, x=x, initial_paths=initial_paths, residual_paths=tuple(compiled.paths), written=written)


def setup_transpose(compiled, x, input_bars, link, written, moved=()):
    """
    The weights on the end state of the previous segment, (d inputs / d end state)^T inputs_bar, and on the inputs of
    the segment's setup that a design moves, for each output.

    Inputs:
       input_bars   one {input path of the residual: weight} per output
       link         setup_link of this segment
       written      paths of the residual's inputs that the setup writes from the end state or from moved
       moved        paths of the inputs of the setup that a design moves

    Outputs:
       carried      one {state path of the previous segment: array} per output
       setup_bars   one {path of moved: array} per output
    """
    carried    = [{} for _ in input_bars]
    setup_bars = [{path: 0. for path in moved} for _ in input_bars]

    # the initials are inputs of the residual themselves
    for path in compiled.paths:
        if path.startswith('initials.'):
            state_path = 'state' + path[len('initials'):]
            for n, inputs_bar in enumerate(input_bars):
                carried[n][state_path] = carried[n].get(state_path, 0.) + np.asarray(inputs_bar[path], dtype=float)

    # an input of the setup outside the state is the input of the residual at the same path
    for path in moved:
        if not path.startswith('state.'):
            for n, inputs_bar in enumerate(input_bars):
                if path in inputs_bar:
                    setup_bars[n][path] = np.asarray(inputs_bar[path], dtype=float)

    # the inputs the setup writes, of those that carry a weight
    written = tuple(path for path in written if path in input_bars[0])
    if len(written) > 0:
        for n, inputs_bar in enumerate(input_bars):
            weights = [np.asarray(inputs_bar[path], dtype=float) for path in written]
            bars    = link.compiled.state_transpose(link.x, link.inputs, weights, paths=written, input_paths=link.initial_paths + moved)[1]
            for path, bar in zip(link.initial_paths, bars):
                state_path = 'state' + path[len('initials'):]
                carried[n][state_path] = carried[n].get(state_path, 0.) + np.asarray(bar, dtype=float)
            for path, bar in zip(moved, bars[len(link.initial_paths):]):
                setup_bars[n][path] = setup_bars[n][path] + np.asarray(bar, dtype=float)
    return carried, setup_bars


def inputs_after_setup(segment, initials, x, compiled, check_structure=True):
    """The inputs of a segment set up from the given end state of the segment before it, at the unknowns x; None
    when the setup gives a segment of another structure. Without check_structure the inputs are read by their paths
    and the segment is not walked (moved_segment_inputs)."""
    segment.state.initials = initials
    set_up_segment(segment, x)
    return moved_segment_inputs(segment, compiled, check_structure)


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
