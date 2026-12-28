# RCAIDE/Library/Mission/Solver/compiled_residual.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import re
import types
import numpy as np

from RCAIDE.Framework.Core import Data, array_namespace
from RCAIDE.Library.Methods.Utilities.Linear_Interpolator import Linear_Interpolator
from RCAIDE.Library.Mission.Common.Pre_Process.configurations import apply_configuration
from RCAIDE.Framework.Analyses.Analysis import Analysis
from RCAIDE.Library.Attributes.Materials.Solid import Solid

# compiled residuals by segment signature, shared by every segment with the same structure
COMPILED_SEGMENTS = {}

# ----------------------------------------------------------------------------------------------------------------------
#  compile_segment
# ----------------------------------------------------------------------------------------------------------------------
def compile_segment(segment, setup=False):
    """
    The compiled residual of a segment and the segment's inputs for it.

    The residual of the segment's iterate steps is compiled with jax.jit as a function of the unknowns and of every
    float the steps read from the analyses (vehicle, surrogate tables, engine design), the state and the initials.
    Segments with the same signature (see segment_inputs) share one compiled function, so a new design with the same
    structure does not compile again. A segment with a new signature whose trace, with its derivative, is the program
    of a segment compiled before (same operations, constants, inputs, state outputs and Python callbacks) shares that
    segment's compiled functions: signatures also differ in what the traced steps never read, such as settings only
    the initialize steps use and the unknowns of the segment before.

    With setup, the segment's initialize steps run before its iterate steps, so the state arrays are also a function of
    the end state of the segment before it (the inputs at initials paths): the link between two segments.

    Inputs:
       segment     an initialized segment (expand_state and initialize have run); with setup, a segment as the
                   mission's initialize and its own expand_state left it, with its initials set
       setup       True for the residual and state of the initialize steps followed by the iterate steps

    Outputs:
       compiled    Compiled_Segment (residual, jacobian, input_derivative, state_derivative)
       inputs      tuple of arrays, the float inputs of this segment that the residual reads, one per compiled.paths
    """
    apply_configuration(segment.analyses.vehicle, segment.configuration)
    references, signature = segment_inputs(segment)
    if setup:
        signature += tuple(('setup step', describe(step)) for step in iterate_steps(segment.process.initialize))
    if signature not in COMPILED_SEGMENTS:
        candidate = Compiled_Segment(segment, references, setup)
        compiled  = {id(earlier): earlier for earlier in COMPILED_SEGMENTS.values()}.values()
        COMPILED_SEGMENTS[signature] = next((earlier for earlier in compiled if earlier.same_program(candidate)), candidate)
    compiled = COMPILED_SEGMENTS[signature]
    compiled.segment = segment
    by_path  = {path: (container, key, kind, path) for container, key, kind, path in references}
    inputs   = tuple(np.asarray(read_input(by_path[path]), dtype=float) for path in compiled.paths)
    if compiled.input_shapes is None:
        compiled.input_shapes = tuple(np.shape(value) for value in inputs)
    return compiled, inputs

# ----------------------------------------------------------------------------------------------------------------------
#  Compiled_Segment
# ----------------------------------------------------------------------------------------------------------------------
class Compiled_Segment:
    """
    The compiled residual of one segment structure, of the unknowns x and the inputs (one array per path):
       residual(x, inputs)                      residual
       jacobian(x, inputs)                      derivative of the residual with respect to x
       input_derivative(x, inputs, direction)   derivative of the residual along a direction of the inputs
       state_derivative(x, inputs, x_direction, direction)
                                                derivative of the state arrays (state_paths) along a direction of
                                                the unknowns and the inputs
       residual_transpose(x, inputs, weights, paths)
                                                weights of the residual times its derivative, with respect to x and
                                                to the inputs at paths (reverse mode); compiled for each tuple of
                                                paths, so the reverse pass to the other inputs drops out of the program
       state_transpose(x, inputs, weights, paths, input_paths)
                                                weights of the state arrays at paths (one weight per path) times their
                                                derivative, with respect to x and to the inputs at input_paths (reverse
                                                mode); compiled for each pair of tuples, so the arrays no weight reaches
                                                and the reverse pass to the other inputs drop out of the program
       state_gradient(x, inputs, function, paths)
                                                derivative with respect to x of function(state arrays at paths), a
                                                scalar; compiled for each function and tuple of paths
       state_shapes(x, inputs)                  (path, shape) of each state array, traced once without compiling
       state_paths_reached(x, inputs, input_paths)
                                                paths of the state arrays that depend on the inputs at input_paths,
                                                by the structure of the trace
    With setup, the initialize steps run before the iterate steps, and paths holds every input the residual or a
    state array depends on.
    """

    def __init__(self, segment, references, setup=False):
        import jax
        import jax.numpy as jnp

        # the segment a trace runs on: any segment with this signature, set by compile_segment before each use
        self.segment = segment
        self.setup   = setup
        self.traces  = 0
        # the shape of each input and the steps of its path, set when the inputs are first read
        self.input_shapes = None
        self.input_steps  = None
        # set by the root finder once the compiled residual has reproduced the NumPy residual of a segment
        self.checked_for_root_finder = False

        # trace with every float input as an argument; the inputs the residual does not read drop out of the trace
        x      = unknowns_vector(segment.state.unknowns)
        paths  = [path for container, key, kind, path in references]
        values = [jnp.asarray(read_input(reference), dtype=float) for reference in references]
        located = []
        def traced_outputs(x, values):
            residual, state_paths, arrays = evaluate_segment(segment, x, paths, values, setup)
            located[:] = state_paths
            return (residual, [jnp.asarray(array, dtype=float) for array in arrays]) if setup else residual
        traced = jax.make_jaxpr(traced_outputs)(jnp.asarray(x), values)
        read   = set()
        for equation in traced.jaxpr.eqns:
            read.update(variable for variable in equation.invars if type(variable).__name__ != 'Literal')
        read.update(variable for variable in traced.jaxpr.outvars if type(variable).__name__ != 'Literal')
        used   = [i for i, variable in enumerate(traced.jaxpr.invars[1:]) if variable in read]

        self.paths = [paths[i] for i in used]

        # what another segment must match to share this program (same_program): first its inputs, their shapes and the
        # state outputs, then, traced only when those match, the program with its derivative
        used_values = [values[i] for i in used]
        self.program_key = (tuple((path, np.shape(value)) for path, value in zip(self.paths, used_values)), tuple(located), setup)
        def program_outputs(x, used_values):
            residual, state_paths, arrays = evaluate_segment(segment, x, self.paths, used_values, setup)
            # the state arrays the program computes. Those it leaves as they are (results of the post-process, such
            # as the stability derivatives) stay NumPy arrays of this segment and are no part of the program
            return residual, [jnp.asarray(array, dtype=float) for array in arrays if not isinstance(array, np.ndarray)]
        self.program_trace = (program_outputs, jnp.asarray(x), used_values)
        self.parts         = None

        def residual(x, inputs):
            self.traces += 1
            return residual_of_inputs(self.segment, x, self.paths, list(inputs), self.setup)
        def input_derivative(x, inputs, direction):
            return jax.jvp(lambda inputs: residual(x, inputs), (inputs,), (direction,))[1]
        def state(x, inputs):
            self.state_paths, arrays = state_of_inputs(self.segment, x, self.paths, list(inputs), self.setup)
            return [jnp.asarray(array, dtype=float) for array in arrays]
        def state_derivative(x, inputs, x_direction, direction):
            return jax.jvp(state, (x, inputs), (x_direction, direction))[1]
        def with_chosen(inputs, chosen, values):
            # the inputs with those at the chosen positions replaced: these are differentiated, the others held
            every = list(inputs)
            for i, value in zip(chosen, values):
                every[i] = value
            return every
        def residual_transpose(x, inputs, weights, paths):
            chosen = [self.paths.index(path) for path in paths]
            def residual_of_chosen(x, values):
                return residual(x, with_chosen(inputs, chosen, values))
            return jax.vjp(residual_of_chosen, x, [inputs[i] for i in chosen])[1](weights)
        def state_transpose(x, inputs, weights, paths, input_paths):
            chosen = [self.paths.index(path) for path in input_paths]
            def weighted_state(x, values):
                arrays  = state(x, with_chosen(inputs, chosen, values))
                by_path = dict(zip(self.state_paths, arrays))
                return [by_path[path] for path in paths]
            return jax.vjp(weighted_state, x, [inputs[i] for i in chosen])[1](list(weights))
        def state_gradient(x, inputs, function, paths):
            def value(x):
                arrays  = state(x, inputs)
                by_path = dict(zip(self.state_paths, arrays))
                return function(*[by_path[path] for path in paths])
            return jax.grad(value)(x)
        self.residual           = jax.jit(residual)
        self.jacobian           = jax.jit(jax.jacfwd(residual))
        self.input_derivative   = jax.jit(input_derivative)
        self.state_derivative   = jax.jit(state_derivative)
        self.residual_transpose = jax.jit(residual_transpose, static_argnames='paths')
        self.state_transpose    = jax.jit(state_transpose, static_argnames=('paths', 'input_paths'))
        self.state_gradient     = jax.jit(state_gradient, static_argnames=('function', 'paths'))
        self.state_function     = state
        self.shapes             = None
        self.reached            = {}

    def state_shapes(self, x, inputs):
        """(path, shape) of each state array, in the order of state_paths and of state_derivative. The shapes are fixed
        by the segment structure this object is compiled for, so they are traced once, without compiling."""
        import jax
        if self.shapes is None:
            arrays      = jax.eval_shape(self.state_function, x, inputs)
            self.shapes = [(path, array.shape) for path, array in zip(self.state_paths, arrays)]
        return self.shapes

    def state_paths_reached(self, x, inputs, input_paths):
        """The paths of the state arrays that depend on the inputs at input_paths: every operation of the trace with
        an argument that depends on them passes the dependence to its results. Structure, so found once per tuple of
        paths, without compiling."""
        import jax
        import jax.numpy as jnp
        if input_paths not in self.reached:
            traced    = jax.make_jaxpr(self.state_function)(jnp.asarray(x), [jnp.asarray(value) for value in inputs])
            variables = traced.jaxpr.invars[1:]
            dependent = {variables[self.paths.index(path)] for path in input_paths}
            for equation in traced.jaxpr.eqns:
                if any(type(variable).__name__ != 'Literal' and variable in dependent for variable in equation.invars):
                    dependent.update(equation.outvars)
            self.reached[input_paths] = [path for path, variable in zip(self.state_paths, traced.jaxpr.outvars)
                                         if type(variable).__name__ != 'Literal' and variable in dependent]
        return self.reached[input_paths]

    def same_program(self, other):
        """True when other traced to this program: the same inputs and state outputs, and the same program with its
        derivative (traced_parts, traced once per compiled segment and only when the inputs and outputs match)."""
        if self.program_key != other.program_key:
            return False
        for compiled in (self, other):
            if compiled.parts is None:
                compiled.parts = traced_parts(*compiled.program_trace)
        return same_parts(self.parts, other.parts)


def traced_parts(function, *arguments):
    """
    What decides the compiled program of function at arguments: traced with its derivative (jvp), so that custom
    derivative rules are part of it. Outputs (text, constants, functions): the operations as text, the constants of the
    program and of every program nested in it, and the Python functions it calls back to, which the text does not
    identify.
    """
    import jax
    import jax.numpy as jnp
    def linearized(*arguments):
        return jax.jvp(function, arguments, jax.tree_util.tree_map(jnp.ones_like, arguments))
    traced    = jax.make_jaxpr(linearized)(*arguments)
    constants = [np.asarray(constant) for constant in traced.consts]
    functions = []
    nested_parts(traced.jaxpr, constants, functions)
    return str(traced.jaxpr), constants, functions


def same_parts(parts, other):
    """True when two traced_parts give the same program: equal text, equal constants and the same functions."""
    text, constants, functions                   = parts
    other_text, other_constants, other_functions = other
    return (text == other_text and len(functions) == len(other_functions) and same_value(constants, other_constants)
            and all(same_value(a, b) for a, b in zip(functions, other_functions)))


def nested_parts(jaxpr, constants, functions):
    """Appends the constants of every program nested in jaxpr (control flow, custom rules) to constants, and every
    Python function an operation keeps as a parameter (host callbacks) to functions."""
    def visit(value):
        if is_traced_program(value) and hasattr(value, 'consts'):
            # a program with its constants
            constants.extend(np.asarray(constant) for constant in value.consts)
            nested_parts(value.jaxpr, constants, functions)
        elif is_traced_program(value):
            nested_parts(value, constants, functions)
        elif isinstance(value, (tuple, list)):
            for item in value:
                visit(item)
        elif callable(value) and not isinstance(value, type):
            functions.append(value)
    for equation in jaxpr.eqns:
        for value in equation.params.values():
            visit(value)
    return


def is_traced_program(value):
    """True for a program JAX traced (a Jaxpr, with or without its constants), told by what it holds: its equations
    or the program it wraps. The class is not imported: JAX offers it only from jax.extend, and loading jax.extend
    adds two entries to the trace context that every compiled program is stored under, so every program traced
    before the import would be traced and compiled again on its next call."""
    if type(value).__module__.split('.')[0] != 'jax':
        return False
    program = getattr(value, 'jaxpr', value)
    return hasattr(program, 'eqns') and hasattr(program, 'outvars')


def same_value(a, b, depth=0):
    """
    True when a and b behave alike as captured by a traced program: numbers, strings and arrays equal in value,
    sequences and plain dicts item by item, functions with the same code and the same captured values, the operations
    and programs of JAX itself by their contents, and any other object only when it is the same object (a component,
    a segment, a Data).
    """
    import types, functools, dataclasses
    import jax
    if a is b:
        return True
    if type(a) is not type(b) or depth > 50:
        return False
    if isinstance(a, (bool, int, float, complex, str, bytes)):
        return a == b or (a != a and b != b)
    if isinstance(a, (np.ndarray, jax.Array)):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b, equal_nan=a.dtype.kind in 'fc')
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same_value(x, y, depth + 1) for x, y in zip(a, b))
    if type(a) is dict:
        return a.keys() == b.keys() and all(same_value(a[key], b[key], depth + 1) for key in a)
    if isinstance(a, jax.tree_util.PyTreeDef):
        return a == b
    if isinstance(a, functools.partial):
        return same_value((a.func, a.args, tuple(sorted(a.keywords.items()))), (b.func, b.args, tuple(sorted(b.keywords.items()))), depth + 1)
    if isinstance(a, types.MethodType):
        return a.__self__ is b.__self__ and same_value(a.__func__, b.__func__, depth + 1)
    if isinstance(a, types.FunctionType):
        cells_a = tuple(cell.cell_contents for cell in a.__closure__ or ())
        cells_b = tuple(cell.cell_contents for cell in b.__closure__ or ())
        return (a.__code__ is b.__code__ and same_value(a.__defaults__, b.__defaults__, depth + 1)
                and same_value(a.__kwdefaults__, b.__kwdefaults__, depth + 1) and same_value(cells_a, cells_b, depth + 1))
    if dataclasses.is_dataclass(a):
        return all(same_value(getattr(a, field.name), getattr(b, field.name), depth + 1) for field in dataclasses.fields(a))
    if isinstance(a, (set, frozenset)):
        return a == b
    if is_traced_program(a):
        # a program kept by an operation: its text, its constants with the nested ones, and the functions it calls
        # back to (JAX 0.12 made the closed and the open program one class, so both are read the same way)
        constants       = [np.asarray(constant) for constant in getattr(a, 'consts', ())]
        other_constants = [np.asarray(constant) for constant in getattr(b, 'consts', ())]
        functions, other_functions = [], []
        nested_parts(getattr(a, 'jaxpr', a), constants, functions)
        nested_parts(getattr(b, 'jaxpr', b), other_constants, other_functions)
        return (str(a) == str(b) and same_value(constants, other_constants, depth + 1)
                and same_value(functions, other_functions, depth + 1))
    if type(a).__module__.split('.')[0] in ('jax', 'jaxlib'):
        # an operation or abstract value of JAX itself: equal by its own equality, or attribute by attribute (the
        # equality of an operation that keeps a function holds only for the same function object)
        if type(a).__eq__ is not object.__eq__ and bool(a == b):
            return True
        return hasattr(a, '__dict__') and same_value(vars(a), vars(b), depth + 1)
    return False

# ----------------------------------------------------------------------------------------------------------------------
#  The residual as a function of the unknowns and the inputs
# ----------------------------------------------------------------------------------------------------------------------
def residual_of_inputs(segment, x, paths, values, setup=False):
    """
    Residual of the segment's iterate steps with unknowns x and the float inputs at paths replaced by values, on NumPy
    or JAX. The steps run on a copy of the state, and the analyses are restored afterwards. With setup, the
    initialize steps run before them.
    """
    return evaluate_segment(segment, x, paths, values, setup)[0]


def state_of_inputs(segment, x, paths, values, setup=False):
    """
    The float arrays of the segment's state after its iterate steps and its position update, as (state paths, arrays):
    what the next segment and the mission outputs read. Same arguments as residual_of_inputs.
    """
    return evaluate_segment(segment, x, paths, values, setup)[1:]


def evaluate_segment(segment, x, paths, values, setup=False):
    """Runs the iterate steps (after the initialize steps with setup) and the position update on a copy of the state;
    residual, state paths and state arrays."""
    state = segment.state
    fresh = copy_state(state, np.array)
    if state.initials:
        dict.__setitem__(fresh, 'initials', copy_state(state.initials, np.array))

    # segment.conditions is an alias of segment.state.conditions, so both are swapped
    segment.state, segment.conditions = fresh, fresh.conditions
    apply_configuration(segment.analyses.vehicle, segment.configuration)
    references = segment_inputs(segment)[0]
    by_path    = {path: (container, key, kind, path) for container, key, kind, path in references}
    replaced   = [by_path[path] for path in paths]
    saved      = [read_input(reference) for reference in replaced]
    try:
        for reference, value, original in zip(replaced, values, saved):
            # a NumPy scalar goes back as the float it replaces (numba kernels are typed on floats)
            if isinstance(value, np.ndarray) and value.ndim == 0 and not isinstance(original, np.ndarray):
                value = float(value)
            write_input(reference, value)
        if setup:
            # without expand_state, which sizes the arrays: structure, which the segment handed in already has
            for step in iterate_steps(segment.process.initialize, frozen_steps=('expand_state',)):
                step(segment)
        # after the inputs and the setup: the state's own unknowns are among them, and a setup writes starting guesses
        set_unknowns(fresh.unknowns, state.unknowns, x)
        for step in iterate_steps(segment.process.iterate):
            step(segment)
        xp       = array_namespace(x, *values)
        residual = xp.concatenate([xp.ravel(value, order='F') for value in float_leaves(fresh.residuals)])
        update_position(segment)
        located  = state_arrays(fresh)
        return residual, [path for container, key, path in located], [container[key] for container, key, path in located]
    finally:
        segment.state, segment.conditions = state, state.conditions
        for reference, value in zip(replaced, saved):
            write_input(reference, value)


def set_up_segment(segment, x):
    """Sets up a segment in its own configuration and evaluates it once at the unknowns x, as the mission leaves it."""
    apply_configuration(segment.analyses.vehicle, segment.configuration)
    segment.process.initialize(segment)
    set_unknowns(segment.state.unknowns, segment.state.unknowns, x)
    segment.process.iterate(segment)
    update_position(segment)
    return


def update_position(segment):
    """The post-process step that integrates the horizontal position, which the next segment starts from."""
    if 'inertial_position' in segment.process.post_process.keys():
        segment.process.post_process.inertial_position(segment)
    return


def state_arrays(state, path='state'):
    """One (container, key, path) per float array of a state, NumPy or JAX, without the initials."""
    located = []
    for key, value in dict.items(state):
        if key == 'initials':
            continue
        if isinstance(value, dict):
            located += state_arrays(value, f"{path}.{key}")
        elif array_namespace(value) is not np or (isinstance(value, np.ndarray) and value.dtype.kind == 'f'):
            located.append((state, key, f"{path}.{key}"))
    return located

# ----------------------------------------------------------------------------------------------------------------------
#  Inputs and signature of a segment
# ----------------------------------------------------------------------------------------------------------------------
def segment_inputs(segment):
    """
    Walks the segment's settings, its analyses, its state and its initials (one level, not the chain of earlier
    segments).

    Outputs:
       references   one (container, key, kind, path) per float input: finite floats and finite float arrays
       signature    everything else, by value (types, tags, flags, integers, non-finite floats, the shapes of the float
                    inputs and the iterate steps): segments with equal signatures run the same compiled residual
    """
    references = []
    static     = [('segment', type(segment).__qualname__)]
    static    += [('step', describe(step)) for step in iterate_steps(segment.process.iterate)]
    static    += [('unknown', path, np.shape(container[key])) for container, key, path in unknown_entries(segment.state.unknowns)]
    # the segment's own settings (speeds, altitudes, distances); its tags name it and its converged flag is a result
    collect_inputs(segment, 'segment', references, static, set(),
                   skip=('analyses', 'configuration', 'state', 'conditions', 'process', 'tag', 'mission_tag', 'converged'))
    collect_inputs(segment.analyses, 'analyses', references, static, set())
    collect_inputs(segment.state, 'state', references, static, set(), skip=('initials',))
    if segment.state.initials:
        collect_inputs(segment.state.initials, 'initials', references, static, set(), skip=('initials',))
    return references, tuple(static)


def signature_difference(segment, other, limit=5):
    """The first entries in which the signatures of two segments differ, as text."""
    first  = {entry[0]: entry[1:] for entry in segment_inputs(segment)[1]}
    second = {entry[0]: entry[1:] for entry in segment_inputs(other)[1]}
    lines  = [f"{path}: {str(first.get(path))[:60]} against {str(second.get(path))[:60]}"
              for path in list(first) + [path for path in second if path not in first] if first.get(path) != second.get(path)]
    return "; ".join(lines[:limit])


# data only the NumPy path reads, so neither an input nor part of the structure of the compiled residual: the idle
# fallback deck of a gas turbine (the JAX matching returns NaN at a point NumPy would route to it)
NUMPY_ONLY = ('idle_fallback',)

# a record of what an analysis was built from, which decides whether it is rebuilt, the last NumPy solve a cryogenic
# tank keeps, the weights pass's center of gravity table for plots, and the switches of what an analysis prints:
# never read by the residual
NOT_INPUTS = ('surrogate_inputs', 'reuse_training_data', 'boil_off_solve_cache', 'center_of_gravity_breakdown',
              'print_weight_analysis_report', 'verbose')

# the energy topology of the segment before is not its end state: it holds the network's components, which the segment
# reads through its own topology. Walked, the trace would credit the components to the segment before.
NOT_END_STATE = ('initials.conditions.energy.topology',)

def collect_inputs(item, path, references, static, seen, skip=()):
    """Appends the float inputs under item to references and everything else to static; skip names keys of item itself."""
    if id(item) in seen:
        static.append((path, 'seen'))
        return
    seen.add(id(item))
    static.append((path, structure_type(item)))

    # the unknowns are arguments of the residual; what the solve writes about itself (convergence, counters) and the
    # flight modes the stability analysis adds to a converged segment, this one or the one before, are results
    if path in ('state.unknowns', 'state.numerics.mission_solver', 'state.conditions.dynamic_stability',
                'initials.conditions.dynamic_stability') or path in NOT_END_STATE:
        return

    if isinstance(item, Linear_Interpolator):
        for i in range(len(item.axes)):
            collect_value(item.axes, i, item.axes[i], 'item', f"{path}.axes[{i}]", references, static, seen)
        collect_value(item, 'values', item.values, 'attribute', f"{path}.values", references, static, seen)
    elif isinstance(item, dict):
        # an analysis's tag and the file its surrogate is stored in are labels no residual reads: two designs whose
        # analyses are named differently share one compiled residual
        label = ('tag', 'filename') if isinstance(item, Analysis) else ()
        for key, value in dict.items(item):
            if key not in skip and key not in label and key not in NUMPY_ONLY and key not in NOT_INPUTS and not (path == 'state' and str(key).startswith('number_of_')):
                collect_value(item, key, value, 'item', f"{path}.{key}", references, static, seen)
        # object attributes of a Data (the conditions size, a vehicle's maps to its own containers), walked after its
        # items so a container held both ways is walked once; not the binding to the preallocated layout
        for key, value in getattr(item, '__dict__', {}).items():
            if key != 'segment_layout':
                collect_value(item, key, value, 'attribute', f"{path}:{key}", references, static, seen)
    else:
        for i, value in enumerate(item):
            collect_value(item, i, value, 'item', f"{path}[{i}]", references, static, seen)
    return


def structure_type(item):
    """The type of a container as part of the structure. A material whose class only sets its properties is data: its
    properties are inputs and its class name a label, so designs that differ only in materials share a compiled residual."""
    kind = type(item)
    if isinstance(item, Solid):
        own_classes = kind.__mro__[:kind.__mro__.index(Solid)]
        if all(name == '__defaults__' for cls in own_classes for name, value in vars(cls).items() if callable(value)):
            return Solid.__qualname__
    return kind.__qualname__


def collect_value(container, key, value, kind, path, references, static, seen):
    """One entry of a container: a float input, a container to walk, or a static value."""
    if is_float_input(value):
        references.append((container, key, kind, path))
        static.append((path, 'float', np.shape(value)))
    elif isinstance(value, (dict, list, Linear_Interpolator)):
        collect_inputs(value, path, references, static, seen)
    else:
        static.append((path, describe(value)))
    return


def is_float_input(value):
    """A finite float or float array. Integers and non-finite floats (inf as "no limit") are static."""
    if isinstance(value, np.ndarray):
        return value.dtype.kind == 'f' and bool(np.all(np.isfinite(value)))
    if isinstance(value, (float, np.floating)):
        return bool(np.isfinite(value))
    return False


def describe(value, seen=None):
    """A static value as something hashable that is equal for equal values; objects are described by their contents."""
    if value is None or isinstance(value, (bool, int, float, str, np.generic)):
        return repr(value)
    if isinstance(value, np.ma.MaskedArray):
        return (str(value.dtype), value.shape, np.ma.getdata(value).tobytes(), np.ma.getmaskarray(value).tobytes())
    if isinstance(value, np.ndarray):
        return (str(value.dtype), value.shape, value.tobytes())
    if isinstance(value, types.ModuleType):
        return value.__name__
    if hasattr(value, '__qualname__'):
        return f"{getattr(value, '__module__', '')}.{value.__qualname__}"

    # containers and objects, each described once
    seen = set() if seen is None else seen
    if id(value) in seen:
        return 'seen'
    seen.add(id(value))
    if isinstance(value, dict):
        return (type(value).__qualname__,) + tuple((repr(key), describe(entry, seen)) for key, entry in dict.items(value))
    if isinstance(value, (list, tuple)):
        return (type(value).__qualname__,) + tuple(describe(entry, seen) for entry in value)
    if isinstance(value, (set, frozenset)):
        return (type(value).__qualname__,) + tuple(sorted(repr(entry) for entry in value))
    if hasattr(value, '__dict__'):
        return (type(value).__qualname__, describe(vars(value), seen))
    # anything else is identified by itself, so a segment holding one never shares a compiled residual wrongly
    return (type(value).__qualname__, id(value))


def moved_segment_inputs(segment, compiled, check_structure=True):
    """
    The inputs of a segment set up at a moved design, for the compiled residual of the design's segment.

    With check_structure the segment is walked (compile_segment), which compares its whole structure with that of the
    design's segment, and the inputs read by their paths are compared with those of the walk. Without it the inputs
    are read by their paths alone: the values the residual reads and not every value of the segment. An input that
    no longer resolves to a finite float of the shape the residual was compiled for sends the segment to the walk.

    Inputs:
       segment           a segment set up at a moved design (set_up_segment)
       compiled          Compiled_Segment of the design's segment
       check_structure   True to walk the segment

    Outputs:
       inputs    list of arrays, one per compiled.paths; None when the segment has another structure
    """
    apply_configuration(segment.analyses.vehicle, segment.configuration)
    values = read_inputs_by_path(segment, compiled)
    if values is not None and not check_structure:
        return values

    other, walked = compile_segment(segment)
    if other is not compiled:
        return None
    walked = [np.asarray(value, dtype=float) for value in walked]
    if values is not None:
        for path, value, expected in zip(compiled.paths, values, walked):
            if not np.array_equal(value, expected):
                raise ValueError(f"{segment.tag}: the input {path} read by its path differs from that of the walk")
    return walked


def read_inputs_by_path(segment, compiled):
    """The inputs at compiled.paths read from a segment by their paths; None when a path does not resolve to a finite
    float or float array of the shape the residual was compiled for."""
    values = []
    for node, shape in zip(values_by_path(segment, compiled), compiled.input_shapes):
        if not is_float_input(node) or np.shape(node) != shape:
            return None
        values.append(np.asarray(node, dtype=float))
    return values


def values_by_path(segment, compiled):
    """The values at compiled.paths read from a segment by their paths, as they are (floats, NumPy or JAX arrays);
    None for a path that does not resolve."""
    if compiled.input_steps is None:
        compiled.input_steps = [path_steps(path) for path in compiled.paths]
    roots  = {'segment': segment, 'analyses': segment.analyses, 'state': segment.state, 'initials': segment.state.initials}
    return [value_at_steps(roots, steps) for steps in compiled.input_steps]


def value_at_steps(roots, steps):
    """The value at the steps of a path (path_steps) from roots, {root name: object}, as it is; None when the path
    does not resolve."""
    if steps is None or steps[0] not in roots:
        return None
    node = roots[steps[0]]
    try:
        for separator, key in steps[1:]:
            if separator == '[' or (separator == '.' and isinstance(node, dict)):
                # an entry of a list or of a Data; the path holds an integer key of a Data as text
                node = node[key] if separator == '[' or key in node else node[int(key)]
            else:
                node = getattr(node, key)
    except (KeyError, IndexError, AttributeError, TypeError, ValueError):
        return None
    return node


def path_steps(path):
    """A path of collect_inputs as its root followed by one (separator, key) per step: '.' an item of a Data or an
    attribute of an interpolator, ':' an attribute, '[' an index. None when the path does not parse."""
    root  = re.match(r'[A-Za-z_]+', path)
    if root is None:
        return None
    steps    = [root.group(0)]
    position = root.end()
    while position < len(path):
        step = re.compile(r'([.:])([^.:\[\]]+)|\[(\d+)\]').match(path, position)
        if step is None:
            return None
        steps.append(('[', int(step.group(3))) if step.group(3) is not None else (step.group(1), step.group(2)))
        position = step.end()
    return steps


def read_input(reference):
    container, key, kind, path = reference
    return getattr(container, key) if kind == 'attribute' else container[key]


def write_input(reference, value):
    container, key, kind, path = reference
    if kind == 'attribute':
        setattr(container, key, value)
    elif isinstance(container, dict):
        dict.__setitem__(container, key, value)
    else:
        container[key] = value
    return

# ----------------------------------------------------------------------------------------------------------------------
#  State helpers
# ----------------------------------------------------------------------------------------------------------------------
def iterate_steps(process, frozen_steps=(), frozen=False):
    """The iterate process as a flat list of functions, in order, without the frozen steps."""
    steps = []
    for key, step in process.items():
        skip = frozen or key in frozen_steps
        if hasattr(step, 'items'):
            steps += iterate_steps(step, frozen_steps, skip)
        elif not skip:
            steps.append(step)
    return steps


def float_leaves(tree):
    """Float arrays of a state branch, in a fixed order."""
    leaves = []
    for key, value in dict.items(tree):
        if isinstance(value, dict):
            leaves += float_leaves(value)
        elif array_namespace(value) is not np or (isinstance(value, np.ndarray) and value.dtype.kind == 'f'):
            leaves.append(value)
    return leaves


def unknown_entries(unknowns, path='unknowns'):
    """One (container, key, path) per unknown, in a fixed order: float arrays, NumPy or JAX (a starting guess a traced
    setup wrote), and scalars (a segment time)."""
    entries = []
    for key, value in dict.items(unknowns):
        if isinstance(value, dict):
            entries += unknown_entries(value, f"{path}.{key}")
        elif array_namespace(value) is not np or (isinstance(value, np.ndarray) and value.dtype.kind == 'f'):
            entries.append((unknowns, key, f"{path}.{key}"))
        elif isinstance(value, (int, float, np.number)) and not isinstance(value, bool):
            entries.append((unknowns, key, f"{path}.{key}"))
    return entries


def unknowns_vector(unknowns):
    """The unknowns of a state as one flat NumPy vector, column-major like Data.pack_array and the solver."""
    return np.concatenate([np.ravel(np.asarray(container[key], dtype=float), order='F') for container, key, path in unknown_entries(unknowns)])


def set_unknowns(tree, numpy_tree, x):
    """Writes the flat vector x into the unknowns of tree, in the order and shapes of the NumPy unknowns."""
    by_path = {path: container for container, key, path in unknown_entries(tree)}
    start   = 0
    for container, key, path in unknown_entries(numpy_tree):
        shape = np.shape(container[key])
        size  = int(np.prod(shape))
        value = x[start:start + size].reshape(shape, order='F')
        # a NumPy scalar unknown stays a float
        dict.__setitem__(by_path[path], key, float(value) if isinstance(value, np.ndarray) and shape == () else value)
        start += size
    return start


def copy_state(state, convert):
    """A copy of the state tree with its float arrays passed through convert; initials are shared, not copied."""
    # made without __init__, which some state classes (expanded_array) take arguments for; the copy is filled below
    new = type(state).__new__(type(state))
    dict.clear(new)
    # object attributes too (such as the conditions size), but not the binding to the preallocated layout
    new.__dict__.update({key: value for key, value in state.__dict__.items() if key != 'segment_layout'})
    for key, value in dict.items(state):
        if key == 'initials':
            dict.__setitem__(new, key, value)
        elif isinstance(value, Data):
            dict.__setitem__(new, key, copy_state(value, convert))
        elif isinstance(value, np.ndarray) and value.dtype.kind == 'f':
            dict.__setitem__(new, key, convert(value))
        else:
            dict.__setitem__(new, key, copy.copy(value))
    return new
