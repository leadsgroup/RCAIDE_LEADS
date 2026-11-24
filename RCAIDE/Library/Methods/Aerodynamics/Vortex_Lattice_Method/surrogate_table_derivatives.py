# RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/surrogate_table_derivatives.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Derivatives through the surrogate tables of the vortex lattice: the training analysis of a mission, its tables'
#  share of an adjoint, and the reverse pass of the training with respect to the numbers it is trained from
# ----------------------------------------------------------------------------------------------------------------------
def training_analysis(mission):
    """The vortex lattice analysis that trains the surrogates the mission's segments share: the first segment's."""
    from RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method import Vortex_Lattice_Method
    for segment in mission.segments.values():
        aerodynamics = segment.analyses.aerodynamics
        if isinstance(aerodynamics, Vortex_Lattice_Method):
            return aerodynamics
    return None


def hold_training(mission, moved_mission):
    """The moved copy's training analysis builds its surrogates from the tables of the mission at its next setup,
    without training (train_surrogates False holds for one initialize)."""
    owner, moved = training_analysis(mission), training_analysis(moved_mission)
    if owner is None:
        return
    moved.settings.train_surrogates = False
    moved.training.subsonic         = owner.training.subsonic
    moved.training.supersonic       = owner.training.supersonic
    moved.training.transonic        = owner.training.transonic
    # the training also records which control surface tables it made
    for key in owner.keys():
        if str(key).endswith('_flag'):
            moved[key] = owner[key]
    return


def is_table_path(path):
    """True for an input of a segment that is a value of a surrogate table."""
    return '.surrogates.' in path and path.endswith('.values')


def table_cotangents(mission, adjoint):
    """{table key: dJ/d(table)} summed over the segments, from the adjoint of one output."""
    weights = {}
    if adjoint is None:
        return weights
    for derivative in adjoint:
        for path, weight in zip(derivative.paths, derivative.inputs):
            if not is_table_path(path):
                continue
            keys = path.split('.')
            regime, key = keys[-3], keys[-2]
            weight = np.asarray(weight)
            if regime != 'subsonic':
                if np.any(weight != 0):
                    raise ValueError(f"{path}: reverse derivatives cover the subsonic surrogate tables only")
                continue
            weights[key] = weights.get(key, 0.) + weight
    return weights


def training_numbers(owner):
    """The numbers the tables are trained from, on the analysis' training vehicle: the defining numbers of every wing,
    the reference area, chord and span, and the center of gravity; a list of float arrays."""
    from RCAIDE.Library.Methods.Geometry.Planform import wing_defining_numbers
    vehicle = owner.training_vehicle
    numbers = []
    for wing in vehicle.wings:
        numbers += list(wing_defining_numbers(wing)[1]())
    center   = vehicle.mass_properties.center_of_gravity
    numbers += [np.array([vehicle.reference_area, vehicle.reference_chord, vehicle.reference_span], dtype=float),
                np.array([center[0][0], center[0][1], center[0][2]], dtype=float)]
    return numbers


def write_training_numbers(vehicle, numbers):
    """Writes training_numbers to a vehicle and recomputes its wings; the values can be JAX arrays."""
    from RCAIDE.Library.Methods.Geometry.Planform import wing_defining_numbers, wing_planform
    position = 0
    for wing in vehicle.wings:
        names, read, write = wing_defining_numbers(wing)
        write(*numbers[position:position + len(names)])
        position += len(names)
        wing_planform(wing)
    references = numbers[position]
    center     = numbers[position + 1]
    vehicle.reference_area, vehicle.reference_chord, vehicle.reference_span = references[0], references[1], references[2]
    vehicle.mass_properties.center_of_gravity = [[center[0], center[1], center[2]]]
    return


def table_number_cotangents(owner, compiled, weights):
    """
    dJ/d(training numbers) for several outputs, each given as dJ/d(tables) {table key: array}: one linearization of
    the training, and its backward pass for one output after another, so the working memory is that of one output.
    Only the tables with a nonzero weight in some output are differentiated, so the backward pass skips the flow cases
    behind the others (the deflected control surfaces of a mission that deflects none).

    Returns
    -------
    cotangents : list
        One list of arrays per output, in the order of training_numbers.
    """
    import jax
    import jax.numpy as jnp
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import train_model

    # a copy of the training vehicle carries the traced numbers, so the design's vehicle keeps its values and their types
    vehicle  = copy.deepcopy(owner.training_vehicle)
    original = training_numbers(owner)
    Mach     = owner.training.Mach[owner.training.Mach < 1]
    keys     = sorted(key for key in set().union(*[set(w.keys()) for w in weights]) if any(np.any(np.asarray(w.get(key, 0.)) != 0) for w in weights))
    if len(keys) == 0:
        return [[np.zeros_like(value) for value in original] for w in weights]

    def tables(numbers):
        write_training_numbers(vehicle, numbers)
        training = train_model(owner, Mach, vehicle, compiled=compiled)
        for key in keys:
            if key not in training:
                raise ValueError(f"surrogate table '{key}' is not a table of the training")
        return tuple(jnp.asarray(training[key]) for key in keys)

    values, pullback = jax.vjp(tables, [jnp.asarray(value) for value in original])
    cotangents = []
    for w in weights:
        # the weights of this output, zero for the tables it does not reach
        weight     = tuple(jnp.broadcast_to(jnp.asarray(w.get(key, 0.), dtype=float), value.shape) for key, value in zip(keys, values))
        gradients, = pullback(weight)
        cotangents.append([np.asarray(gradient) for gradient in gradients])
    return cotangents


def check_table_numbers(owner, moved_owner, tolerance=1e-9):
    """Raises a ValueError when the surrogate inputs of a moved training vehicle are not those of the design's vehicle
    with the moved training numbers written to it: the variable then reaches the tables through something else."""
    from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method import surrogate_inputs
    rebuilt = copy.deepcopy(owner.training_vehicle)
    write_training_numbers(rebuilt, training_numbers(moved_owner))
    expected = surrogate_inputs(moved_owner, rebuilt)
    actual   = surrogate_inputs(moved_owner, moved_owner.training_vehicle)
    differ   = []
    for path in set(expected) | set(actual):
        a, b = expected.get(path), actual.get(path)
        try:
            a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
            if a.shape != b.shape or np.any(np.abs(a - b) > tolerance * np.maximum(1., np.abs(b))):
                differ.append(path)
        except (TypeError, ValueError):
            if not (a == b if not isinstance(a, np.ndarray) else np.array_equal(a, b)):
                differ.append(path)
    if len(differ) > 0:
        raise ValueError("a variable reaches the surrogate tables through values the reverse pass does not cover: "
                         + ', '.join(sorted(differ)[:10]))
    return
