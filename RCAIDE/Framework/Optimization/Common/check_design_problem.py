# RCAIDE/Framework/Optimization/Common/check_design_problem.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import numpy as np

from RCAIDE.Framework.Core import Data, DataOrdered
from .design_values         import value_at, same_value

# ----------------------------------------------------------------------------------------------------------------------
#  check_design_problem
# ----------------------------------------------------------------------------------------------------------------------
def check_design_problem(problem):
    """
    Checks the variables, update_vehicle and update_missions of a design problem, and makes the copies for the moved
    designs.

    Parameters
    ----------
    problem : Design_Problem
        Not yet evaluated.

    Returns
    -------
    None
        problem.moved_models holds two copies of the vehicle, missions and performance evaluations.

    Notes
    -----
    Each check raises a ValueError naming the path:
       1. no segment is split by hp_decomposition, since paths to a split segment would not resolve;
       2. the path resolves;
       3. the value's owner is a component, the vehicle or a mission segment, and its class declares the key;
       4. the value is a float (an integer is structure);
       5. update_vehicle adds no value that no class declares, changes no undeclared value and no variable;
       6. update_missions adds no value to a segment and changes only declared floats of the segments, not variables.
    That the setup does not compute a variable, and that a variable changes something, is checked by the first
    evaluation.
    """
    from RCAIDE.Library.Mission.Common.Pre_Process import undeclared_vehicle_paths
    from RCAIDE.Library.Mission.Common.Pre_Process.hp_decompose_mission import is_decomposed

    # the pieces of a decomposed segment replace it in the mission, so paths to it would not resolve
    for tag, mission in problem.missions.items():
        for key, segment in mission.segments.items():
            if is_decomposed(segment):
                raise ValueError(f"missions.{tag}.segments.{key}: hp_decomposition splits this segment into pieces; "
                                 f"set state.numerics.hp_decomposition.enabled = False on it")

    model = Data(vehicle=problem.vehicle, missions=problem.missions, performance=problem.performance)
    for variable in problem.variables:
        if len(variable) != 5:
            raise ValueError(f"{variable}: a variable is [path, initial, lower bound, upper bound, scale]")
    paths = []
    for path, initial, lower, upper, scale in problem.variables:
        paths.append(path)
    for path in paths:
        check_variable_path(model, path)

    if problem.update_vehicle is not None:
        # the values before the update: those no class declares, and the variables
        undeclared = undeclared_vehicle_paths(problem.vehicle)
        before     = {}
        for path in undeclared + paths:
            before[path] = copy.deepcopy(value_at(model, path))

        problem.update_vehicle(problem.vehicle)

        added = []
        for path in undeclared_vehicle_paths(problem.vehicle):
            if path not in undeclared:
                added.append(path)
        if len(added) > 0:
            raise ValueError('update_vehicle added values that no class declares: ' + ', '.join(added))
        for path, value in before.items():
            if not same_value(value, value_at(model, path)):
                kind = 'a variable' if path in paths else 'a value that no class declares'
                raise ValueError(f"update_vehicle changed {path}, {kind}")

    if problem.update_missions is not None:
        before = segment_values(problem.missions)
        problem.update_missions(problem.missions)
        after  = segment_values(problem.missions)
        added  = []
        for path in after:
            if path not in before:
                added.append(path)
        if len(added) > 0:
            raise ValueError('update_missions added values to segments: ' + ', '.join(added))
        for path, value in before.items():
            if same_value(value, after[path]):
                continue
            if path in paths:
                raise ValueError(f"update_missions changed {path}, a variable")
            check_variable_path(model, path)

    # copied before any setup, together so that the copied missions fly the copied vehicle
    problem.moved_models = Data(plus=copy.deepcopy(model), minus=copy.deepcopy(model))

    # the copies are set up many times for the derivatives: what the vehicle script leaves undeclared is listed, and
    # the weight and energy network reports are printed, by the problem's own missions only
    for moved in problem.moved_models.values():
        for mission in moved.missions.values():
            mission.undeclared_vehicle_values = []
            for segment in mission.segments.values():
                if segment.analyses.weights is not None:
                    segment.analyses.weights.print_weight_analysis_report = False
                if segment.analyses.energy is not None:
                    segment.analyses.energy.verbose = False
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks of one variable and of the couplings
# ----------------------------------------------------------------------------------------------------------------------
def check_variable_path(model, path):
    """Raises a ValueError unless the path is a float that a component, the vehicle or a segment class declares."""
    keys = path.split('.')
    if keys[0] not in ('vehicle', 'missions'):
        raise ValueError(f"{path}: a variable path starts at 'vehicle' or 'missions'")

    # the nearest owner with its own class (not a plain Data) declares the rest of the path
    node  = model
    owner = None
    start = 0
    for index, key in enumerate(keys):
        if not isinstance(node, (Data, DataOrdered)) or key not in node.keys():
            raise ValueError(f"{path}: '{key}' does not resolve")
        if index == len(keys) - 1:
            break
        node = node[key]
        if isinstance(node, (Data, DataOrdered)) and type(node) not in (Data, DataOrdered):
            owner = node
            start = index + 1
    value = node[keys[-1]]

    module = type(owner).__module__ if owner is not None else ''
    if not (module.startswith('RCAIDE.Library.Components') or module == 'RCAIDE.Vehicle' or module.startswith('RCAIDE.Framework.Mission.Segments')):
        raise ValueError(f"{path}: the owner is not a component, the vehicle or a mission segment")

    default = type(owner)()
    for key in keys[start:]:
        if not isinstance(default, (Data, DataOrdered)) or key not in default.keys():
            raise ValueError(f"{path}: {type(owner).__name__} does not declare '{'.'.join(keys[start:])}'")
        default = default[key]

    if isinstance(value, bool) or not isinstance(value, (float, np.floating)):
        raise ValueError(f"{path}: the value is a {type(value).__name__}, not a float")
    return


def segment_values(missions):
    """{path: copy of the value} of every value a mission's segments hold, outside their state, analyses and process."""
    values = {}
    for tag, mission in missions.items():
        for key, segment in mission.segments.items():
            path = f"missions.{tag}.segments.{key}"
            collect_values(segment, path, values, set(), skip=('state', 'analyses', 'process', 'conditions', 'configuration'))
    return values


def collect_values(node, path, values, seen, skip=()):
    """Adds a copy of every value under node that is not itself a Data, by path."""
    if id(node) in seen:
        return
    seen.add(id(node))
    for key in node.keys():
        if key in skip:
            continue
        value = node[key]
        if isinstance(value, (Data, DataOrdered)):
            collect_values(value, path + '.' + str(key), values, seen)
        else:
            values[path + '.' + str(key)] = copy.deepcopy(value)
    return
