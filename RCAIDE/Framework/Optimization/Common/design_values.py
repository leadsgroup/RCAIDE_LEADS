# RCAIDE/Framework/Optimization/Common/design_values.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Writing a design
# ----------------------------------------------------------------------------------------------------------------------
def set_design(problem, model, design):
    """Writes the design onto a model (vehicle, missions and performance) and runs update_vehicle and update_missions."""
    for path, value in design.items():
        write_value(model, path, value)
    if problem.update_vehicle is not None:
        problem.update_vehicle(model.vehicle)
    if problem.update_missions is not None:
        problem.update_missions(model.missions)
    return


def write_value(model, path, value):
    """Writes a value at a path from the model, such as 'vehicle.wings.main_wing.spans.projected'."""
    keys = path.split('.')
    node = model
    for key in keys[:-1]:
        node = node[key]
    node[keys[-1]] = value
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Reading values and outputs
# ----------------------------------------------------------------------------------------------------------------------
def value_at(model, path):
    """The value at a path from the model (vehicle, missions and performance)."""
    node = model
    for key in path.split('.'):
        node = node[key]
    return node


def read_outputs(problem, model):
    """{output name: float} of a model (vehicle, missions and performance) that has been solved and evaluated."""
    values  = problem.outputs(model.vehicle, model.missions, model.performance)
    outputs = {}
    for name, value in output_entries(values).items():
        outputs[name] = float(value)
    return outputs


def output_entries(values):
    """{name: value} with one value per name: an output that is a one-dimensional array gives name[0], name[1], ..."""
    entries = {}
    for name, value in values.items():
        if np.ndim(value) == 0:
            entries[name] = value
        else:
            for k in range(len(value)):
                entries[f'{name}[{k}]'] = value[k]
    return entries


def same_value(first, second):
    """True when two values are equal, arrays element by element and dictionaries entry by entry."""
    if isinstance(first, dict) and isinstance(second, dict):
        if first.keys() != second.keys():
            return False
        for key in first:
            if not same_value(first[key], second[key]):
                return False
        return True
    try:
        return bool(np.all(np.asarray(first) == np.asarray(second)))
    except Exception:
        return first is second
