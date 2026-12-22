# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/evaluate_limit_loads.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core                                                                      import Data
from RCAIDE.Framework.Mission.Common                                                            import Conditions
from RCAIDE.Library.Mission.Common.Pre_Process                                                  import geometry_preprocess_routine, apply_configuration
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_limit_load_response  import limit_load_inputs, limit_load_case_arrays
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_limit_load_response  import compute_limit_load_response, compute_limit_load_gradients

import copy
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  limit_load_numbers
# ----------------------------------------------------------------------------------------------------------------------
def limit_load_numbers(limit_loads, vehicle):
    """
    The numbers the compiled cases take, of a vehicle whose geometry is set up here.

    Parameters
    ----------
    limit_loads : Limit_Loads
    vehicle : Vehicle
        The problem's vehicle or one of its moved copies.

    Returns
    -------
    numbers : Data
        numbers.values, numbers.structure   of limit_load_inputs
        numbers.case_values, numbers.fuel_tags, numbers.fuel_values   of limit_load_case_arrays
    """
    # the same analyses on this vehicle, in the configuration of the cases
    analyses         = copy.copy(limit_loads.analyses)
    analyses.vehicle = vehicle
    apply_configuration(vehicle, limit_loads.configuration)
    geometry_preprocess_routine(analyses)

    values, structure                   = limit_load_inputs(vehicle)
    case_values, fuel_tags, fuel_values = limit_load_case_arrays(analyses, limit_loads.load_cases(vehicle))

    numbers             = Data()
    numbers.values      = values
    numbers.structure   = structure
    numbers.case_values = case_values
    numbers.fuel_tags   = fuel_tags
    numbers.fuel_values = fuel_values
    return numbers


# ----------------------------------------------------------------------------------------------------------------------
#  compile_limit_load_cases
# ----------------------------------------------------------------------------------------------------------------------
def compile_limit_load_cases(limit_loads, numbers):
    """
    The cases and their gradients as compiled functions of the numbers of a vehicle.

    Parameters
    ----------
    limit_loads : Limit_Loads
    numbers : Data
        Of limit_load_numbers, for the problem's vehicle.

    Returns
    -------
    compiled : Data
        compiled.response(values, case_values, fuel_values)    utilization, tip deflection and change of each case
        compiled.gradients(values, case_values, fuel_values)   of compute_limit_load_gradients
        compiled.structure, compiled.fuel_tags                 what the functions were compiled for
    """
    import jax

    def response(values, case_values, fuel_values):
        result = compute_limit_load_response(values, case_values, fuel_values, limit_loads.analyses, numbers.fuel_tags,
                                             limit_loads.wing_tag, limit_loads.tolerance, limit_loads.maximum_iterations)
        return result.utilization, result.tip_deflection, result.change

    def gradients(values, case_values, fuel_values):
        return compute_limit_load_gradients(values, case_values, fuel_values, limit_loads.analyses, numbers.fuel_tags,
                                            limit_loads.wing_tag, limit_loads.tolerance, limit_loads.maximum_iterations)

    compiled           = Data()
    compiled.response  = jax.jit(response)
    compiled.gradients = jax.jit(gradients)
    compiled.structure = numbers.structure
    compiled.fuel_tags = numbers.fuel_tags
    return compiled


# ----------------------------------------------------------------------------------------------------------------------
#  evaluate_limit_loads
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_limit_loads(limit_loads):
    """
    The utilization and the tip deflection of the wing at each load case, on the vehicle of limit_loads.analyses.
    The first call compiles the cases.

    Parameters
    ----------
    limit_loads : Limit_Loads

    Returns
    -------
    results : Conditions
        One row for each load case; see Limit_Loads.
    """
    vehicle = limit_loads.analyses.vehicle
    numbers = limit_load_numbers(limit_loads, vehicle)
    if limit_loads.compiled is None:
        limit_loads.compiled = compile_limit_load_cases(limit_loads, numbers)
    check_same_structure(limit_loads, numbers)

    utilization, tip_deflection, change = limit_loads.compiled.response(numbers.values, numbers.case_values, numbers.fuel_values)

    # one row for each load case: its flight condition, its mass and load factor, and the wing structure
    n_cases = len(numbers.case_values)
    results                                      = Conditions()
    results.load_factor                          = numbers.case_values[:, 4:5]

    results.freestream                           = Conditions()
    results.freestream.mach_number               = numbers.case_values[:, 0:1]
    results.freestream.dynamic_pressure          = numbers.case_values[:, 1:2]
    results.freestream.density                   = numbers.case_values[:, 2:3]
    results.freestream.gravity                   = numbers.case_values[:, 3:4]

    results.weights                              = Conditions()
    results.weights.vehicle                      = Conditions()
    results.weights.vehicle.mass                 = numbers.case_values[:, 5:6]

    wing                                         = Conditions()
    wing.utilization                             = np.reshape(np.asarray(utilization), (n_cases, 1))
    wing.tip_deflection                          = np.reshape(np.asarray(tip_deflection), (n_cases, 1))
    convergence                                  = Conditions()
    convergence.converged                        = np.reshape(np.asarray(change) < limit_loads.tolerance, (n_cases, 1))
    results.aerostructures                       = Conditions()
    results.aerostructures[limit_loads.wing_tag] = wing
    results.aerostructures.convergence           = convergence

    # the design last evaluated; its gradients are taken when a derivative asks for them
    design              = Data()
    design.numbers      = numbers
    design.results      = results
    design.gradients    = None
    limit_loads.design  = design
    return results


# ----------------------------------------------------------------------------------------------------------------------
#  evaluate_moved_limit_loads
# ----------------------------------------------------------------------------------------------------------------------
def evaluate_moved_limit_loads(limit_loads, plus_vehicle, minus_vehicle, step, solve):
    """
    The results of evaluate_limit_loads at the design moved up and down by step in one variable.

    The gradients of each case with every float of the vehicle and with the numbers of the case are taken once per
    design, in reverse mode. They are multiplied by the change of those floats and numbers between the two moved
    vehicles, which are set up here and not solved, and the results of the design are moved along that derivative.
    With solve the cases are solved at the two moved vehicles instead.

    Parameters
    ----------
    limit_loads : Limit_Loads
        Evaluated by evaluate_limit_loads at the design.
    plus_vehicle, minus_vehicle : Vehicle
        The moved copies of the vehicle, at the design moved up and down by step in one variable.
    step : float
        The move of the variable.
    solve : bool
        True solves the cases at the two moved vehicles.

    Returns
    -------
    plus_results, minus_results : Conditions
        The results of the design with the utilization and the tip deflection of the wing at the two moved designs.
    """
    design      = limit_loads.design
    plus        = limit_load_numbers(limit_loads, plus_vehicle)
    minus       = limit_load_numbers(limit_loads, minus_vehicle)
    check_same_structure(limit_loads, plus)
    check_same_structure(limit_loads, minus)

    n_cases       = len(design.numbers.case_values)
    wing_tag      = limit_loads.wing_tag
    plus_results  = copy.deepcopy(design.results)
    minus_results = copy.deepcopy(design.results)
    if solve:
        utilization_plus, tip_deflection_plus, change_plus    = limit_loads.compiled.response(plus.values, plus.case_values, plus.fuel_values)
        utilization_minus, tip_deflection_minus, change_minus = limit_loads.compiled.response(minus.values, minus.case_values, minus.fuel_values)
        plus_results.aerostructures[wing_tag].utilization     = np.reshape(np.asarray(utilization_plus), (n_cases, 1))
        plus_results.aerostructures[wing_tag].tip_deflection  = np.reshape(np.asarray(tip_deflection_plus), (n_cases, 1))
        minus_results.aerostructures[wing_tag].utilization    = np.reshape(np.asarray(utilization_minus), (n_cases, 1))
        minus_results.aerostructures[wing_tag].tip_deflection = np.reshape(np.asarray(tip_deflection_minus), (n_cases, 1))
        return plus_results, minus_results

    if design.gradients is None:
        # other evaluations may have left the vehicle in another configuration: it is set up for the cases again
        # before they are traced
        limit_load_numbers(limit_loads, limit_loads.analyses.vehicle)
        design.gradients = limit_loads.compiled.gradients(design.numbers.values, design.numbers.case_values, design.numbers.fuel_values)
    utilization_gradients, tip_deflection_gradients = design.gradients

    # change of the numbers of the cases with the variable, by central difference of the two setups
    value_changes = []
    for i in range(len(plus.values)):
        value_changes.append((plus.values[i] - minus.values[i]) / (2 * step))
    case_change   = (plus.case_values - minus.case_values) / (2 * step)
    fuel_change   = (plus.fuel_values - minus.fuel_values) / (2 * step)

    utilization_derivative    = np.reshape(chain_rule(utilization_gradients, value_changes, case_change, fuel_change), (n_cases, 1))
    tip_deflection_derivative = np.reshape(chain_rule(tip_deflection_gradients, value_changes, case_change, fuel_change), (n_cases, 1))

    wing = design.results.aerostructures[wing_tag]
    plus_results.aerostructures[wing_tag].utilization     = wing.utilization    + step * utilization_derivative
    plus_results.aerostructures[wing_tag].tip_deflection  = wing.tip_deflection + step * tip_deflection_derivative
    minus_results.aerostructures[wing_tag].utilization    = wing.utilization    - step * utilization_derivative
    minus_results.aerostructures[wing_tag].tip_deflection = wing.tip_deflection - step * tip_deflection_derivative
    return plus_results, minus_results


def chain_rule(gradients, value_changes, case_change, fuel_change):
    """The derivative of one output at each case: its gradients with the numbers of the cases (of
    compute_limit_load_gradients) times the change of those numbers with the variable."""
    vehicle_gradients, case_gradient, fuel_gradient = gradients
    n_cases    = len(case_change)
    derivative = np.zeros(n_cases)
    for c in range(n_cases):
        derivative[c] = np.sum(np.asarray(case_gradient[c]) * case_change[c]) + np.sum(np.asarray(fuel_gradient[c]) * fuel_change[c])
    for i in range(len(value_changes)):
        gradient = np.asarray(vehicle_gradients[i])   # one row for each case
        for c in range(n_cases):
            derivative[c] += np.sum(gradient[c] * value_changes[i])
    return derivative


def check_same_structure(limit_loads, numbers):
    """Raises if a vehicle does not have the structure the cases were compiled for."""
    if numbers.structure != limit_loads.compiled.structure or numbers.fuel_tags != limit_loads.compiled.fuel_tags:
        raise ValueError('limit loads: the vehicle no longer has the structure the cases were compiled for (a component, a segment, '
                         'an integer or a tank changed). A design variable may only change floats.')
    return
