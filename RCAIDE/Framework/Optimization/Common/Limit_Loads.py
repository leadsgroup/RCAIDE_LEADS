# RCAIDE/Framework/Optimization/Common/Limit_Loads.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import numpy as np
from RCAIDE.Framework.Core import Data

# ----------------------------------------------------------------------------------------------------------------------
#  Limit_Loads
# ----------------------------------------------------------------------------------------------------------------------
class Limit_Loads(Data):
    """
    The wing structure at limit loads as outputs of a design problem: at each load case the exact flexible wing is
    solved at the angle of attack at which the wing carries the lift of the case, outside the missions.

    Attributes
    ----------
    analyses : Analyses.Vehicle
        Analyses of the problem's vehicle with geometry, aerodynamics (vortex lattice) and aerostructures (beams).
        They are not those of the missions, which may fly the rigid wing.
    load_cases : function
        load_cases(vehicle) gives the list of load cases (see compute_maneuver_load_cases) of a vehicle. The number
        of cases and their tanks may not change with the design; their numbers (mass, speed) may.
    configuration : Data, optional
        The configuration the cases are flown in, as a mission segment holds it (segment.configuration), such as that
        of the cruise segment for the clean wing. The missions leave the vehicle in the configuration last applied,
        so a problem with configurations gives one here. None leaves the vehicle as it is.
    wing_tag : str
        Tag of the wing that carries the lift and whose response is given.
    tolerance : float
        Largest change of deflection over span in one pass at which a case is converged.
    maximum_iterations : int
        Pass limit of a case.
    compiled : Data
        The compiled cases and their gradients, made by the first evaluation.
    design : Data
        The numbers of the design last evaluated, and its gradients once a derivative asked for them.

    Notes
    -----
    Outputs added to those of the problem, with c the number of the case in the list, from 0:
        limit_load_utilization_c      smooth aggregate of load over allowable in strength and buckling
        limit_load_tip_deflection_c   vertical deflection of the wing tip [m]
    """
    def __defaults__(self):
        self.analyses           = None
        self.load_cases         = None
        self.configuration      = None
        self.wing_tag           = 'main_wing'
        self.tolerance          = 1e-8
        self.maximum_iterations = 200
        self.compiled           = None
        self.design             = None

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
    from RCAIDE.Library.Mission.Common.Pre_Process import geometry_preprocess_routine, apply_configuration
    from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_limit_load_response import limit_load_inputs, limit_load_case_arrays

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
    from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.compute_limit_load_response import compute_limit_load_response, compute_limit_load_gradients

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
#  limit_load_outputs
# ----------------------------------------------------------------------------------------------------------------------
def limit_load_outputs(limit_loads, vehicle):
    """
    The utilization and the tip deflection of the wing at each load case, of the problem's vehicle. The first call
    compiles the cases.

    Parameters
    ----------
    limit_loads : Limit_Loads
    vehicle : Vehicle
        The problem's vehicle, which limit_loads.analyses hold.

    Returns
    -------
    outputs : dict
        {output name: value}, see Limit_Loads.
    """
    numbers = limit_load_numbers(limit_loads, vehicle)
    if limit_loads.compiled is None:
        limit_loads.compiled = compile_limit_load_cases(limit_loads, numbers)
    check_same_structure(limit_loads, numbers)

    utilization, tip_deflection, change = limit_loads.compiled.response(numbers.values, numbers.case_values, numbers.fuel_values)

    # the design last evaluated; its gradients are taken when a derivative asks for them
    design              = Data()
    design.numbers      = numbers
    design.gradients    = None
    design.converged    = np.asarray(change) < limit_loads.tolerance
    limit_loads.design  = design

    outputs = {}
    for c in range(len(numbers.case_values)):
        outputs[f'limit_load_utilization_{c}']    = float(utilization[c])
        outputs[f'limit_load_tip_deflection_{c}'] = float(tip_deflection[c])
    return outputs


# ----------------------------------------------------------------------------------------------------------------------
#  limit_load_derivatives
# ----------------------------------------------------------------------------------------------------------------------
def limit_load_derivatives(limit_loads, plus_vehicle, minus_vehicle, step, finite_difference=False):
    """
    The derivative of every output of limit_load_outputs with respect to one variable, at the design last evaluated.

    The gradients of each case with every float of the vehicle and with the numbers of the case are taken once per
    design, in reverse mode. They are multiplied by the change of those floats and numbers between the two moved
    copies, which are set up here and not solved: the setup is differenced and the solve is not. With
    finite_difference the cases are solved at the two moved copies instead.

    Parameters
    ----------
    limit_loads : Limit_Loads
        Evaluated by limit_load_outputs at the design.
    plus_vehicle, minus_vehicle : Vehicle
        The moved copies of the problem's vehicle, at the design moved up and down by step in one variable.
    step : float
        The move of the variable.
    finite_difference : bool
        True solves the cases at the two moved copies.

    Returns
    -------
    derivatives : dict
        {output name: derivative}
    """
    design      = limit_loads.design
    plus        = limit_load_numbers(limit_loads, plus_vehicle)
    minus       = limit_load_numbers(limit_loads, minus_vehicle)
    check_same_structure(limit_loads, plus)
    check_same_structure(limit_loads, minus)
    n_cases     = len(design.numbers.case_values)
    derivatives = {}

    if finite_difference:
        # the cases solved at the two moved copies
        utilization_plus, tip_deflection_plus, change_plus    = limit_loads.compiled.response(plus.values, plus.case_values, plus.fuel_values)
        utilization_minus, tip_deflection_minus, change_minus = limit_loads.compiled.response(minus.values, minus.case_values, minus.fuel_values)
        utilization_derivative    = (np.asarray(utilization_plus) - np.asarray(utilization_minus)) / (2 * step)
        tip_deflection_derivative = (np.asarray(tip_deflection_plus) - np.asarray(tip_deflection_minus)) / (2 * step)
    else:
        if design.gradients is None:
            # the other outputs may have left the problem's vehicle in another configuration: it is set up for the
            # cases again before they are traced
            limit_load_numbers(limit_loads, limit_loads.analyses.vehicle)
            design.gradients = limit_loads.compiled.gradients(design.numbers.values, design.numbers.case_values, design.numbers.fuel_values)
        utilization_gradients, tip_deflection_gradients = design.gradients

        # change of the numbers of the cases with the variable, by central difference of the two setups
        value_changes = []
        for i in range(len(plus.values)):
            value_changes.append((plus.values[i] - minus.values[i]) / (2 * step))
        case_change   = (plus.case_values - minus.case_values) / (2 * step)
        fuel_change   = (plus.fuel_values - minus.fuel_values) / (2 * step)

        utilization_derivative    = chain_rule(utilization_gradients, value_changes, case_change, fuel_change)
        tip_deflection_derivative = chain_rule(tip_deflection_gradients, value_changes, case_change, fuel_change)

    for c in range(n_cases):
        derivatives[f'limit_load_utilization_{c}']    = utilization_derivative[c]
        derivatives[f'limit_load_tip_deflection_{c}'] = tip_deflection_derivative[c]
    return derivatives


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
