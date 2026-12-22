# RCAIDE/Library/Methods/Powertrain/Converters/Cross_Flow_Heat_Exchanger/design_cross_flow_heat_exchanger.py
#
# Created:  Apr 2024, S. Shekar
# Modified: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE imports
from RCAIDE.Framework.Optimization.Common import Design_Problem, solve_design_problem
from RCAIDE.Library.Methods.Powertrain.Converters.Cross_Flow_Heat_Exchanger.size_cross_flow_heat_exchanger import size_cross_flow_heat_exchanger

# Python package imports
from copy import deepcopy
import os
import sys

# ----------------------------------------------------------------------------------------------------------------------
#  Design Cross Flow Heat Exchanger
# ----------------------------------------------------------------------------------------------------------------------
def design_cross_flow_heat_exchanger(HEX, coolant_line, battery, single_side_contact=True, dry_mass=True,
                                     solver_name='SLSQP', iterations=200, solver_sense_step=1E-3,
                                     solver_tolerance=1E-2, print_iterations=False):
    """
    Sizes a cross-flow heat exchanger for the least combined pumping power, fan power and mass.

    Parameters
    ----------
    HEX : RCAIDE.Library.Components.Powertrain.Converters.Cross_Flow_Heat_Exchanger
        With inlet_temperature_of_cold_fluid set.
    coolant_line, battery, single_side_contact, dry_mass
        Not used.
    solver_name : str
        Optimizer, default 'SLSQP'.
    iterations : int
        Most optimizer iterations.
    solver_sense_step : float
        Step of the finite differences, relative to each variable's scale.
    solver_tolerance : float
        Optimizer tolerance.
    print_iterations : bool
        True prints every design the optimizer evaluates.

    Returns
    -------
    HEX : Cross_Flow_Heat_Exchanger
        With its design inlet pressures and mass flow rates, stack dimensions, air frontal area and pressure drop,
        heat removed and mass set.

    Notes
    -----
    The coolant inlet temperature is set to 323 K and the heat to remove to 100 kW, whatever the heat exchanger held.

    References
    ----------
    Shah RK, Sekulic DP. Fundamentals of Heat Exchanger Design. John Wiley & Sons; 2003.
    """
    HEX.coolant_temperature_of_hot_fluid = 323
    HEX.design_heat_removed              = 100000

    problem = cross_flow_heat_exchanger_design_problem(HEX)
    problem.relative_step = solver_sense_step

    # Commense suppression of console window output
    if print_iterations == False:
        devnull = open(os.devnull, 'w')
        sys.stdout = devnull
    try:
        solution = solve_design_problem(problem, optimizer=solver_name, iterations=iterations, tolerance=solver_tolerance)
    finally:
        # Terminate suppression of console window output
        sys.stdout = sys.__stdout__

    if not solution.optimizer.success:
        print("Cross-flow heat-exchanger desing optimization failed: ", solution.optimizer.message)
    print('\nSizing ', HEX.tag)
    print(solution.optimizer.message)

    # the design, and the heat exchanger it sizes
    designed = problem.vehicle
    results  = size_cross_flow_heat_exchanger(designed)
    HEX.design_air_inlet_pressure     = designed.design_air_inlet_pressure
    HEX.design_coolant_inlet_pressure = designed.design_coolant_inlet_pressure
    HEX.design_air_mass_flow_rate     = designed.design_air_mass_flow_rate
    HEX.design_coolant_mass_flow_rate = designed.design_coolant_mass_flow_rate
    HEX.stack_length                  = results.stack_length
    HEX.stack_width                   = results.stack_width
    HEX.stack_height                  = results.stack_height
    HEX.design_air_frontal_area       = results.air_frontal_area
    HEX.design_air_pressure_diff      = results.air_pressure_diff
    HEX.design_heat_removed           = results.heat_removed
    HEX.mass_properties.mass          = results.mass
    return HEX


def cross_flow_heat_exchanger_design_problem(HEX):
    """
    The sizing of a cross-flow heat exchanger as a Design_Problem.

    Parameters
    ----------
    HEX : Cross_Flow_Heat_Exchanger

    Returns
    -------
    problem : Design_Problem
        problem.vehicle is a copy of the heat exchanger that the design changes.

    Notes
    -----
    The variables are the air inlet pressure and the two mass flow rates. The coolant inlet pressure does not enter
    the sizing (the coolant is taken as incompressible), so it is held at 160 kPa.
    """
    model = deepcopy(HEX)
    model.design_coolant_inlet_pressure = 160e3

    problem         = Design_Problem()
    problem.vehicle = model

    #   [ path                                   , initial , lower bound , upper bound , scale ]
    problem.variables = [
        [ 'vehicle.design_air_inlet_pressure'    , 200e3   , 200e3       , 220e3 + 1   , 1.0   ],
        [ 'vehicle.design_air_mass_flow_rate'    , 1.0     , 0.1         , 5.0         , 1.0   ],
        [ 'vehicle.design_coolant_mass_flow_rate', 0.1     , 0.1         , 1.0         , 1.0   ],
    ]

    # the model starts at the initial design, so every variable holds a float
    for path, initial, lower, upper, scale in problem.variables:
        model[path.split('.')[1]] = float(initial)

    problem.outputs   = cross_flow_heat_exchanger_design_outputs
    problem.objective = [ 'mass_power_objective', 100000. ]
    #   [ output         , sense, edge , scale ]
    problem.constraints = [
        [ 'stack_length' , '<'  , 2.0  , 1.0   ],
        [ 'stack_width'  , '<'  , 3.0  , 1.0   ],
        [ 'stack_height' , '<'  , 2.0  , 1.0   ],
        [ 'stack_length' , '>'  , 0.1  , 1.0   ],
        [ 'stack_width'  , '>'  , 0.1  , 1.0   ],
        [ 'stack_height' , '>'  , 0.1  , 1.0   ],
        [ 'heat_residual', '<'  , 5.0  , 1.0   ],
    ]
    return problem


def cross_flow_heat_exchanger_design_outputs(HEX, missions, performance):
    """The objective and constraints of the heat exchanger design: power and mass, stack dimensions, heat residual."""
    results = size_cross_flow_heat_exchanger(HEX)

    # the coolant power and the mass are scaled by 1000 for the optimizer
    power_coolant = results.power_draw_coolant * 1000
    power_air     = results.power_draw_air
    mass          = results.mass * 1000

    outputs = {}
    outputs['mass_power_objective'] = (power_coolant**2 + power_air**2 + mass**2)**0.5
    outputs['stack_length']         = results.stack_length
    outputs['stack_width']          = results.stack_width
    outputs['stack_height']         = results.stack_height
    outputs['heat_residual']        = abs(results.heat_removed - HEX.design_heat_removed)
    return outputs
