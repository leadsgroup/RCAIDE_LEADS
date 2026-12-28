# RCAIDE/Library/Methods/Powertrain/Converters/Liquid_Cooled_Wavy_Channel/design_wavy_channel.py
#
# Created:  Apr 2024, S. Shekar
# Modified: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE imports
from RCAIDE.Framework.Core import Units
from RCAIDE.Framework.Optimization.Common import Design_Problem, solve_design_problem
from RCAIDE.Library.Methods.Powertrain.Converters.Liquid_Cooled_Wavy_Channel.size_wavy_channel import size_wavy_channel

# Python package imports
from copy import deepcopy
import os
import sys

# ----------------------------------------------------------------------------------------------------------------------
#  Wavy Channel Design
# ----------------------------------------------------------------------------------------------------------------------
def design_wavy_channel(HAS, battery, single_side_contact=True, dry_mass=True,
                        solver_name='SLSQP', iterations=200, solver_sense_step=1E-4,
                        solver_tolerance=1E-3, print_iterations=False):
    """
    Sizes a liquid-cooled wavy channel for the least combined cell spacing, pumping power and mass that removes the
    design heat from a battery module.

    Parameters
    ----------
    HAS : RCAIDE.Library.Components.Powertrain.Converters.Liquid_Cooled_Wavy_Channel
        With coolant_inlet_temperature, design_battery_operating_temperature and design_heat_removed set.
    battery : battery module
        The module the channel cools.
    single_side_contact, dry_mass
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
    HAS : Liquid_Cooled_Wavy_Channel
        With its coolant flow rate, channel width, side thickness and contact angle, mass, design power draw,
        coolant outlet temperature and pressure drop, and channel area set. The cell spacing the channel needs is
        written to battery.geometric_configuration.

    Notes
    -----
    The battery pack is taken as a lumped mass.

    References
    ----------
    Zhao, C., Clarke, M., Kellermann H., Verstraete D., "Design of a Liquid Cooling System for Lithium-Ion Battery
    Packs for eVTOL Aircraft"
    """
    if HAS.coolant_inlet_temperature == None:
        raise ValueError('specify coolant inlet temperature')
    if HAS.design_battery_operating_temperature == None:
        raise ValueError('specify design battery temperature')
    if HAS.design_heat_removed == None:
        raise ValueError('specify heat generated')

    problem = wavy_channel_design_problem(HAS, battery)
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
        print("Wavy-channel desing optimization failed: ", solution.optimizer.message)
    print('\nSizing ', HAS.tag)
    print(solution.optimizer.message)

    # the design, and the channel it sizes
    designed = problem.vehicle.heat_acquisition_system
    results  = size_wavy_channel(designed, problem.vehicle)
    HAS.coolant_flow_rate          = designed.coolant_flow_rate
    HAS.channel_width              = designed.channel_width
    HAS.channel_side_thickness     = designed.channel_side_thickness
    HAS.channel_contact_angle      = designed.channel_contact_angle
    HAS.mass_properties.mass       = results.mass
    HAS.design_power_draw          = results.power_draw
    HAS.coolant_outlet_temperature = results.coolant_outlet_temperature
    HAS.coolant_pressure_drop      = results.coolant_pressure_drop
    HAS.channel_area               = results.channel_area

    # Update Battery Spacing based on Wavy Channel
    battery.geometric_configuration.parallel_spacing = results.parallel_spacing
    battery.geometric_configuration.normal_spacing   = results.normal_spacing
    return HAS


def wavy_channel_design_problem(HAS, battery):
    """
    The sizing of a wavy channel as a Design_Problem.

    Parameters
    ----------
    HAS : Liquid_Cooled_Wavy_Channel
    battery : battery module

    Returns
    -------
    problem : Design_Problem
        problem.vehicle is a copy of the battery module carrying a copy of the channel, which the design changes.
    """
    model                         = deepcopy(battery)
    model.heat_acquisition_system = deepcopy(HAS)

    problem         = Design_Problem()
    problem.vehicle = model

    channel = 'vehicle.heat_acquisition_system.'
    #   [ path                              , initial                    , lower bound      , upper bound      , scale ]
    problem.variables = [
        [ channel + 'coolant_flow_rate'     , HAS.coolant_flow_rate      , 0.05             , 2.5              , 1E-1  ],
        [ channel + 'channel_width'         , HAS.channel_width          , 0.001            , 0.01             , 1E-3  ],
        [ channel + 'channel_side_thickness', HAS.channel_side_thickness , 0.001            , 0.002            , 1E-3  ],
        [ channel + 'channel_contact_angle' , HAS.channel_contact_angle  , 48*Units.degrees , 70*Units.degrees , 1.0   ],
    ]

    # the model starts at the initial design, so every variable holds a float
    for path, initial, lower, upper, scale in problem.variables:
        model.heat_acquisition_system[path.split('.')[-1]] = float(initial)

    problem.outputs   = wavy_channel_design_outputs
    problem.objective = [ 'mass_power_objective', 10. ]
    #   [ output                  , sense, edge , scale ]
    problem.constraints = [
        [ 'heat_energy_constraint', '>'  , 0.0  , 1.0   ],
        [ 'thickness_constraint'  , '>'  , 0.0  , 1.0   ],
    ]
    return problem


def wavy_channel_design_outputs(battery, missions, performance):
    """The objective and constraints of the wavy channel design: spacing, power and mass; heat removed; wall thickness."""
    HAS     = battery.heat_acquisition_system
    results = size_wavy_channel(HAS, battery)

    # the spacing, the mass and the power are scaled for the optimizer
    spacing = (results.normal_spacing + results.parallel_spacing) * 100
    mass    = results.mass / 100
    power   = results.power_draw * 10

    outputs = {}
    outputs['mass_power_objective']   = (spacing**2 + power**2 + mass**2)**0.5
    outputs['heat_energy_constraint'] = results.heat_removed - results.heat_generated
    outputs['thickness_constraint']   = HAS.channel_width - 2 * HAS.channel_side_thickness
    return outputs
