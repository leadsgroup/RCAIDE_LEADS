# RCAIDE/Library/Methods/Powertrain/Converters/Rotor/Design/optimization_setup.py
#
# Created:  Jul 2024, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE Imports
import RCAIDE
from RCAIDE.Framework.Optimization.Common                                           import Design_Problem
from RCAIDE.Library.Methods.Powertrain.Converters.Rotor.Design.blade_geometry_setup  import blade_geometry_setup
from RCAIDE.Library.Methods.Powertrain.Converters.Rotor.Design.evaluate_rotor_design import update_blade_geometry, rotor_design_outputs

# Python package imports
import numpy as np
from copy import deepcopy

# ----------------------------------------------------------------------------------------------------------------------
#  Optimization Setup
# ----------------------------------------------------------------------------------------------------------------------
def optimization_setup(rotor, number_of_stations, print_iterations):
    """
    Sets up the blade design of a lift rotor or a prop-rotor as a Design_Problem.

    Parameters
    ----------
    rotor : RCAIDE.Library.Components.Powertrain.Converters.Rotor
        Rotor component (Lift_Rotor or Prop_Rotor) with optimization parameters
    number_of_stations : int
        Number of radial stations for blade discretization
    print_iterations : bool
        Flag to print the performance of each design

    Returns
    -------
    problem : Design_Problem
        problem.vehicle is a copy of the rotor, turned to the hover orientation, that the design changes. The rotor
        itself only gets its airfoil polars, radial stations and OEI targets (blade_geometry_setup).

    Notes
    -----
    The design variables are:
        - chord_r, chord_p, chord_q, chord_t: Parameters defining the chord distribution
        - twist_r, twist_p, twist_q, twist_t: Parameters defining the twist distribution
        - hover.design_tip_mach: Tip Mach number in hover
        - oei.design_tip_mach, oei.design_blade_pitch_command: one engine inoperative
        - cruise.design_tip_mach, cruise.design_blade_pitch_command: prop-rotors only

    Constraints ensure:
        - Thrust and power requirements are met
        - Blade taper is within reasonable bounds (0.3 to 0.9)
        - Blade twist is positive
        - Maximum sectional lift coefficient is below 0.8
        - Chord and twist distribution parameters maintain reasonable ratios

    **Major Assumptions**
        * Minimum allowable blade taper: 0.3
        * Maximum allowable blade taper: 0.9
        * Maximum sectional lift coefficient: 0.8

    See Also
    --------
    RCAIDE.Library.Methods.Powertrain.Converters.Rotor.Design.blade_geometry_setup
    RCAIDE.Library.Methods.Powertrain.Converters.Rotor.Design.evaluate_rotor_design
    """
    prop_rotor = type(rotor) == RCAIDE.Library.Components.Powertrain.Converters.Prop_Rotor
    if not (prop_rotor or type(rotor) == RCAIDE.Library.Components.Powertrain.Converters.Lift_Rotor):
        raise AssertionError('rotor must be of Lift-Rotor or Prop-Rotor class')

    # the rotor is set up for blade design (airfoil polars, radial stations, OEI targets), and the design works on a
    # copy of it turned to the hover orientation
    blade_geometry_setup(rotor, number_of_stations)
    model                          = deepcopy(rotor)
    model.orientation_euler_angles = [0.0,np.pi/2,0.0]

    problem         = Design_Problem()
    problem.vehicle = model

    # -------------------------------------------------------------------
    # Variables
    # -------------------------------------------------------------------
    R       = model.tip_radius
    tm_ll_h = model.optimization_parameters.tip_mach_range[0]
    tm_ul_h = model.optimization_parameters.tip_mach_range[1]
    tm_0_h  = (tm_ul_h + tm_ll_h)/2

    #   [ path                                    , initial  , lower bound , upper bound , scale ]
    problem.variables = [
        [ 'vehicle.chord_r'                       , 0.2*R    , 0.05*R      , 0.2*R       , 1.0   ],
        [ 'vehicle.chord_p'                       , 2.       , 0.25        , 2.0         , 1.0   ],
        [ 'vehicle.chord_q'                       , 1.       , 0.25        , 1.5         , 1.0   ],
        [ 'vehicle.chord_t'                       , 0.1*R    , 0.02*R      , 0.1*R       , 1.0   ],
        [ 'vehicle.twist_r'                       , np.pi/6  , 0.          , np.pi/4     , 1.0   ],
        [ 'vehicle.twist_p'                       , 1.       , 0.25        , 2.0         , 1.0   ],
        [ 'vehicle.twist_q'                       , 0.5      , 0.25        , 1.5         , 1.0   ],
        [ 'vehicle.twist_t'                       , np.pi/6  , 0.          , np.pi/4     , 1.0   ],
        [ 'vehicle.hover.design_tip_mach'         , tm_0_h   , tm_ll_h     , tm_ul_h     , 1.0   ],
        [ 'vehicle.oei.design_tip_mach'           , tm_0_h   , tm_ll_h     , 0.85        , 1.0   ],
        [ 'vehicle.oei.design_blade_pitch_command', 0.       , -np.pi/5    , np.pi/5     , 1.0   ],
    ]
    if prop_rotor:
        problem.variables += [
        [ 'vehicle.cruise.design_tip_mach'         , tm_ll_h  , tm_ll_h     , tm_ul_h     , 1.0   ],
        [ 'vehicle.cruise.design_blade_pitch_command', np.pi/8, -np.pi/5    , np.pi/5     , 1.0   ],
        ]

    # the model starts at the initial design, so every variable holds a float
    for path, initial, lower, upper, scale in problem.variables:
        keys = path.split('.')[1:]
        node = model
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = float(initial)

    # -------------------------------------------------------------------
    # Objective and constraints
    # -------------------------------------------------------------------
    problem.update_vehicle = update_blade_geometry
    problem.outputs        = lambda rotor, missions: rotor_design_outputs(rotor, print_iterations)
    problem.objective      = [ 'objective', 1.0 ]
    #   [ output                          , sense, edge , scale ]
    problem.constraints = [
        [ 'hover_thrust_power_residual'   , '<'  , 1E-3 , 1.0   ],
        [ 'blade_taper_constraint'        , '>'  , 0.3  , 1.0   ],
        [ 'blade_taper_constraint'        , '<'  , 0.9  , 1.0   ],
        [ 'blade_twist_constraint'        , '>'  , 0.0  , 1.0   ],
        [ 'max_sectional_cl_hover'        , '<'  , 0.8  , 1.0   ],
        [ 'chord_p_to_q_ratio'            , '>'  , 0.5  , 1.0   ],
        [ 'twist_p_to_q_ratio'            , '>'  , 0.5  , 1.0   ],
        [ 'oei_thrust_power_residual'     , '<'  , 1E-3 , 1.0   ],
    ]
    if prop_rotor:
        problem.constraints += [
        [ 'cruise_thrust_power_residual'  , '<'  , 1E-3 , 1.0   ],
        [ 'max_sectional_cl_cruise'       , '<'  , 0.8  , 1.0   ],
        ]
    return problem
