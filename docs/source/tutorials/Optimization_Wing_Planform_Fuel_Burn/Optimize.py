# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE imports
import RCAIDE
from RCAIDE.Framework.Core import Units, Data, base_vehicle
from RCAIDE.Framework.Optimization.Common import Design_Problem, evaluate_design, solve_design_problem
from RCAIDE.Library.Methods.Performance   import compute_take_off_field_length

# local file imports
import Vehicles     # defines aircraft
import Analyses     # defines analyses
import Missions     # defines flight profile

# python imports
import time
import jax

# the derivatives need double precision
jax.config.update("jax_enable_x64", True)

# ----------------------------------------------------------------------------------------------------------------------
#  Main Script
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The wing of an Embraer E190 that burns the least fuel on a 1500 nmi mission flown at a fixed cruise altitude and
    # speed, without a span wider than the gates the aircraft uses or a longer runway than the original wing needs.

    # define optimization problem
    problem = define_optimization_problem()

    # start clock
    ti = time.time()

    # each design solves the mission once; the gradients of the objective and the constraints come from the mission
    # derivative without solving it again
    solution = solve_design_problem(problem, optimizer='SLSQP', iterations=50, tolerance=1e-6)

    # stop clock
    tf           = time.time()
    elapsed_time = round((tf-ti)/60,2)
    print('Simulation Time: ' + str(elapsed_time) + ' mins')
    print('Optimizer: ' + solution.optimizer.message + ', ' + str(len(solution.history)) + ' designs evaluated')

    # write optimization outputs
    print('\nOptimal design')
    for path, value in solution.design.items():
        print(f'  {path:45s} {value:.6g}')
    print('Outputs')
    for name, value in solution.outputs.items():
        print(f'  {name:45s} {value:.6g}')
    return

# ----------------------------------------------------------------------------------------------------------------------
#   Inputs, Objective, & Constraints
# ----------------------------------------------------------------------------------------------------------------------
def define_optimization_problem():

    # the vehicle and its configurations, analyses and missions, as the tutorial files build them
    configs  = Vehicles.setup()
    analyses = Analyses.setup(configs)
    missions = Missions.setup(analyses)

    problem          = Design_Problem()
    problem.vehicle  = base_vehicle(configs.base)
    problem.missions = Data(base_mission=missions.base_mission)

    # the gradients are taken at the converged state, so the segments are solved tightly
    for segment in problem.missions.base_mission.segments.values():
        segment.state.numerics.mission_solver.tolerance = 1e-10

    # the takeoff field length, with the takeoff flaps and slats, is evaluated after the mission
    takeoff_segment       = problem.missions.base_mission.segments.takeoff_ground_run
    takeoff               = RCAIDE.Framework.Performance.Evaluation()
    takeoff.tag           = 'takeoff'
    takeoff.method        = compute_take_off_field_length
    takeoff.analyses      = takeoff_segment.analyses
    takeoff.configuration = takeoff_segment.configuration
    problem.performance.append(takeoff)

    # -------------------------------------------------------------------
    # Variables: paths to floats of the vehicle
    # -------------------------------------------------------------------
    # the wing is defined by its span, root chord and segments, so its area and aspect ratio follow these two
    #   [ path                                      , initial , lower bound , upper bound , scale ]
    problem.variables = [
        [ 'vehicle.wings.main_wing.spans.projected'  , 28.72   , 24.         , 40.         , 28.72 ],
        [ 'vehicle.wings.main_wing.chords.root'      , 6.2     , 4.5         , 8.          , 6.2   ],
    ]

    # -------------------------------------------------------------------
    # Objective and constraints, on the outputs
    # -------------------------------------------------------------------
    problem.outputs     = mission_outputs
    #   [ output, scale ]
    problem.objective   = [ 'fuel_burn', 10000. ]
    # the span stays below 36 m, the limit of aerodrome code letter C (ICAO Annex 14, Volume I, 9th edition, 2022,
    # Table 1-1), so the aircraft keeps fitting the gates it was designed for; the fuel burned fits in the tanks; and
    # the takeoff field length is no longer than that of the original wing, so the aircraft keeps its airports
    original_design      = {variable[0]: variable[1] for variable in problem.variables}
    takeoff_field_length = evaluate_design(problem, original_design, derivatives=False).outputs['takeoff_field_length']
    #   [ output                 , sense, edge                 , scale  ]
    problem.constraints = [
        [ 'fuel_margin'          , '>'  , 0.                   , 1.     ],
        [ 'span'                 , '<'  , 36.                  , 36.    ],
        [ 'takeoff_field_length' , '<'  , takeoff_field_length , 1000.  ],
    ]
    return problem

# ----------------------------------------------------------------------------------------------------------------------
#   Outputs
# ----------------------------------------------------------------------------------------------------------------------
def mission_outputs(vehicle, missions, performance):
    # array operations only (no float()), so a reverse derivative can trace this function
    segments    = missions.base_mission.segments
    fuel_burn   = segments.takeoff_ground_run.conditions.weights.vehicle.mass[0, 0] - segments.landing_roll.conditions.weights.vehicle.mass[-1, 0]
    max_fuel    = vehicle.mass_properties.max_fuel
    return {'fuel_burn':            fuel_burn,
            'fuel_margin':          (max_fuel - fuel_burn) / max_fuel,
            'span':                 vehicle.wings.main_wing.spans.projected,
            'takeoff_field_length': performance.takeoff.results.field_length[0, 0]}

if __name__ == '__main__':
    main()
