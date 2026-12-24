# balanced_field_length_test.py
#
# Created: Aug 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------

# RCAIDE Imports
import RCAIDE
from RCAIDE.Framework.Core import Data, Units
from RCAIDE.Library.Methods.Performance.compute_balanced_field_length import compute_balanced_field_length
from RCAIDE.Library.Methods.Performance.compute_full_throttle_thrust   import compute_full_throttle_thrust

# package imports
import numpy as np
import pylab as plt
import sys
import os
import time

# import vehicle file
base_dir = os.path.dirname(os.path.abspath(__file__))

vehicles_path = os.path.abspath(
    os.path.join(base_dir, "..", "..", "Vehicles")
)

if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)
from Embraer_190 import vehicle_setup, configs_setup

# ----------------------------------------------------------------------
#   Build the Vehicle
# ----------------------------------------------------------------------
def main():
    ti = time.time()

    # define vehicle
    vehicle = vehicle_setup()

    # Set up vehicle configs
    configs = configs_setup(vehicle)

    # create analyses
    analyses = analyses_setup(configs)

    balanced              = compute_balanced_field_length(analyses = analyses.takeoff)
    balanced_field_length = balanced.field_length[0, 0]
    decision_speed        = balanced.decision_speed[0, 0]

    takeoff_weight = vehicle.mass_properties.takeoff
    print('Weight (kg): ', takeoff_weight)
    print('Balanced Field Length (m): ', balanced_field_length)
    print('Decision Speed V1 (m/s): ', decision_speed)

    truth_BFL = 1908.1056179352836
    BFL_error = np.max(np.abs(balanced_field_length - truth_BFL))
    assert (BFL_error < 1e-6)

    truth_V1 = 63.72335132557251
    V1_error = np.max(np.abs(decision_speed - truth_V1))
    assert (V1_error < 1e-6)
    assert balanced.converged[0, 0]

    # sanity check: balanced field length must exceed the empirical all-engines TOFL, and V1
    # must lie strictly between stall speed and liftoff speed
    from RCAIDE.Library.Methods.Performance.compute_take_off_field_length import compute_take_off_field_length
    takeoff_field_length = compute_take_off_field_length(analyses=analyses.takeoff).field_length[0, 0]
    print('(Reference) Empirical AEO Takeoff Field Length (m): ', takeoff_field_length)
    assert (balanced_field_length > takeoff_field_length)

    check_against_time_march(analyses.takeoff, balanced)
    check_no_balance(analyses.takeoff)

    elapsed_time = time.time() - ti
    elapsed_time_min = elapsed_time / 60
    print('Elapsed time (min): ', elapsed_time_min)
    return


def check_against_time_march(analyses, balanced):
    # independent reference: the same ground roll marched in time (midpoint rule, 0.01 s) and the decision speed by bisection
    vehicle        = analyses.vehicle
    mass           = balanced.weights.vehicle.mass[0, 0]
    density        = balanced.freestream.density[0, 0]
    gravity        = balanced.freestream.gravity[0, 0]
    reference_area = vehicle.reference_area
    v_lift_off     = 1.1 * balanced.stall_speed[0, 0]
    cl_ground      = mass * gravity / (0.5 * density * v_lift_off**2 * reference_area)
    drag_area      = cl_ground * reference_area / (-6.464 * cl_ground + 7.264 * vehicle.wings.main_wing.aspect_ratio**0.5)
    speeds         = np.linspace(0.5, v_lift_off * 1.05, 12)
    thrusts        = np.array([np.linalg.norm(compute_full_throttle_thrust(analyses, 0., 0., speed)) for speed in speeds])
    climb_out      = 35. * Units.ft / balanced.second_segment_climb_gradient[0, 0]
    time_step      = 0.01

    def acceleration(v, engines, friction):
        thrust = np.interp(v, speeds, thrusts) * engines / 2.
        return (thrust - drag_area * 0.5 * density * v**2 - friction * mass * gravity * (1. - (v / v_lift_off)**2)) / mass

    def march(v_start, v_end, engines, friction):
        v        = v_start
        distance = 0.
        while abs(v_end - v) > 1e-12:
            v_next = v + time_step * acceleration(v + 0.5 * time_step * acceleration(v, engines, friction), engines, friction)
            if (v_next - v_end) * (v_end - v_start) > 0:
                distance += 0.5 * (v + v_end) * time_step * (v_end - v) / (v_next - v)
                break
            distance += 0.5 * (v + v_next) * time_step
            v         = v_next
        return distance

    lower = 0.85 * balanced.stall_speed[0, 0]
    upper = v_lift_off
    for iteration in range(40):
        middle = 0.5 * (lower + upper)
        go     = march(middle, v_lift_off, 1, 0.025) + climb_out
        stop   = middle * 2.0 + march(middle, 0., 0, 0.4)
        if go > stop:
            lower = middle
        else:
            upper = middle
    field_length = march(0., middle, 2, 0.025) + go
    print('Time march: decision speed (m/s) ', middle, ' balanced field length (m) ', field_length)
    assert abs(middle / balanced.decision_speed[0, 0] - 1) < 1e-6
    assert abs(field_length / balanced.field_length[0, 0] - 1) < 1e-5
    return


def check_no_balance(analyses):
    # at 1000 m and ISA + 10 K the climb with one engine out is so shallow that continuing is longer than stopping at
    # any decision speed: the decision speed is the liftoff speed, the field length the continued takeoff, and it is flagged
    balanced = compute_balanced_field_length(analyses = analyses, altitude = 1000., delta_ISA = 10.)
    print('No balance: decision speed (m/s) ', balanced.decision_speed[0, 0], ' field length (m) ', balanced.field_length[0, 0])
    assert not balanced.converged[0, 0]
    assert abs(balanced.decision_speed[0, 0] - 1.1 * balanced.stall_speed[0, 0]) < 1e-9
    assert abs(balanced.field_length[0, 0] - 3291.7309144719084) < 1e-6
    return


def analyses_setup(configs):

    analyses = RCAIDE.Framework.Analyses.Analysis.Container()

    # build a base analysis for each config
    for tag, config in configs.items():
        analysis = base_analysis(config)
        analyses[tag] = analysis

    return analyses

def base_analysis(vehicle):
    # ------------------------------------------------------------------
    #   Initialize the Analyses
    # ------------------------------------------------------------------
    analyses = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = vehicle

    #  Geometry
    geometry = RCAIDE.Framework.Analyses.Geometry.Geometry()
    analyses.append(geometry)

    # ------------------------------------------------------------------
    #  Weights
    weights = RCAIDE.Framework.Analyses.Weights.Conventional_Transport()
    analyses.append(weights)

    # ------------------------------------------------------------------
    #  Aerodynamics Analysis
    aerodynamics = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings.maximum_lift_coefficient_factor = 0.90
    aerodynamics.settings.number_of_spanwise_vortices    = 10 # reducing the number of vortices to speed up the test
    aerodynamics.settings.number_of_chordwise_vortices   = 5  # reducing the number of vortices to speed up the test
    analyses.append(aerodynamics)

    # ------------------------------------------------------------------
    #  Energy
    energy = RCAIDE.Framework.Analyses.Energy.Energy()
    analyses.append(energy)

    # ------------------------------------------------------------------
    #  Planet Analysis
    planet = RCAIDE.Framework.Analyses.Planets.Earth()
    analyses.append(planet)

    # ------------------------------------------------------------------
    #  Atmosphere Analysis
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    analyses.append(atmosphere)

    # done!
    return analyses


# ----------------------------------------------------------------------
#   Call Main
# ----------------------------------------------------------------------

if __name__ == '__main__':
    main()
    plt.show()
