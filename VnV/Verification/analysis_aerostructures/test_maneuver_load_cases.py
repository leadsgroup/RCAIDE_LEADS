# VnV/Verification/analysis_aerostructures/test_maneuver_load_cases.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                       import Data, Units
from RCAIDE.Library.Methods.Aerostructures.Common.compute_maneuver_load_cases    import compute_maneuver_load_cases
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    check_corners_of_the_envelope()
    check_positive_limit_load_factor()
    print('test_maneuver_load_cases passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def build_vehicle(max_takeoff):
    vehicle                             = RCAIDE.Vehicle()
    vehicle.reference_area              = 60.0
    vehicle.mass_properties.max_takeoff = max_takeoff
    return vehicle

# ----------------------------------------------------------------------------------------------------------------------
#  Tests
# ----------------------------------------------------------------------------------------------------------------------
def check_corners_of_the_envelope():
    # three corners for each mass state: the positive limit load factor at the maneuvering and dive speeds and the
    # negative one at the design cruise speed. A speed of 100 m/s equivalent is a dynamic pressure of 6,125 Pa, and
    # a 20,000 kg aircraft at 2.5 g on 60 m^2 then needs a lift coefficient of 2.5 * 20,000 * 9.80665 / (6,125 * 60).
    vehicle = build_vehicle(20000.0)
    states  = [Data(tag='full', mass=20000.0, fuel_masses={'tank': 1500.0}), Data(tag='empty', mass=18500.0, fuel_masses={'tank': 0.0})]
    cases   = compute_maneuver_load_cases(vehicle, 100.0, 125.0, 160.0, states, positive_limit_load=2.5)
    assert len(cases) == 6
    assert [c.load_factor for c in cases[:3]] == [2.5, 2.5, -1.0]
    assert [c.equivalent_airspeed for c in cases[:3]] == [100.0, 160.0, 125.0]
    assert [c.mass_state for c in cases] == ['full'] * 3 + ['empty'] * 3

    first = cases[0]
    assert abs(first.dynamic_pressure - 6125.0) < 1e-9
    assert abs(first.lift_coefficient - 2.5 * 20000.0 * 9.80665 / (6125.0 * 60.0)) < 1e-12
    assert abs(first.mach_number - 100.0 / 340.294) < 1e-12
    assert first.fuel_masses == {'tank': 1500.0} and cases[3].fuel_masses == {'tank': 0.0}

    # the negative case carries a negative lift, and the lighter state needs less lift
    assert cases[2].lift_coefficient < 0.0
    assert abs(cases[3].lift_coefficient / first.lift_coefficient - 18500.0 / 20000.0) < 1e-12
    return


def check_positive_limit_load_factor():
    # 14 CFR 25.337(b): 2.1 + 24,000 / (W + 10,000) with W in pounds, not less than 2.5 and not more than 3.8.
    # At 5,000 lb the formula gives 3.70; at 10,000 lb, 3.30; above 50,000 lb it is below 2.5; below 4,118 lb it is above 3.8.
    state = [Data(tag='only', mass=1000.0, fuel_masses={})]
    for weight_lb, expected in [(2000.0, 3.8), (5000.0, 3.7), (10000.0, 3.3), (50000.0, 2.5), (500000.0, 2.5)]:
        vehicle = build_vehicle(weight_lb * Units.lb)
        cases   = compute_maneuver_load_cases(vehicle, 100.0, 125.0, 160.0, state)
        assert abs(cases[0].load_factor - expected) < 1e-9, (weight_lb, cases[0].load_factor, expected)
        assert cases[2].load_factor == -1.0
    return


if __name__ == '__main__':
    main()
