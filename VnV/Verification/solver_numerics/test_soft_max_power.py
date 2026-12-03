# VnV/Verification/solver_numerics/test_soft_max_power.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Mission.Solver.solver import segment_soft_max_power

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The peak power objective of a segment is a smooth maximum of the propulsive power at its control points.
    # It is checked against the exact maximum, which it must not understate and may exceed by at most
    # log(points) times the spread over the sharpness, and for continuity as a constant power starts to vary.
    check_bounds_the_peak()
    check_constant_power()
    check_continuous_from_constant_power()
    print('test_soft_max_power passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_bounds_the_peak(sharpness=30.0):
    random = np.random.default_rng(0)
    for scale in (1e2, 1e5, 1e7):
        power  = scale * (1. + random.random(16))
        value  = segment_soft_max_power(segment_with(power), sharpness)
        spread = (np.var(power) + 1e-6 * (np.mean(power)**2 + 1.))**0.5
        assert np.max(power) <= value <= np.max(power) + np.log(16) * spread / sharpness, f"{value} against a peak of {np.max(power)}"
    print('  the smooth maximum lies between the peak and the peak plus log(points) spread / sharpness')
    return


def check_constant_power(sharpness=30.0):
    for level in (0., 2.4e5):
        value    = segment_soft_max_power(segment_with(level * np.ones(16)), sharpness)
        spread   = 1e-3 * (level**2 + 1.)**0.5
        expected = level + np.log(16) * spread / sharpness
        assert np.isfinite(value) and np.isclose(value, expected, rtol=1e-12, atol=1e-12), f"{value} against {expected} at a constant {level} W"
    print('  a constant power gives the power plus log(points) floor / sharpness, also at zero power')
    return


def check_continuous_from_constant_power():
    # a variation of one part in 1e9 of a constant power must move the objective by about as little
    level    = 2.4e5
    constant = segment_soft_max_power(segment_with(level * np.ones(16)))
    power    = level * np.ones(16)
    power[7] = level * (1. + 1e-9)
    varied   = segment_soft_max_power(segment_with(power))
    assert abs(varied - constant) <= 1e-6 * level, f"the objective jumps by {varied - constant} W as a constant power starts to vary"
    print(f"  a variation of 1e-9 of a constant power moves the objective by {abs(varied - constant) / level:.1e} of the power")
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Segment
# ----------------------------------------------------------------------------------------------------------------------
def segment_with(power):
    segment = Data()
    segment.state = Data()
    segment.state.conditions = Data()
    segment.state.conditions.energy = Data()
    segment.state.conditions.energy.outputs = Data()
    segment.state.conditions.energy.outputs.power = Data()
    segment.state.conditions.energy.outputs.power.propulsive = np.reshape(np.asarray(power, dtype=float), (-1, 1))
    return segment


if __name__ == '__main__':
    main()
