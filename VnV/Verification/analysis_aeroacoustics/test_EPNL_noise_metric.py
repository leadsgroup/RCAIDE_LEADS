# test_EPNL_noise_metric.py
#
# Created: Dec 2026, M. Clarke

# References:
# [1]: 14 CFR Part 36, Appendix A, Section A36.4.5, duration correction.

""" Verification of EPNL_noise_metric against the half-second summation form of A36.4.5.4 and against the
closed-form duration integral of a triangular noise time history.
"""

# ----------------------------------------------------------------------
#   Imports
# ----------------------------------------------------------------------
from RCAIDE.Library.Methods.Aeroacoustics.Metrics.EPNL_noise_metric import EPNL_noise_metric

import numpy as np


# ----------------------------------------------------------------------
#   Main
# ----------------------------------------------------------------------
def main():
    check_half_second_form()
    check_closed_form_integral()
    check_window_at_start_of_record()
    check_flyover_sampling()
    return


def triangle_history(time, peak=100.0, slope=1.0):
    # PNLT rising and falling at slope dB/s around t = 0, on a 1 x 1 microphone grid
    return (peak - slope * np.abs(time))[:, None, None]


def check_half_second_form():
    # with 0.5 s samples EPNL = 10 log(sum antilog(PNLT/10)) + 10 log(0.5/10) over the 10 dB down window [1]
    time  = np.arange(-20.0, 20.0 + 0.25, 0.5)
    PNLT  = triangle_history(time)
    in_10 = PNLT[:, 0, 0] >= PNLT.max() - 10
    truth = 10 * np.log10(np.sum(10 ** (PNLT[in_10, 0, 0] / 10))) + 10 * np.log10(0.5 / 10)
    EPNL  = EPNL_noise_metric(PNLT, time)[0, 0]
    print('Half-second form: ', EPNL, ' truth: ', truth)
    assert np.abs(EPNL - truth) < 1e-10
    return


def check_closed_form_integral():
    # integral of antilog(PNLT/10) over the 10 dB down window of a triangle, divided by T = 10 s [1]
    peak, slope = 100.0, 1.0
    energy = 2 * 10 ** (peak / 10) * (10 / (slope * np.log(10))) * (1 - 10 ** (-1))
    truth  = 10 * np.log10(energy / 10)

    # the result must not depend on the sampling, including uneven spacing
    uniform_fine = np.linspace(-20.0, 20.0, 1601)
    uneven       = np.sort(np.concatenate((np.linspace(-20.0, 0.0, 300), np.linspace(0.0, 20.0, 1200)[1:])))
    for time in [uniform_fine, uneven]:
        EPNL = EPNL_noise_metric(triangle_history(time, peak, slope), time)[0, 0]
        print('Closed form: ', EPNL, ' truth: ', truth)
        assert np.abs(EPNL - truth) < 0.05
    return


def check_window_at_start_of_record():
    # a record that starts inside the 10 dB down window sums from its first sample, with no wrap to the end
    time  = np.arange(0.0, 20.0 + 0.25, 0.5)
    PNLT  = triangle_history(time - 2.0)
    in_10 = PNLT[:, 0, 0] >= PNLT.max() - 10
    truth = 10 * np.log10(np.sum(10 ** (PNLT[in_10, 0, 0] / 10))) + 10 * np.log10(0.5 / 10)
    EPNL  = EPNL_noise_metric(PNLT, time)[0, 0]
    print('Window at start: ', EPNL, ' truth: ', truth)
    assert np.abs(EPNL - truth) < 1e-10
    return


def check_flyover_sampling():
    # point source flyover with spherical spreading; coarse samples like RCAIDE's must match the A36.4.5.4
    # half-second computation of the same history [1]
    def flyover(t, L1=130.0, h=300.0, V=80.0):
        return L1 - 20 * np.log10(np.sqrt(h**2 + (V * t)**2))

    t_half = np.arange(-60.0, 60.0 + 1e-9, 0.5)
    P_half = flyover(t_half)
    in_10  = P_half >= P_half.max() - 10
    truth  = 10 * np.log10(np.sum(10 ** (P_half[in_10] / 10))) + 10 * np.log10(0.5 / 10)

    for dt in [1.0, 1.7, 3.0]:
        time = np.arange(-60.0, 60.0 + 1e-9, dt)
        EPNL = EPNL_noise_metric(flyover(time)[:, None, None], time)[0, 0]
        print('Flyover sampled at', dt, 's: ', EPNL, ' truth: ', truth)
        assert np.abs(EPNL - truth) < 0.1
    return


if __name__ == '__main__':
    main()
