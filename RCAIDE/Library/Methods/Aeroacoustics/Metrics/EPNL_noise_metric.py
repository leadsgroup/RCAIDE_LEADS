# RCAIDE/Methods/Aeroacoustics/Metrics/EPNL_noise_metric.py
#
#
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# Python package imports
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  EPNL_noise_metric
# ----------------------------------------------------------------------------------------------------------------------
def EPNL_noise_metric(PNLT, time, normalizing_time = 10.0, dB_down = 10.0):
    """Computes the effective perceived noise level from a time history of tone-corrected perceived noise level.

    Parameters
    ----------
    PNLT : ndarray, shape (n_time, n_mic_x, n_mic_y)
        Tone-corrected perceived noise level at each time and microphone [PNdB].
    time : ndarray, shape (n_time,)
        Increasing sample times [s]; the spacing need not be uniform.
    normalizing_time : float
        Normalizing time constant T [s], A36.4.5.4.
    dB_down : float
        Level below PNLTM that bounds the duration, A36.4.5.1.

    Returns
    -------
    EPNL : ndarray, shape (n_mic_x, n_mic_y)
        Effective perceived noise level [EPNdB].

    Notes
    -----
    EPNL = PNLTM + D with D = 10 log[(1/T) sum PNLT_k antilog(PNLT_k/10) dt_k] - PNLTM, summed from the first to the
    last sample at or above PNLTM - dB_down (A36.4.5.2, A36.4.5.5). Each sample is weighted by its own time step, so
    with 0.5 s samples and T = 10 s this is the A36.4.5.4 form with the -13 dB constant.

    References
    ----------
    [1] 14 CFR Part 36, Appendix A, Section A36.4.
    """
    PNLTM     = np.max(PNLT, axis=0)
    dt        = np.gradient(time)

    # first and last sample of each microphone at or above PNLTM - dB_down
    above     = PNLT >= (PNLTM - dB_down)[None, :, :]
    n_time    = PNLT.shape[0]
    first     = np.argmax(above, axis=0)
    last      = n_time - 1 - np.argmax(above[::-1], axis=0)
    k         = np.arange(n_time)[:, None, None]
    in_window = (k >= first[None, :, :]) & (k <= last[None, :, :])

    energy    = np.sum(np.where(in_window, 10 ** (PNLT / 10) * dt[:, None, None], 0.0), axis=0)
    D         = 10 * np.log10(energy / normalizing_time) - PNLTM
    EPNL      = PNLTM + D
    return EPNL
