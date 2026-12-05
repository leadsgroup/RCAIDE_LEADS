# RCAIDE/Library/Methods/Performance/compute_noise_certification_metrics.py
#
#
# Created:  Jul 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE imports
from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Methods.Aeroacoustics.Common import post_process_noise_data
from RCAIDE.Library.Methods.Aeroacoustics.Common.background_noise import background_noise

# Package imports
import numpy as np
from scipy.interpolate import RegularGridInterpolator

# ----------------------------------------------------------------------
#  Compute Aircraft Noise Certification Data
# ----------------------------------------------------------------------
def compute_noise_certification_metrics(approach_mission                 = None,
                                        takeoff_mission                  = None,
                                        microphone_x_resolution          = 21,
                                        microphone_y_resolution          = 11,
                                        noise_times_steps                = 81,
                                        number_of_microphone_in_stencil  = 1800,
                                        approach_distance_from_threshold = 2000.0,
                                        aim_point_distance_from_threshold= 300.0,
                                        flyover_distance_from_roll_start = 6500.0,
                                        lateral_distance_from_centerline = 450.0):
    """Computes the EPNL at the approach, flyover and lateral certification points of 14 CFR Part 36 Appendix B,
    and the maximum A-weighted noise contours of the approach, the takeoff and the two combined.

    Parameters
    ----------
    approach_mission : Mission
        Approach to the runway; it must descend to the ground along a straight glide path, flown in +x.
    takeoff_mission : Mission
        Takeoff from the start of the ground roll at x = 0, flown in +x.
    microphone_x_resolution, microphone_y_resolution : int
        Number of microphones along and across the flight path.
    noise_times_steps : int
        Number of noise evaluation times per segment.
    number_of_microphone_in_stencil : int
        Number of microphones evaluated per time step.
    approach_distance_from_threshold : float
        Approach point distance before the runway threshold [m], B36.3(c).
    aim_point_distance_from_threshold : float
        Distance beyond the threshold where the descent path meets the runway [m], B36.3(c).
    flyover_distance_from_roll_start : float
        Flyover point distance from the start of the takeoff roll [m], B36.3(b).
    lateral_distance_from_centerline : float
        Distance of the lateral line from the runway centerline [m], B36.3(a)(1).

    Returns
    -------
    noise_data : Data
        Certification EPNL (approach_noise_2000m, flyover_noise_6500m, sideline_noise_450m) and the contours.
        All positions are in a runway frame with the threshold and the start of the takeoff roll at x = 0.

    Notes
    -----
    The aim point is where the final approach track, extended in a straight line, reaches the ground. The approach
    point is aim_point_distance_from_threshold + approach_distance_from_threshold before it, which on a 3 degree
    path is 120 m below the aircraft as B36.3(c) states. The lateral EPNL is the maximum along the lateral line
    during the takeoff only, B36.3(a)(1).

    References
    ----------
    [1] 14 CFR Part 36, Appendix B, Sections B36.3 and B36.7.
    """

    # set the microphone grid of each mission in its own frame
    for segment in approach_mission.segments:
        if segment.analyses.aeroacoustics == None:
            raise AssertionError('Noise analysis not specifed!')
        noise_analysis = segment.analyses.aeroacoustics
        noise_analysis.settings.microphone_x_resolution         = microphone_x_resolution
        noise_analysis.settings.microphone_y_resolution         = microphone_y_resolution
        noise_analysis.settings.noise_times_steps               = noise_times_steps
        noise_analysis.settings.number_of_microphone_in_stencil = number_of_microphone_in_stencil
        noise_analysis.settings.microphone_min_y                = 1E-6
        noise_analysis.settings.microphone_max_y                = 1800
        noise_analysis.settings.microphone_min_x                = 1E-6
        noise_analysis.settings.microphone_max_x                = 8000

    for segment in takeoff_mission.segments:
        if segment.analyses.aeroacoustics == None:
            raise AssertionError('Acoustics analysis not specifed!')
        noise_analysis = segment.analyses.aeroacoustics
        noise_analysis.settings.microphone_x_resolution         = microphone_x_resolution
        noise_analysis.settings.microphone_y_resolution         = microphone_y_resolution
        noise_analysis.settings.noise_times_steps               = noise_times_steps
        noise_analysis.settings.number_of_microphone_in_stencil = number_of_microphone_in_stencil
        noise_analysis.settings.microphone_min_y                = 1E-6
        noise_analysis.settings.microphone_max_y                = 1800
        noise_analysis.settings.microphone_min_x                = -2000 + 1E-6
        noise_analysis.settings.microphone_max_x                = 8000

    # evaluate both missions
    approach_results = approach_mission.evaluate()
    takeoff_results  = takeoff_mission.evaluate()

    # post process noise data
    approach_noise_data = post_process_noise_data(approach_results, compute_EPNL=True)
    takeoff_noise_data  = post_process_noise_data(takeoff_results, compute_EPNL=True)

    # aim point: the last two approach track points extended in a straight line to the ground
    approach_x        = approach_noise_data.aircraft_position[:, 0]
    approach_h        = -approach_noise_data.aircraft_position[:, 2]
    glide_slope       = (approach_h[-2] - approach_h[-1]) / (approach_x[-1] - approach_x[-2])
    aim_point_x       = approach_x[-1] + approach_h[-1] / glide_slope
    threshold_x       = aim_point_x - aim_point_distance_from_threshold

    # shift the approach into the runway frame, threshold at x = 0
    approach_pos             = approach_noise_data.aircraft_position.copy()
    approach_pos[:, 0]      -= threshold_x
    approach_mic_locs        = approach_noise_data.microphone_locations.copy()
    approach_mic_locs[:,:,0]-= threshold_x
    approach_mic_x           = approach_mic_locs[:, 0, 0]
    approach_mic_y           = approach_mic_locs[0, :, 1]
    if not (approach_mic_x[0] <= -approach_distance_from_threshold <= approach_mic_x[-1]):
        raise ValueError('Approach point lies outside the approach microphone grid; check the approach start altitude.')

    takeoff_mic_locs = takeoff_noise_data.microphone_locations
    takeoff_mic_x    = takeoff_mic_locs[:, 0, 0]
    takeoff_mic_y    = takeoff_mic_locs[0, :, 1]

    # certification points, each from its own mission on its own microphone grid
    approach_EPNL = np.interp(-approach_distance_from_threshold, approach_mic_x, approach_noise_data.EPNL[:, 0])
    flyover_EPNL  = np.interp(flyover_distance_from_roll_start, takeoff_mic_x, takeoff_noise_data.EPNL[:, 0])
    lateral_EPNL  = np.max([np.interp(lateral_distance_from_centerline, takeoff_mic_y, takeoff_noise_data.EPNL[i, :]) for i in range(len(takeoff_mic_x))])

    # combined contour on the takeoff grid, with the approach resampled onto it
    approach_SPL_dBA_max = np.max(approach_noise_data.SPL_dBA, axis=0)
    takeoff_SPL_dBA_max  = np.max(takeoff_noise_data.SPL_dBA, axis=0)
    approach_surrogate   = RegularGridInterpolator((approach_mic_x, approach_mic_y), approach_SPL_dBA_max, bounds_error=False, fill_value=background_noise())
    approach_on_takeoff  = approach_surrogate(takeoff_mic_locs[:, :, 0:2].reshape(-1, 2)).reshape(takeoff_SPL_dBA_max.shape)
    cert_SPL_dBA_max     = np.maximum(approach_on_takeoff, takeoff_SPL_dBA_max)

    noise_data = Data(
        certification_SPL_dBA_max          = cert_SPL_dBA_max,
        certification_trajectory           = np.concatenate((approach_pos, takeoff_noise_data.aircraft_position), axis=0),
        certification_microphone_locations = takeoff_mic_locs,

        approach_SPL_dBA_max               = approach_SPL_dBA_max,
        approach_SPL_dBA                   = approach_noise_data.SPL_dBA,
        approach_time                      = approach_noise_data.time,
        approach_trajectory                = approach_pos,
        approach_microphone_locations      = approach_mic_locs,

        takeoff_SPL_dBA_max                = takeoff_SPL_dBA_max,
        takeoff_SPL_dBA                    = takeoff_noise_data.SPL_dBA,
        takeoff_time                       = takeoff_noise_data.time,
        takeoff_trajectory                 = takeoff_noise_data.aircraft_position,
        takeoff_microphone_locations       = takeoff_mic_locs,
    )

    print('Certification Noise')
    print('-----------------------------------------------')
    print('2000 m  Approach Noise   :', round(approach_EPNL, 2))
    print('6500 m  Flyover Noise    :', round(flyover_EPNL, 2))
    print('450  m  Sideline Noise   :', round(lateral_EPNL, 2))

    noise_data.approach_noise_2000m = approach_EPNL
    noise_data.flyover_noise_6500m  = flyover_EPNL
    noise_data.sideline_noise_450m  = lateral_EPNL

    return noise_data
