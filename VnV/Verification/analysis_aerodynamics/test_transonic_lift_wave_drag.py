# VnV/Verification/analysis_aerodynamics/test_transonic_lift_wave_drag.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Methods.Aerodynamics.Common.Drag.compressibility_drag import transonic_lift_wave_drag

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # Wave drag of one spanwise strip that covers the whole reference area. The pressure ahead of the shock comes
    # from the strip's lift coefficient, the Mach number ahead of the shock from that pressure, and the drag from
    # Lock's shock drag formula, which is derived for a Mach number ahead of the shock above one. So a strip whose
    # Mach number ahead of the shock is below one has no wave drag, at any lift coefficient, and the wave drag
    # starts from zero where that Mach number passes one.
    check_no_wave_drag_in_subsonic_flow()
    check_wave_drag_where_the_flow_is_supersonic()
    check_wave_drag_starts_from_zero()
    check_against_the_formula()
    check_against_the_strip_integral()
    print('test_transonic_lift_wave_drag passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_no_wave_drag_in_subsonic_flow():
    for mach, lift_coefficient in ((0.60, 0.35), (0.60, 0.65), (0.70, 0.35)):
        ahead = mach_ahead_of_shock(mach, lift_coefficient)
        drag  = strip_wave_drag(mach, lift_coefficient)
        assert ahead < 1. and drag == 0., f"Mach {mach}, CL {lift_coefficient}: wave drag {drag} with Mach {ahead} ahead of the shock"
    print('  no wave drag where the Mach number ahead of the shock is below one')
    return


def check_wave_drag_where_the_flow_is_supersonic():
    # the second case has a pressure coefficient above -0.6, the threshold the method once used
    for mach, lift_coefficient in ((0.80, 0.50), (0.90, 0.25)):
        ahead = mach_ahead_of_shock(mach, lift_coefficient)
        drag  = strip_wave_drag(mach, lift_coefficient)
        assert ahead > 1. and drag > 0., f"Mach {mach}, CL {lift_coefficient}: wave drag {drag} with Mach {ahead} ahead of the shock"
        print(f"  Mach {mach:.2f}, lift coefficient {lift_coefficient:.2f}: Mach {ahead:.3f} ahead of the shock, wave drag {1e4 * drag:.3f} counts")
    return


def check_wave_drag_starts_from_zero():
    # across the Mach number at which the flow ahead of the shock turns supersonic, the wave drag rises from zero without a step
    lift_coefficient = 0.5
    mach             = np.linspace(0.60, 0.80, 2001)
    drag             = np.array([strip_wave_drag(m, lift_coefficient) for m in mach])
    onset            = int(np.argmax(drag > 0.))
    assert drag[onset - 1] == 0. and 0. < drag[onset] < 1e-12, f"wave drag starts at {drag[onset]} at Mach {mach[onset]}"
    assert np.all(np.diff(drag[onset:]) > 0.), "wave drag does not rise with Mach number after its onset"
    print(f"  at lift coefficient {lift_coefficient}, the wave drag starts from zero at Mach {mach[onset]:.4f} (Mach {mach_ahead_of_shock(mach[onset], lift_coefficient):.4f} ahead of the shock)")
    return

def check_against_the_formula(sweep=25. * np.pi / 180., curvature=0.23):
    # Lock's shock drag written out here (Lock, The Aeronautical Journal 90, 1986): the freestream factor
    # (2/1.4) ((1 + 0.2 M^2)/M)^3 of Eq. (12a), which with the polynomial of Eq. (13a) gives the constant 0.243 of
    # Eq. (16), and the swept wing form of Eq. (22), cos^4 of the sweep at the Mach number normal to it. Eq. (16)
    # as printed lacks the square on the freestream Mach number; Eq. (12a) and the values of Figure 1 have it.
    for mach, lift_coefficient in ((0.75, 0.65), (0.80, 0.50), (0.85, 0.35)):
        ahead    = mach_ahead_of_shock(mach, lift_coefficient, sweep)
        normal   = mach * np.cos(sweep)
        expected = (0.243 * np.cos(sweep)**4 / curvature * ((1. + 0.2 * normal**2) / normal)**3
                    * (ahead - 1.)**4 * (2. - ahead) / (ahead * (1. + 0.2 * ahead**2)))
        drag     = strip_wave_drag(mach, lift_coefficient, sweep)
        assert abs(drag - expected) <= 1e-12 * expected, f"Mach {mach}, CL {lift_coefficient}: wave drag {drag} against {expected}"
    print('  the wave drag equals the formula with the freestream factor ((1 + 0.2 M^2)/M)^3')
    return


def check_against_the_strip_integral(sweep=25. * np.pi / 180., curvature=0.23, semi_span=10., root_chord=4., tip_chord=1., strips=40, mach=0.80):
    # Lock's Eq. (24) for the whole wing, written out here over one half of a tapered wing with a lift coefficient
    # that falls toward the tip: the integral over eta = y/s of (c/c_bar) C_Dw, with s the semi-span and
    # c_bar = S/(2s) the mean chord. The method is given the strips of both halves.
    eta              = (np.arange(strips) + 0.5) / strips
    chord            = root_chord + (tip_chord - root_chord) * eta
    lift_coefficient = 0.65 - 0.25 * eta
    reference_area   = (root_chord + tip_chord) * semi_span
    mean_chord       = reference_area / (2. * semi_span)
    normal           = mach * np.cos(sweep)
    ahead            = np.array([mach_ahead_of_shock(mach, cl, sweep) for cl in lift_coefficient])
    local            = (0.243 * np.cos(sweep)**4 / curvature * ((1. + 0.2 * normal**2) / normal)**3
                        * (ahead - 1.)**4 * (2. - ahead) / (ahead * (1. + 0.2 * ahead**2)))
    assert np.all(ahead > 1.), "a strip of the check has no shock"
    expected         = np.sum(chord / mean_chord * local) / strips

    # the same strips on the left and the right half
    conditions = Data()
    conditions.freestream   = Data(mach_number=np.array([[mach]]))
    conditions.aerodynamics = Data(coefficients=Data(lift=Data(spanwise=np.tile(lift_coefficient, 2)[None, :])))
    lattice    = Data(strip_chord_lengths=np.tile(chord, 2)[None, :], leading_edge_sweeps=np.tile(np.full(strips, sweep), 2)[None, :], chord_widths=np.tile(np.full(strips, semi_span / strips), 2)[None, :])
    geometry   = Data(reference_area=reference_area, wings=Data(main_wing=Data(areas=Data(projected=reference_area))))
    drag       = float(transonic_lift_wave_drag(conditions, lattice, geometry)[0, 0])
    assert abs(drag - expected) <= 1e-12 * expected, f"wave drag of the wing {drag} against {expected} from the strip integral"
    print(f"  the wave drag of a tapered wing, {1e4 * drag:.3f} counts, equals the strip integral of Eq. (24)")
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Strip
# ----------------------------------------------------------------------------------------------------------------------
def strip_wave_drag(mach, lift_coefficient, sweep=25. * np.pi / 180.):
    conditions = Data()
    conditions.freestream = Data(mach_number=np.array([[mach]]))
    conditions.aerodynamics = Data(coefficients=Data(lift=Data(spanwise=np.array([[lift_coefficient]]))))
    lattice    = Data(strip_chord_lengths=np.array([[2.]]), leading_edge_sweeps=np.array([[sweep]]), chord_widths=np.array([[5.]]))
    geometry   = Data(reference_area=10., wings=Data(main_wing=Data(areas=Data(projected=10.))))
    return float(transonic_lift_wave_drag(conditions, lattice, geometry)[0, 0])


def mach_ahead_of_shock(mach, lift_coefficient, sweep=25. * np.pi / 180.):
    """From the isentropic relation between the pressure coefficient and the local Mach number normal to the sweep."""
    pressure_coefficient = 0.9825 * lift_coefficient**2 - 2.5132 * lift_coefficient + 0.0279
    return float(np.sqrt((5. + mach**2 * np.cos(sweep)**2) / (1. + 0.7 * mach**2 * pressure_coefficient)**(2. / 7.) - 5.))


if __name__ == '__main__':
    main()
