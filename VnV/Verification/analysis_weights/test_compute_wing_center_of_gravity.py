# VnV/Verification/analysis_weights/test_compute_wing_center_of_gravity.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

from RCAIDE.Library.Methods.Geometry.Planform import wing_planform
from RCAIDE.Library.Methods.Geometry.Planform.wing_planform import airfoil_geometry
from RCAIDE.Library.Methods.Geometry.Airfoil import compute_naca_4series
from RCAIDE.Library.Methods.Mass_Properties.Center_of_Gravity import compute_wing_center_of_gravity

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Vehicles'))
from Embraer_190 import vehicle_setup

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The center of gravity of a wing from its wing box and its skin, and its volume and moments of inertia as a
    # solid, on the wings of the Embraer 190: against stored values, against a section summed by hand, and on JAX.
    vehicle = vehicle_setup()
    for wing in vehicle.wings:
        wing.mass_properties.mass = 1000.
        wing_planform(wing)

    check_stored_values(vehicle)
    check_straight_wing(vehicle)
    check_jax(vehicle)
    print('test_compute_wing_center_of_gravity passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_stored_values(vehicle):
    # center of gravity x and z [m], volume [m^3] and the diagonal of the inertia tensor [kg-m^2] of a 1000 kg wing
    stored = {'main_wing':             [4.431021174671535, 0.49988308968902023, 33.49790738388816, 26423.541380746083, 2767.5518229898107, 28980.158375547955],
              'horizontal_stabilizer': [2.899159019274439, 0.3429529410244999, 5.335153767397713, 5353.879775589349, 1199.2868991783605, 6455.084542943926],
              'vertical_stabilizer':   [3.2048920072466194, 2.149843846601178, 4.40796564393007, 1728.8492102232851, 3071.6292021741083, 1365.1866886457226]}
    for tag, values in stored.items():
        wing     = vehicle.wings[tag]
        print_inputs(wing)
        center   = compute_wing_center_of_gravity(wing, vehicle)[0]
        inertia  = np.asarray(wing.mass_properties.moments_of_inertia.tensor)
        computed = [center[0], center[2], wing.volume_properties.gross_volume, inertia[0, 0], inertia[1, 1], inertia[2, 2]]
        print(f"  {tag}: {[float(value) for value in computed]}")
        assert center[1] == 0, f"{tag}: the center of gravity is off the plane of symmetry"
        assert np.max(np.abs(np.array(computed) / np.array(values) - 1)) < 1e-9, f"{tag}: {computed} against {values}"
    return

def print_inputs(wing):
    # what the stored values are computed from, printed in full so that a run on another machine can be compared
    print(f"  {wing.tag}: area {wing.areas.reference!r}, span {wing.spans.projected!r}, root chord {wing.chords.root!r}, "
          f"mean chord {wing.chords.mean_aerodynamic!r}, thickness to chord {wing.thickness_to_chord!r}")
    for segment in wing.segments:
        line = f"    segment {segment.tag}: span fraction {segment.percent_span_location!r}, chord fraction {segment.root_chord_percent!r}, " \
               f"thickness to chord {segment.thickness_to_chord!r}"
        if segment.airfoil is not None:
            geometry = airfoil_geometry(segment.airfoil)
            line    += f", airfoil points: sum x {float(np.sum(geometry.x_coordinates))!r}, sum y {float(np.sum(geometry.y_coordinates))!r}"
        print(line)

    # the pieces the method builds from them: where each segment sits, the area of each section, and the Gauss points
    # of the spanwise integration; and the state of the process, which an earlier test of a full run can have changed
    module = sys.modules[compute_wing_center_of_gravity.__module__]
    for segment in wing.segments:
        geometry = airfoil_geometry(segment.airfoil) if segment.airfoil is not None else compute_naca_4series('0012')
        chord    = wing.chords.root * segment.root_chord_percent
        x        = np.asarray(geometry.x_coordinates) * chord
        y        = np.asarray(geometry.y_coordinates) * chord
        area     = module.polygon_moments(np, x, y)[0]
        print(f"    segment {segment.tag}: origin {segment.origin!r}, points {np.asarray(geometry.x_coordinates).dtype} "
              f"{np.shape(geometry.x_coordinates)}, first x {float(x[0])!r}, last y {float(y[-1])!r}, section area {float(area)!r}")
    points, weights = np.polynomial.legendre.leggauss(3)
    print(f"    Gauss points {points.tolist()!r}, weights {weights.tolist()!r}")
    print(f"    method from {module.__file__}, airfoil reader from {sys.modules[airfoil_geometry.__module__].__file__}")
    print(f"    numpy {np.__version__}, error state {np.geterr()!r}, JAX loaded {'jax' in sys.modules}"
          + (f", x64 {sys.modules['jax'].config.jax_enable_x64}" if 'jax' in sys.modules else ''))
    return

def check_straight_wing(vehicle):
    # A wing of constant chord without sweep or dihedral, with a NACA 0012 at both ends: its volume is the area of
    # the section times the span, and its center lies on the chord line. The area of the section is summed here
    # from its thickness, and the center of the skin from the lengths of the pieces of the outline.
    # the horizontal stabilizer is given by its area, aspect ratio and taper, and has no airfoil
    wing = vehicle.wings.horizontal_stabilizer
    wing.taper                = 1.0
    wing.sweeps.quarter_chord = 0.0
    wing.dihedral             = 0.0
    wing_planform(wing)
    center   = compute_wing_center_of_gravity(wing, vehicle)[0]
    chord    = wing.chords.root
    geometry = compute_naca_4series('0012')
    x_upper  = np.ravel(geometry.x_upper_surface)
    y_upper  = np.ravel(geometry.y_upper_surface)
    area     = 2 * np.sum(0.5 * (y_upper[1:] + y_upper[:-1]) * np.diff(x_upper)) * chord**2
    volume   = area * wing.spans.projected
    error    = abs(wing.volume_properties.gross_volume / volume - 1)
    print(f"  straight wing: volume {wing.volume_properties.gross_volume:.6f} m^3, section area times span {volume:.6f} m^3, difference {error:.1e}; "
          f"center of gravity at {center[0] / chord:.4f} of the chord, {center[2]:.1e} m from the chord line")
    assert error < 1e-4, f"volume {wing.volume_properties.gross_volume} against {volume}"
    assert abs(center[2]) < 1e-12, f"the center of gravity of a symmetric section is off the chord line by {center[2]}"

    # the wing box, between the spars at 10% and 60% of the chord, lies ahead of the skin, around the whole section
    pieces = np.hypot(np.diff(x_upper), np.diff(y_upper))
    skin   = np.sum(0.5 * (x_upper[1:] + x_upper[:-1]) * pieces) / np.sum(pieces)
    assert 0.1 < center[0] / chord < skin, f"center of gravity at {center[0] / chord} of the chord, skin at {skin}"
    return

def check_jax(vehicle):
    # the center of gravity as a function of the span and the root chord: NumPy, JAX and compiled, with the forward
    # and reverse derivatives against central differences of the NumPy path
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives

    wing   = vehicle.wings.main_wing
    stored = (wing.spans.projected, wing.chords.root)
    def center_of_gravity(numbers):
        try:
            wing.spans.projected, wing.chords.root = numbers[0], numbers[1]
            wing_planform(wing)
            center = compute_wing_center_of_gravity(wing, vehicle)[0]
            return center[0], center[2], wing.volume_properties.gross_volume, wing.mass_properties.moments_of_inertia.tensor
        finally:
            wing.spans.projected, wing.chords.root = stored
            wing_planform(wing)

    report = check_derivatives(center_of_gravity, (np.array(stored, dtype=float),), steps=(1e-4, 1e-5, 1e-6), n_directions=2)
    print(f"  main wing with span and root chord: values {report.value_error:.1e}, compiled {report.compiled_error:.1e}, "
          f"derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
    assert report.passed, f"wing center of gravity JAX check failed: {report}"
    return


if __name__ == '__main__':
    main()
