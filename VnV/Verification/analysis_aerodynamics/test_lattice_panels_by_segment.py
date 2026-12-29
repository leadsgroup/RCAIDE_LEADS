# VnV/Verification/analysis_aerodynamics/test_lattice_panels_by_segment.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import control_surface_conditions, call_VLM
from RCAIDE.Library.Methods.Geometry.Planform import wing_planform

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The spanwise stations of a wing's lattice are spread over its semispan, whichever wing segment they fall in, so
    # a station changes segment when a design moves a segment break: the lift jumps and the structure of the lattice
    # changes. With the panels given for each wing segment the stations of a segment lie between its breaks and move
    # with them.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Vehicles")))
    check_one_segment_given_is_the_even_lattice()
    check_lift_is_continuous_in_the_break_location()
    check_lift_at_a_moved_break()
    check_division_that_does_not_fit_is_refused()
    print('test_lattice_panels_by_segment passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_one_segment_given_is_the_even_lattice():
    # a wing of one span between its root and tip segments: all of the panels given to it is the even lattice
    from test_high_lift_induced_drag import build_wing_vehicle
    vehicle, wing = build_wing_vehicle()
    settings      = lattice_settings(12)
    even          = lift_and_drag(settings, vehicle)
    settings.number_of_spanwise_vortices_by_segment = {'main_wing': [12]}
    given         = lift_and_drag(settings, vehicle)
    assert np.allclose(even, given, rtol=1e-12, atol=0.), (even, given)
    print(f"  one segment: lift and induced drag {given}, those of the even lattice to 1e-12")
    return


def check_lift_is_continuous_in_the_break_location():
    # the first break of the Boeing 737 wing moved in equal steps across a station of the even lattice (0.3 of the
    # semispan with 10 panels): with the panels given, equal steps of the break give equal steps of the lift
    vehicle  = boeing_737()
    settings = lattice_settings(10)
    settings.number_of_spanwise_vortices_by_segment = {'main_wing': [3, 6, 1]}
    lift     = []
    for location in 0.3 + 1e-4 * np.arange(-10, 11):
        move_first_break(vehicle, location)
        lift.append(lift_and_drag(settings, vehicle)[0])
    steps     = np.diff(lift)
    typical   = np.median(steps)
    departure = np.max(np.abs(steps - typical)) / abs(typical)
    assert abs(typical) > 1e-9, f"the break does not move the lift: {typical}"
    assert departure < 1e-2, f"the lift jumps as the break moves: a step departs from the typical step by {departure:.1e} of it"
    print(f"  lift over 20 steps of 1e-4 of the semispan of the first break: every step within {departure:.1e} of the typical step")

    # without them a station changes segment in that range, and one step is unlike the others
    settings.number_of_spanwise_vortices_by_segment = None
    lift = []
    for location in 0.3 + 1e-4 * np.arange(-10, 11):
        move_first_break(vehicle, location)
        lift.append(lift_and_drag(settings, vehicle)[0])
    steps = np.diff(lift)
    jump  = np.max(np.abs(steps - np.median(steps))) / abs(np.median(steps))
    print(f"  the same steps on the lattice spread over the semispan: one step departs by {jump:.1e} of the typical step")
    assert jump > 10 * departure, (jump, departure)
    return


def check_lift_at_a_moved_break():
    # stored values: Boeing 737 wing with its first break at 0.35 of the semispan, panels 3, 6 and 1
    vehicle  = boeing_737()
    settings = lattice_settings(10)
    settings.number_of_spanwise_vortices_by_segment = {'main_wing': [3, 6, 1]}
    move_first_break(vehicle, 0.35)
    values   = lift_and_drag(settings, vehicle)
    stored   = np.array([0.4354539157232985, 0.0065975310030938865])
    print(f"  lift and induced drag with the first break at 0.35: {values.tolist()}")
    assert np.allclose(values, stored, rtol=1e-8, atol=0.), (values.tolist(), stored.tolist())
    return


def check_division_that_does_not_fit_is_refused():
    vehicle  = boeing_737()
    settings = lattice_settings(10)
    for division in ([10], [3, 3, 3], [0, 9, 1]):
        settings.number_of_spanwise_vortices_by_segment = {'main_wing': division}
        refused = False
        try:
            lift_and_drag(settings, vehicle)
        except ValueError:
            refused = True
        assert refused, division
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def lattice_settings(spanwise_panels):
    settings = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method().settings
    settings.number_of_spanwise_vortices  = spanwise_panels
    settings.number_of_chordwise_vortices = 5
    settings.spanwise_cosine_spacing      = False
    return settings


def lift_and_drag(settings, vehicle):
    conditions = control_surface_conditions(np.array([0.3]))
    conditions.aerodynamics.angles.alpha[:] = 2. * Units.deg
    results    = call_VLM(conditions, settings, vehicle)
    return np.array([results.CLift[0, 0], results.CDrag_induced[0, 0]])


def boeing_737():
    """The Boeing 737 with its main wing alone."""
    from Boeing_737 import vehicle_setup
    full    = vehicle_setup()
    vehicle = RCAIDE.Vehicle()
    vehicle.append_component(full.wings.main_wing)
    vehicle.reference_area = full.reference_area
    wing_planform(vehicle.wings.main_wing)
    return vehicle


def move_first_break(vehicle, location):
    wing = vehicle.wings.main_wing
    list(wing.segments.values())[1].percent_span_location = location
    wing_planform(wing)
    return


if __name__ == '__main__':
    main()
