# VnV/Verification/aircraft_performance/test_take_off_field_length_turboprop.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Performance.compute_take_off_field_length import compute_take_off_field_length
from RCAIDE.Library.Methods.Performance.compute_stall_speed           import compute_stall_speed

import os
import sys
import numpy as np
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Vehicles'))
from ATR_72 import vehicle_setup, configs_setup

import take_off_field_length_test as reference

# The takeoff field length estimate on a turboprop, whose off-design model reads the freestream state as column
# arrays. The reference is the manufacturer's factsheet of the ATR 72-600 ("ATR 72-600", Airfield performance):
# take-off distance 1,279 m at the basic maximum takeoff weight of 22,800 kg, ISA, sea level, and a take-off speed
# (V2 min at MTOW) of 116 KCAS. The flaps are at 15 degrees, ASSUMED to be the setting of those two numbers (the
# factsheet does not give it).

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    check_field_length_at_published_V2()
    check_estimated_V2()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_field_length_at_published_V2():
    # the thrust and the correlation alone: V2 is set to the manufacturer's through the vehicle's V2 to stall ratio
    analyses = take_off_analyses()
    vehicle  = analyses.vehicle

    published_V2                       = 116. * Units.knots
    stall_speed                        = compute_stall_speed(analyses).stall_speed[0, 0]
    vehicle.flight_envelope.V2_VS_ratio = published_V2 / stall_speed

    takeoff      = compute_take_off_field_length(analyses=analyses)
    field_length = takeoff.field_length[0, 0]
    print('Takeoff field length at 116 KCAS [m]: ', field_length, ' against 1279 m: ', field_length / 1279. - 1)

    assert abs(takeoff.freestream.velocity[0, 0] - published_V2) < 1e-9
    assert abs(field_length - 1304.7166860702055) < 1e-6
    assert abs(field_length / 1279. - 1) < 0.05
    return

def check_estimated_V2():
    # the whole estimate: V2 from the estimated maximum lift coefficient, which is low on this wing, so V2 is high
    analyses = take_off_analyses()

    takeoff        = compute_take_off_field_length(analyses=analyses)
    V2             = takeoff.freestream.velocity[0, 0]
    field_length   = takeoff.field_length[0, 0]
    climb_gradient = takeoff.second_segment_climb_gradient[0, 0]
    print('Estimated V2 [kt]: ', V2 / Units.knots, ' against 116 KCAS: ', V2 / (116. * Units.knots) - 1)
    print('Maximum lift coefficient: ', takeoff.maximum_lift_coefficient[0, 0])
    print('Takeoff field length [m]: ', field_length, ' against 1279 m: ', field_length / 1279. - 1)
    print('Second segment climb gradient: ', climb_gradient)

    assert abs(V2 - 129.07422736445193 * Units.knots) < 1e-6
    assert abs(field_length - 1643.1093905728087) < 1e-6
    assert abs(climb_gradient - 0.049224489200352356) < 1e-8
    # known shortfall of the maximum lift estimate: V2 11% high, so the field length 28% long
    assert abs(V2 / (116. * Units.knots) - 1) < 0.15
    assert climb_gradient > 0
    return

def take_off_analyses():
    vehicle  = vehicle_setup()
    vehicle.wings.main_wing.control_surfaces.flap.deflection = 15. * Units.degrees
    configs  = configs_setup(vehicle)
    analyses = reference.analyses_setup(configs)
    return analyses.base


if __name__ == '__main__':
    main()
    print('test_take_off_field_length_turboprop passed')
