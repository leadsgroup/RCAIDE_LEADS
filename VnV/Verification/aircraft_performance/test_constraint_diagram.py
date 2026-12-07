# VnV/Verification/aircraft_performance/test_constraint_diagram.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Units, Data
from RCAIDE.Framework.Requirements import Requirements, Climb_Requirement
from RCAIDE.Library.Methods.Performance.Constraint_Analysis import *
from RCAIDE.Library.Plots.Performance import plot_constraint_diagram

import numpy as np
import matplotlib.pyplot as plt

# The constraint analysis equations are checked against the worked examples in Roskam, Airplane Design Part I
# (DARcorporation, 1985), and the E-19 constraint diagram of the EADG worked example against stored values.

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    check_roskam_rate_of_climb()
    check_roskam_climb_gradient()
    check_roskam_takeoff()
    check_e19_constraint_diagram()
    return


def check_roskam_rate_of_climb():
    # Roskam Part I p. 135: FAR 23.65 climb, 300 fpm at sea level, W/S = 20 psf,
    # (C_L^1.5/C_D)max = 12.1, eta_p = 0.8 gives W/P = 28.1 lbf/hp.
    power_to_weight = compute_climb_power_to_weight(20 * Units.psf, 1.225, 1.0, 1.0 / 12.1, rate_of_climb = 300 * Units.fpm)
    weight_to_power = 0.8 * (Units.hp / Units.lbf) / power_to_weight

    print('Roskam rate of climb      W/P = {:.2f} lbf/hp (Roskam 28.1)'.format(weight_to_power))
    assert abs(weight_to_power - 28.1) / 28.1 < 0.01
    return


def check_roskam_climb_gradient():
    # Roskam Part I p. 138: CGRP = 0.1482 with eta_p = 0.8 gives (W/P)(W/S)^0.5 = 102.4.
    # C_L = 1.6 and climb gradient 1/12, with C_D chosen so that CGRP = 0.1482.
    lift_coefficient = 1.6
    climb_gradient   = 1.0 / 12.0
    drag_coefficient = (0.1482 * np.sqrt(lift_coefficient) - climb_gradient) * lift_coefficient
    wing_loading_psf = 16.0

    power_to_weight = compute_climb_power_to_weight(wing_loading_psf * Units.psf, 1.225, lift_coefficient, drag_coefficient,
                                                    climb_gradient = climb_gradient)
    weight_to_power = 0.8 * (Units.hp / Units.lbf) / power_to_weight
    roskam_product  = weight_to_power * np.sqrt(wing_loading_psf)

    print('Roskam climb gradient     (W/P)(W/S)^0.5 = {:.1f} (Roskam 102.4)'.format(roskam_product))
    assert abs(roskam_product - 102.4) / 102.4 < 0.01
    return


def check_roskam_takeoff():
    # Roskam Part I p. 97: S_TO = 1500 ft gives TOP23 = 145.6, and at 5000 ft (sigma = 0.8616)
    # (W/S)(W/P)/C_L,max,TO = 125.4. With W/S = 10 psf and C_L,max,TO = 1: W/P = 12.54 lbf/hp.
    power_to_weight = compute_takeoff_power_to_weight(10 * Units.psf, 1500 * Units.ft, 0.8616, 1.0)
    weight_to_power = (Units.hp / Units.lbf) / power_to_weight

    print('Roskam takeoff            W/P = {:.2f} lbf/hp (Roskam 12.54)'.format(weight_to_power))
    assert abs(weight_to_power - 12.54) / 12.54 < 0.005
    return


def check_e19_constraint_diagram():
    requirements, aircraft = e19_inputs()
    results = compute_constraint_diagram(requirements, aircraft)
    design  = results.design_point

    print('E-19 design point         W/S = {:.1f} N/m^2, W/P = {:.5f} N/W ({}, {})'.format(
        design.wing_loading, design.weight_to_power, design.limiting_wing_loading, design.limiting_power_constraint))

    plot_constraint_diagram(results)
    plt.close('all')

    # stored 2026-12-07
    stored_wing_loading    = 2848.9747869217135
    stored_weight_to_power = 0.07073909804625346
    assert abs(design.wing_loading - stored_wing_loading) / stored_wing_loading < 1e-6
    assert abs(design.weight_to_power - stored_weight_to_power) / stored_weight_to_power < 1e-6
    assert design.limiting_wing_loading == 'stall'
    assert design.limiting_power_constraint == 'takeoff'
    return


def e19_inputs():
    # E-19 requirements from the EADG whitepaper requirement tables. Assumptions are marked.
    requirements = Requirements()
    requirements.certification_basis    = 'FAR_23'
    requirements.stall_speed            = 109 * Units.kts / 1.3       # approach speed / 1.3 (CS-23.73)
    requirements.landing_field_length   = 1200.0
    requirements.takeoff_field_length   = 1440.0
    requirements.maximum_speed          = 82.3
    requirements.maximum_speed_altitude = 10000 * Units.ft

    climbs = [Climb_Requirement(tag = 'FAR_23_65_rate',          rate_of_climb  = 300 * Units.fpm, configuration = 'takeoff'),
              Climb_Requirement(tag = 'FAR_23_65_gradient',      climb_gradient = 0.04,            configuration = 'takeoff'),
              Climb_Requirement(tag = 'FAR_23_67_gradient_5000', climb_gradient = 0.012,           configuration = 'takeoff', altitude = 5000 * Units.ft, engines_inoperative = 1),
              Climb_Requirement(tag = 'FAR_23_67_gradient_SL',   climb_gradient = 0.006,           configuration = 'takeoff', engines_inoperative = 1),
              Climb_Requirement(tag = 'FAR_23_77_balked',        climb_gradient = 0.0333,          configuration = 'landing'),
              Climb_Requirement(tag = 'service_ceiling',         rate_of_climb  = 100 * Units.fpm, altitude = 25000 * Units.ft)]
    for climb in climbs:
        requirements.append_climb_requirement(climb)

    aircraft = Data()
    aircraft.aspect_ratio      = 12.0
    aircraft.oswald_efficiency = 0.8
    aircraft.maximum_lift_coefficient   = Data(clean = 1.8,   takeoff = 2.0,   landing = 2.5)
    aircraft.zero_lift_drag_coefficient = Data(clean = 0.020, takeoff = 0.020, landing = 0.020)   # assumption: no flap/gear increments given
    aircraft.propeller_efficiency          = 0.8
    aircraft.number_of_engines             = 2
    aircraft.power_lapse_exponent          = 0.0                                                # electric motors
    aircraft.landing_weight_fraction       = 1.0                                                # battery electric, no fuel burned
    aircraft.maximum_speed_weight_fraction = 1.0
    return requirements, aircraft


if __name__ == '__main__':
    main()
