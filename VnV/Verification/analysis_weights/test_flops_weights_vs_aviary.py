# VnV/Verification/analysis_weights/test_flops_weights_vs_aviary.py
#
# Created: Dec 2026, M. Clarke
#
# Checks the RCAIDE FLOPS transport weight equations against NASA Aviary's FLOPS model of the Boeing 737-800,
# "large_single_aisle_2" (OpenMDAO/Aviary, commit 452789463d9). Every reference value below is taken from
#   aviary/validation_cases/validation_data/test_data/large_single_aisle_2_FLOPS_data.py   (called LSA2 below)
# and is quoted with its Aviary variable name and line number. The RCAIDE functions are given only the inputs they
# read, set to the LSA2 inputs converted to SI.
#
# Two kinds of rows are printed:
#   match   - the RCAIDE equation is the FLOPS equation and the inputs agree; checked to a relative tolerance of 1e-3
#   differs - RCAIDE and FLOPS disagree for a known reason; the RCAIDE value is checked against the FLOPS equation
#             evaluated with RCAIDE's own input, which proves the reason. Update the row when RCAIDE is changed.

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units
import RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Conventional.Transport.FLOPS as FLOPS

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    vehicle = build_large_single_aisle_2()
    rows    = []

    check_wing(vehicle, rows)
    check_horizontal_tail(vehicle, rows)
    check_vertical_tail(vehicle, rows)
    check_fuselage(vehicle, rows)
    check_landing_gear(vehicle, rows)
    check_propulsion_system(vehicle, rows)
    check_systems(vehicle, rows)
    check_operating_items(vehicle, rows)
    check_paint(rows)
    check_empty_mass_margin(rows)

    print_table(rows)
    print_operating_mass(rows)

    # the detailed wing is a second Aviary case, kept out of the operating mass sum above
    detailed_rows = []
    check_wing_detailed(vehicle, detailed_rows)
    print_table(detailed_rows)
    print('test_flops_weights_vs_aviary passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Vehicle
# ----------------------------------------------------------------------------------------------------------------------
def build_large_single_aisle_2():
    # LSA2 inputs (lines 22-238), converted to SI
    vehicle = RCAIDE.Vehicle()
    vehicle.mass_properties.max_takeoff       = 174200.0 * Units.lbs     # Aircraft.Design.GROSS_MASS
    vehicle.mass_properties.max_fuel          = 46063.0 * Units.lbs      # Aircraft.Fuel.MAX_CAPACITY_MASS
    vehicle.mass_properties.max_landing       = 146328.0 * Units.lbs     # Aircraft.Design.TOUCHDOWN_MASS_MAX (line 259)
    vehicle.flight_envelope.maximum_mach_operational = 0.82              # Aircraft.Design.MAX_MACH (FLOPS VMAX)
    vehicle.flight_envelope.design_range      = 2960.0 * Units.nmi       # Aircraft.Design.RANGE
    vehicle.flight_envelope.ultimate_load     = 3.75                     # Aircraft.Wing.ULTIMATE_LOAD_FACTOR
    vehicle.reference_area                    = 1341.0 * Units.ft**2     # Aircraft.Wing.AREA
    vehicle.number_of_passengers              = 162                      # Aircraft.CrewPayload.Design.NUM_PASSENGERS
    vehicle.number_of_seats                   = 162
    vehicle.number_of_first_class_seats       = 12                       # Aircraft.CrewPayload.Design.NUM_FIRST_CLASS
    vehicle.number_of_business_class_seats    = 0                        # Aircraft.CrewPayload.Design.NUM_BUSINESS_CLASS
    vehicle.number_of_economy_class_seats     = 150                      # Aircraft.CrewPayload.Design.NUM_ECONOMY_CLASS
    vehicle.systems.accessories               = 'medium range'

    # main wing
    wing                        = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag                    = 'main_wing'
    wing.areas.reference        = 1341.0 * Units.ft**2               # Aircraft.Wing.AREA
    wing.spans.projected        = 112.57 * Units.ft                  # Aircraft.Wing.SPAN
    wing.taper                  = 0.237343146184852                  # Aircraft.Wing.TAPER_RATIO
    wing.thickness_to_chord     = 0.131732727515702                  # Aircraft.Wing.THICKNESS_TO_CHORD
    wing.sweeps.quarter_chord   = 25.03 * Units.deg                  # Aircraft.Wing.SWEEP
    wing.dihedral               = 0.0                                # Aircraft.Wing.DIHEDRAL is not set in LSA2 (Aviary default 0)
    # FLOPS lumps all movable wing surfaces into one area, CONTROL_SURFACE_AREA_RATIO times the wing area
    flap                        = RCAIDE.Library.Components.Wings.Control_Surfaces.Flap()
    flap.area                   = 0.333 * 1341.0 * Units.ft**2       # Aircraft.Wing.CONTROL_SURFACE_AREA_RATIO
    wing.append_control_surface(flap)
    vehicle.append_component(wing)

    # horizontal tail
    wing                        = RCAIDE.Library.Components.Wings.Horizontal_Tail()
    wing.tag                    = 'horizontal_stabilizer'
    wing.areas.reference        = 407.335370699457 * Units.ft**2     # Aircraft.HorizontalTail.AREA
    wing.taper                  = 0.3008                             # Aircraft.HorizontalTail.TAPER_RATIO
    vehicle.append_component(wing)

    # vertical tail
    wing                        = RCAIDE.Library.Components.Wings.Vertical_Tail()
    wing.tag                    = 'vertical_stabilizer'
    wing.areas.reference        = 284.499779284585 * Units.ft**2     # Aircraft.VerticalTail.AREA
    wing.taper                  = 0.21082082638898                   # Aircraft.VerticalTail.TAPER_RATIO
    vehicle.append_component(wing)

    # fuselage
    fuselage                    = RCAIDE.Library.Components.Fuselages.Fuselage()
    fuselage.lengths.total      = 124.75 * Units.ft                  # Aircraft.Fuselage.LENGTH
    fuselage.width              = 12.33 * Units.ft                   # Aircraft.Fuselage.MAX_WIDTH
    fuselage.heights.maximum    = 13.0208 * Units.ft                 # Aircraft.Fuselage.MAX_HEIGHT
    vehicle.append_component(fuselage)

    # containerized cargo: FLOPS puts cargo plus passenger baggage in containers (Aviary cargo_containers.py:30)
    cargo_bay                       = RCAIDE.Library.Components.Cargo_Bays.Cargo_Bay()
    cargo_bay.containerized         = True
    cargo_bay.mass_properties.mass  = (4077.0 + 5670.0) * Units.lbs  # Aircraft.CrewPayload.CARGO_MASS + BAGGAGE_MASS
    vehicle.cargo_bays.append(cargo_bay)

    # two wing-mounted CFM56-7B27 turbofans in 7 ft x 11.65 ft nacelles
    network = RCAIDE.Framework.Networks.Fuel()
    for side in [1, -1]:
        turbofan                        = RCAIDE.Library.Components.Powertrain.Propulsors.Turbofan()
        turbofan.tag                    = 'turbofan_' + str(side)
        turbofan.wing_mounted           = True
        turbofan.sealevel_static_thrust = 27301.0 * Units.lbf        # Aircraft.Engine.SCALED_SLS_THRUST
        nacelle                         = RCAIDE.Library.Components.Nacelles.Body_of_Revolution_Nacelle()
        nacelle.diameter                = 7.0 * Units.ft             # Aircraft.Nacelle.REFERENCE_AVG_DIAMETER
        nacelle.length                  = 11.65 * Units.ft           # Aircraft.Nacelle.REFERENCE_AVG_LENGTH
        turbofan.nacelle                = nacelle
        # LSA2 gives the main gear length (84 in) directly; RCAIDE computes it from the engine position,
        # 12 FNAC + (0.26 - tan(dihedral)) (YEE - 6 WF). Placing the engine at YEE = 6 WF inches gives exactly 12 x 7 = 84 in.
        turbofan.origin                 = [[0.0, side * 6.0 * 12.33 * Units.inches, 0.0]]
        network.propulsors.append(turbofan)

    # seven fuel tanks, Aircraft.Fuel.NUM_TANKS
    for i in range(7):
        network.sources.append(RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank())

    # an APU component: RCAIDE only books the APU group weight on APU components
    network.systems.append(RCAIDE.Library.Components.Powertrain.Systems.Auxiliary_Power_Unit())
    vehicle.networks.append(network)
    return vehicle

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_wing(vehicle, rows):
    # LSA2 sets the wing mass as an input (Aircraft.Wing.MASS = 15288 lbm, line 226), but it also lists the three
    # FLOPS wing terms it equals: bending 6016.9 (Aircraft.Wing.BENDING_MATERIAL_MASS, line 363), shear and control
    # 7552.6 (Aircraft.Wing.SHEAR_CONTROL_MASS, line 369) and miscellaneous 1718.7 (Aircraft.Wing.MISC_MASS, line 368).
    # The simple FLOPS wing is Aviary wing_simple.py:45-76 and wing_common.py:44-91, 258-272, 338-345.
    settings = RCAIDE.Framework.Analyses.Weights.Conventional_Transport().settings
    W_wing   = FLOPS.compute_wing_weight(vehicle, vehicle.wings.main_wing, 0.0, 'Simple', settings, 1)
    compare(rows, 'wing (simple FLOPS)', W_wing / Units.lbs, 6016.9 + 7552.6 + 1718.7, 'match')
    return


def check_wing_detailed(vehicle, rows):
    # Aviary's detailed-wing variant of the same aircraft,
    #   aviary/validation_cases/validation_data/test_data/large_single_aisle_2_detailwing_FLOPS_data.py   (LSA2DW)
    # gives three wing stations: eta [0, 0.3238, 1.0] (Aircraft.Wing.INPUT_STATION_DISTRIBUTION, line 201), chord over
    # semispan [0.4441, 0.2313, 0.0729] (CHORD_PER_SEMISPAN_DISTRIBUTION, line 196), t/c [0.145, 0.115, 0.104]
    # (THICKNESS_TO_CHORD_DISTRIBUTION, line 218) and load path sweeps [0, 22] deg (LOAD_PATH_SWEEP_DISTRIBUTION,
    # line 204), with the engines at eta 0.28131 (Aircraft.Engine.WING_LOCATIONS, line 159) and a 10350 lbm engine
    # pod (Aircraft.Engine.POD_MASS, line 354). Its outputs are a bending material factor 9.0236 (line 374), a pod
    # inertia factor 0.959104 (line 378), bending material 6276.3 lbm (line 375), shear and control 7552.6 lbm
    # (line 381), miscellaneous 1718.7 lbm (line 380) and a wing mass of 15548 lbm (Aircraft.Wing.MASS, line 221).
    # The FLOPS detailed wing is Aviary wing_detailed.py:145-313 with wing_common.py:44-91.
    vehicle   = copy.deepcopy(vehicle)
    wing      = vehicle.wings.main_wing
    semispan  = 112.57 / 2                                         # Aircraft.Wing.SPAN, LSA2DW line 209
    wing.chords.root = 0.4441 * semispan * Units.ft
    stations  = [0.0, 0.3238, 1.0]
    chords    = [0.4441, 0.2313, 0.0729]
    tcs       = [0.145, 0.115, 0.104]
    # RCAIDE segments take quarter chord sweeps; the FLOPS load path sweeps are given here, the closest RCAIDE input
    sweeps    = [0.0, 22.0, 22.0]
    for i in range(3):
        segment                       = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag                   = 'section_' + str(i)
        segment.percent_span_location = stations[i]
        segment.root_chord_percent    = chords[i] / chords[0]
        segment.thickness_to_chord    = tcs[i]
        segment.sweeps.quarter_chord  = sweeps[i] * Units.deg
        wing.append_segment(segment)
    for network in vehicle.networks:
        for propulsor in network.propulsors:
            side = np.sign(propulsor.origin[0][1])
            propulsor.origin = [[0.0, side * 0.28131 * semispan * Units.ft, 0.0]]

    # the pod weight is passed in kg, as RCAIDE's operating empty weight does; LSA2DW uses 100 integration stations
    # (Aircraft.Wing.NUM_INTEGRATION_STATIONS, line 207)
    settings = RCAIDE.Framework.Analyses.Weights.Conventional_Transport().settings
    W_wing   = FLOPS.compute_wing_weight(vehicle, wing, 10350.0 * Units.lbs, 'Complex', settings, 1,
                                         number_of_integration_stations=100) / Units.lbs

    # the shear/control and miscellaneous terms are the simple-wing equations checked in check_wing, so the rest of
    # the wing is its bending material
    compare(rows, 'wing bending (detailed)', W_wing - 7552.6 - 1718.7, 6276.3, 'match')
    compare(rows, 'wing (detailed FLOPS)', W_wing, 15548.0, 'match')
    return


def check_horizontal_tail(vehicle, rows):
    # Aircraft.HorizontalTail.MASS = 1931.8 lbm, LSA2 line 311
    W_ht = FLOPS.compute_horizontal_tail_weight(vehicle, vehicle.wings.horizontal_stabilizer)
    compare(rows, 'horizontal tail', W_ht / Units.lbs, 1931.8, 'match')
    return


def check_vertical_tail(vehicle, rows):
    # Aircraft.VerticalTail.MASS = 1035.6 lbm, LSA2 line 360
    W_vt = FLOPS.compute_vertical_tail_weight(vehicle, vehicle.wings.vertical_stabilizer)
    compare(rows, 'vertical tail', W_vt / Units.lbs, 1035.6, 'match')
    return


def check_fuselage(vehicle, rows):
    # Aircraft.Fuselage.MASS = 16790 lbm, LSA2 line 307
    W_fus = FLOPS.compute_fuselage_weight(vehicle)
    compare(rows, 'fuselage', W_fus / Units.lbs, 16790.0, 'match')
    return


def check_landing_gear(vehicle, rows):
    # Aircraft.LandingGear.MAIN_GEAR_MASS and NOSE_GEAR_MASS, LSA2 lines 319-320, use the landing mass
    # Aircraft.Design.TOUCHDOWN_MASS_MAX = 146328 lbm (line 259) = GROSS_MASS x LANDING_TO_TAKEOFF_MASS_RATIO 0.84 (line 21).
    # the vehicle's max_landing is that landing mass
    gear = FLOPS.compute_landing_gear_weight(vehicle)
    compare(rows, 'main landing gear', gear.main / Units.lbs, 0.0117 * 146328.0**0.95 * 84.0**0.43, 'match')
    compare(rows, 'nose landing gear', gear.nose / Units.lbs, 0.048 * 146328.0**0.67 * 58.8**0.43, 'match')
    return


def check_propulsion_system(vehicle, rows):
    W = FLOPS.compute_propulsion_system_weight(vehicle, None, None)

    # Aircraft.Propulsion.TOTAL_ENGINE_MASS = 16143 lbm, LSA2 line 347, from the user engine mass
    # Aircraft.Engine.REFERENCE_MASS = 8071.35 lbm (line 163) scaled by (thrust ratio)^1.15 (Aviary engine.py:63-65)
    # RCAIDE always uses the FLOPS default baseline weight THRSO / 5.5 and has no engine mass input
    compare(rows, 'engines (2)', W.W_engine / Units.lbs, 16143.0, 'differs',
            2 * 27301.0 / 5.5, 'engine weight fixed at THRSO/5.5 = 4964 lb each, user 8071 lb ignored')

    # Aircraft.Propulsion.TOTAL_THRUST_REVERSERS_MASS = 1856.4 lbm, LSA2 line 355
    compare(rows, 'thrust reversers', W.W_thrust_reverser / Units.lbs, 1856.4, 'match')

    # Aircraft.Propulsion.TOTAL_ENGINE_CONTROLS_MASS = 0.26 x 2 x 27301^0.5, LSA2 lines 337-339
    compare(rows, 'engine controls', W.W_engine_controls / Units.lbs, 0.26 * 2 * 27301.0**0.5, 'match')

    # Aircraft.Propulsion.TOTAL_STARTER_MASS = 11 x 2 x 0.82^0.32 x 7^1.6, LSA2 line 353
    compare(rows, 'starters', W.W_starter / Units.lbs, 11.0 * 2 * 0.82**0.32 * 7.0**1.6, 'match')

    # Aircraft.Fuel.FUEL_SYSTEM_MASS = 682.7 lbm, LSA2 line 295
    compare(rows, 'fuel system', W.W_fuel_system / Units.lbs, 682.7, 'match')

    # Aircraft.Nacelle.MASS = 806.0988 lbm per nacelle, LSA2 line 328; RCAIDE returns both nacelles
    compare(rows, 'nacelles (2)', W.W_nacelle / Units.lbs, 2 * 806.0988, 'match')
    return


def check_systems(vehicle, rows):
    W = FLOPS.compute_systems_weight(vehicle)

    # FLOPS equations evaluated with the inputs RCAIDE uses where they differ from LSA2:
    #   flight crew: LSA2 Aircraft.CrewPayload.NUM_FLIGHT_CREW = 2 (line 66); RCAIDE sets 3 for 150 or more seats
    #   passenger compartment length: LSA2 Aircraft.Fuselage.PASSENGER_COMPARTMENT_LENGTH = 98.5 ft (line 105);
    #   RCAIDE always uses the Aviary geometry default 0.6085 XL atan(XL/59)^1.1
    XL     = 124.75
    WF     = 12.33
    DF     = 13.0208
    FPAREA = XL * WF
    NFLCR  = 3
    XLP    = 0.6085 * XL * np.arctan(XL / 59.0)**1.1
    WAVONC = 15.8 * 2960.0**0.1 * NFLCR**0.7 * FPAREA**0.43

    # Aircraft.Wing.SURFACE_CONTROL_MASS = 1835.0 lbm, LSA2 line 370
    compare(rows, 'surface controls', W.W_flight_control / Units.lbs, 1835.0, 'match')

    # Aircraft.APU.MASS = 1014.0 lbm, LSA2 line 273
    compare(rows, 'APU', W.W_apu / Units.lbs, 1014.0, 'match')

    # Aircraft.Instruments.MASS = 484.0 lbm, LSA2 line 317
    compare(rows, 'instruments', W.W_instruments / Units.lbs, 484.0, 'differs',
            0.48 * FPAREA**0.57 * 0.82**0.5 * (10 + 2.5 * NFLCR + 2), 'flight crew 3 (RCAIDE rule) vs input 2')

    # Aircraft.Hydraulics.MASS = 1075.3 lbm, LSA2 line 313
    compare(rows, 'hydraulics', W.W_hyd_pnu / Units.lbs, 1075.3, 'match')

    # Aircraft.Avionics.MASS = 1339.4 lbm, LSA2 line 275
    compare(rows, 'avionics', W.W_avionics / Units.lbs, 1339.4, 'differs',
            WAVONC, 'flight crew 3 (RCAIDE rule) vs input 2')

    # Aircraft.Electrical.MASS = 1935.6 lbm, LSA2 line 291
    compare(rows, 'electrical', W.W_electrical / Units.lbs, 1935.6, 'differs',
            92.0 * XL**0.4 * WF**0.14 * 2**0.69 * (1 + 0.044 * NFLCR + 0.0015 * 162), 'flight crew 3 (RCAIDE rule) vs input 2')

    # Aircraft.Furnishings.MASS = 14690 lbm, LSA2 line 299
    compare(rows, 'furnishings', W.W_furnish / Units.lbs, 14690.0, 'differs',
            127 * NFLCR + 112 * 12 + 44 * 150 + 2.6 * XLP * (WF + DF), 'flight crew 3 and cabin length 86.8 ft vs input 98.5 ft')

    # Aircraft.AirConditioning.MASS = 1603.75 lbm, LSA2 line 269
    compare(rows, 'air conditioning', W.W_ac / Units.lbs, 1603.75, 'differs',
            (3.2 * (FPAREA * DF)**0.6 + 9 * 162**0.83) * 0.82 + 0.075 * WAVONC, 'carries the avionics weight (crew 3)')

    # Aircraft.AntiIcing.MASS = 195.93 lbm, LSA2 line 271
    compare(rows, 'anti-icing', W.W_anti_ice / Units.lbs, 195.93, 'match')
    return


def check_operating_items(vehicle, rows):
    W = FLOPS.compute_operating_items_weight(vehicle)

    # Aircraft.Fuel.UNUSABLE_FUEL_MASS = 497.7 (line 297) + Aircraft.Propulsion.TOTAL_ENGINE_OIL_MASS = 125.42 (line 341)
    compare(rows, 'unusable fuel + oil', W.misc / Units.lbs, 497.7 + 125.42, 'match')

    # Aircraft.CrewPayload.FLIGHT_CREW_MASS = 450 lbm, LSA2 line 285 (2 crew x 225 lb)
    compare(rows, 'flight crew', W.flight_crew / Units.lbs, 450.0, 'differs',
            3 * 225.0, 'flight crew 3 (RCAIDE rule) vs input 2')

    # Aircraft.CrewPayload.CABIN_CREW_MASS = 975 lbm, LSA2 line 286
    compare(rows, 'cabin crew', W.flight_attendants / Units.lbs, 975.0, 'match')

    # Aircraft.CrewPayload.PASSENGER_SERVICE_MASS = 2787.30285438 lbm, LSA2 line 287
    compare(rows, 'passenger service', W.passenger_service / Units.lbs, 2787.30285438, 'match')

    # Aircraft.CrewPayload.CARGO_CONTAINER_MASS = 1925 lbm, LSA2 line 283
    compare(rows, 'cargo containers', W.cargo_containers / Units.lbs, 1925.0, 'match')
    return


def check_paint(rows):
    # Aircraft.Paint.MASS = 582.3 lbm, LSA2 line 331 (0.07 lb/ft2 x 8319 ft2 wetted area, Aviary paint.py:20-23).
    # RCAIDE sets paint to zero in compute_operating_empty_weight.py:263
    compare(rows, 'paint', 0.0, 582.3, 'differs', 0.0, 'not computed by RCAIDE (set to 0)')
    return


def check_empty_mass_margin(rows):
    # Aircraft.Design.EMPTY_MASS_MARGIN = 451.3 lbm, LSA2 line 258 (0.00514 x empty mass, Aviary empty_margin.py:58-60).
    # RCAIDE has no empty mass margin
    compare(rows, 'empty mass margin', 0.0, 451.3, 'differs', 0.0, 'no RCAIDE equivalent')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Comparison and printing
# ----------------------------------------------------------------------------------------------------------------------
def compare(rows, name, rcaide, flops, status, reproduced=None, reason='', tolerance=1e-3):
    # a 'match' row must agree with FLOPS; a 'differs' row must agree with the FLOPS equation evaluated with
    # RCAIDE's own input, which shows the difference is that input and nothing else
    if status == 'match':
        assert abs(rcaide - flops) <= tolerance * abs(flops), f"{name}: RCAIDE {rcaide:.2f} lb, FLOPS {flops:.2f} lb"
    else:
        assert abs(rcaide - reproduced) <= tolerance * max(abs(reproduced), 1.0), \
               f"{name}: RCAIDE {rcaide:.2f} lb no longer {reproduced:.2f} lb ({reason}); update this row"
    rows.append([name, rcaide, flops, status, reason])
    return


def print_table(rows):
    print(f"\n{'component':<22}{'RCAIDE [lb]':>13}{'FLOPS [lb]':>13}{'diff [%]':>10}  status")
    for name, rcaide, flops, status, reason in rows:
        diff = 100 * (rcaide - flops) / flops
        print(f"{name:<22}{rcaide:>13.1f}{flops:>13.1f}{diff:>10.2f}  {status}  {reason}")
    return


def print_operating_mass(rows):
    # the operating mass is the sum of every row; Aviary Mission.OPERATING_MASS = 95007 lbm, LSA2 line 260
    rcaide = sum(row[1] for row in rows)
    flops  = sum(row[2] for row in rows)
    print(f"\n{'operating mass':<22}{rcaide:>13.1f}{flops:>13.1f}{100 * (rcaide - flops) / flops:>10.2f}")
    print(f"{'Aviary OPERATING_MASS':<22}{'':>13}{95007.0:>13.1f}")
    assert abs(flops - 95007.0) <= 2e-4 * 95007.0, "the FLOPS rows no longer add up to the Aviary operating mass"
    return


if __name__ == '__main__':
    main()
