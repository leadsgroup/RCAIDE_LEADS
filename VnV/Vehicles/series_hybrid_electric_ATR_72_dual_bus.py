# series_hybrid_electric_ATR_72_dual_bus.py
#
# Created: 2026, network robustness regression
#
# Same airframe as series_hybrid_electric_ATR_72.py, but with a deliberately
# realistic dual-electrical-bus architecture instead of a single mixed bus:
#
#   - Main propulsive bus:   providers = 2x turboelectric_generator ONLY (no battery)
#   - Essential/standby bus: provider  = a small dedicated battery pack ONLY,
#                             consumer  = avionics
#
# The two buses are completely isolated from each other. Each bus is
# individually unambiguous (main bus: generator-only -> psi should resolve to
# 0; essential bus: battery-only -> psi should resolve to 1), but a
# vehicle-wide (rather than per-distributor) existence check for "are there
# batteries AND other electrical providers anywhere in the network" sees both
# a battery (on the essential bus) and generators (on the main bus) and
# concludes the whole vehicle is ambiguous -- which is wrong for both buses
# individually. This mirrors a real aircraft's standby-battery-bus
# architecture (kept electrically independent from the main generator bus for
# certification reasons), not a synthetic edge case.

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE imports
import RCAIDE
from   RCAIDE.Framework.Core import Units
from RCAIDE.Library.Methods.Powertrain.Propulsors.Electric_Rotor                          import design_electric_rotor
from RCAIDE.Library.Methods.Powertrain.Converters.Turboelectric_Generator                 import design_turboelectric_generator

# python imports
import numpy as np
from   copy import deepcopy
import os

# ----------------------------------------------------------------------
#   Main
# ----------------------------------------------------------------------
def vehicle_setup():
    # ------------------------------------------------------------------
    #   Initialize the Vehicle
    # ------------------------------------------------------------------

    vehicle = RCAIDE.Vehicle()
    vehicle.tag = 'ATR_72_dual_bus'

    # ------------------------------------------------------------------
    #   Vehicle-level Properties
    # ------------------------------------------------------------------

    # mass properties
    vehicle.mass_properties.max_takeoff               = 23000
    vehicle.mass_properties.takeoff                   = 23000
    vehicle.mass_properties.operating_empty           = 13600
    vehicle.mass_properties.max_zero_fuel             = 21000
    vehicle.mass_properties.cargo                     = 7400
    vehicle.mass_properties.center_of_gravity         = [[0,0,0]] # Unknown
    vehicle.mass_properties.max_fuel                  = 5000

    # envelope properties
    vehicle.flight_envelope.design_mach_number        = 0.41
    vehicle.flight_envelope.design_range              = 5471000 *Units.meter
    vehicle.flight_envelope.design_cruise_altitude    = 25000 *Units.feet
    vehicle.flight_envelope.ultimate_load             = 3.75
    vehicle.flight_envelope.positive_limit_load       = 1.5
    vehicle.flight_envelope.design_dynamic_pressure   = 4424

    # basic parameters
    vehicle.reference_area                            = 61.0
    vehicle.number_of_passengers                                = 72
    vehicle.systems.control                           = "fully powered"
    vehicle.systems.accessories                       = "short range"


    # ################################################# Landing Gear #############################################################

    main_gear                                = RCAIDE.Library.Components.Landing_Gear.Main_Landing_Gear()
    main_gear.tire_diameter                  = 34  *  Units.inches
    main_gear.rim_diameter                   = 16  *  Units.inches
    main_gear.tire_width                     = 10  *  Units.inches
    main_gear.strut_length                   = 1 *  Units.meter
    main_gear.wheels                         = 4
    main_gear.number_of_gear_types_in_tandem = 1
    main_gear.number_of_wheels_in_gear_type  = 2
    main_gear.xz_plane_symmetric             = True
    main_gear.origin = [[12.025, 2.050, -0.5]]  # gear CG at the 12.5 m axle (APM AC-ATR Fig. 2.2.5)
    vehicle.append_component(main_gear)

    nose_gear                                 = RCAIDE.Library.Components.Landing_Gear.Nose_Landing_Gear()
    nose_gear.tire_diameter                   = 17   *  Units.inches
    nose_gear.rim_diameter                    = 7    *  Units.inches
    nose_gear.tire_width                      = 17   *  Units.inches
    nose_gear.strut_length                    = 1 *  Units.meter
    nose_gear.wheels                          = 2
    nose_gear.number_of_gear_types_in_tandem  = 1
    nose_gear.number_of_wheels_in_gear_type   = 2
    nose_gear.origin = [[1.178, 0.000, -0.5]]  # gear CG at the 1.728 m axle (APM AC-ATR Fig. 2.2.5)
    vehicle.append_component(nose_gear)

    # ################################################# Wings #############################################################
    # ------------------------------------------------------------------
    #   Main Wing
    # ------------------------------------------------------------------

    wing                                  = RCAIDE.Library.Components.Wings.Main_Wing()
    wing.tag                              = 'main_wing'
    wing.areas.reference                  = 61.0
    wing.spans.projected                  = 27.12
    wing.aspect_ratio                     = (wing.spans.projected**2) /  wing.areas.reference
    wing.sweeps.quarter_chord             = 0.0
    wing.thickness_to_chord               = 0.1
    wing.chords.root                      = 2.7
    wing.chords.tip                       = 1.35
    wing.total_length                     = wing.chords.root
    wing.taper                            = wing.chords.tip/wing.chords.root
    wing.chords.mean_aerodynamic          = wing.chords.root * 2/3 * (( 1 + wing.taper + wing.taper**2 )/( 1 + wing.taper ))
    wing.areas.exposed                    = 2 * wing.areas.reference
    wing.areas.wetted                     = 2 * wing.areas.reference
    wing.origin                           = [[11.08,0,2.009316366]]
    wing.aerodynamic_center               = [11.08 + 0.25*wing.chords.root ,0,2.009316366]
    wing.vertical                         = False
    wing.xz_plane_symmetric               = True
    wing.dynamic_pressure_ratio           = 1.0


    # Wing Segments
    segment                               = RCAIDE.Library.Components.Wings.Segments.Segment()
    segment.tag                           = 'inboard'
    segment.percent_span_location         = 0.0
    segment.twist                         = 0.0 * Units.deg
    segment.root_chord_percent            = 1.
    segment.dihedral_outboard             = 0.0  * Units.degrees
    segment.sweeps.quarter_chord          = 0.0 * Units.degrees
    segment.thickness_to_chord            = .15
    wing.append_segment(segment)

    segment                               = RCAIDE.Library.Components.Wings.Segments.Segment()
    segment.tag                           = 'outboard'
    segment.percent_span_location         = 0.324
    segment.twist                         = 0.0 * Units.deg
    segment.root_chord_percent            = 1.0
    segment.dihedral_outboard             = 0.0 * Units.degrees
    segment.sweeps.leading_edge           = 4.7 * Units.degrees
    segment.thickness_to_chord            = .13
    wing.append_segment(segment)

    segment                               = RCAIDE.Library.Components.Wings.Segments.Segment()
    segment.tag                           = 'tip'
    segment.percent_span_location         = 1.
    segment.twist                         = 0. * Units.degrees
    segment.root_chord_percent            = wing.taper
    segment.thickness_to_chord            = 0.12
    segment.dihedral_outboard             = 0.
    segment.sweeps.quarter_chord          = 0.
    wing.append_segment(segment)

    # add to vehicle
    # control surfaces, as in the RESEARCH ATR_72 model (sizes not from a cited source)
    flap                          = RCAIDE.Library.Components.Wings.Control_Surfaces.Flap()
    flap.tag                      = 'flap'
    flap.span_fraction_start      = 0.1
    flap.span_fraction_end        = 0.727
    flap.deflection               = 0.0 * Units.degrees
    flap.configuration_type       = 'double_slotted'
    flap.chord_fraction           = 0.25
    wing.append_control_surface(flap)

    aileron                       = RCAIDE.Library.Components.Wings.Control_Surfaces.Aileron()
    aileron.tag                   = 'aileron'
    aileron.span_fraction_start   = 0.727
    aileron.span_fraction_end     = 1
    aileron.deflection            = 0.0 * Units.degrees
    aileron.chord_fraction        = 0.4
    wing.append_control_surface(aileron)

    vehicle.append_component(wing)

    # ------------------------------------------------------------------
    #  Horizontal Stabilizer
    # ------------------------------------------------------------------
    wing                         = RCAIDE.Library.Components.Wings.Horizontal_Tail()
    wing.tag                     = 'horizontal_stabilizer'
    wing.spans.projected         = 7.31  # APM AC-ATR Fig. 2.2.5
    wing.areas.reference         = 11.73  # APM AC-ATR Fig. 2.2.5
    wing.aspect_ratio            = (wing.spans.projected**2) /  wing.areas.reference
    wing.sweeps.leading_edge     = 11.56*Units.degrees
    wing.thickness_to_chord      = 0.15
    wing.chords.root             = 2.200130
    wing.chords.tip              = 1.009180
    wing.total_length            = wing.chords.root
    wing.taper                   = wing.chords.tip/wing.chords.root
    wing.chords.mean_aerodynamic = wing.chords.root * 2/3 * (( 1 + wing.taper + wing.taper**2 )/( 1 + wing.taper ))
    wing.twists.root             = 0 * Units.degrees
    wing.twists.tip              = 0 * Units.degrees
    wing.origin                  = [[25.505088,0,5.510942426]]
    wing.aerodynamic_center      = [25.505088+ 0.25*wing.chords.root,0,2.009316366]
    wing.vertical                = False
    wing.xz_plane_symmetric      = True
    wing.dynamic_pressure_ratio  = 1.0

    # add to vehicle
    # control surfaces, as in the RESEARCH ATR_72 model (sizes not from a cited source)
    elevator                       = RCAIDE.Library.Components.Wings.Control_Surfaces.Elevator()
    elevator.tag                   = 'elevator'
    elevator.span_fraction_start   = 0.1
    elevator.span_fraction_end     = 0.9
    elevator.deflection            = 0.0  * Units.deg
    elevator.chord_fraction        = 0.3
    wing.append_control_surface(elevator)

    vehicle.append_component(wing)

    # ------------------------------------------------------------------
    #   Vertical Stabilizer
    # ------------------------------------------------------------------
    wing                                   = RCAIDE.Library.Components.Wings.Vertical_Tail()
    wing.tag                               = 'vertical_stabilizer'
    wing.spans.projected                   = 4.5
    wing.areas.reference                   = 12.7
    wing.sweeps.quarter_chord              = 54 * Units.degrees
    wing.thickness_to_chord                = 0.1
    wing.aspect_ratio                      = (wing.spans.projected**2) /  wing.areas.reference
    wing.chords.root                       = 8.75
    wing.chords.tip                        = 1.738510759
    wing.total_length                      = wing.chords.root
    wing.taper                             = wing.chords.tip/wing.chords.root
    wing.chords.mean_aerodynamic           = wing.chords.root * 2/3 * (( 1 + wing.taper + wing.taper**2 )/( 1 + wing.taper ))
    wing.areas.exposed                     = 2 * wing.areas.reference
    wing.areas.wetted                      = 2 * wing.areas.reference
    wing.twists.root                       = 0 * Units.degrees
    wing.twists.tip                        = 0 * Units.degrees
    wing.origin                            = [[17.34807199,0,1.3]]
    wing.aerodynamic_center                = [17.34807199,0,1.3+ 0.25*wing.chords.root]
    wing.vertical                          = True
    wing.xz_plane_symmetric                = False
    wing.t_tail                            = True
    wing.dynamic_pressure_ratio            = 1.0

    # Wing Segments
    segment                               = RCAIDE.Library.Components.Wings.Segments.Segment()
    segment.tag                           = 'segment_1'
    segment.percent_span_location         = 0.0
    segment.twist                         = 0.0
    segment.root_chord_percent            = 1.0
    segment.dihedral_outboard             = 0.0
    segment.sweeps.leading_edge           = 75 * Units.degrees
    segment.thickness_to_chord            = 0.15
    wing.append_segment(segment)

    segment                               = RCAIDE.Library.Components.Wings.Segments.Segment()
    segment.tag                           = 'segment_2'
    segment.percent_span_location         = 1.331360381/wing.spans.projected
    segment.twist                         = 0.0
    segment.root_chord_percent            = 4.25/wing.chords.root
    segment.dihedral_outboard             = 0
    segment.sweeps.leading_edge           = 54 * Units.degrees
    segment.thickness_to_chord            = 0.15
    wing.append_segment(segment)

    segment                               = RCAIDE.Library.Components.Wings.Segments.Segment()
    segment.tag                           = 'segment_3'
    segment.percent_span_location         = 3.058629978/wing.spans.projected
    segment.twist                         = 0.0
    segment.root_chord_percent            = 2.35/wing.chords.root
    segment.dihedral_outboard             = 0
    segment.sweeps.leading_edge           = 31 * Units.degrees
    segment.thickness_to_chord            = 0.13
    wing.append_segment(segment)

    segment                               = RCAIDE.Library.Components.Wings.Segments.Segment()
    segment.tag                           = 'segment_4'
    segment.percent_span_location         = 4.380739035/wing.spans.projected
    segment.twist                         = 0.0
    segment.root_chord_percent            = 2.190082795/wing.chords.root
    segment.dihedral_outboard             = 0
    segment.sweeps.leading_edge           = 52 * Units.degrees
    segment.thickness_to_chord            = 0.13
    wing.append_segment(segment)

    segment                               = RCAIDE.Library.Components.Wings.Segments.Segment()
    segment.tag                           = 'segment_5'
    segment.percent_span_location         = 1.0
    segment.twist                         = 0.0
    segment.root_chord_percent            = 1.3/wing.chords.root
    segment.dihedral_outboard             = 0
    segment.sweeps.leading_edge           = 0 * Units.degrees
    segment.thickness_to_chord            = 0.13
    wing.append_segment(segment)

    # add to vehicle
    # control surfaces, as in the RESEARCH ATR_72 model (sizes not from a cited source)
    rudder                       = RCAIDE.Library.Components.Wings.Control_Surfaces.Rudder()
    rudder.tag                   = 'rudder'
    rudder.span_fraction_start   = 0.09
    rudder.span_fraction_end     = 1
    rudder.deflection            = 0.0  * Units.deg
    rudder.chord_fraction        = 0.3
    wing.append_control_surface(rudder)

    vehicle.append_component(wing)


    ## ########################################################## Landing Gear Pods  ################################################################
    landing_gear_pod                                    = RCAIDE.Library.Components.Booms.Boom()
    landing_gear_pod.tag                                = 'landing_gear_pod'
    landing_gear_pod.origin                             = [[  9.82, 0,  -0.082]]
    landing_gear_pod.lengths.total                      = 6
    landing_gear_pod.width                              = 3.5
    landing_gear_pod.heights.maximum                    = 1.30
    landing_gear_pod.heights.at_quarter_length          = 1.05
    landing_gear_pod.heights.at_three_quarters_length   = 1.05
    landing_gear_pod.effective_diameter                 = 3.5
    landing_gear_pod.areas.wetted                       = 8.6715
    landing_gear_pod.areas.front_projected              = np.pi *( 1.30 / 2)*( 3.5   / 2)
    landing_gear_pod.differential_pressure              = 0.

    # Segment
    segment                           = RCAIDE.Library.Components.Booms.Segments.Segment()
    segment.tag                       = 'segment_1'
    segment.percent_x_location        = 0
    segment.percent_z_location        = 0
    segment.height                    = 0.01
    segment.width                     = 2.35
    landing_gear_pod.append_segment(segment)

    # Segment
    segment                           = RCAIDE.Library.Components.Booms.Segments.Segment()
    segment.tag                       = 'segment_2'
    segment.percent_x_location        = 1.14 / landing_gear_pod.lengths.total
    segment.percent_z_location        = -0.25 / landing_gear_pod.lengths.total
    segment.height                    = 1.05
    segment.width                     = 3.15
    landing_gear_pod.append_segment(segment)

    # Segment
    segment                           = RCAIDE.Library.Components.Booms.Segments.Segment()
    segment.tag                       = 'segment_3'
    segment.percent_x_location        = 3 / landing_gear_pod.lengths.total
    segment.percent_z_location        = -0.25 /landing_gear_pod.lengths.total
    segment.height                    = 1.30
    segment.width                     = 3.5
    landing_gear_pod.append_segment(segment)


    # Segment
    segment                           = RCAIDE.Library.Components.Booms.Segments.Segment()
    segment.tag                       = 'segment_4'
    segment.percent_x_location        = 4.86 /landing_gear_pod.lengths.total
    segment.percent_z_location        =  -0.25 /landing_gear_pod.lengths.total
    segment.height                    = 1.05
    segment.width                     = 3.15
    landing_gear_pod.append_segment(segment)

    # Segment
    segment                           = RCAIDE.Library.Components.Booms.Segments.Segment()
    segment.tag                       = 'segment_5'
    segment.percent_x_location        = 6  /landing_gear_pod.lengths.total
    segment.percent_z_location        = 0
    segment.height                    = 0.01
    segment.width                     = 2.35
    landing_gear_pod.append_segment(segment)

    # add to vehicle
    vehicle.append_component(landing_gear_pod)


    # ########################################################## Fuselage  ################################################################
    # ------------------------------------------------------------------
    #  Fuselage
    # ------------------------------------------------------------------
    fuselage = RCAIDE.Library.Components.Fuselages.Fuselage()
    fuselage.tag = 'fuselage'
    fuselage.seats_abreast                      = 4
    fuselage.seat_pitch                         = 18
    fuselage.fineness.nose                      = 1.6
    fuselage.fineness.tail                      = 2.
    fuselage.lengths.total                      = 27.12
    fuselage.lengths.nose                       = 3.375147531
    fuselage.lengths.tail                       = 9.2
    fuselage.effective_diameter                 = 2.985093814
    fuselage.lengths.cabin                      = fuselage.lengths.total- (fuselage.lengths.nose + fuselage.lengths.tail  )
    fuselage.width                              = 2.985093814
    fuselage.heights.maximum                    = 2.755708426
    fuselage.areas.side_projected               = fuselage.heights.maximum * fuselage.lengths.total * Units['meters**2']
    fuselage.areas.wetted                       = np.pi * fuselage.width   * fuselage.lengths.total * Units['meters**2']
    fuselage.areas.front_projected              = np.pi * (fuselage.width/2) **2
    fuselage.differential_pressure              = 5.0e4 * Units.pascal
    fuselage.heights.at_quarter_length          = fuselage.heights.maximum * Units.meter
    fuselage.heights.at_three_quarters_length   = fuselage.heights.maximum * Units.meter
    fuselage.heights.at_wing_root_quarter_chord = fuselage.heights.maximum* Units.meter

     # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_1'
    segment.percent_x_location                  = 0.0000
    segment.percent_z_location                  = 0.0000
    segment.height                              = 1E-3
    segment.width                               = 1E-3
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_2'
    segment.percent_x_location                  = 0.08732056/fuselage.lengths.total
    segment.percent_z_location                  = 0.0000
    segment.height                              = 0.459245202
    segment.width                               = 0.401839552
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_3'
    segment.percent_x_location                  = 0.197094977/fuselage.lengths.total
    segment.percent_z_location                  = 0.001
    segment.height                              = 0.688749197
    segment.width                               = 0.918490404
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_4'
    segment.percent_x_location                  = 0.41997031/fuselage.lengths.total
    segment.percent_z_location                  = 0.0000
    segment.height                              = 0.975896055
    segment.width                               = 1.320329956
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_5'
    segment.percent_x_location                  = 0.753451685/fuselage.lengths.total
    segment.percent_z_location                  = 0.0014551442477876075 # this is given as a percentage of the fuselage length i.e. location of the center of the cross section/fuselage length
    segment.height                              = 1.320329956
    segment.width                               = 1.664763858
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_6'
    segment.percent_x_location                  = 1.14389933/fuselage.lengths.total
    segment.percent_z_location                  = 0.0036330994100294946
    segment.height                              = 1.607358208
    segment.width                               = 2.009316366
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_7'
    segment.percent_x_location                  = 1.585491874/fuselage.lengths.total
    segment.percent_z_location                  = 0.008262262758112099
    segment.height                              = 2.18141471
    segment.width                               = 2.411155918
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_8'
    segment.percent_x_location                  = 2.031242539/fuselage.lengths.total
    segment.percent_z_location                  = 0.013612882669616513
    segment.height                              = 2.468442962
    segment.width                               = 2.698065563
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_9'
    segment.percent_x_location                  = 2.59009412/fuselage.lengths.total
    segment.percent_z_location                  = 0.01636321766224188
    segment.height                              = 2.640659912
    segment.width                               = 2.812876863
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_10'
    segment.percent_x_location                  = 3.375147531/fuselage.lengths.total
    segment.percent_z_location                  = 0.01860240047935103
    segment.height                              = 2.755708426
    segment.width                               = 2.985093814
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_11'
    segment.percent_x_location                  = 17.01420312/fuselage.lengths.total
    segment.percent_z_location                  = 0.01860240047935103
    segment.height                              = 2.755708426
    segment.width                               = 2.985093814
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_12'
    segment.percent_x_location                  = 18.64210783/fuselage.lengths.total
    segment.percent_z_location                  = 0.01860240047935103
    segment.height                              = 2.698302776
    segment.width                               = 2.927925377
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_13'
    segment.percent_x_location                  = 22.7416002/fuselage.lengths.total
    segment.percent_z_location                  = 0.043363795685840714
    segment.height                              = 1.779575158
    segment.width                               = 1.722050901
    fuselage.append_segment(segment)

    # Segment
    segment                                     = RCAIDE.Library.Components.Fuselages.Segments.Segment()
    segment.tag                                 = 'segment_14'
    segment.percent_x_location                  = 1.
    segment.percent_z_location                  = 0.06630560070058995
    segment.height                              = 0.401839552
    segment.width                               = 0.401839552
    fuselage.append_segment(segment)

    # add to vehicle
    vehicle.append_component(fuselage)

    # ########################################################  Energy Network  #########################################################
    net                                         = RCAIDE.Framework.Networks.Network()

    #------------------------------------------------------------------------------------------------------------------------------------
    # Main propulsive bus -- fed ONLY by the two turboelectric generators, no battery
    #------------------------------------------------------------------------------------------------------------------------------------
    bus                              = RCAIDE.Library.Components.Powertrain.Distributors.Electrical_Bus()
    bus.tag                          = 'propulsive_bus'
    # A generator-only bus has no source to derive voltage from automatically
    # (see Electrical_Bus.initialize()), so it must be set explicitly here.
    bus.design_voltage               = 800.0

    #------------------------------------------------------------------------------------------------------------------------------------
    #  Starboard Propulsor
    #------------------------------------------------------------------------------------------------------------------------------------
    starboard_propulsor                              = RCAIDE.Library.Components.Powertrain.Propulsors.Electric_Rotor()
    starboard_propulsor.tag                          = 'starboard_propulsor'

    # Electronic Speed Controller
    esc                                              = RCAIDE.Library.Components.Powertrain.Modulators.Electronic_Speed_Controller()
    esc.tag                                          = 'esc_1'
    esc.efficiency                                   = 0.95
    esc.origin                                       = [[ 9.111545 ,4.219315295, 1.616135105]]
    esc.nominal_voltage                              = bus.design_voltage
    starboard_propulsor.electronic_speed_controller  = esc

    # Propeller
    propeller                                        = RCAIDE.Library.Components.Powertrain.Converters.Propeller()
    propeller.tag                                    = 'propeller_1'
    propeller.tip_radius                             = 13*Units.ft / 2
    propeller.number_of_blades                       = 6
    propeller.hub_radius                             = 20.  * Units.inches / 2
    propeller.cruise.design_freestream_velocity      = 270 * Units.kts
    propeller.cruise.design_angular_velocity         = 1200 *  Units.rpm
    propeller.cruise.design_altitude                 = 25000. * Units.feet
    propeller.cruise.design_thrust                   = 15000 * Units.N

    propeller.origin                                 = [[ 9.111545 ,4.219315295, 1.616135105]]
    ospath                                           = os.path.abspath(__file__)
    separator                                        = os.path.sep
    rel_path                                         = os.path.dirname(ospath)   + separator
    airfoil                                          = RCAIDE.Library.Components.Airfoils.Airfoil()
    airfoil.tag                                      = 'NACA_4412'
    airfoil.coordinate_file                          =  rel_path + 'Airfoils' + separator + 'NACA_4412.txt'   # absolute path
    airfoil.polar_files                              =[ rel_path + 'Airfoils' + separator + 'Polars' + separator + 'NACA_4412_polar_Re_50000.txt',
                                                        rel_path + 'Airfoils' + separator + 'Polars' + separator + 'NACA_4412_polar_Re_100000.txt',
                                                        rel_path + 'Airfoils' + separator + 'Polars' + separator + 'NACA_4412_polar_Re_200000.txt',
                                                        rel_path + 'Airfoils' + separator + 'Polars' + separator + 'NACA_4412_polar_Re_500000.txt',
                                                        rel_path + 'Airfoils' + separator + 'Polars' + separator + 'NACA_4412_polar_Re_1000000.txt']
    propeller.append_airfoil(airfoil)
    propeller.airfoil_polar_stations                 = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
    starboard_propulsor.rotor                        = propeller

    # DC_Motor
    motor                                            = RCAIDE.Library.Components.Powertrain.Converters.DC_Motor()
    motor.efficiency                                 = 0.98
    motor.origin                                     = [[ 9.111545 ,4.219315295, 1.616135105]]
    motor.nominal_voltage                            = bus.design_voltage * 0.7
    motor.no_load_current                            = 1
    starboard_propulsor.motor                        = motor

    # design starboard propulsor
    design_electric_rotor(starboard_propulsor)

    #------------------------------------------------------------------------------------------------------------------------------------
    #   Nacelle
    #------------------------------------------------------------------------------------------------------------------------------------
    nacelle                                     = RCAIDE.Library.Components.Nacelles.Stack_Nacelle()
    nacelle.tag                                 = 'nacelle_1'
    nacelle.length                              = 5
    nacelle.diameter                            = 0.85
    nacelle.areas.wetted                        = 1.0
    nacelle.origin                              = [[ 9.111545 ,4.219315295, 1.616135105]]
    nacelle.flow_through                        = False

    nac_segment                                 = RCAIDE.Library.Components.Nacelles.Segments.Segment()
    nac_segment.tag                             = 'segment_1'
    nac_segment.percent_x_location              = 0.0
    nac_segment.height                          = 0.0
    nac_segment.width                           = 0.0
    nacelle.append_segment(nac_segment)

    nac_segment                                 = RCAIDE.Library.Components.Nacelles.Segments.Segment()
    nac_segment.tag                             = 'segment_2'
    nac_segment.percent_x_location              = 0.2 /  nacelle.length
    nac_segment.percent_z_location              = 0
    nac_segment.height                          = 0.4
    nac_segment.width                           = 0.4
    nacelle.append_segment(nac_segment)

    nac_segment                                 = RCAIDE.Library.Components.Nacelles.Segments.Segment()
    nac_segment.tag                             = 'segment_3'
    nac_segment.percent_x_location              = 0.6 /  nacelle.length
    nac_segment.percent_z_location              = 0
    nac_segment.height                          = 0.52
    nac_segment.width                           = 0.700
    nacelle.append_segment(nac_segment)

    nac_segment                                 = RCAIDE.Library.Components.Nacelles.Segments.Segment()
    nac_segment.tag                             = 'segment_4'
    nac_segment.percent_x_location              = 0.754 /  nacelle.length
    nac_segment.percent_z_location              = -0.16393 /  nacelle.length
    nac_segment.height                          = 0.9
    nac_segment.width                           = 0.85
    nacelle.append_segment(nac_segment)

    nac_segment                                 = RCAIDE.Library.Components.Nacelles.Segments.Segment()
    nac_segment.tag                             = 'segment_5'
    nac_segment.percent_x_location              = 1.154  /  nacelle.length
    nac_segment.percent_z_location              = -0.0819  /  nacelle.length
    nac_segment.height                          = 0.8
    nac_segment.width                           = 0.85
    nacelle.append_segment(nac_segment)

    nac_segment                                 = RCAIDE.Library.Components.Nacelles.Segments.Segment()
    nac_segment.tag                             = 'segment_6'
    nac_segment.percent_x_location              = 3.414   / nacelle.length
    nac_segment.percent_z_location              = 0.08197  /  nacelle.length
    nac_segment.height                          = 0.6
    nac_segment.width                           = 0.85
    nacelle.append_segment(nac_segment)

    nac_segment                                 = RCAIDE.Library.Components.Nacelles.Segments.Segment()
    nac_segment.tag                             = 'segment_7'
    nac_segment.percent_x_location              = 0.96
    nac_segment.percent_z_location              = 0.08197  /  nacelle.length
    nac_segment.height                          = 0.3
    nac_segment.width                           = 0.50
    nacelle.append_segment(nac_segment)

    nac_segment                                 = RCAIDE.Library.Components.Nacelles.Segments.Segment()
    nac_segment.tag                             = 'segment_8'
    nac_segment.percent_x_location              = 1.0
    nac_segment.percent_z_location              = 0
    nac_segment.height                          = 0.001
    nac_segment.width                           = 0.001
    nacelle.append_segment(nac_segment)

    starboard_propulsor.nacelle =  nacelle

    # append propulsor to distribution line
    net.propulsors.append(starboard_propulsor)

    #------------------------------------------------------------------------------------------------------------------------------------
    # Port Propulsor
    #------------------------------------------------------------------------------------------------------------------------------------
    port_propulsor                                     = deepcopy(starboard_propulsor)
    port_propulsor.tag                                 = "port_propulsor"
    port_propulsor.electronic_speed_controller.origin  = [[ 9.111545 ,-4.219315295, 1.616135105]]
    port_propulsor.electronic_speed_controller.tag     = 'port_propulsor_esc'
    port_propulsor.rotor.tag                           = 'port_propulsor_propeller'
    port_propulsor.rotor.origin                        =  [[ 9.111545 ,-4.219315295, 1.616135105]]
    port_propulsor.nacelle.tag                         = 'port_propulsor_nacelle'
    port_propulsor.nacelle.origin                      =  [[ 9.111545 ,-4.219315295, 1.616135105]]
    port_propulsor.motor.tag                           = 'port_propulsor_motor'
    port_propulsor.motor.origin                        =  [[ 9.111545 ,-4.219315295, 1.616135105]]

    # append propulsor to distribution line
    net.propulsors.append(port_propulsor)

    #------------------------------------------------------------------------------------------------------------------------------------
    # Assign propulsive bus to propulsors
    starboard_propulsor.assigned_distributors = [[bus.tag]]
    port_propulsor.assigned_distributors      = [[bus.tag]]
    net.distributors.append(bus)

    #-------------------------------------------------------------------------------------------------------------------------
    # Fuel Distribution Line
    #-------------------------------------------------------------------------------------------------------------------------
    fuel_line                                  = RCAIDE.Library.Components.Powertrain.Distributors.Fuel_Line()
    fuel_line.working_fluid                    = RCAIDE.Library.Attributes.Propellants.Jet_A1()

    #------------------------------------------------------------------------------------------------------------------------------------
    # Turboelectric_Generator
    #------------------------------------------------------------------------------------------------------------------------------------
    turboelectric_generator                                     = RCAIDE.Library.Components.Powertrain.Converters.Turboelectric_Generator()
    turboelectric_generator.origin                              = [[ 15 ,0, 1.616135105]]
    turboelectric_generator.length                              = 0.945

    #------------------------------------------------------------------------------------------------------------------------------------
    # Turboshaft of the Turboelectric_Generator
    turboshaft                          = RCAIDE.Library.Components.Powertrain.Converters.Turboshaft()
    turboelectric_generator.turboshaft  = turboshaft
    turboshaft.design_altitude          = 25000*Units.ft
    turboshaft.design_mach_number       = 0.5
    turboshaft.design_power             = 3E6 *Units.W
    turboshaft.design_angular_velocity  = 30000.0*Units.rpm

    # working fluid
    turboshaft.working_fluid          = RCAIDE.Library.Attributes.Gases.Air()
    ram                                                       = RCAIDE.Library.Components.Powertrain.Converters.Ram()
    ram.tag                                                   = 'ram'
    turboshaft.ram                    = ram

    # inlet nozzle
    inlet_nozzle                                              = RCAIDE.Library.Components.Powertrain.Converters.Compression_Nozzle()
    inlet_nozzle.tag                                          = 'inlet nozzle'
    inlet_nozzle.polytropic_efficiency                        = 0.98
    inlet_nozzle.pressure_ratio                               = 0.98
    turboshaft.inlet_nozzle           = inlet_nozzle

    # compressor
    compressor                                                = RCAIDE.Library.Components.Powertrain.Converters.Compressor()
    compressor.tag                                            = 'compressor'
    compressor.polytropic_efficiency                          = 0.91
    compressor.pressure_ratio                                 = 4.35
    compressor.mass_flow_rate                                 = 1.9
    turboshaft.compressor             = compressor

    # low pressure turbine
    low_pressure_turbine                                      = RCAIDE.Library.Components.Powertrain.Converters.Turbine()
    low_pressure_turbine.tag                                  ='lpt'
    low_pressure_turbine.mechanical_efficiency                = 0.99
    low_pressure_turbine.polytropic_efficiency                = 0.93
    turboshaft.low_pressure_turbine   = low_pressure_turbine

    # high pressure turbine
    high_pressure_turbine                                     = RCAIDE.Library.Components.Powertrain.Converters.Turbine()
    high_pressure_turbine.tag                                 ='hpt'
    high_pressure_turbine.mechanical_efficiency               = 0.99
    high_pressure_turbine.polytropic_efficiency               = 0.93
    turboshaft.high_pressure_turbine  = high_pressure_turbine

    # combustor
    combustor                                                 = RCAIDE.Library.Components.Powertrain.Converters.Combustor()
    combustor.tag                                             = 'Comb'
    combustor.efficiency                                      = 0.99
    combustor.alphac                                          = 1.0
    combustor.turbine_inlet_temperature                       = 889
    combustor.pressure_ratio                                  = 0.95
    combustor.fuel_data                                       = RCAIDE.Library.Attributes.Propellants.Jet_A()
    turboshaft.combustor              = combustor

    # core nozzle
    core_nozzle                                               = RCAIDE.Library.Components.Powertrain.Converters.Expansion_Nozzle()
    core_nozzle.tag                                           = 'core nozzle'
    core_nozzle.polytropic_efficiency                         = 0.95
    core_nozzle.pressure_ratio                                = 0.99
    turboshaft.core_nozzle            = core_nozzle

    #-----------------------------------------------------------------------------------------------------------------------------------
    # Generator of the Turboelectric_Generator
    generator                         = RCAIDE.Library.Components.Powertrain.Converters.Generator()
    turboelectric_generator.generator = generator
    generator.efficiency              = 0.98
    generator.nominal_voltage         = bus.design_voltage
    generator.no_load_current         = 1
    generator.design_power            = turboshaft.design_power
    generator.design_angular_velocity = turboshaft.design_angular_velocity

    # design turboelectric_generator
    design_turboelectric_generator(turboelectric_generator)

    # Two identical generators are the SOLE providers on the propulsive bus --
    # no battery here. This bus is individually unambiguous (psi should
    # resolve to 0.0, all-generator).
    turboelectric_generator.power_split_ratio     = 0.5
    turboelectric_generator.assigned_distributors = [[fuel_line.tag, bus.tag]]
    net.converters.append(turboelectric_generator)

    turboelectric_generator_2 = deepcopy(turboelectric_generator)
    turboelectric_generator_2.tag  = 'turboelectric_generator_2'
    net.converters.append(turboelectric_generator_2)

    #-------------------------------------------------------------------------------------------------------------------------
    #  Energy Source: Fuel Tank
    #-------------------------------------------------------------------------------------------------------------------------
    # fuel tank
    fuel_tank                                        = RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank()
    fuel_tank.origin                                 = vehicle.wings.main_wing.origin
    fuel_tank.fuel                                   = RCAIDE.Library.Attributes.Propellants.Jet_A1()
    fuel_tank.fuel.mass_properties.mass              = vehicle.mass_properties.max_fuel
    fuel_tank.fuel.origin                            = vehicle.wings.main_wing.mass_properties.center_of_gravity
    fuel_tank.fuel.mass_properties.center_of_gravity = vehicle.wings.main_wing.aerodynamic_center
    fuel_tank.volume_properties.internal             = fuel_tank.fuel.mass_properties.mass/fuel_tank.fuel.density

    fuel_tank.assigned_distributors = [[fuel_line.tag]]
    net.sources.append(fuel_tank)

    # Append fuel line to network
    net.distributors.append(fuel_line)

    #------------------------------------------------------------------------------------------------------------------------------------
    # Essential/standby bus -- fed ONLY by a small dedicated battery, powers
    # ONLY avionics. Completely isolated from the propulsive bus above,
    # mirroring a real aircraft's standby-battery architecture.
    #------------------------------------------------------------------------------------------------------------------------------------
    essential_bus                    = RCAIDE.Library.Components.Powertrain.Distributors.Electrical_Bus()
    essential_bus.tag                = 'essential_bus'

    essential_battery_pack                                        = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack()
    essential_battery_pack.tag                                    = 'essential_battery_pack'
    essential_bat_module                                          = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules.Lithium_Ion_NMC()
    essential_bat_module.electrical_configuration.series          = 20
    essential_bat_module.electrical_configuration.parallel        = 4
    essential_bat_module.cell.nominal_capacity                    = 3.8
    essential_bat_module.geometric_configuration.normal_count     = 4
    essential_bat_module.geometric_configuration.parallel_count   = 4

    for _ in range(2):
        essential_bat_copy = deepcopy(essential_bat_module)
        essential_battery_pack.append_module(essential_bat_copy)

    essential_battery_pack.battery_module_electric_configuration = 'Series'
    essential_battery_pack.assigned_distributors                 = [[essential_bus.tag]]
    net.sources.append(essential_battery_pack)
    essential_battery_pack.initialize(net)

    #------------------------------------------------------------------------------------------------------------------------------------
    # Avionics -- the essential bus's sole consumer
    #------------------------------------------------------------------------------------------------------------------------------------
    avionics                     = RCAIDE.Library.Components.Powertrain.Systems.Avionics()
    avionics.power_draw          = 30. # Watts
    avionics.assigned_distributors = [[essential_bus.tag]]
    net.systems.append(avionics)

    net.distributors.append(essential_bus)

    # Append energy network to aircraft
    vehicle.append_energy_network(net)

    # ------------------------------------------------------------------
    #   Carbon fiber sandwich construction of the propeller blades
    # ------------------------------------------------------------------
    Materials = RCAIDE.Library.Attributes.Materials
    for network in vehicle.networks:
        for propulsor in network.propulsors:
            if 'rotor' in propulsor:
                propulsor.rotor.structural.construction.torsion_carrier = Materials.Bidirectional_Carbon_Fiber()
                propulsor.rotor.structural.construction.shear_carrier   = Materials.Bidirectional_Carbon_Fiber()
                propulsor.rotor.structural.construction.bending_carrier = Materials.Unidirectional_Carbon_Fiber()
                propulsor.rotor.structural.construction.core            = Materials.Carbon_Fiber_Honeycomb()
                propulsor.rotor.structural.construction.adhesive        = Materials.Epoxy()

    return vehicle

# ----------------------------------------------------------------------
#   Define the Configurations
# ---------------------------------------------------------------------

def configs_setup(vehicle):

    # ------------------------------------------------------------------
    #   Initialize Configurations
    # ------------------------------------------------------------------

    configs         = RCAIDE.Library.Components.Configs.Config.Container()
    base_config     = RCAIDE.Library.Components.Configs.Config(vehicle)
    base_config.tag = 'base'
    configs.append(base_config)
    return configs
