# RCAIDE/Library/Missions/Common/Pre_Process/geometry.py
# 
# 
# Created:  Apr 2023, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ---------------------------------------------------------------------------------------------------------------------- 
import RCAIDE
from RCAIDE.Framework.Core import Units, array_namespace
from RCAIDE.Library.Methods.Geometry.LOPA      import  compute_layout_of_passenger_accommodations
from RCAIDE.Library.Methods.Geometry.Planform  import  fuselage_planform, wing_planform , compute_fuel_volume 
from .configurations                           import  apply_configuration

# python imports 
import numpy as  np 
import os, sys
import pandas as pd
# ----------------------------------------------------------------------------------------------------------------------
#  geometry
# ----------------------------------------------------------------------------------------------------------------------  
def geometry(mission):
    """
    Initializes and processes geometry for mission segments

    Parameters
    ----------
    mission : Mission
        The mission containing segments to be analyzed
            - analyses.geometry : Analysis
                Stability analysis module
                - vehicle : Vehicle
                    Aircraft geometry definition
                    - wings : list
                        Wing geometry definitions
                - process.compute.lift.inviscid_wings : Process
                    Lift computation process
                - surrogates : Data
                    Stability surrogate models 
        
    
    Returns
    -------
    None
        Updates mission segment analyses directly
    
    Notes
    -----
    This function prepares the geometry for each mission segment 
    
    See Also
    --------
    RCAIDE.Library.Methods.Geometry.Planform
    RCAIDE.Framework.Mission.Segments
    """
    first_segment = None
    for segment in mission.segments:
        if segment.analyses.geometry is None:
            raise AssertionError('Geometry Analyses not defined')
        if first_segment is None:
            first_segment = segment

    # every segment flies the same vehicle, so its geometry is processed once
    apply_configuration(first_segment.analyses.vehicle, first_segment.configuration)
    geometry_preprocess_routine(first_segment.analyses)
    return

def geometry_preprocess_routine(analyses):
    settings = analyses.geometry.settings
    vehicle  = analyses.vehicle
    
    # initalize variables 
    sectional_area = 0
    length         = 0.
    largest_chord  = 0.
    largest_span   = 0.
    defined_cabins = False 
    NPF            = 0
    NPB            = 0
    NPE            = 0    
    # ================================================================================================================================================
    # update fuselage properties
    # ================================================================================================================================================  
    total_seats = 0
    for fuselage in vehicle.fuselages: 
        compute_layout_of_passenger_accommodations(fuselage) 
        fuselage_planform(fuselage) 
        length = array_namespace(length, fuselage.lengths.total).maximum(length, fuselage.lengths.total)
        sectional_area = fuselage.areas.front_projected
        
        for cabin in fuselage.cabins: 
            defined_cabins = True
            for cabin_class in cabin.classes:  
                if type(cabin_class) == RCAIDE.Library.Components.Fuselages.Cabins.Classes.Economy:
                    NPE +=  cabin_class.number_of_seats 
                elif type(cabin_class) == RCAIDE.Library.Components.Fuselages.Cabins.Classes.Business: 
                    NPB +=  cabin_class.number_of_seats 
                elif type(cabin_class) == RCAIDE.Library.Components.Fuselages.Cabins.Classes.First:
                    NPF +=  cabin_class.number_of_seats  
            total_seats += cabin.number_of_seats 
        for cabin in fuselage.cabins:     
            if cabin.number_of_passengers == 0: # if cabin class  passengers are not defined, use ratio of cabin to aircraft
                cabin.number_of_passengers = min(total_seats,int( np.round((cabin.number_of_seats / total_seats) *  vehicle.number_of_passengers)))
            
    # ================================================================================================================================================
    # update landing gear properties  
    # ================================================================================================================================================
    for landing_gear in  vehicle.landing_gears: 
        symm               = landing_gear.xz_plane_symmetric
        landing_gear.wheels = landing_gear.number_of_gear_types_in_tandem * landing_gear.number_of_wheels_in_gear_type * (symm + 1) 
    
    # ================================================================================================================================================
    # update wing properties
    # ================================================================================================================================================
    main_wing_chord = None
    for wing in vehicle.wings:
        # --------------------------------------------------------------------------------------------------------------------
        #  Blended Wing Body
        # --------------------------------------------------------------------------------------------------------------------
        if isinstance(wing, RCAIDE.Library.Components.Wings.Blended_Wing_Body):
            # compute planform properties
            wing_planform(wing)
            compute_layout_of_passenger_accommodations(wing)
            main_wing_chord = wing.chords.mean_aerodynamic

            # the centre-body root chord is the body axis, so a twisted centreline only offsets the angle of attack
            root_twist = wing.segments[list(wing.segments.keys())[0]].twist if len(wing.segments) > 0 else wing.twists.root
            if abs(root_twist) > 1e-6:
                print(f'Warning: {wing.tag} centreline twist is {root_twist / Units.degrees:.2f} deg. A blended wing body has no fuselage, '
                      f'so its root chord is the body axis; this twist tilts the body and offsets the angle of attack. '
                      f'Twist the other sections relative to the root chord instead.')

            # update reference properties 
            if settings.overwrite_reference:
                vehicle.reference_area = wing.areas.reference
                vehicle.LEMAC          = wing.LEMAC 
     
            for cabin in wing.cabins: 
                defined_cabins = True
                for cabin_class in cabin.classes:  
                    if type(cabin_class) == RCAIDE.Library.Components.Fuselages.Cabins.Classes.Economy:
                        NPE +=  cabin_class.number_of_seats
                    elif type(cabin_class) == RCAIDE.Library.Components.Fuselages.Cabins.Classes.Business:
                        NPB +=  cabin_class.number_of_seats
                    elif type(cabin_class) == RCAIDE.Library.Components.Fuselages.Cabins.Classes.First:
                        NPF +=  cabin_class.number_of_seats 
                total_seats += cabin.number_of_seats 
                
                if cabin.number_of_passengers == 0: # if cabin class  passengers are not defined, use ratio of cabin to aircraft
                    cabin.number_of_passengers =  min(total_seats,int( np.round((cabin.number_of_seats / total_seats) *  vehicle.number_of_passengers)))
                        
        # --------------------------------------------------------------------------------------------------------------------
        # All other wing surfaces
        # --------------------------------------------------------------------------------------------------------------------
        else: 
            wing_planform(wing)
            if isinstance(wing, RCAIDE.Library.Components.Wings.Main_Wing):
                main_wing_chord = wing.chords.mean_aerodynamic
            if isinstance(wing, RCAIDE.Library.Components.Wings.Main_Wing) and settings.overwrite_reference:
                vehicle.reference_area = wing.areas.reference
                vehicle.LEMAC          = wing.LEMAC 
             
        xp = array_namespace(wing.chords.mean_aerodynamic, wing.spans.projected, wing.chords.root, largest_chord, largest_span, length)

        # largest mean chord, span and length of this setup's components
        largest_chord = xp.maximum(largest_chord, wing.chords.mean_aerodynamic)
        largest_span  = xp.maximum(largest_span, wing.spans.projected)
        length        = xp.maximum(length, wing.chords.root)

        # max cross sectional area 
        sectional_area +=  wing.areas.front_projected

    # reference chord is the main wing MAC; the largest MAC of any lifting surface when no main wing is defined
    # ASSUMED: the reference span and the length are those of the components, so typed values are replaced
    vehicle.reference_chord = main_wing_chord if main_wing_chord is not None else largest_chord
    vehicle.reference_span  = largest_span
    vehicle.length          = length

    for network in  vehicle.networks: 
        for propulsor in network.propulsors:  
            sectional_area += (propulsor.diameter**2) * np.pi / 4.0
            
    vehicle.maximum_cross_sectional_area = sectional_area

    # --------------------------------------------------------------------------------------------------------------------
    # Update passenger imformation 
    # --------------------------------------------------------------------------------------------------------------------
  
    if  vehicle.number_of_passengers == 0:
        pass 
    else:   
        if defined_cabins:
            vehicle.number_of_first_class_seats    = NPF
            vehicle.number_of_business_class_seats = NPB
            vehicle.number_of_economy_class_seats  = NPE
            vehicle.number_of_seats                = total_seats
        else:
            vehicle.number_of_first_class_seats    = vehicle.number_of_passengers / 20.
            vehicle.number_of_business_class_seats = vehicle.number_of_passengers / 10.
            vehicle.number_of_economy_class_seats  = vehicle.number_of_passengers - NPF - NPB
            vehicle.number_of_seats                = vehicle.number_of_passengers

    # --------------------------------------------------------------------------------------------------------------------
    # Compute fuel volume  
    # -------------------------------------------------------------------------------------------------------------------- 
    compute_fuel_volume(vehicle, compute_fuel_volume=settings.compute_fuel_volume, update_max_fuel=settings.update_max_fuel)

    if settings.write_geometry_properties:
        write_geometry_to_excel(vehicle) 
               
    return 

def write_geometry_to_excel(vehicle):

    """
    Export vehicle geometry and related fuel/propulsor data to an Excel workbook.

    Parameters
    ----------
    vehicle : RCAIDE.Vehicle
        Vehicle object containing fuselages, wings, segments, networks, fuel tanks,
        and propulsors to be serialized into tabular sheets.

    Notes
    -----
    None
    """

    excel_filename = os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), os.path.splitext(os.path.basename(sys.argv[0]))[0] + "_geometry_description.xlsx")
    fuselage_rows = []
    wing_rows     = []
    segment_rows  = []
    fuel_rows     = []
    prop_rows     = []

    # Collect Fuselage Level Properties
    for fuselage in vehicle.fuselages:
        fuselage_rows.append({
            "Fuselage Tag"                           : fuselage.tag,
            "Fuselage Origin"                        : fuselage.origin[0],
            "Total Length (m)"                       : fuselage.lengths.total,
            "Nose Length (m)"                        : fuselage.lengths.nose,
            "Tail Length (m)"                        : fuselage.lengths.tail,
            "Maximum Height (m)"                     : fuselage.heights.maximum,
            "Width (m)"                              : fuselage.width,
            "Effective Diameter (m)"                 : fuselage.effective_diameter,
            "Fineness Nose"                          : fuselage.fineness.nose,
            "Fineness Tail"                          : fuselage.fineness.tail,
            "Front Projected Area (m^2)"             : fuselage.areas.front_projected,
            "Side Projected Area (m^2)"              : fuselage.areas.side_projected,
            "Wetted Area (m^2)"                      : fuselage.areas.wetted,
            "Passengers"                             : fuselage.number_of_passengers,
            "Seats"                                  : fuselage.number_of_seats,
        })

    # Collect wing-level properties
    for wing in vehicle.wings:
        wing_rows.append({
            "Wing Tag"                      : wing.tag,
            "Wing Origin"                   : wing.origin[0],
            "Projected Span (m)"            : wing.spans.projected,
            "Root Chord (m)"                : wing.chords.root,
            "Mean Aerodynamic Chord (m)"    : wing.chords.mean_aerodynamic,
            "Gross Aspect Ratio"            : wing.aspect_ratio,
            "Trapezoid Aspect Ratio"        : wing.spans.projected**2/wing.areas.reference,
            "LEMAC (m)"                     : wing.LEMAC,
            "Reference Area (m^2)"          : wing.areas.reference,
            "Wetted Area (m^2)"             : wing.areas.wetted,
            "XZ Symmetric"                  : wing.xz_plane_symmetric,
            "XY Symmetric"                  : wing.xy_plane_symmetric,
        })

        # Collect segment-level properties for each wing
        for segment in wing.segments:
            segment_rows.append({
                "Wing Tag"                      : wing.tag,
                "Segment Tag"                   : segment.tag,
                "Segment Origin"                : f'[{str(segment.origin[0][0])}, {str(segment.origin[0][1])}, {str(segment.origin[0][2])}]',
                "Spanwise Location (%)"         : segment.percent_span_location * 100.0,
                "Root Chord Fraction"           : segment.root_chord_percent,
                "Twist (deg)"                   : segment.twist / Units.degree,
                "Outboard Dihedral (deg)"       : segment.dihedral_outboard / Units.degree,
                "Quarter-Chord Sweep (deg)"     : segment.sweeps.quarter_chord / Units.degree,
                "Leading-Edge Sweep (deg)"      : segment.sweeps.leading_edge / Units.degree
            })

    # Collect fuel tank properties from fuel lines and busses
    for network in vehicle.networks:
        network_tag = getattr(network, "tag", None)

        # Propulsors
        for propulsor in network.propulsors:
            prop_rows.append({
                "Network Tag"           : network_tag,
                "Propulsor Origin"      : propulsor.origin[0],
                "Propulsor Tag"         : getattr(propulsor, "tag", None),
                "Type"                  : propulsor.__class__.__name__,
                "Length (m)"            : getattr(propulsor, "length", None),
                "Diameter (m)"          : getattr(propulsor, "diameter", None),
                "Bypass Ratio"          : getattr(propulsor, "bypass_ratio", None),
                "Sealevel Static Thrust [lbf]" : getattr(propulsor, "sealevel_static_thrust", None)/Units.lbf,
                "TSFC [lb/lbf-hr]"      : getattr(propulsor, "TSFC", None)[0][0]
            })
            
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank):
                fuel_tank = source
                fuel_rows.append({
                    "Network Tag"                  : network_tag,
                    "Tank Type"                    : str(type(fuel_tank)[0]).split('.')[-1],
                    "Fuel Tank Tag"                : fuel_tank.tag,
                    "Wing Tag"                     : getattr(fuel_tank, "wing_tag", None),
                    "Fuselage Tag"                 : getattr(fuel_tank, "fuselage_tag", None),
                    "Percent Span Location"        : getattr(fuel_tank, "percent_span_location", None),
                    "Segments Bounding Tank"       : getattr(fuel_tank, "segments_bounding_tank", None),
                    "Segments % Chord Start"       : getattr(fuel_tank, "segments_percent_chord_start", None),
                    "Segments % Chord End"         : getattr(fuel_tank, "segments_percent_chord_end", None),
                    "BWB Aft Tank"                 : getattr(fuel_tank, "transverse_tank", None),
                    "XZ Plane Symmetric"           : getattr(fuel_tank, "xz_plane_symmetric", None),
                    "Fuel Net Volume (m^3)"        : getattr(getattr(fuel_tank.fuel, "volume_properties", None), "net_volume", None) if fuel_tank.fuel else None,
                    "Fuel Gross Volume (m^3)"      : getattr(getattr(fuel_tank, "volume_properties", None), "gross_volume", None) if fuel_tank.fuel else None,
                    "Fuel Mass (kg)"               : getattr(getattr(fuel_tank.fuel, "mass_properties", None), "mass", None) if fuel_tank.fuel else None,
                })

    # Write to Excel with separate sheets for wings and segments
    with pd.ExcelWriter(excel_filename) as writer:
        pd.DataFrame(fuselage_rows).to_excel(writer, sheet_name='Fuselage_Properties', index=False)
        pd.DataFrame(wing_rows).to_excel(writer, sheet_name='Wing_Properties', index=False)
        pd.DataFrame(segment_rows).to_excel(writer, sheet_name='Segment_Properties', index=False)
        pd.DataFrame(fuel_rows).to_excel(writer, sheet_name='Fuel_Tanks', index=False)
        pd.DataFrame(prop_rows).to_excel(writer, sheet_name='Propulsors', index=False)
    
    print(f"Geometry Description written to Excel:\n  {excel_filename}")
    return 
