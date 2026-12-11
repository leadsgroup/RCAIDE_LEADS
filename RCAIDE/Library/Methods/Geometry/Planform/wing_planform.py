# RCAIDE/Library/Methods/Geometry/Planform/wing_planform.py
# 
# 
# Created:  Jul 2024, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE 
from RCAIDE.Framework.Core import array_namespace
from RCAIDE.Library.Methods.Geometry.Planform.convert_sweep import convert_sweep_segments
from RCAIDE.Library.Methods.Geometry.Airfoil                import  compute_naca_4series, import_airfoil_geometry
from RCAIDE.Library.Methods.Geometry.Planform.compute_segment_centroid import compute_segment_centroid

# package imports 
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Wing Segmented Planform
# ----------------------------------------------------------------------------------------------------------------------    
def wing_planform(wing, double_slotted_flap_area_factor=1.37, triple_slotted_flap_area_factor=1.55):
    """Computes standard wing planform values.

    Assumptions:
    Multisegmented wing. There is no unexposed wetted area, ie wing area that
    intersects inside a fuselage. Aerodynamic center is at 25% mean aerodynamic chord.
    A slotted flap's area is its stowed planform area times a factor for the elements nested under the wing.

    Source:
    Flap area factors: total element chord over stowed flap chord of the double (0.15c + 0.295c) and triple
    (0.15c + 0.235c + 0.12c) slotted flaps with a 0.325c stowed chord in Omar, Zierten and Mahal, NASA CR-2214, 1973,
    pp. 9-10. Rudolph, NASA CR-4746, 1996, Table 4.1, gives flap weight per stowed area 1.06 to 1.48 (double) and
    1.69 (triple) times that of a single-slotted flap.

    Inputs:
    wing.
      chords.root              [m]
      spans.projected          [m]
      symmetric                <boolean> Determines if wing is symmetric
      control_surfaces         flaps use configuration_type ('double_slotted', 'triple_slotted', else one element)
    double_slotted_flap_area_factor  [-] total over stowed area of a double slotted flap
    triple_slotted_flap_area_factor  [-] total over stowed area of a triple slotted flap

    Outputs:
    wing.
      spans.total                [m]
      chords.tip                 [m]
      chords.mean_aerodynamics   [m]
      wing.chords.mean_geometric [m]
      areas.reference            [m^2]
      taper                      [-]
      sweeps.quarter_chord       [radians]
      aspect_ratio               [-]
      thickness_to_chord         [-]
      dihedral                   [radians]
      
      aerodynamic_center         [m]      x, y, and z location

        
    
    Properties Used:
    N/A
    """ 
    sym  = wing.xz_plane_symmetric
    # a wing given without segments is defined by its reference area, aspect ratio, taper and sweep: its root and tip
    # segments are set from those at every pass, so one set of formulas serves both kinds of wing and a second pass
    # gives the same wing
    planform_defined = len(wing.segments) < 2 or wing.segments_from_planform
    if planform_defined:
        set_root_and_tip_segments(wing)
        defined_area         = wing.areas.reference
        defined_aspect_ratio = wing.aspect_ratio
        defined_taper        = wing.taper
        defined_sweep        = wing.sweeps.quarter_chord
        defined_thickness    = wing.thickness_to_chord

    # Unpack
    RC       = wing.chords.root
    vertical = wing.vertical
    span     = wing.spans.projected
    
    # Pull all the segment data into array format
    span_locs = []
    sweeps    = []
    dihedrals = []
    chords    = []
    t_cs      = []

    seg_keys = list(wing.segments.keys())  
    for i in range(len(wing.segments)): 
        seg       = wing.segments[seg_keys[i]]
        span_locs.append(seg.percent_span_location)
        chords.append(seg.root_chord_percent)
        
        if i ==  (len(wing.segments) - 1):
            sweeps.append(sweeps[-1])
            seg.sweeps.quarter_chord = sweeps[-1]
            seg.sweeps.leading_edge  = sweeps[-1]
        else:
            if seg.sweeps.quarter_chord !=  None: 
                sweeps.append(seg.sweeps.quarter_chord)                
            
            elif seg.sweeps.quarter_chord == None and  seg.sweeps.leading_edge != None:
                # covert leading edge to quarter chord
                next_seg  = wing.segments[seg_keys[i+1]]                
                quarter_chord_sweep =  convert_sweep_segments(seg.sweeps.leading_edge, seg, next_seg, wing, old_ref_chord_fraction=0.0, new_ref_chord_fraction=0.25)
                sweeps.append(quarter_chord_sweep)
                seg.sweeps.quarter_chord = quarter_chord_sweep 
            else:
                raise AssertionError("Quarter chord or leading edge sweep must be defined") 
         
        if seg.airfoil != None:
            seg.airfoil.geometry   = airfoil_geometry(seg.airfoil)
            seg.thickness_to_chord = seg.airfoil.geometry.thickness_to_chord
        t_cs.append(seg.thickness_to_chord)
        dihedrals.append(seg.dihedral_outboard)
        
    # Convert to arrays, of JAX when a number of the wing is a JAX value
    xp        = array_namespace(RC, span, *span_locs, *sweeps, *dihedrals, *chords, *t_cs)
    chords    = stacked(xp, chords)
    span_locs = stacked(xp, span_locs)
    sweeps    = stacked(xp, sweeps)
    dihedrals = stacked(xp, dihedrals)
    t_cs      = stacked(xp, t_cs)
    if xp is np and len(span_locs) > 1 and (np.any(np.diff(span_locs) <= 0) or span_locs[0] < 0 or span_locs[-1] > 1):
        raise ValueError(f"segments of {wing.tag} must be ordered root to tip with percent_span_location strictly increasing between 0 and 1")
    
    # Basic calcs:
    semispan     = span/(1+sym)
    lengths_ndim = span_locs[1:]-span_locs[:-1]
    lengths_dim  = lengths_ndim*semispan
    chords_dim   = RC*chords
    tapers       = chords[1:]/chords[:-1]
    
    # Calculate the areas of each segment
    As = (lengths_dim*chords_dim[:-1]-(chords_dim[:-1]-chords_dim[1:])*(lengths_dim/2)) 
    Af = lengths_dim*((chords_dim[:-1]*t_cs[:-1]+chords_dim[1:]*t_cs[1:])/2)

    # Calculate the wing area
    ref_area = xp.sum(As)*(1+sym)
    frontal_area = xp.sum(Af)*(1+sym)
    
    # Calculate the Aspect Ratio
    AR = (span**2)/ref_area
    
    # Calculate the total span
    lens = lengths_dim/xp.cos(dihedrals[:-1])
    total_len = xp.sum(lens)*(1+sym)
    
    # Calculate the mean geometric chord
    mgc = ref_area/span
    
    # Calculate the mean aerodynamic chord: the integral of the chord squared over each linearly tapered segment
    integral = lengths_ndim*(chords_dim[:-1]**2 + chords_dim[:-1]*chords_dim[1:] + chords_dim[1:]**2)/3
    MAC = (semispan*(1+sym)/(ref_area))*xp.sum(integral)
    
    # Calculate the taper ratio
    lamda = chords[-1]/chords[0]
    
    # the tip chord
    ct = chords_dim[-1]
    
    # Calculate an average t/c weighted by area
    t_c = xp.sum(As*t_cs[:-1])/(ref_area/(1+sym))
    
    # Calculate the segment leading edge sweeps
    r_offsets = chords_dim[:-1]/4
    t_offsets = chords_dim[1:]/4
    le_sweeps = xp.arctan((r_offsets+xp.tan(sweeps[:-1])*(lengths_dim)-t_offsets)/(lengths_dim)) 
    le_sweeps = xp.concatenate([le_sweeps, xp.zeros(1)])
    
    # Calculate the effective sweeps
    c_4_sweep     = xp.arctan(xp.sum(lengths_ndim*xp.tan(sweeps[:-1])))
    le_sweep_total= xp.arctan(xp.sum(lengths_ndim*xp.tan(le_sweeps[:-1])))

    # Calculate the aerodynamic center, but first the centroid
    dxs = xp.cumsum(xp.concatenate([xp.zeros(1),xp.tan(le_sweeps[:-1])*lengths_dim]))
    dys = xp.cumsum(xp.concatenate([xp.zeros(1),lengths_dim]))
    dzs = xp.cumsum(xp.concatenate([xp.zeros(1),xp.tan(dihedrals[:-1])*lengths_dim]))
    
    Cxys = compute_segment_centroid(le_sweeps[:-1],lengths_dim,dxs[:-1],dys[:-1],dzs[:-1], tapers,
                                    dihedrals[:-1], chords_dim[:-1], chords_dim[1:])

    centroid = xp.sum(Cxys*As, axis=1)/(ref_area/(1+sym))

    # the aerodynamic center is at the quarter chord; a vertical surface spans along z, as its segment origins do
    ac_x = centroid[0] - MAC*.25
    ac_y = centroid[2] if vertical else centroid[1]
    ac_z = centroid[1] if vertical else centroid[2]
    if sym== True:
        ac_y = 0.*ac_y
    aerodynamic_center = xp.stack([ac_x, ac_y, ac_z])
    
    # Total length for supersonics
    total_length = xp.tan(le_sweep_total)*semispan + chords[-1]*RC
    
    if vertical: 
        for i in range(len(wing.segments)):
            wing.segments[seg_keys[i]].sweeps.leading_edge = le_sweeps[i]
            wing.segments[seg_keys[i]].origin = [[dxs[i],dzs[i],dys[i]]]
    else:
        for i in range(len(wing.segments)):
            wing.segments[seg_keys[i]].sweeps.leading_edge = le_sweeps[i]
            wing.segments[seg_keys[i]].origin = [[dxs[i],dys[i],dzs[i]]]
    wing.spans.total                     = total_len
    wing.chords.mean_geometric           = mgc
    wing.chords.mean_aerodynamic         = MAC
    wing.chords.tip                      = ct
    wing.taper                           = lamda
    wing.areas.projected                 = ref_area
    wing.areas.reference                 = ref_area
    wing.areas.front_projected           = frontal_area
    wing.sweeps.quarter_chord            = c_4_sweep
    wing.sweeps.leading_edge             = le_sweep_total
    wing.thickness_to_chord              = t_c
    wing.aerodynamic_center              = aerodynamic_center 
    wing.total_length                    = total_length  
    wing.aspect_ratio                    = AR
        
    # update remainder segment properties
    segment_properties(wing)


    if planform_defined:
        # the definition stays as given, not as computed back from the segments
        wing.areas.reference      = defined_area
        wing.areas.projected      = defined_area
        wing.aspect_ratio         = defined_aspect_ratio
        wing.taper                = defined_taper
        wing.sweeps.quarter_chord = defined_sweep
        wing.thickness_to_chord   = defined_thickness

    # control surfaces: span, end chords and area over the wing's piecewise-linear chord distribution (exact for
    # straight-tapered segments); span fractions are of the projected span, so a symmetric wing's surfaces count both sides
    span_locations = [segment.percent_span_location for segment in wing.segments]
    segment_chords = [segment.root_chord_percent * wing.chords.root for segment in wing.segments]
    bw             = wing.spans.projected
    for cs in wing.control_surfaces:
        start, end = cs.span_fraction_start, cs.span_fraction_end
        flap       = isinstance(cs, RCAIDE.Library.Components.Wings.Control_Surfaces.Flap)
        ns         = array_namespace(start, end, cs.chord_fraction, bw, *span_locations, *segment_chords)
        # the values are checked where they are numbers, not while a derivative is traced through them
        if ns is np and not 0 <= start <= end <= 1:
            raise ValueError(f"control surface {cs.tag} of {wing.tag} needs 0 <= span_fraction_start <= span_fraction_end <= 1")
        if flap and cs.configuration_type not in ['plain', 'split', 'fowler', 'single_slotted', 'double_slotted', 'triple_slotted']:
            raise ValueError(f"flap {cs.tag} of {wing.tag} has an unknown configuration_type '{cs.configuration_type}'")
        eta           = stacked(ns, span_locations)
        chord         = stacked(ns, segment_chords)
        # the part of each wing panel inside the surface: the panel's ends held within the surface's span
        inner         = ns.clip(eta[:-1], start, end)
        outer         = ns.clip(eta[1:], start, end)
        cs.span       = (end - start) * bw
        cs.root_chord = cs.chord_fraction * ns.interp(start, eta, chord)
        cs.tip_chord  = cs.chord_fraction * ns.interp(end, eta, chord)
        cs.area       = cs.chord_fraction * bw * ns.sum(0.5 * (ns.interp(inner, eta, chord) + ns.interp(outer, eta, chord)) * (outer - inner))
        if flap and cs.configuration_type == 'double_slotted':
            cs.area = cs.area * double_slotted_flap_area_factor
        elif flap and cs.configuration_type == 'triple_slotted':
            cs.area = cs.area * triple_slotted_flap_area_factor

    seg_keys = list(wing.segments.keys())  
    for tag, segment in enumerate(wing.segments): 
        if segment.chords.reference_area_root:                      
            segment_root_chord       = wing.segments[seg_keys[tag]].root_chord_percent * wing.chords.root
            segment_start_span       = wing.segments[seg_keys[tag]].percent_span_location * wing.spans.projected

            next_seg = wing.segments[seg_keys[tag+1]]
            trailing_edge_sweep = convert_sweep_segments(segment.sweeps.quarter_chord, segment, next_seg, wing, old_ref_chord_fraction=0.25, new_ref_chord_fraction=1.0)
            leading_edge_sweep  = convert_sweep_segments(segment.sweeps.quarter_chord, segment, next_seg, wing, old_ref_chord_fraction=0.25, new_ref_chord_fraction=0.0)

            # reference trapezoid: this panel's leading and trailing edges extended from the centerline to the tip
            span                 = wing.spans.projected
            projected_root_chord = segment_root_chord + segment_start_span/2 * (xp.tan(leading_edge_sweep) - xp.tan(trailing_edge_sweep))
            projected_tip_chord  = projected_root_chord + span/2 * (xp.tan(trailing_edge_sweep) - xp.tan(leading_edge_sweep))
            wing.areas.reference = (projected_root_chord + projected_tip_chord)/2 * span
            wing.aspect_ratio    = span**2 / wing.areas.reference
            wing.chords.mean_aerodynamic =   2./3.*( projected_root_chord+projected_tip_chord - projected_root_chord*projected_tip_chord/(projected_root_chord+projected_tip_chord) )

            # estimating aerodynamic center coordinates
            outboard_segment_origin =  wing.segments[seg_keys[tag+1]].origin
            taper = projected_tip_chord/projected_root_chord
            y_coord = span / 6. * (( 1. + 2. * taper ) / (1. + taper))
            LEMAC = wing.origin[0][0] + outboard_segment_origin[0][0] + xp.tan(leading_edge_sweep)*(y_coord - wing.segments[seg_keys[tag+1]].percent_span_location * wing.spans.projected/2)
            # estimate LEMAC
            wing.LEMAC =  LEMAC

    return wing

def set_root_and_tip_segments(wing):
    """Sets the span, the root chord and the root and tip segments of a wing given without segments.

    Assumptions:
    Trapezoidal wing. The quarter-chord sweep defines the wing; a leading-edge sweep given at the first pass is
    converted to it once. The root and tip segments are remade at every pass, so edits to them are not kept.

    Source:
    None

    Inputs:
    wing.
      areas.reference          [m^2]
      aspect_ratio             [-]
      taper                    [-]
      sweeps.quarter_chord     [radians]
      sweeps.leading_edge      [radians]  first pass only
      dihedral                 [radians]
      thickness_to_chord       [-]

    Outputs:
    wing.
      spans.projected          [m]
      chords.root              [m]
      segments.root
      segments.tip
      segments_from_planform   <boolean>

    Properties Used:
    N/A
    """
    if wing.airfoil != None:
        wing.airfoil.geometry   = airfoil_geometry(wing.airfoil)
        wing.thickness_to_chord = wing.airfoil.geometry.thickness_to_chord

    sref       = wing.areas.reference
    ar         = wing.aspect_ratio
    taper      = wing.taper
    span       = (ar*sref)**.5
    chord_root = 2*sref/span/(1+taper)

    first_pass = len(wing.segments) < 2
    if first_pass:
        if wing.sweeps.leading_edge != None:
            # a one-sided wing (a vertical tail) has the sweep offsets of a mirrored wing of twice its aspect ratio
            mirrored_ar = ar * (2 - wing.xz_plane_symmetric)
            xp          = array_namespace(wing.sweeps.leading_edge, mirrored_ar, taper)
            wing.sweeps.quarter_chord = xp.arctan(xp.tan(wing.sweeps.leading_edge) - 4*0.25*(1-taper)/(mirrored_ar*(1+taper)))

        segment     = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag = 'root'
        wing.append_segment(segment)

        segment     = RCAIDE.Library.Components.Wings.Segments.Segment()
        segment.tag = 'tip'
        wing.append_segment(segment)
        wing.segments_from_planform = True

    wing.spans.projected = span
    wing.chords.root     = chord_root

    root                        = wing.segments.root
    root.percent_span_location  = 0.0
    root.root_chord_percent     = 1.0
    root.sweeps.quarter_chord   = wing.sweeps.quarter_chord
    root.dihedral_outboard      = wing.dihedral
    root.thickness_to_chord     = wing.thickness_to_chord
    root.twist                  = wing.twists.root
    root.airfoil                = wing.airfoil

    tip                         = wing.segments.tip
    tip.percent_span_location   = 1.0
    tip.root_chord_percent      = taper
    tip.thickness_to_chord      = wing.thickness_to_chord
    tip.twist                   = wing.twists.tip
    tip.airfoil                 = wing.airfoil
    return

def segment_properties(wing):
    """Computes detailed segment properties. These are currently used for parasite drag calculations.

    Assumptions:
    Segments are trapezoids

    Source:
    http://aerodesign.stanford.edu/aircraftdesign/aircraftdesign.html (Stanford AA241 A/B Course Notes)

    Inputs:
    wing.
      percent_span_unexposed [m]
      symmetric                 [-]
      spans.projected           [m]
      thickness_to_chord        [-]
      areas.wetted              [m^2]
      chords.root               [m]
      Segments.
        percent_span_location   [-]
        root_chord_percent      [-]

    Outputs:
    wing.areas.wetted           [m^2]
    wing.areas.reference        [m^2]
    wing.segments.
      taper                     [-]
      chords.mean_aerodynamic   [m]
      areas.
        reference               [m^2]
        exposed                 [m^2]
        wetted                  [m^2]
        

    Properties Used:
    N/A
    """  
        
    # Unpack wing
    percent_span_unexposed    = wing.percent_span_unexposed
    symm                      = wing.xz_plane_symmetric
    semispan                  = wing.spans.projected*0.5 * (2 - symm)
    segments                  = wing.segments
    wing_root_chord           = wing.chords.root  
    segment_names             = list(segments.keys())
    num_segments              = len(segment_names)
    xp                        = array_namespace(semispan, wing_root_chord, wing.origin[0][0], *[value for name in segment_names for value in
                                    (segments[name].percent_span_location, segments[name].root_chord_percent, segments[name].thickness_to_chord, segments[name].origin[0][0])])
    
    # initialize areas to 0
    total_wetted_area         = 0.0 
    center_body_area          = 0.0
    total_reference_area      = 0.0
    aft_center_body_area      = 0.0    
    
    for seg_idx in range(num_segments):
        if seg_idx == num_segments-1:
            continue 
        else:
            # unpack segment 
            inboard_segment   = segments[segment_names[seg_idx]]
            outboard_segment  = segments[segment_names[seg_idx+1]]
            
            # segment thickness to chord ratio 
            t_c_w     = inboard_segment.thickness_to_chord
            
            # segment span
            span_seg  = semispan*(outboard_segment.percent_span_location - inboard_segment.percent_span_location ) 
            
            # compute the exposed wing segment area 
            chord_root    = wing_root_chord*inboard_segment.root_chord_percent
            chord_tip     = wing_root_chord*outboard_segment.root_chord_percent 
            taper         = chord_tip/chord_root              
            mac_seg       = chord_root * 2/3 * (( 1 + taper  + taper**2 )/( 1 + taper))
            Sref_seg      = span_seg*(chord_root+chord_tip)*0.5
            if seg_idx == 0:  
                wing_root     = chord_root + percent_span_unexposed*((chord_tip - chord_root)/span_seg)   
                S_exposed_seg = (span_seg-percent_span_unexposed)*(wing_root+chord_tip)*0.5      
            else:   
                S_exposed_seg = Sref_seg
            
            # multiply if wing is symmetric  
            if wing.xz_plane_symmetric:
                Sref_seg      = Sref_seg*2
                S_exposed_seg = S_exposed_seg*2
            
            # compute wetted area of segment
            # wetted area, constant below a thickness ratio of 0.05, where the two expressions meet
            Swet_seg = (1.977 + 0.52*xp.maximum(t_c_w, 0.05)) * S_exposed_seg
             
            # store segment properties   
            inboard_segment.taper                          = taper 
            inboard_segment.chords.mean_aerodynamic        = mac_seg 
            inboard_segment.areas.reference                = Sref_seg
            inboard_segment.aspect_ratio                   = (span_seg **2) / Sref_seg
            inboard_segment.areas.exposed                  = S_exposed_seg
            inboard_segment.areas.wetted                   = Swet_seg
            total_wetted_area                              += Swet_seg

            if isinstance(outboard_segment, RCAIDE.Library.Components.Wings.Segments.Blended_Wing_Body_Fuselage_Segment):
                
                # center body 
                center_body_chord_root    = wing_root_chord*inboard_segment.root_chord_percent  -  wing.aft_center_body.length 
                center_body_chord_tip     = wing_root_chord*outboard_segment.root_chord_percent -  wing.aft_center_body.length  
                center_body_Sref_seg      = span_seg*(center_body_chord_root+center_body_chord_tip)*0.5 
                
                # aft center body 
                aft_center_body_chord_root    = wing.aft_center_body.length
                aft_center_body_chord_tip     = wing.aft_center_body.length
                aft_center_body_Sref_seg      = span_seg*(aft_center_body_chord_root+aft_center_body_chord_tip)*0.5 
               
                # double area if symmetric 
                if wing.xz_plane_symmetric:
                    center_body_Sref_seg = center_body_Sref_seg*2 
                    aft_center_body_Sref_seg = aft_center_body_Sref_seg*2  
                
                center_body_area += center_body_Sref_seg
                aft_center_body_area +=  aft_center_body_Sref_seg 
            total_reference_area += Sref_seg

    # LEMAC: chord-weighted mean leading-edge location over the piecewise-linear planform
    y_seg      = stacked(xp, [segments[name].percent_span_location for name in segment_names]) * semispan
    c_seg      = stacked(xp, [segments[name].root_chord_percent for name in segment_names]) * wing_root_chord
    x_seg      = stacked(xp, [segments[name].origin[0][0] for name in segment_names]) + wing.origin[0][0]
    dy         = y_seg[1:] - y_seg[:-1]
    c_0, c_1   = c_seg[:-1], c_seg[1:]
    x_0, x_1   = x_seg[:-1], x_seg[1:]
    wing.LEMAC = xp.sum(dy*(2*c_0*x_0 + c_0*x_1 + c_1*x_0 + 2*c_1*x_1)/6) / xp.sum(dy*(c_0 + c_1)/2)

    wing.areas.reference   = total_reference_area
    wing.areas.projected   = total_reference_area
    if isinstance(wing,RCAIDE.Library.Components.Wings.Blended_Wing_Body):
        wing.center_body.area     = center_body_area
        wing.aft_center_body.area = aft_center_body_area 

    wing.areas.wetted    = total_wetted_area
        
    return wing


def airfoil_geometry(airfoil):
    """Geometry of an airfoil: generated for a NACA 4-series airfoil, read from its coordinate file otherwise."""
    if type(airfoil) == RCAIDE.Library.Components.Airfoils.NACA_4_Series_Airfoil:
        return compute_naca_4series(airfoil.NACA_4_Series_code, thickness_multiplier = airfoil.thickness_multiplier)
    return import_airfoil_geometry(airfoil.coordinate_file, thickness_multiplier = airfoil.thickness_multiplier)


def stacked(xp, values):
    """A list of numbers as one array of the given namespace."""
    return xp.stack([xp.asarray(value, dtype=float) for value in values])
