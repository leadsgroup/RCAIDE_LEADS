# RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/generate_wing_vortex_distribution.py
# 
# Created:  May 2018, M. Clarke
# Modified: Apr 2020, M. Clarke
#           Jun 2021, A. Blaufox
#           Apr 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                  import Data 
from RCAIDE.Library.Methods.Geometry.Airfoil                import compute_naca_4series, import_airfoil_geometry
from RCAIDE.Library.Methods.Geometry.Planform.convert_sweep import convert_sweep_segments
  
# package imports 
import numpy as np


# ----------------------------------------------------------------------
#  Discretize Wings
# ----------------------------------------------------------------------
def generate_wing_vortex_distribution(VD,wing,n_cw,n_sw,spc):
    """ This generates vortex distribution points for the given wing 

    Assumptions:  
    
    For control surfaces, "positve" deflection corresponds to the RH rule where the axis of rotation is the OUTBOARD-pointing hinge vector
    symmetry: the LH rule is applied to the reflected surface for non-ailerons. Ailerons follow a RH rule for both sides
    
    The hinge_vector will only ever be calcualted on the first strip of any control/all-moving surface. It is assumed that all control
    surfaces are trapezoids, thus needing only one hinge, and that all all-moving surfaces have exactly one point of rotation.

    Source:   
    None
    
    Inputs:   
    VD                   - vortex distribution 
    
    Properties Used:
    N/A
    """  
    # get geometry of wing  
    span          = wing.spans.projected
    xz_sym        = wing.xz_plane_symmetric 
    xy_sym        = wing.xy_plane_symmetric 
    yz_sym        = wing.yz_plane_symmetric  
    wing_origin   = wing.origin[0]
    VD.vortex_lift.append(wing.vortex_lift)

    # determine if vehicle has symmetry 
    if xz_sym is True :
        span = span/2
        VD.vortex_lift.append(wing.vortex_lift)
        
    VD.counter  +=1 
    # ---------------------------------------------------------------------------------------
    # STEP 3: Get discretization control variables  
    # --------------------------------------------------------------------------------------- 
    # get y_coordinates (y-locations of the edges of each strip in wing-local coords)
    if spc == True: # discretize wing using cosine spacing     
        n               = np.linspace(n_sw+1,0,n_sw+1)         # vectorize
        thetan          = n*(np.pi/2)/(n_sw+1)                 # angular stations 
        y_coordinates   = span*np.cos(thetan)   # y locations based on the angular spacing           
    else:    
        y_coordinates  = np.linspace(0,span,n_sw+1)  # y locations based on the angular spacing
 
    # ---------------------------------------------------------------------------------------
    # STEP 4: Setup span_break and section arrays. A 'section' is the trapezoid between two 
    # ---------------------------------------------------------------------------------------  
    del_y = y_coordinates[1:] - y_coordinates[:-1]   
    
    # -------------------------------------------------------------------------------------------------------------
    # Run the strip contruction loop again if wing is symmetric. 
    # Reflection plane = x-y plane for vertical wings. Otherwise, reflection plane = x-z plane 
    symmetry_mask = np.array([[0,0,0],[yz_sym,xz_sym,xy_sym]])
    signs         = np.array([1, -1])  
    side_idx = 0
    for sym_sign in signs[[True,xz_sym]]:

        yz_sym_sign   = 1 if symmetry_mask[side_idx,0] == 0 else -1
        xz_sym_sign   = 1 if symmetry_mask[side_idx,1] == 0 else -1
        xy_sym_sign   = 1 if symmetry_mask[side_idx,2] == 0 else -1
        
        # create empty vectors for coordinates 
        xah_w  = np.zeros((n_sw,n_cw))
        yah_w  = np.zeros((n_sw,n_cw))
        zah_w  = np.zeros((n_sw,n_cw))
        xbh_w  = np.zeros((n_sw,n_cw))
        ybh_w  = np.zeros((n_sw,n_cw))
        zbh_w  = np.zeros((n_sw,n_cw))   
        xch_w  = np.zeros((n_sw,n_cw))
        ych_w  = np.zeros((n_sw,n_cw))
        zch_w  = np.zeros((n_sw,n_cw))   
        xa1_w  = np.zeros((n_sw,n_cw))
        ya1_w  = np.zeros((n_sw,n_cw))
        za1_w  = np.zeros((n_sw,n_cw))
        xa2_w  = np.zeros((n_sw,n_cw))
        ya2_w  = np.zeros((n_sw,n_cw))
        za2_w  = np.zeros((n_sw,n_cw))   
        xb1_w  = np.zeros((n_sw,n_cw))
        yb1_w  = np.zeros((n_sw,n_cw))
        zb1_w  = np.zeros((n_sw,n_cw))
        xb2_w  = np.zeros((n_sw,n_cw))
        yb2_w  = np.zeros((n_sw,n_cw))
        zb2_w  = np.zeros((n_sw,n_cw))   
        xac_w  = np.zeros((n_sw,n_cw))
        yac_w  = np.zeros((n_sw,n_cw))
        zac_w  = np.zeros((n_sw,n_cw))   
        xbc_w  = np.zeros((n_sw,n_cw))
        ybc_w  = np.zeros((n_sw,n_cw))
        zbc_w  = np.zeros((n_sw,n_cw)) 
        xc_w   = np.zeros((n_sw,n_cw))
        yc_w   = np.zeros((n_sw,n_cw))
        zc_w   = np.zeros((n_sw,n_cw))
        x_w    = np.zeros((2*n_sw,n_cw+1))  
        y_w    = np.zeros((2*n_sw,n_cw+1)) 
        z_w    = np.zeros((2*n_sw,n_cw+1)) 
        x_c    = np.zeros((2*n_sw,n_cw)) 
        y_c    = np.zeros((2*n_sw,n_cw)) 
        z_c    = np.zeros((2*n_sw,n_cw))
        x_h    = np.zeros((2*n_sw,n_cw)) 
        y_h    = np.zeros((2*n_sw,n_cw)) 
        z_h    = np.zeros((2*n_sw,n_cw))           
        cs_ws  = np.zeros(n_sw+1) 
             
        # x_w, x_c, x_h and the like hold the rows at the two ends of each strip: a station gives one row to the strip
        # inboard of it and one to the strip outboard of it
        seg_idx       = 0
        row           = 0
        eta           = y_coordinates / span
        wing_seg_tags = list(wing.segments.keys())
        for y_i in range(len(y_coordinates)):
            delta_y = y_coordinates[y_i]
            
            # Step 1. check to see if y-location of horseshoe vortex is within current wing segment  
            inboard_segment  = wing.segments[wing_seg_tags[seg_idx]]
            outboard_segment = wing.segments[wing_seg_tags[seg_idx+1]]
            
            try: 
                if delta_y == outboard_segment.percent_span_location * span:
                    pass
                else:
                    while delta_y >= outboard_segment.percent_span_location * span: 
                        seg_idx += 1
                        inboard_segment = wing.segments[wing_seg_tags[seg_idx]]
                        outboard_segment = wing.segments[wing_seg_tags[seg_idx+1]]
            except:
                raise AssertionError("Insufficient surface panelization discretization. Increase number of spanwise and chordwise vortices.")
                
            # Step 2. get segment properties  
            segment_root_chord    = wing.chords.root*inboard_segment.root_chord_percent
            segment_tip_chord     = wing.chords.root*outboard_segment.root_chord_percent 
            segment_root_twist    = inboard_segment.twist
            segment_tip_twist     = outboard_segment.twist 
            inboard_segment_y     = inboard_segment.percent_span_location * span   
            outboard_segment_y    = outboard_segment.percent_span_location * span 
            segment_span          = outboard_segment_y -  inboard_segment_y   
            local_y_val           = delta_y - inboard_segment_y
            local_percent_y_val   = local_y_val /segment_span 
            local_chord           = segment_root_chord -  (segment_root_chord - segment_tip_chord) *  local_y_val / segment_span
            local_twist           = segment_root_twist -  (segment_root_twist - segment_tip_twist) *  local_y_val / segment_span
            
            # Step 3. get global shift 
            # guarantee that all segments have leading edge sweep
            if inboard_segment.sweeps.leading_edge is None:
                old_sweep                 = inboard_segment.sweeps.quarter_chord
                new_sweep                 = convert_sweep_segments(old_sweep, inboard_segment, outboard_segment, wing, old_ref_chord_fraction=0.25, new_ref_chord_fraction=0.0)
                inboard_segment.sweeps.leading_edge = new_sweep 
                
            dihedral = inboard_segment.dihedral_outboard
            LE_sweep = inboard_segment.sweeps.leading_edge
            
            if wing.vertical:
                delta_z  = inboard_segment.origin[0][1] +  np.tan(dihedral) * local_y_val
                delta_x  = inboard_segment.origin[0][0] +  np.tan(LE_sweep) * local_y_val 
            else:
                delta_z  = inboard_segment.origin[0][2] +  np.tan(dihedral) * local_y_val
                delta_x  = inboard_segment.origin[0][0] +  np.tan(LE_sweep) * local_y_val
                
            # Get points of airfoil
            airfoil_x_pts_non_dim , airfoil_z_pts_non_dim = generate_interplated_airfoil_points(inboard_segment, outboard_segment,local_percent_y_val, n_cw+1)  
            
            # Dimensionalize x and z locations of airfoil points and shift to local strip coordinates (x along chord, y along span, z normal to wing plane)
            airfoil_x_pts_dim = airfoil_x_pts_non_dim*local_chord
            airfoil_z_pts_dim = airfoil_z_pts_non_dim*local_chord
            # the strips that the station bounds: the one inboard of it, then the one outboard of it
            strips = []
            if y_i > 0:
                strips.append((eta[y_i-1], eta[y_i]))
            if y_i < n_sw:
                strips.append((eta[y_i], eta[y_i+1]))

            for strip_start, strip_end in strips:
                # each control surface deflects a strip by the part of the strip's span that it covers
                deflections = []
                for cs in wing.control_surfaces:
                    # spoilers are captured by the empirical high-lift model; no geometric panel deflection
                    if type(cs) == RCAIDE.Library.Components.Wings.Control_Surfaces.Spoiler:
                        continue
                    coverage     = span_coverage(cs.span_fraction_start, cs.span_fraction_end, strip_start, strip_end)
                    leading_edge = type(cs) == RCAIDE.Library.Components.Wings.Control_Surfaces.Slat
                    if type(cs) == RCAIDE.Library.Components.Wings.Control_Surfaces.Aileron:
                        angle = cs.deflection * sym_sign
                    elif type(cs) == RCAIDE.Library.Components.Wings.Control_Surfaces.Rudder:
                        angle = cs.deflection * xz_sym_sign
                    elif type(cs) in (RCAIDE.Library.Components.Wings.Control_Surfaces.Flaperon,
                                       RCAIDE.Library.Components.Wings.Control_Surfaces.Elevon,
                                       RCAIDE.Library.Components.Wings.Control_Surfaces.Ruddervator):
                        # symmetric command plus the differential command, which flips on the mirrored side
                        angle = cs.deflection + cs.secondary_deflection * sym_sign
                    else:
                        angle = cs.deflection
                    deflections.append((angle*coverage, cs.chord_fraction, leading_edge))
                airfoil_x_pts_1, airfoil_z_pts_1 = apply_control_surface_deflections(airfoil_x_pts_dim, airfoil_z_pts_dim, deflections)

                # place horshoe vortex location at quarter chord of the airfoil points. This is a common choice for the location of the bound vortex in VLM.
                diff_x = np.diff(airfoil_x_pts_1)
                diff_z = np.diff(airfoil_z_pts_1)
                airfoil_x_pts_1_h = airfoil_x_pts_1[:-1] + diff_x/4
                airfoil_z_pts_1_h = airfoil_z_pts_1[:-1] + diff_z/4
            
                # place control point at 3/4 chord of the airfoil points. This is a common choice for the location of the control point in VLM.
                airfoil_x_pts_1_c = airfoil_x_pts_1[:-1] + 3*diff_x/4
                airfoil_z_pts_1_c = airfoil_z_pts_1[:-1] + 3*diff_z/4
            
                # Dimensionalize x locations of vortex points amnd shift to local strip coordinates (x along chord, y along span, z normal to wing plane)
                airfoil_x_pts_2   = delta_x + airfoil_x_pts_1 
                airfoil_x_pts_2_h = delta_x + airfoil_x_pts_1_h 
                airfoil_x_pts_2_c = delta_x + airfoil_x_pts_1_c 
             
                # Shift vortex points to global coordinates (x along chord, y along span, z normal to wing plane)
                airfoil_z_pts_3 = airfoil_z_pts_1 + delta_z
                airfoil_z_pts_3_h = airfoil_z_pts_1_h + delta_z
                airfoil_z_pts_3_c = airfoil_z_pts_1_c + delta_z
            
                # Twist vortex points to account for local twist of strip. 
                # Note that twist is a rotation about the y-axis in the local strip coordinate system, 
                # which corresponds to a rotation about the z-axis in the global coordinate system 
                # for vertical wings and a rotation about the x-axis in the global coordinate system for non-vertical wings.
                # Twist occures about the leading edge   
                pivot_x = delta_x
                pivot_z = delta_z   
           
                airfoil_x_pts_4    = pivot_x + np.cos(local_twist)*(airfoil_x_pts_2-pivot_x) + np.sin(local_twist)*( airfoil_z_pts_3- pivot_z) 
                airfoil_x_pts_4_h  = pivot_x + np.cos(local_twist)*(airfoil_x_pts_2_h-pivot_x) + np.sin(local_twist)*( airfoil_z_pts_3_h- pivot_z) 
                airfoil_x_pts_4_c  = pivot_x + np.cos(local_twist)*(airfoil_x_pts_2_c-pivot_x) + np.sin(local_twist)*( airfoil_z_pts_3_c- pivot_z) 

                airfoil_z_pts_4   = pivot_z - np.sin(local_twist)*(airfoil_x_pts_2-pivot_x) + np.cos(local_twist)*( airfoil_z_pts_3- pivot_z)
                airfoil_z_pts_4_h = pivot_z - np.sin(local_twist)*(airfoil_x_pts_2_h-pivot_x) + np.cos(local_twist)*( airfoil_z_pts_3_h- pivot_z)
                airfoil_z_pts_4_c = pivot_z - np.sin(local_twist)*(airfoil_x_pts_2_c-pivot_x) + np.cos(local_twist)*( airfoil_z_pts_3_c- pivot_z)      
             
                # store coordinates of panels, horseshoeces vortices and control points relative to wing root----------
                if wing.vertical:
                    x_w[row,:] = airfoil_x_pts_4 
                    y_w[row,:] = airfoil_z_pts_4
                    z_w[row,:] = np.ones(len(airfoil_x_pts_4))*delta_y 
                    x_c[row,:] = airfoil_x_pts_4_c 
                    y_c[row,:] = airfoil_z_pts_4_c 
                    z_c[row,:] = np.ones(len(airfoil_x_pts_4_c))*delta_y 
                    x_h[row,:] = airfoil_x_pts_4_h 
                    y_h[row,:] = airfoil_z_pts_4_h 
                    z_h[row,:] = np.ones(len(airfoil_x_pts_4_h))*delta_y           
                
                else:
                    x_w[row,:] = airfoil_x_pts_4 
                    y_w[row,:] = np.ones(len(airfoil_x_pts_4))*delta_y 
                    z_w[row,:] = airfoil_z_pts_4
                    x_c[row,:] = airfoil_x_pts_4_c 
                    y_c[row,:] = np.ones(len(airfoil_x_pts_4_c))*delta_y 
                    z_c[row,:] = airfoil_z_pts_4_c 
                    x_h[row,:] = airfoil_x_pts_4_h 
                    y_h[row,:] = np.ones(len(airfoil_x_pts_4_h))*delta_y 
                    z_h[row,:] = airfoil_z_pts_4_h            
            
                row += 1

            cs_ws[y_i] = local_chord
            
            if delta_y != outboard_segment.percent_span_location * span:
                # store this strip's discretization information--------------------------------------------------------
                LE_inds        = np.full(n_cw, False)
                TE_inds        = np.full(n_cw, False)
                LE_inds[0]     = True
                TE_inds[-1]    = True
                
                RNMAX                      = np.ones(n_cw, np.int16)*n_cw
                panel_numbers              = np.linspace(1,n_cw,n_cw, dtype=np.int16)     
                exposed_leading_edge_flag  = 1 
                            
                VD.panels_per_strip.append(np.ravel(RNMAX))
                VD.chordwise_panel_number.append(np.ravel(panel_numbers))
                VD.leading_edge_indices.append(np.ravel(LE_inds))
                VD.trailing_edge_indices.append(np.ravel(TE_inds))
                VD.exposed_leading_edge_flag.append(np.atleast_1d(exposed_leading_edge_flag))
            
        cs_w  = (cs_ws[:1] +  cs_ws[1:]) / 2
        
        # adjust origin for symmetry with special case for vertical symmetry 
        if side_idx == 1: 


            xa1_w = x_w[0::2,:-1]* yz_sym_sign
            ya1_w = y_w[0::2,:-1]* xz_sym_sign
            za1_w = z_w[0::2,:-1]* xy_sym_sign
            xa2_w = x_w[0::2,1:]* yz_sym_sign
            ya2_w = y_w[0::2,1:]* xz_sym_sign
            za2_w = z_w[0::2,1:]* xy_sym_sign
            xb1_w = x_w[1::2,:-1]* yz_sym_sign
            yb1_w = y_w[1::2,:-1]* xz_sym_sign
            zb1_w = z_w[1::2,:-1]* xy_sym_sign
            xb2_w = x_w[1::2,1:]* yz_sym_sign
            yb2_w = y_w[1::2,1:]* xz_sym_sign
            zb2_w = z_w[1::2,1:]* xy_sym_sign
            xac_w = x_c[0::2]* yz_sym_sign
            yac_w = y_c[0::2]* xz_sym_sign  
            zac_w = z_c[0::2]* xy_sym_sign
            xbc_w = x_c[1::2]* yz_sym_sign
            ybc_w = y_c[1::2]* xz_sym_sign 
            zbc_w = z_c[1::2]* xy_sym_sign
            xah_w = x_h[0::2]* yz_sym_sign
            yah_w = y_h[0::2]* xz_sym_sign
            zah_w = z_h[0::2]* xy_sym_sign
            xbh_w = x_h[1::2]* yz_sym_sign
            ybh_w = y_h[1::2]* xz_sym_sign
            zbh_w = z_h[1::2]* xy_sym_sign
            xch_w = (xah_w + xbh_w)/2
            ych_w = (yah_w + ybh_w)/2
            zch_w = (zah_w + zbh_w)/2  
            xc_w  = (xac_w + xbc_w)/2  
            yc_w  = (yac_w + ybc_w)/2  
            zc_w  = (zac_w + zbc_w)/2  

            wing_origin_x = wing_origin[0]* yz_sym_sign
            wing_origin_y = wing_origin[1]* xz_sym_sign
            wing_origin_z = wing_origin[2]* xy_sym_sign
        else: 

            xa1_w = x_w[0::2,:-1]
            ya1_w = y_w[0::2,:-1]
            za1_w = z_w[0::2,:-1]
            xa2_w = x_w[0::2,1:]
            ya2_w = y_w[0::2,1:]
            za2_w = z_w[0::2,1:]
            xb1_w = x_w[1::2,:-1]
            yb1_w = y_w[1::2,:-1]
            zb1_w = z_w[1::2,:-1]
            xb2_w = x_w[1::2,1:]
            yb2_w = y_w[1::2,1:]
            zb2_w = z_w[1::2,1:]  
            xac_w = x_c[0::2] 
            yac_w = y_c[0::2]   
            zac_w = z_c[0::2]
            xbc_w = x_c[1::2] 
            ybc_w = y_c[1::2]  
            zbc_w = z_c[1::2] 
            xah_w = x_h[0::2]
            yah_w = y_h[0::2]
            zah_w = z_h[0::2]
            xbh_w = x_h[1::2] 
            ybh_w = y_h[1::2] 
            zbh_w = z_h[1::2] 
            xch_w = (xah_w + xbh_w)/2
            ych_w = (yah_w + ybh_w)/2
            zch_w = (zah_w + zbh_w)/2  
            xc_w  = (xac_w + xbc_w)/2  
            yc_w  = (yac_w + ybc_w)/2  
            zc_w  = (zac_w + zbc_w)/2  
        
            wing_origin_x = wing_origin[0]  
            wing_origin_y = wing_origin[1]  
            wing_origin_z = wing_origin[2] 
            
        # adjusting coordinate axis so reference point is at the nose of the aircraft------------------------------
        xah = xah_w.flatten() + wing_origin_x # x coordinate of left corner of bound vortex 
        yah = yah_w.flatten() + wing_origin_y # y coordinate of left corner of bound vortex 
        zah = zah_w.flatten() + wing_origin_z # z coordinate of left corner of bound vortex 
        xbh = xbh_w.flatten() + wing_origin_x # x coordinate of right corner of bound vortex 
        ybh = ybh_w.flatten() + wing_origin_y # y coordinate of right corner of bound vortex 
        zbh = zbh_w.flatten() + wing_origin_z # z coordinate of right corner of bound vortex 
        xch = xch_w.flatten() + wing_origin_x # x coordinate of center of bound vortex on panel
        ych = ych_w.flatten() + wing_origin_y # y coordinate of center of bound vortex on panel
        zch = zch_w.flatten() + wing_origin_z # z coordinate of center of bound vortex on panel   
        xa1 = xa1_w.flatten() + wing_origin_x # x coordinate of top left corner of panel
        ya1 = ya1_w.flatten() + wing_origin_y # y coordinate of bottom left corner of panel
        za1 = za1_w.flatten() + wing_origin_z # z coordinate of top left corner of panel
        xa2 = xa2_w.flatten() + wing_origin_x # x coordinate of bottom left corner of panel
        ya2 = ya2_w.flatten() + wing_origin_y # y coordinate of bottom left corner of panel
        za2 = za2_w.flatten() + wing_origin_z # z coordinate of bottom left corner of panel   
        xb1 = xb1_w.flatten() + wing_origin_x # x coordinate of top right corner of panel  
        yb1 = yb1_w.flatten() + wing_origin_y # y coordinate of top right corner of panel 
        zb1 = zb1_w.flatten() + wing_origin_z # z coordinate of top right corner of panel 
        xb2 = xb2_w.flatten() + wing_origin_x # x coordinate of bottom rightcorner of panel 
        yb2 = yb2_w.flatten() + wing_origin_y # y coordinate of bottom rightcorner of panel 
        zb2 = zb2_w.flatten() + wing_origin_z # z coordinate of bottom right corner of panel  
        xac = xac_w.flatten() + wing_origin_x  # x coordinate of control points on panel
        yac = yac_w.flatten() + wing_origin_y  # y coordinate of control points on panel
        zac = zac_w.flatten() + wing_origin_z  # z coordinate of control points on panel
        xbc = xbc_w.flatten() + wing_origin_x  # x coordinate of control points on panel
        ybc = ybc_w.flatten() + wing_origin_y  # y coordinate of control points on panel
        zbc = zbc_w.flatten() + wing_origin_z  # z coordinate of control points on panel 
        xc  =  xc_w.flatten()  + wing_origin_x  # x coordinate of control points on panel
        yc  =  yc_w.flatten()  + wing_origin_y  # y coordinate of control points on panel
        zc  =  zc_w.flatten()  + wing_origin_z  # y coordinate of control points on panel
        # one row of nodes per station: the inboard end of every strip and the outboard end of the last (mirrored like
        # the panel corners)
        x   =   np.concatenate([x_w[0::2], x_w[-1:]]).flatten() * yz_sym_sign + wing_origin_x
        y   =   np.concatenate([y_w[0::2], y_w[-1:]]).flatten() * xz_sym_sign + wing_origin_y
        z   =   np.concatenate([z_w[0::2], z_w[-1:]]).flatten() * xy_sym_sign + wing_origin_z
        
        # VD discretization information----------------------------------------------------------------------------
        
        # increment number of wings and panels
        n_panels = len(xch)
        VD.n_w  += 1             
        VD.horizontal_tail = np.append(VD.horizontal_tail, int(isinstance(wing, RCAIDE.Library.Components.Wings.Horizontal_Tail)))
        VD.n_cp += n_panels 
        
        # store this wing's discretization information
        first_panel_ind  = VD.n_cp - n_panels # equal to the old VD.XAH.size, now that XAH is accumulated as a list
        first_strip_ind  = VD.chordwise_breaks.size
        chordwise_breaks = first_panel_ind + np.arange(n_panels)[0::n_cw]
        ID               = VD.counter*1

        VD.chordwise_breaks = np.append(VD.chordwise_breaks, np.int32(chordwise_breaks))
        VD.spanwise_breaks  = np.append(VD.spanwise_breaks , np.int32(first_strip_ind ))
        VD.n_sw             = np.append(VD.n_sw            , np.int16(n_sw)            )
        VD.n_cw             = np.append(VD.n_cw            , np.int16(n_cw)            )
        VD.surface_ID.append(np.ones(n_cw*n_sw)*ID*xz_sym_sign)
        VD.surface_ID_full.append(np.ones((n_cw+1)*(n_sw+1))*ID*xz_sym_sign)

        # ---------------------------------------------------------------------------------------
        # STEP 7: Store wing in vehicle vector
        # ---------------------------------------------------------------------------------------
        VD.XAH.append(np.ravel(np.array(xah)))
        VD.YAH.append(np.ravel(np.array(yah)))
        VD.ZAH.append(np.ravel(np.array(zah)))
        VD.XBH.append(np.ravel(np.array(xbh)))
        VD.YBH.append(np.ravel(np.array(ybh)))
        VD.ZBH.append(np.ravel(np.array(zbh)))
        VD.XCH.append(np.ravel(np.array(xch)))
        VD.YCH.append(np.ravel(np.array(ych)))
        VD.ZCH.append(np.ravel(np.array(zch)))
        VD.XA1.append(np.ravel(np.array(xa1)))
        VD.YA1.append(np.ravel(np.array(ya1)))
        VD.ZA1.append(np.ravel(np.array(za1)))
        VD.XA2.append(np.ravel(np.array(xa2)))
        VD.YA2.append(np.ravel(np.array(ya2)))
        VD.ZA2.append(np.ravel(np.array(za2)))
        VD.XB1.append(np.ravel(np.array(xb1)))
        VD.YB1.append(np.ravel(np.array(yb1)))
        VD.ZB1.append(np.ravel(np.array(zb1)))
        VD.XB2.append(np.ravel(np.array(xb2)))
        VD.YB2.append(np.ravel(np.array(yb2)))
        VD.ZB2.append(np.ravel(np.array(zb2)))
        VD.XAC.append(np.ravel(np.array(xac)))
        VD.YAC.append(np.ravel(np.array(yac)))
        VD.ZAC.append(np.ravel(np.array(zac)))
        VD.XBC.append(np.ravel(np.array(xbc)))
        VD.YBC.append(np.ravel(np.array(ybc)))
        VD.ZBC.append(np.ravel(np.array(zbc)))
        VD.XC.append(np.ravel(np.array(xc)))
        VD.YC.append(np.ravel(np.array(yc)))
        VD.ZC.append(np.ravel(np.array(zc)))
        VD.X.append(np.ravel(np.array(x)))
        VD.Y.append(np.ravel(np.array(y)))
        VD.Z.append(np.ravel(np.array(z)))
        VD.CS.append(np.ravel(np.array(cs_w)))
        VD.DY.append(np.ravel(np.array(del_y)))
        
        side_idx += 1
    
    if ( xz_sym == True) or (yz_sym == True)  or (xy_sym == True ):
        sym = 1
    else:
        sym = 0
        
    VD.symmetric_wings = np.append(VD.symmetric_wings, int(sym))
    
    if wing.vertical:
        VD.vertical_wing =  np.append(VD.vertical_wing, int(1))
    else:
        VD.vertical_wing =  np.append(VD.vertical_wing, int(0))
    
    area = wing.areas.projected
    VD.wing_areas.append(area/(sym+1))
    if sym:
        VD.wing_areas.append(area/(sym+1)) 
    
    return VD

def generate_interplated_airfoil_points(inboard_segment,outboard_segment,local_percent_y_val,ncpts): 
        """ Takes in two airfoils, interpolates between their coordinates to generate new
        airfoil geometries and saves new airfoil files.
        
        Assumptions: Linear geometric transition between airfoils
        
        Source: None
        
        Inputs:
        a1                 first airfoil                                [ airfoil ]
        a2                 second airfoil                               [ airfoil ]
        nairfoils          number of airfoils                           [ unitless ]
        
        """
        
        # Get points of inboard segment airfoil 
        if inboard_segment.airfoil:
            if type(inboard_segment.airfoil) == RCAIDE.Library.Components.Airfoils.NACA_4_Series_Airfoil:
                a_geo_1 = compute_naca_4series(inboard_segment.airfoil.NACA_4_Series_code,ncpts*2-1, thickness_multiplier = inboard_segment.airfoil.thickness_multiplier)
            else:
                a_geo_1 = import_airfoil_geometry(inboard_segment.airfoil.coordinate_file,ncpts*2+1, thickness_multiplier = inboard_segment.airfoil.thickness_multiplier)
        else:
            a_geo_1 =  Data()
            a_geo_1.camber_coordinates = np.zeros(ncpts)              
            a_geo_1.x_upper_surface    = np.linspace(0,1,ncpts)
    
    
        # Get points of outboard segment airfoil     
        if outboard_segment.airfoil:
            if type(outboard_segment.airfoil) == RCAIDE.Library.Components.Airfoils.NACA_4_Series_Airfoil:
                a_geo_2 = compute_naca_4series(outboard_segment.airfoil.NACA_4_Series_code,ncpts*2-1, thickness_multiplier = outboard_segment.airfoil.thickness_multiplier)
            else:
                a_geo_2 = import_airfoil_geometry(outboard_segment.airfoil.coordinate_file,ncpts*2+1, thickness_multiplier = outboard_segment.airfoil.thickness_multiplier)
        else:
            a_geo_2 =  Data()
            a_geo_2.camber_coordinates = np.zeros(ncpts)              
            a_geo_2.x_upper_surface    = np.linspace(0,1,ncpts)
                
        
        # for each point around the airfoil, interpolate between the two given airfoil coordinates
        z = np.linspace(0,1,ncpts)
        
        y_u_lb = a_geo_1.camber_coordinates 
        y_u_ub = a_geo_2.camber_coordinates  
        x_u_lb = a_geo_1.x_upper_surface 
        x_u_ub = a_geo_2.x_upper_surface    
        
        # broadcasting interpolation
        cambers = (z[None,...] * (y_u_ub[...,None] - y_u_lb[...,None]) + (y_u_lb[...,None])).T 
        x_vals  = (z[None,...] * (x_u_ub[...,None] - x_u_lb[...,None]) + (x_u_lb[...,None])).T  
           
        idx = int(local_percent_y_val *ncpts)
        
        if idx == len(cambers):
            idx -= 1
        airfoil_z_coords = cambers[idx]
        airfoil_x_coords = x_vals[idx]
         
        return airfoil_x_coords, airfoil_z_coords
    
    
def span_coverage(surface_start, surface_end, strip_start, strip_end):
    """The fraction of a strip's span, between two span fractions, that a control surface covers."""
    covered = np.minimum(surface_end, strip_end) - np.maximum(surface_start, strip_start)
    return np.clip(covered/(strip_end - strip_start), 0., 1.)


def apply_control_surface_deflections(airfoil_x_pts, airfoil_z_pts, deflections):
    """ Moves the camber line of an airfoil with the deflections of its control surfaces.

    Assumptions:
    The points are rotated about a hinge at the chord fraction of each surface, and the moves of the surfaces add

    Inputs:
    airfoil_x_pts, airfoil_z_pts   camber line                                              [m]
    deflections                    one entry per control surface:
       angle                          deflection                                             [rad]
       chord_fraction                 chord fraction of the surface                          [-]
       leading_edge                   True for a surface that hinges from the leading edge

    Outputs:
    airfoil_x_pts_defl, airfoil_z_pts_defl   deflected camber line                           [m]
    """
    chord = airfoil_x_pts[-1]

    airfoil_x_pts_defl = airfoil_x_pts
    airfoil_z_pts_defl = airfoil_z_pts
    for angle, chord_fraction, leading_edge in deflections:
        # distance from each point to the hinge; the points on the fixed side of the hinge do not move
        if leading_edge:
            hinge          = chord*chord_fraction
            hinge_distance = np.where(airfoil_x_pts > hinge, 0., hinge - airfoil_x_pts)
            x_deflection   = (1 - np.cos(angle))*hinge_distance
        else:
            hinge          = chord*(1-chord_fraction)
            hinge_distance = np.where(airfoil_x_pts < hinge, 0., airfoil_x_pts - hinge)
            x_deflection   = -(1 - np.cos(angle))*hinge_distance
        if np.all(hinge_distance == 0) and (angle != 0):
            print("Warning: Control surface deflection angle is non-zero but control surface is not actually deflecting any points. \n Check control surface chord fraction and airfoil discretization.")

        # rigid rotation about the hinge: chordwise shift is d*(1 - cos), normal shift d*sin
        airfoil_x_pts_defl = airfoil_x_pts_defl + x_deflection
        airfoil_z_pts_defl = airfoil_z_pts_defl - np.sin(angle)*hinge_distance

    return airfoil_x_pts_defl, airfoil_z_pts_defl

