# RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/postprocess_vortex_distribution.py
# 
# Created:  Aug 2025, M. Clarke
#           Apr 2026, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------------------------------------------------------

# package imports 
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  postprocess_vortex_distribution
# ----------------------------------------------------------------------------------------------------------------------
def postprocess_vortex_distribution(VD, settings):
    """ 
    Recomputes data about the VD. Should be called any time VD panel 
    values (e.g. VD.XA1, VD.XCH, etc) are changed.

    Assumptions: 
      - the last VLM_wing in VD.VLM_wings is last to get discretized and thus has the highest surface_ID

    Source:  


    Inputs: 
    VD       - vehicle vortex distribution                    [Unitless] 
    settings - Vortex_Lattice.settings                        [Unitless] 
    
    Outputs:      
    VD       - vehicle vortex distribution                    [Unitless] 


    Properties Used:
    N/A
    """     
    #unpack
    LE_ind     = VD.leading_edge_indices
    TE_ind     = VD.trailing_edge_indices
    strip_n_cw = VD.panels_per_strip[LE_ind]

    # Compute Panel Areas and Normals
    VD.panel_areas = np.array(compute_panel_area(VD))
    VD.normals     = np.array(compute_unit_normal(VD))  
    
    # Reshape chord_lengths
    VD.chord_lengths = np.atleast_2d(VD.chord_lengths) #need to be 2D for later calculations
    
    # Compute panel-wise variables used in VORLAX
    X1c   = (VD.XA1+VD.XB1)/2
    X2c   = (VD.XA2+VD.XB2)/2
    Z1c   = (VD.ZA1+VD.ZB1)/2
    Z2c   = (VD.ZA2+VD.ZB2)/2
    SLOPE = (Z2c - Z1c)/(X2c - X1c)
    SLE   = SLOPE[LE_ind]    
    D     = np.sqrt((VD.YAH-VD.YBH)**2+(VD.ZAH-VD.ZBH)**2)[LE_ind]
    
    # Leading edge sweeps 
    panel_sweeps = np.arctan((VD.XA1-VD.XB1) /(VD.YA1-VD.YB1))
    panel_sweeps[VD.YA1 > VD.YB1] = -panel_sweeps[VD.YA1 > VD.YB1]
    VD.leading_edge_sweeps =  panel_sweeps[LE_ind] 

    # Strip widths: projected spanwise extent of each strip (A inboard, B outboard; abs for the mirrored half)
    Del_Y =  np.abs(VD.YB1-VD.YA1)
    VD.chord_widths  = Del_Y[LE_ind]  
    
    # Compute strip-wise values
    LE_X           = X1c[LE_ind]
    LE_Z           = Z1c[LE_ind]
    TE_X           = X2c[TE_ind]
    TE_Z           = Z2c[TE_ind]
    tan_incidence  = np.repeat((LE_Z-TE_Z)/(LE_X-TE_X), strip_n_cw) # ZETA  in vorlax
    strip_chords   = np.sqrt((TE_X-LE_X)**2 + (TE_Z-LE_Z)**2)
    chord_adjusted = np.repeat(strip_chords, strip_n_cw) # CHORD in vorlax
    
    XC_TE_wings  = np.repeat(VD.XC [TE_ind], strip_n_cw)
    YC_TE_wings  = np.repeat(VD.YC [TE_ind], strip_n_cw)
    ZC_TE_wings  = np.repeat(VD.ZC [TE_ind], strip_n_cw)
    XA_TE_wings  = np.repeat(VD.XA2[TE_ind], strip_n_cw)
    YA_TE_wings  = np.repeat(VD.YA2[TE_ind], strip_n_cw)
    ZA_TE_wings  = np.repeat(VD.ZA2[TE_ind], strip_n_cw)
    XB_TE_wings  = np.repeat(VD.XB2[TE_ind], strip_n_cw)
    YB_TE_wings  = np.repeat(VD.YB2[TE_ind], strip_n_cw)
    ZB_TE_wings  = np.repeat(VD.ZB2[TE_ind], strip_n_cw)    
    
    # Compute wing-only values
    Y_SW = VD.YC[TE_ind]
    
    # Pack VORLAX variables
    VD.SLOPE                   = SLOPE
    VD.SLE                     = SLE
    VD.D                       = D         
    VD.tangent_incidence_angle = tan_incidence
    VD.chord_lengths           = np.atleast_2d(chord_adjusted)   # per panel
    VD.strip_chord_lengths     = strip_chords                    # per spanwise strip
    VD.Y_SW                    = Y_SW
    
    VD.XC_TE  = XC_TE_wings
    VD.YC_TE  = YC_TE_wings
    VD.ZC_TE  = ZC_TE_wings
    VD.XA_TE  = XA_TE_wings
    VD.YA_TE  = YA_TE_wings
    VD.ZA_TE  = ZA_TE_wings
    VD.XB_TE  = XB_TE_wings
    VD.YB_TE  = YB_TE_wings
    VD.ZB_TE  = ZB_TE_wings 
    return VD 

# ----------------------------------------------------------------------
#  Panel Computations
# ---------------------------------------------------------------------- 
def compute_panel_area(VD):
    """ This computes the area of the panels on the lifting surface of the vehicle 

    Assumptions: 
    None

    Source:   
    None
    
    Inputs:   
    VD                   - vortex distribution    
    
    Properties Used:
    N/A
    """     
    
    # create vectors for panel corders
    P1P2 = np.array([VD.XB1 - VD.XA1,VD.YB1 - VD.YA1,VD.ZB1 - VD.ZA1]).T
    P1P3 = np.array([VD.XA2 - VD.XA1,VD.YA2 - VD.YA1,VD.ZA2 - VD.ZA1]).T
    P2P3 = np.array([VD.XA2 - VD.XB1,VD.YA2 - VD.YB1,VD.ZA2 - VD.ZB1]).T
    P2P4 = np.array([VD.XB2 - VD.XB1,VD.YB2 - VD.YB1,VD.ZB2 - VD.ZB1]).T   
    
    # compute area of quadrilateral panel
    A_panel = 0.5*(np.linalg.norm(np.cross(P1P2,P1P3),axis=1) + np.linalg.norm(np.cross(P2P3, P2P4),axis=1))
    
    return A_panel

 
def compute_unit_normal(VD):
    """ This computes the unit normal vector of each panel


    Assumptions: 
    None

    Source:
    None
    
    Inputs:   
    VD                   - vortex distribution    
    
    Properties Used:
    N/A
    """     

     # create vectors for panel
    P1P2 = np.array([VD.XB1 - VD.XA1,VD.YB1 - VD.YA1,VD.ZB1 - VD.ZA1]).T
    P1P3 = np.array([VD.XA2 - VD.XA1,VD.YA2 - VD.YA1,VD.ZA2 - VD.ZA1]).T

    cross = np.cross(P1P2,P1P3) 

    unit_normal = (cross.T / np.linalg.norm(cross,axis=1)).T

    # same normal as the influence matrix and forces in VLM: (0, -sin(phi), cos(phi)), phi = arctan(dz/dy)
    dy   = VD.YBC - VD.YAC
    dz   = VD.ZBC - VD.ZAC
    side = np.where(panels_of_reversed_strips(VD), -1.0, 1.0)
    flip = unit_normal[:,2]*side*dy - unit_normal[:,1]*side*dz < 0
    unit_normal[flip,:] = -unit_normal[flip,:]

    return unit_normal


def panels_of_reversed_strips(VD):
    """ True for every panel of a chordwise strip whose leading-edge bound vortex runs from B to A along y (the
    mirrored side of a surface). The orientation of a panel is that of its strip: a rudder panel deflected past the
    vertical keeps the orientation of the fin it is on."""
    leading_edge   = np.atleast_2d(VD.leading_edge_indices)[0]
    strip_of_panel = np.cumsum(leading_edge) - 1
    first_panel    = np.flatnonzero(leading_edge)[strip_of_panel]
    return (VD.YAH > VD.YBH)[..., first_panel]


def arctangent_of_ratio(numerator, denominator, reversed_strip):
    """ The angle of the vector (denominator, numerator), turned half a turn on a reversed strip
    (panels_of_reversed_strips), so it is continuous through a vertical panel."""
    angle      = np.arctan(numerator/denominator)
    other_side = (denominator < 0) != reversed_strip
    return np.where(other_side, np.where(angle > 0, angle - np.pi, angle + np.pi), angle)