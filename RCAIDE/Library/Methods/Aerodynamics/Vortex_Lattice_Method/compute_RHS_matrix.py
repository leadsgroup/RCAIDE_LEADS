# RCAIDE/Methods/Aerodynamics/Common/Lift/compute_RHS_matrix.py
# 
# 
# Created: Aug 2025, M. Clarke
# Modified: Oct 2026, H. Hussien

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------   
from RCAIDE.Framework.Core import Data, array_namespace
from RCAIDE.Library.Components import Wings
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.extract_wing_collocation_points        import extract_wing_collocation_points
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.postprocess_vortex_distribution        import chordwise_strips
from RCAIDE.Library.Methods.Powertrain.Converters.Rotor.compute_rotor_wake_induced_velocity import compute_rotor_wake_induced_velocity

# package imports 
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Compute RHS matrix 
# ----------------------------------------------------------------------------------------------------------------------    
def compute_RHS_matrix(VD,delta,phi,conditions,settings,geometry):

    """ This computes the right hand side matrix for the VLM. In this
    function, induced velocites from propeller wake are also included
    when relevent and where specified

    Source:
    1. Low-Speed Aerodynamics, Second Edition by Joseph Katz, Allen Plotkin
    Pgs. 331-338

    2. VORLAX Source Code

    Inputs:
    geometry
        networks                                 [Unitless]
        vehicle vortex distribution              [Unitless]

    conditions.aerodynamics.angles.alpha         [radians]
    conditions.aerodynamics.angles.beta          [radians]
    conditions.freestream.velocity               [m/s]
    conditions.static_stability.pitch_rate       [radians/s]
    conditions.static_stability.roll_rate        [radians/s]
    conditions.static_stability.yaw_rate         [radians/s]

    sur_flag    - use_surrogate flag             [Unitless]
    delta, phi  - flow tangency angles           [radians]

    Outputs:
    rhs.
        RHS
        ONSET
        Vx_ind_total
        Vz_ind_total
        V_distribution
        dt
        YGIRO
        ZGIRO
        VX
        SCNTL
        CCNTL
        COD
        SID

    Properties Used:
    N/A
    """

    # unpack 
    aoa              = conditions.aerodynamics.angles.alpha 
    PSI, _, _        = rotation_in_VORLAX_axes(conditions)
    num_eval_pts     = len(VD.XC[0])
    xp               = array_namespace(aoa, PSI, conditions.freestream.velocity, VD.XC)
    PSI_distribution = xp.repeat(PSI,num_eval_pts, axis = 1) 
    V_distribution   =  xp.ones_like(aoa) * conditions.freestream.velocity
    num_ctrl_pts     = len(aoa)  

    rot_V_wake_ind   = xp.zeros((num_ctrl_pts,num_eval_pts,3))
    dt               = 0
    if any(network.wing_on_rotor_coupling for network in geometry.networks):
        # rotor slipstream of coupled networks acts on the main wing, or the last wing when there is no main wing 
        wing_idx = len(geometry.wings) - 1
        for i, wing in enumerate(geometry.wings):
            if isinstance(wing,Wings.Main_Wing) or isinstance(wing,Wings.Blended_Wing_Body):
                wing_idx = i
        wing_CPs, slipstream_vd_ids = extract_wing_collocation_points(VD,conditions,settings,geometry,wing_idx)
        
        for network in geometry.networks:
            if not network.wing_on_rotor_coupling:
                continue
            for propulsor in network.propulsors: 
                if 'rotor' in  propulsor:
                    rotor =  propulsor.rotor
                elif 'propeller' in  propulsor :
                    rotor =  propulsor.propeller
                else:
                    continue
                # rotor performance is not computed during surrogate training
                if rotor.tag in conditions.energy.converters:
                    rot_V_wake_ind[:,slipstream_vd_ids,:] += compute_rotor_wake_induced_velocity(rotor,conditions,wing_CPs)
                    
    Vx_ind_total = rot_V_wake_ind[:,:,0]
    Vy_ind_total = rot_V_wake_ind[:,:,1]
    Vz_ind_total = rot_V_wake_ind[:,:,2]

    rhs = build_RHS(VD, conditions, settings, aoa, delta, phi, PSI_distribution,
                    Vx_ind_total, Vy_ind_total, Vz_ind_total, V_distribution, dt)
    
    return rhs 

def rotation_in_VORLAX_axes(conditions):
    """Sideslip, roll rate and yaw rate in the VORLAX axes (x aft, y right, z up). Etkin & Reid (Dynamics of Flight,
    Sec. 1.6) define beta, p and r about x forward, z down, so all three change sign; pitch rate does not."""
    return -conditions.aerodynamics.angles.beta, -conditions.static_stability.roll_rate, -conditions.static_stability.yaw_rate


def build_RHS(VD, conditions, settings, aoa_distribution, delta, phi, PSI_distribution,
              Vx_ind_total, Vy_ind_total, Vz_ind_total, V_distribution, dt):
    """ This uses freestream conditions, induced wake velocities, and rotation
    rates (pitch, roll, yaw) to find the boundary conditions (RHS) needed to
    compute gamma. The function defaults to a classical boundary condition
    equation, RHS = V dot N, where V is the unit velocity vector only the panel
    and N is the panel unit normal. However, the user may also define
    settings.use_VORLAX_matrix_calculation to use the boundary condition equation
    from VORLAX, the code on which this VLM is based. This is useful for future
    developers who need to compare numbers 1:1 with VORLAX.

    Note if using VORLAX boundary conditions:
    VORLAX does not take induced wake velocity into account. Additionally,
    VORLAX uses the camber, twist, and dihedral values of a strip's leading
    edge panel for every panel in that strip when calculating panel normals.

    Source:
    1. Low-Speed Aerodynamics, Second Edition by Joseph Katz, Allen Plotkin Pgs. 331-338

    2. VORLAX Source Code

    Inputs:
    settings.use_VORLAX_matrix_calculation  - RHS equation switch               [boolean]
    conditions.static_stability.pitch_rate -                                   [radians/s]
    conditions.static_stability.roll_rate  -                                   [radians/s]
    conditions.static_stability.yaw_rate   -                                   [radians/s]
    aoa_distribution                        - angle of attack                   [radians]
    PSI_distribution                        - sideslip angle                    [radians]
    V[]_ind_total                           - component induced wake velocities [m/s]
    V_distribution                          - freestream velocity magnitude     [m/s]
    delta, phi                              - flow tangency angles              [radians]

    Outputs:
    rhs  -  a Data object used to hold several values including RHS

    Properties Used:
    N/A
    """
    xp             = array_namespace(VD.XCH, VD.YCH, VD.ZCH, VD.XBAR, VD.ZBAR, VD.chord_lengths, VD.SLOPE, VD.normals, phi,
                                     aoa_distribution, PSI_distribution, conditions.freestream.velocity)
    RNMAX          = VD.panels_per_strip
    leading_edge, strip_of_panel = chordwise_strips(VD)

    # VORLAX frame RHS calculation---------------------------------------------------------
    ALFA   = aoa_distribution
    PSIRAD = PSI_distribution
    PITCHQ = conditions.static_stability.pitch_rate
    _, ROLLQ, YAWQ = rotation_in_VORLAX_axes(conditions)
    VINF   = conditions.freestream.velocity

    SINALF = xp.sin(ALFA)
    COSIN  = xp.cos(ALFA) * xp.sin(PSIRAD)
    COSCOS = xp.cos(ALFA) * xp.cos(PSIRAD)
    PITCH  = PITCHQ / VINF
    ROLL   = ROLLQ  / VINF
    YAW    = YAWQ   / VINF

    # unpack/rename variables from VD
    X      = VD.XCH
    YY     = VD.YCH
    ZZ     = VD.ZCH
    XBAR   = VD.XBAR
    ZBAR   = VD.ZBAR
    CHORD  = VD.chord_lengths
    DELTAX = 0.5/RNMAX

    # LOCATE VORTEX LATTICE CONTROL POINT WITH RESPECT TO THE
    # ROTATION CENTER (XBAR, 0, ZBAR). THE RELATIVE COORDINATES
    # ARE XGIRO, YGIRO, AND ZGIRO.
    X_MAT  = XBAR[:,strip_of_panel]
    Z_MAT  = ZBAR[:,strip_of_panel]
    phi_LE = phi[:,leading_edge][:,strip_of_panel]

    XGIRO = X + CHORD*DELTAX - X_MAT
    YGIRO = YY
    ZGIRO = ZZ - Z_MAT

    #COMPUTE DIRECTION COSINES.
    SCNTL  = VD.SLOPE/xp.sqrt(1. + VD.SLOPE **2)
    CCNTL  = 1. / xp.sqrt(1.0 + SCNTL**2)
    COD    = xp.cos(phi_LE)
    SID    = xp.sin(phi_LE)

    # COMPUTE VELOCITY COMPONENT ALONG X-AXIS INDUCED BY THE RIGID
    # BODY ROTATION, ONSET.
    ONSET = - PITCH *ZGIRO + YAW *YGIRO

    # Only one of the VORLAX-frame or body-frame RHS is ever used (selected by
    # settings.use_VORLAX_matrix_calculation below), so only that one is computed.
    use_VORLAX_RHS = settings.use_VORLAX_matrix_calculation
    if use_VORLAX_RHS:
        # VORLAX frame RHS calculation-------------------------------------------------
        # VX, VY, VZ ARE THE FLOW ONSET VELOCITY COMPONENTS AT THE LEADING
        # EDGE (STRIP MIDPOINT). VX, VY, VZ AND THE ROTATION RATES ARE
        # REFERENCED TO THE FREE STREAM VELOCITY.
        VX = (COSCOS - PITCH*ZGIRO + YAW  *YGIRO)
        VY = (COSIN  - YAW  *XGIRO + ROLL *ZGIRO)
        VZ = (SINALF - ROLL *YGIRO + PITCH*XGIRO)

        # COMPUTE ONSET FLOW COMPONENT ALONG THE OUTWARD NORMAL TO
        # THE SURFACE AT THE CONTROL POINT, ALOC.
        RHS = VX *SCNTL + VY *CCNTL *SID - VZ *CCNTL *COD
    else:
        # Body-Frame RHS calculation----------------------------------------------------
        # Add wake and rotation effects to the freestream
        Vx_rotation       = -PITCHQ*ZGIRO + YAWQ  *YGIRO
        Vy_rotation       = -YAWQ  *XGIRO + ROLLQ *ZGIRO
        Vz_rotation       = -ROLLQ *YGIRO + PITCHQ*XGIRO

        Vx                = V_distribution*xp.cos(aoa_distribution)*xp.cos(PSI_distribution) + Vx_rotation + Vx_ind_total
        Vy                = V_distribution*xp.cos(aoa_distribution)*xp.sin(PSI_distribution) + Vy_rotation + Vy_ind_total
        Vz                = V_distribution*xp.sin(aoa_distribution)                          + Vz_rotation + Vz_ind_total

        # compute RHS: dot(v, panel_normals)
        V_unit_vector    = ((xp.array([Vx,Vy,Vz])/V_distribution).T).swapaxes(0,1)[:, :,np.newaxis,:]
        panel_normals    = VD.normals[:, :,np.newaxis,:]
        RHS              = xp.sum(xp.sum(V_unit_vector*panel_normals, axis=2), axis=2 )

    #pack values--------------------------------------------------------------------------
    rhs = Data()
    rhs.RHS            = RHS
    rhs.ONSET          = ONSET
    rhs.Vx_ind_total   = Vx_ind_total
    rhs.Vz_ind_total   = Vz_ind_total
    rhs.V_distribution = V_distribution
    rhs.dt             = dt

    #these values will be used later to calculate EFFINC
    rhs.YGIRO  = YGIRO
    rhs.ZGIRO  = ZGIRO
    rhs.SCNTL  = SCNTL
    rhs.CCNTL  = CCNTL
    rhs.COD    = COD
    rhs.SID    = SID

    return rhs
