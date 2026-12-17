# RCAIDE/Methods/Aeroacoustics/Multi_Fidelity/harmonic_noise_plane.py
# 
# 
# Created:  Jul 2024, Niranjan Nanjappa

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE
from RCAIDE.Framework.Core                                 import orientation_product, orientation_transpose  
from RCAIDE.Library.Methods.Aeroacoustics.Common           import convert_to_third_octave_band

# Python Package imports  
import numpy as np
from scipy.special import jv 
import scipy as sp

# ----------------------------------------------------------------------------------------------------------------------
# Compute Harmonic Noise 
# ---------------------------------------------------------------------------------------------------------------------- 
def harmonic_noise_plane(conditions,coordinates,rotor,settings,aeroacoustics,cpt):
    '''This computes the harmonic noise (i.e. thickness and loading noise) in the frequency domain 
    of a rotor at any angle of attack with load distribution along the blade span and blade chord. This is a 
    level 3 fidelity approach. All sources are computed using the helicoidal surface theory.

    Assumptions:
    1) Acoustic non-compactness of loads along blade chord.
    2) Acoustic non-compactness of loads along blade span.
    3) Acoustic compactness of loads along blade thickness.

    Source:
    1) Hanson, D. B. (1995). Sound from a propeller at angle of attack: a new theoretical viewpoint. 
    Proceedings - Royal Society of London, A, 449(1936).
    
    2) Hanson, D. B. "Noise radiation of propeller loading sources with angular inflow" AIAA 1990-3955.
    13th Aeroacoustics Conference. October 1990.
    
    3) Hanson, Donald B. "Helicoidal surface theory for harmonic noise of rotors in the far field."
    AIAA Journal 18.10 (1980): 1213-1220.

    3) Hubbard, Harvey H., ed. Aeroacoustics of flight vehicles: theory and practice. Vol. 1.
    NASA Office of Management, Scientific and Technical Information Program, 1991.


    Inputs: 
        harmonics_blade               - blade harmonics                                                            [Unitless]
        harmonics_load                - loading harmonics (modes within each blade harmonic mode)                  [Unitless]
        freestream                    - freestream data structure                                                  [m/s]
        angle_of_attack               - aircraft angle of attack                                                   [rad]
        position_vector               - position vector of aircraft                                                [m]
        velocity_vector               - velocity vector of aircraft                                                [m/s] 
        rotors                        - data structure of rotors                                                   [None]
        aeroacoustic_data             - data structure of acoustic data                                            [None]
        settings                      - accoustic settings                                                         [None] 
        res                           - results data structure                                                     [None] 

    Outputs 
        res.                                    *acoustic data is stored and passed in data structures*                                                                            
            SPL_prop_harmonic_bpf_spectrum       - harmonic noise in blade passing frequency spectrum              [dB]
            SPL_prop_harmonic_bpf_spectrum_dBA   - dBA-Weighted harmonic noise in blade passing frequency spectrum [dbA]                  
            SPL_prop_harmonic_1_3_spectrum       - harmonic noise in 1/3 octave spectrum                           [dB]
            SPL_prop_harmonic_1_3_spectrum_dBA   - dBA-Weighted harmonic noise in 1/3 octave spectrum              [dBA] 
            p_pref_harmonic                      - pressure ratio of harmonic noise                                [Unitless]
            p_pref_harmonic_dBA                  - pressure ratio of dBA-weighted harmonic noise                   [Unitless]


    Properties Used:
        N/A
    
    Code Convention - The number in front of a variable name indicates the number of dimensions of the variable.
                      For instance, m_6 is the 6 dimensional harmonic modes variable, m_5 is 5 dimensional harmonic modes variable
    '''     

    aeroacoustic_data       = conditions.energy.converters[rotor.tag] 
    harmonics_blade         = settings.harmonics
    # loading modes k = -K..K, at most half the number of azimuthal stations
    K_load                  = min(5, aeroacoustic_data.number_azimuthal_stations//2)
    harmonics_load          = np.arange(-K_load, K_load + 1)
    angle_of_attack         = np.atleast_2d(conditions.aerodynamics.angles.alpha[cpt]) 
    velocity_vector         = np.atleast_2d(conditions.frames.inertial.velocity_vector[cpt])  
    freestream              = conditions.freestream       
    num_h_b                 = len(harmonics_blade)
    num_h_l                 = len(harmonics_load)
    num_cpt                 = len(angle_of_attack) 
    num_mic                 = len(coordinates.X_hub[0,:,0,0,0]) 
    phi_0                   = np.array([rotor.phase_offset_angle])  # phase angle offset  
    airfoils                = rotor.airfoils 
    num_sec                 = len(rotor.radius_distribution) 
    orientation             = np.array(rotor.orientation_euler_angles) * 1 
    body2thrust             = sp.spatial.transform.Rotation.from_euler('xyz', orientation).as_matrix()
    commanded_thrust_vector =  np.atleast_2d(conditions.energy.converters[rotor.tag].commanded_thrust_vector_angle[cpt]) 
    for jj,airfoil in enumerate(airfoils):
        airfoil_points      = airfoil.number_of_points
    chord_coord             = int(np.floor(airfoil_points/2))

    thrust_vec         = aeroacoustic_data.thrust
 
    # Lift and Drag - coefficients and distributions 
    fL      = aeroacoustic_data.disc_lift_distribution[cpt][None,:, :]
    fD      = aeroacoustic_data.disc_drag_distribution[cpt][None,:, :]
    CL      = aeroacoustic_data.disc_lift_coefficient[cpt][None,:, :]
    CD      = aeroacoustic_data.disc_drag_coefficient[cpt][None,:, :]
                
    thickness = aeroacoustic_data.blade_upper_surface[cpt][:,0,:] - aeroacoustic_data.blade_lower_surface[cpt][:,0,:]
    
    # load coefficient on each chordwise panel; its modes are those of the product CL fL, not the product of the modes
    num_az         = CL.shape[2]
    # the Nyquist mode (k = N/2 for an even number of stations N) is shared equally by +k and -k
    K              = harmonics_load[-1]
    nyquist        = np.where(np.arange(K+1) == num_az/2, 0.5, 1.0)[None,None,:,None]
    
    # the section force is 1/2 rho W^2 c CL with the BEMT relative speed W, which varies around the azimuth, while the
    # radiation integral carries 1/2 rho U^2 with U = sqrt(V^2 + (Omega r)^2) (Hanson 1980, Eqs. 11, 39-40), so the
    # coefficients are scaled by (W/U)^2 before their modes are taken
    W_sq           = aeroacoustic_data.disc_axial_velocity[cpt]**2 + aeroacoustic_data.disc_tangential_velocity[cpt]**2
    U_sq           = np.linalg.norm(velocity_vector)**2 + (aeroacoustic_data.omega[cpt,0]*np.array(rotor.radius_distribution))**2
    q_ratio        = (W_sq/U_sq[:,None])[None,:,:,None]
    c_L            = sp.fft.rfft(q_ratio*CL[:,:,:,None]*fL, axis=2)[:,:,0:K+1,:]*nyquist/num_az
    c_D            = sp.fft.rfft(q_ratio*CD[:,:,:,None]*fD, axis=2)[:,:,0:K+1,:]*nyquist/num_az
    
    # the azimuth advances with the rotation, so F(psi) = sum_k F_k exp(-i k psi) (Hanson 1995, Eq. 4.2): F_k is the
    # conjugate of the rfft coefficient for k >= 0 and the rfft coefficient itself for -k
    G_Lk           = np.concatenate((c_L[:,:,K:0:-1], np.conj(c_L[:,:,0:K+1])), axis=2)
    G_Dk           = np.concatenate((c_D[:,:,K:0:-1], np.conj(c_D[:,:,0:K+1])), axis=2)
    
    # ----------------------------------------------------------------------------------
    # Rotational Noise - Loading Noise
    # ----------------------------------------------------------------------------------  
    # [control point, microphones, rotors, radial distribution, blade harmonics, load harmonics]  
    
    # freestream density and speed of sound
    rho_3          = np.tile(freestream.density[cpt,:,None],(1,num_mic,num_h_b))
    a_3            = np.tile(freestream.speed_of_sound[cpt,:,None],(1,num_mic,num_h_b))
    
    B              = rotor.number_of_blades
    
    # blade harmonics
    m_3            = np.tile(harmonics_blade[None,None,:],(num_cpt,num_mic,1))
    m_4            = np.tile(harmonics_blade[None,None,:,None],(num_cpt,num_mic,1,num_h_l))
    m_5            = np.tile(harmonics_blade[None,None,None,:,None],(num_cpt,num_mic,num_sec,1,num_h_l))
                                                                                            
    # loading harmonics
    k_4            = np.tile(harmonics_load[None,None,None,:],(num_cpt,num_mic,num_h_b,1))
    k_5            = np.tile(harmonics_load[None,None,None,None,:],(num_cpt,num_mic,num_sec,num_h_b,1))
    
    # reference atmospheric pressure
    p_ref          = 2E-5
    
    # net angle of inclination of propeller axis wrt inertial axis
    alpha          = np.arccos(np.dot(velocity_vector[0,:], thrust_vec[cpt,:])/(np.linalg.norm(velocity_vector)*np.linalg.norm(thrust_vec[cpt,:])))
    alpha_4        = alpha*np.ones_like(k_4)
    alpha_5        = alpha*np.ones_like(k_5)
    
    # rotor angular speed
    omega_3        = np.tile(aeroacoustic_data.omega[cpt,:,None],(1,num_mic,num_h_b))   
    
    R              = rotor.radius_distribution
    
    # Non-dimensional radius distribution
    z_5            = np.tile((R/rotor.tip_radius)[None,None,:,None,None],(num_cpt,num_mic,1,num_h_b,num_h_l))
    
    # Radial chord distribution
    c_5            = np.tile(rotor.chord_distribution[None,None,:,None,None],(num_cpt,num_mic,1,num_h_b,num_h_l))
    
    MCA_5          = np.tile(rotor.mid_chord_alignment[None,None,:,None,None],(num_cpt,num_mic,1,num_h_b,num_h_l))
    
    # chord to diameter ratio
    R_tip          = rotor.tip_radius
    D              = 2*rotor.tip_radius
    B_D_5          = c_5/D
    
    # maximum thickness to chord ratio
    t_b            = rotor.thickness_to_chord
    t_b_5          = np.tile(t_b[None,None,:,None,None],(num_cpt,num_mic,1,num_h_b,num_h_l))
    
    # chordwise thickness shape with unit maximum; thickness_to_chord sets its size (Hanson 1980, Eq. 31)
    H              = thickness/np.max(thickness, axis=1, keepdims=True)
    
    
    # Rotorcraft speed and mach number
    V_3            = np.tile(np.linalg.norm(velocity_vector, axis=1) [:,None,None],(1,num_mic,num_h_b))
    M_3            = V_3/a_3
    M_5            = np.tile(M_3[:,:,None,:,None],(1,1,num_sec,1,num_h_l))
    
    # Rotor tip speed and mach number
    V_tip          = R_tip*omega_3                                                        
    M_t_3          = V_tip/a_3
    M_t_5          = np.tile(M_t_3[:,:,None,:,None],(1,1,num_sec,1,num_h_l))
    
    # Section relative mach number
    M_r_5          = np.sqrt(M_5**2 + (z_5**2)*(M_t_5**2))
    
    # retarded theta
    theta_r        = coordinates.theta_hub_r[cpt,:,0,0]
    theta_r_3      = np.tile(theta_r[None,:,None],(1,1,num_h_b))
    theta_r_4      = np.tile(theta_r[None,:,None,None],(1,1,num_h_b,num_h_l))
    theta_r_5      = np.tile(theta_r[None,:,None,None,None],(1,1,num_sec,num_h_b,num_h_l))
    
    # retarded distance to source
    Y              = np.sqrt(coordinates.X_hub[cpt,:,0,0,1]**2 +  coordinates.X_hub[cpt,:,0,0,2] **2)
    Y_3            = np.tile(Y[None,:,None],(1,1,num_h_b))
    r_3            = Y_3/np.sin(theta_r_3)
    
    # phase angles
    phi_0_vec      = np.tile(phi_0[:,None,None,None],(num_cpt,num_mic,num_h_b,num_h_l))
    phi_4          = np.tile(coordinates.phi_hub_r[cpt,:,0,0,None,None],(1,1,num_h_b,num_h_l)) + phi_0_vec
    phi_5          = np.tile(phi_4[:,:,None,:,:],(1,1,num_sec,1,1))
    
    # total angle between propeller axis and r vector
    theta_r_prime_4 = np.arccos(np.cos(theta_r_4)*np.cos(alpha_4) + np.sin(theta_r_4)*np.sin(phi_4)*np.sin(alpha_4))
    theta_r_prime_5 = np.arccos(np.cos(theta_r_5)*np.cos(alpha_5) + np.sin(theta_r_5)*np.sin(phi_5)*np.sin(alpha_5))
        
    # observer azimuth about the propeller axis, from both of its components (Hanson 1995, Eq. 3.10)
    phi_prime_4    = np.arctan2(-np.cos(theta_r_4)*np.sin(alpha_4) + np.sin(theta_r_4)*np.sin(phi_4)*np.cos(alpha_4), np.sin(theta_r_4)*np.cos(phi_4))
    
    # Velocity in the rotor frame
    T_body2inertial = conditions.frames.body.transform_to_inertial
    T_inertial2body = orientation_transpose(T_body2inertial)
    V_body          = orientation_product(T_inertial2body,velocity_vector)
    body2thrust,_   = rotor.body_to_prop_vel(commanded_thrust_vector)
    T_body2thrust   = orientation_transpose(body2thrust)
    V_thrust        = orientation_product(T_body2thrust,V_body)
    V_thrust_perp   = np.atleast_2d(V_thrust[cpt,0,None])
    V_thrust_perp_3 = np.tile(V_thrust_perp[:,:,None],(1,num_mic,num_h_b))
    M_thrust_3      = V_thrust_perp_3/a_3
    M_thrust_5      = np.tile(M_thrust_3[:,:,None,:,None],(1,1,num_sec,1,num_h_l))
    
    # helicoid angle
    zeta_5          = np.arctan(M_thrust_5/(z_5*M_t_5))
    
    # wavenumbers
    k_m_3          = m_3*B*omega_3/a_3
    k_m_bar        = k_m_3/(1 - M_3*np.cos(theta_r_3))
    k_x_hat_5      = 2*B_D_5*(((m_5*B-k_5)*np.cos(zeta_5))/z_5 + (m_5*B*M_t_5*np.cos(theta_r_prime_5)*np.sin(zeta_5))/(1-M_5*np.cos(theta_r_5)))
    k_y_hat_5      = 2*B_D_5*(((m_5*B-k_5)*np.sin(zeta_5))/z_5 - (m_5*B*M_t_5*np.cos(theta_r_prime_5)*np.cos(zeta_5))/(1-M_5*np.cos(theta_r_5)))
    
    # phase angles
    phi_s_5        = k_x_hat_5*MCA_5/c_5 
    
    aeroacoustics.f= B*m_3*omega_3/(2*np.pi)

    
    # uniform chordwise grid of the thickness shape, X = -1/2 at the leading edge
    X_edge         = np.linspace(-0.5,0.5,chord_coord+1)
    X              = 0.5*(X_edge[0:-1] + X_edge[1:])
    
    # fL and fD are the fraction of the section load carried by each panel, placed at the panel midpoints of the
    # airfoil analysis, so the source functions of Hanson 1980 Eqs. 37-38 (times CL and CD) are sums over the panels
    X_load         = np.zeros((num_sec,chord_coord))
    for jj,airfoil in enumerate(airfoils):
        x_panel    = np.array(airfoil.geometry.x_coordinates)
        LE_ind     = int((len(x_panel)-1)/2)
        locs       = np.where(np.array(rotor.airfoil_polar_stations) == jj)[0]
        X_load[locs,:] = 0.5*(x_panel[LE_ind:-1] + x_panel[LE_ind+1:]) - 0.5
    # [control point, microphones, radial distribution, blade harmonics, load harmonics, chordwise coordinate]
    exp_load_6     = np.exp(1j*k_x_hat_5[:,:,:,:,:,None]*X_load[None,None,:,None,None,:])
    psi_Lk_5       = np.sum(G_Lk[:,None,:,None,:,:]*exp_load_6, axis=5)
    psi_Dk_5       = np.sum(G_Dk[:,None,:,None,:,:]*exp_load_6, axis=5)
    
    # sweep phase of every source (Hanson 1980, Eqs. 36 and 44); the observer azimuth enters through phi_prime below
    psi_hat_Lk_5   = psi_Lk_5*np.exp(1j*phi_s_5)
    psi_hat_Dk_5   = psi_Dk_5*np.exp(1j*phi_s_5)
    psi_hat_Fk_5   = 0.5*(k_y_hat_5*psi_hat_Lk_5 + k_x_hat_5*psi_hat_Dk_5)
    
    
    # FREQUENCY DOMAIN PRESSURE TERM FOR LOADING
    J_mBk_5        = jv(m_5*B-k_5, (m_5*B*z_5*M_t_5*np.sin(theta_r_prime_5))/(1-M_5*np.cos(theta_r_5)))
    L_Integrand_5  = (M_r_5**2)*psi_hat_Fk_5*J_mBk_5
    L_Summand_4    = np.trapezoid(L_Integrand_5, x=z_5[0,0,:,0,0], axis=2)*np.exp(1j*(m_4*B-k_4)*(phi_prime_4-(np.pi/2)))
    L_Summation_3  = np.sum(L_Summand_4, axis=3)
    P_Lm           = (-1j*rho_3*(a_3**2)*B*np.exp(1j*k_m_3*r_3)*L_Summation_3)/(4*np.pi*(r_3/R_tip)*(1-M_3*np.cos(theta_r_3)))
    
    # FREQUENCY DOMAIN PRESSURE TERM FOR THICKNESS
    # thickness is steady in the blade frame, so only the mode k = 0 radiates and only that mode is computed
    k0             = list(harmonics_load).index(0)
    k_x_0_4        = k_x_hat_5[:,:,:,:,k0]
    psi_V_4        = np.trapezoid(H[None,None,:,None,:]*np.exp(1j*k_x_0_4[:,:,:,:,None]*X), x=X, axis=4)*np.exp(1j*phi_s_5[:,:,:,:,k0])
    V_Integrand_4  = (M_r_5[:,:,:,:,k0]**2)*(k_x_0_4**2)*t_b_5[:,:,:,:,k0]*psi_V_4*J_mBk_5[:,:,:,:,k0]
    V_Summation_3  = np.trapezoid(V_Integrand_4, x=z_5[0,0,:,0,0], axis=2)*np.exp(1j*m_3*B*(phi_prime_4[:,:,:,k0]-(np.pi/2)))
    P_Vm           = (-rho_3*(a_3**2)*B*np.exp(1j*k_m_3*r_3)*V_Summation_3)/(4*np.pi*(r_3/R_tip)*(1-M_3*np.cos(theta_r_3)))
    
    
    # SOUND PRESSURE LEVELS
    # the harmonic is the complex sum of its sources (Hanson 1980, Eq. 30); P_mB is the coefficient of a
    # two-sided series (Eq. 29), so the rms of each harmonic is sqrt(2)|P_mB|
    aeroacoustics.SPL_prop_harmonic_bpf_spectrum     = 20*np.log10(np.sqrt(2)*np.abs(P_Lm + P_Vm)/p_ref)  
    aeroacoustics.SPL_prop_harmonic_1_3_spectrum     = convert_to_third_octave_band(aeroacoustics.SPL_prop_harmonic_bpf_spectrum,aeroacoustics.f,settings)          
    aeroacoustics.SPL_prop_harmonic_1_3_spectrum[np.isinf(aeroacoustics.SPL_prop_harmonic_1_3_spectrum)]         = 0 
    
    return
    