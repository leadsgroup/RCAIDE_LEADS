# RCAIDE/Library/Methods/Aerodynamics/Common/Drag/compressibility_drag.py
# 
# Created:  Jul 2024, RCAIDE Team 

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Library.Methods.Utilities         import Cubic_Spline_Blender  
from RCAIDE.Library.Components.Wings          import Main_Wing 

# package imports
import numpy as np

from RCAIDE.Framework.Core import array_namespace
# ---------------------------------------------------------------------------------------------------------------------- 
#  Compressibility Drag Total
# ----------------------------------------------------------------------------------------------------------------------  
def compressibility_drag(state,settings,geometry):
    """
    Computes compressibility drag coefficient for full aircraft including volume drag effects.

    Parameters
    ----------
    state : Data
        Flight conditions and aerodynamic state containing:
            - conditions.freestream.mach_number : float
                Freestream Mach number [unitless]
            - conditions.aerodynamics.coefficients.lift.total : float
                Total lift coefficient [unitless]
    settings : dict
        Aerodynamic analysis settings containing:
            - supersonic.begin_drag_rise_mach_number : float
                Mach number at which drag rise begins [unitless]
            - supersonic.end_drag_rise_mach_number : float
                Mach number at which drag rise ends [unitless]
    geometry : Data
        Aircraft geometry containing:
            - reference_area : float
                Reference area for drag coefficient calculation [m²]
            - wings : list
                List of wing objects containing:
                  - sweeps.leading_edge : float
                      Leading edge sweep angle [radians]
                  - thickness_to_chord : float
                      Thickness-to-chord ratio [unitless]

    Returns
    -------
    None
        Results are stored in state.conditions.aerodynamics.coefficients.drag.compressible.total

    Notes
    -----
    This function calculates the compressibility drag coefficient using empirical correlations
    based on wing geometry and flight conditions. The calculation accounts for the critical
    Mach number and the drag rise characteristics of swept wings.
    
    **Major Assumptions**
        * Compressibility effects are primarily due to wing geometry
        * Critical Mach number correlation is valid for typical transport aircraft
        * Cubic spline blending smooths transition between subsonic and supersonic regimes
    
    **Theory**

    The critical Mach number is calculated using a regression fit from AA241:

    :math:`M_{cc} \\cos(\\Lambda) = 0.922 - 1.154(t/c) - 0.305 C_L + 0.333(t/c)^2 + 0.467(t/c)C_L + 0.087 C_L^2`

    where:
      - :math:`M_{cc}` is the critical Mach number
      - :math:`\\Lambda` is the leading edge sweep angle [radians]
      - :math:`t/c` is the thickness-to-chord ratio corrected for sweep
      - :math:`C_L` is the lift coefficient corrected for sweep

    The corrected thickness-to-chord ratio is:

    :math:`(t/c)_{eff} = \\frac{t/c}{\\cos(\\Lambda)}`

    The corrected lift coefficient is:

    :math:`C_{L,eff} = \\frac{C_L}{\\cos^2(\\Lambda)}`

    The divergence ratio is:

    :math:`M/M_{cc} = \\frac{M}{M_{cc}}`

    The compressibility drag coefficient follows Shevell's correlation:

    :math:`\\Delta C_{D,comp} = 0.0019 \\left(\\frac{M}{M_{cc}}\\right)^{14.641} \\cos^3(\\Lambda)`
    
    **Definitions**

    'Compressibility Drag'
        Additional drag caused by compressibility effects as the aircraft approaches and exceeds the critical Mach number.
    
    'Critical Mach Number'
        The freestream Mach number at which the local flow over some part of the aircraft first reaches sonic velocity.
    
    'Drag Rise'
        Rapid increase in drag coefficient as the aircraft approaches and exceeds the critical Mach number.

    References
    ----------
    [1] Stanford AA241 Lecture Notes
    [2] Shevell, R. S. (1989). "Fundamentals of Flight." Prentice Hall.

    See Also
    --------
    RCAIDE.Library.Components.Wings.Main_Wing
    RCAIDE.Library.Components.Wings.Blended_Wing_Body
    RCAIDE.Library.Methods.Utilities.Cubic_Spline_Blender
    """

    # Unpack
    conditions           = state.conditions
    Mach                 = conditions.freestream.mach_number  
    sup_low_mach_cutoff  = settings.supersonic.begin_drag_rise_mach_number 
    sup_high_mach_cutoff = settings.supersonic.end_drag_rise_mach_number
    sub_low_mach_cutoff  = settings.subsonic.begin_transonic_rise_mach_number      
    sub_high_mach_cutoff = settings.subsonic.end_transonic_rise_rise_mach_number    
    
    # functions smoothing 
    sup_spline = Cubic_Spline_Blender(sup_low_mach_cutoff,sup_high_mach_cutoff) 
    sup_h00    = lambda M:sup_spline.compute(M)  
    sub_spline = Cubic_Spline_Blender(sub_low_mach_cutoff, sub_high_mach_cutoff)  
    sub_h00    = lambda M:sub_spline.compute(M)   

    subsonic_CDc          = subsonic_compressibility_drag(state,settings,geometry) 
    transonic_CDw_lift    = transonic_lift_wave_drag(conditions, state.analyses.aerodynamics.vortex_distribution, geometry) 
    supersonic_CDw_volume = supersonic_volume_wave_drag(conditions, settings, geometry) 
    supersonic_CDw_lift   = supersonic_lift_wave_drag(conditions, settings, geometry)
    
    # Apply smoothing functions
    sub_CDc          = subsonic_CDc *(sub_h00(Mach)) 
    trans_CDw_lift   = transonic_CDw_lift  * (1-sub_h00(Mach))  
    sup_CDw_lift     = supersonic_CDw_lift  * (1-sup_h00(Mach))
    sup_CDw_volume   = supersonic_CDw_volume * (1-sup_h00(Mach)) 
    
    # compute totals 
    total_CDc        = sup_CDw_lift +  trans_CDw_lift  +  sup_CDw_volume  +  sub_CDc
    total_CDw        = sup_CDw_lift  + sup_CDw_volume  + trans_CDw_lift   
    total_CDw_lift   = sup_CDw_lift  + trans_CDw_lift
    
    # store results  
    conditions.aerodynamics.coefficients.drag.compressible.total           = total_CDc   
    conditions.aerodynamics.coefficients.drag.compressible.wave.total      = total_CDw             
    conditions.aerodynamics.coefficients.drag.compressible.wave.volume     = sup_CDw_volume                
    conditions.aerodynamics.coefficients.drag.compressible.wave.lift       = total_CDw_lift              

    return  

def subsonic_compressibility_drag(state,settings,geometry):
    """
    Computes compressibility drag coefficient for full aircraft including volume drag effects.

    Parameters
    ----------
    state : Data
        Flight conditions and aerodynamic state containing:
            - conditions.freestream.mach_number : float
                Freestream Mach number [unitless]
            - conditions.aerodynamics.coefficients.lift.total : float
                Total lift coefficient [unitless]
    settings : dict
        Aerodynamic analysis settings containing:
            - supersonic.begin_drag_rise_mach_number : float
                Mach number at which drag rise begins [unitless]
            - supersonic.end_drag_rise_mach_number : float
                Mach number at which drag rise ends [unitless]
    geometry : Data
        Aircraft geometry containing:
            - reference_area : float
                Reference area for drag coefficient calculation [m²]
            - wings : list
                List of wing objects containing:
                  - sweeps.leading_edge : float
                      Leading edge sweep angle [radians]
                  - thickness_to_chord : float
                      Thickness-to-chord ratio [unitless]

    Returns
    -------
    None
        Results are stored in state.conditions.aerodynamics.coefficients.drag.compressible.total

    Notes
    -----
    This function calculates the compressibility drag coefficient using empirical correlations
    based on wing geometry and flight conditions. The calculation accounts for the critical
    Mach number and the drag rise characteristics of swept wings.
    
    **Major Assumptions**
        * Compressibility effects are primarily due to wing geometry
        * Critical Mach number correlation is valid for typical transport aircraft
        * Cubic spline blending smooths transition between subsonic and supersonic regimes
    
    **Theory**

    The critical Mach number is calculated using a regression fit from AA241:

    :math:`M_{cc} \\cos(\\Lambda) = 0.922 - 1.154(t/c) - 0.305 C_L + 0.333(t/c)^2 + 0.467(t/c)C_L + 0.087 C_L^2`

    where:
      - :math:`M_{cc}` is the critical Mach number
      - :math:`\\Lambda` is the leading edge sweep angle [radians]
      - :math:`t/c` is the thickness-to-chord ratio corrected for sweep
      - :math:`C_L` is the lift coefficient corrected for sweep

    The corrected thickness-to-chord ratio is:

    :math:`(t/c)_{eff} = \\frac{t/c}{\\cos(\\Lambda)}`

    The corrected lift coefficient is:

    :math:`C_{L,eff} = \\frac{C_L}{\\cos^2(\\Lambda)}`

    The divergence ratio is:

    :math:`M/M_{cc} = \\frac{M}{M_{cc}}`

    The compressibility drag coefficient follows Shevell's correlation:

    :math:`\\Delta C_{D,comp} = 0.0019 \\left(\\frac{M}{M_{cc}}\\right)^{14.641} \\cos^3(\\Lambda)`
    
    **Definitions**

    'Compressibility Drag'
        Additional drag caused by compressibility effects as the aircraft approaches and exceeds the critical Mach number.
    
    'Critical Mach Number'
        The freestream Mach number at which the local flow over some part of the aircraft first reaches sonic velocity.
    
    'Drag Rise'
        Rapid increase in drag coefficient as the aircraft approaches and exceeds the critical Mach number.

    References
    ----------
    [1] Stanford AA241 Lecture Notes
    [2] Shevell, R. S. (1989). "Fundamentals of Flight." Prentice Hall.

    See Also
    --------
    RCAIDE.Library.Components.Wings.Main_Wing
    RCAIDE.Library.Components.Wings.Blended_Wing_Body
    RCAIDE.Library.Methods.Utilities.Cubic_Spline_Blender
    """

    # Unpack
    conditions          = state.conditions
    Mach                = conditions.freestream.mach_number    
    xp                  = array_namespace(Mach)
    cd_compressibility  = xp.zeros_like(Mach)
    cl                  = conditions.aerodynamics.coefficients.lift.total
    for wing in  geometry.wings:
        if isinstance(wing,RCAIDE.Library.Components.Wings.Main_Wing) or isinstance(wing,RCAIDE.Library.Components.Wings.Blended_Wing_Body):
            sweep_w   = wing.sweeps.leading_edge 
    
            # Get effective CLift_wings and sweep
            tc = wing.thickness_to_chord / xp.cos(sweep_w)
            cl = conditions.aerodynamics.coefficients.lift.total/ (xp.cos(sweep_w) ** 2)
    
            # Compressibility drag based on regressed fits from AA241 
            mcc_cos_ws = 0.922321524499352  - 1.153885166170620*tc  - 0.304541067183461*cl    \
                           + 0.332881324404729*tc*tc  + 0.467317361111105*tc*cl   + 0.087490431201549*cl*cl
    
            # Crest-critical Mach number, corrected for wing sweep
            Mcc = mcc_cos_ws/ xp.cos(sweep_w)      
    
            # Divergence ratio
            mo_Mach = Mach/Mcc
    
            # Compressibility correlation, Shevell
            dcdc_cos3g = 0.0019*mo_Mach**14.641
    
            # Compressibility drag  
            cd_compressibility = dcdc_cos3g * (xp.cos(sweep_w)**3)  
 
    cd_comp  = cd_compressibility 

    return  cd_comp


# ---------------------------------------------------------------------------------------------------------------------- 
#  transonic_wave_drag
# ----------------------------------------------------------------------------------------------------------------------
def transonic_lift_wave_drag(conditions, vortex_distribution, geometry, surface_curvature=0.46): 
    """
    Computes transonic lift wave drag coefficient using empirical correlations.

    Parameters
    ----------
    conditions : Data
        Flight conditions containing:
            - freestream.mach_number : float
                Freestream Mach number [unitless]
            - aerodynamics.coefficients.lift.total : float
                Total lift coefficient [unitless]
            - aerodynamics.coefficients.lift.spanwise : float, optional
                Spanwise lift distribution [unitless]
    settings : dict
        Analysis settings containing:
            - use_surrogate : bool
                Flag to use surrogate model
            - vortex_distribution : Data, optional
                Vortex distribution data containing:
                - chord_lengths : array
                    Chord lengths at spanwise stations [m]
                - leading_edge_sweeps : array
                    Leading edge sweep angles [radians]
                - chord_widths : array
                    Chord widths at spanwise stations [m]
    geometry : Data
        Aircraft geometry containing:
            - reference_area : float
                Reference area [m²]

    surface_curvature : float, optional
        Non-dimensional airfoil surface curvature at the foot of the shock, c kappa_w [unitless]. Lock [1] (p. 212)
        gives 1/4 to 1/2 for a typical wing section; 0.46 reproduces the wind tunnel cruise drag of the NASA CRM.

    Returns
    -------
    CD_wave_transonic : float
        Transonic lift wave drag coefficient [unitless]

    Notes
    -----
    This function calculates the transonic lift wave drag using either a surrogate
    model or detailed spanwise analysis based on shock wave formation from Lock (1986). A generic
    airfoil (RAE 5225) is assumed for the Cp data.
    
    **Major Assumptions**
        * Surrogate model is valid for Mach 0.7-0.95 range
        * A shock forms where the local Mach number from the pressure coefficient exceeds one
        * The non-dimensional surface curvature at the shock foot is the same for every strip (surface_curvature)
        * The sweep of each strip's leading edge stands in for the shock sweep of Lock [1] Eq. 22
        * Spanwise analysis accounts for sweep effects
    
    **Theory**

    For surrogate model:
    :math:`C_{D,wave} = f(C_L) \\cdot (12.5M - 8.75)`

    For detailed analysis:
    :math:`C_{D,wave} = \\sum_{i=1}^{n} C_{D,wave,i} \\cdot \\frac{S_i}{S_{ref}}`

    where each segment's wave drag is:
    :math:`C_{D,wave,i} = \\frac{\\cos^4(\\Lambda)}{\\kappa} \\cdot 0.243 \\cdot \\left(\\frac{1+0.2M^2\\cos^2(\\Lambda)}{M\\cos(\\Lambda)}\\right)^3 \\cdot (M_1^* - 1)^4 \\cdot \\frac{2-M_1^*}{M_1^*(1+0.2M_1^{*2})}`

    The local Mach number before shock is:
    :math:`M_1^* = \\sqrt{\\frac{5+M^2\\cos^2(\\Lambda)}{(1+0.7M^2C_p)^{2/7}} - 5}`
    
    **Definitions**

    'Transonic Wave Drag'
        Wave drag occurring in the transonic regime (M ≈ 0.7-0.95).
    
    'Shock Wave'
        Discontinuity in flow properties caused by compressibility effects.
    
    'Pressure Coefficient'
        Dimensionless pressure difference normalized by dynamic pressure.

    References
    ----------
    [1] Lock, R. C. (1986). "The Prediction of the Drag of Aerofoils and Wings at High Subsonic Speeds." Aeronautical Journal.
    [2] Harris, C. D. (1990). "NASA Supercritical Airfoils." NASA TP 2969.
    [3] Anderson, J. D. Modern Compressible Flow, Sec. 3.6: a normal shock requires a supersonic Mach number ahead of it.

    """
    Mach              = conditions.freestream.mach_number  
    S_ref             = geometry.reference_area 
    xp                = array_namespace(Mach, conditions.aerodynamics.coefficients.lift.spanwise)
    CD_wave_transonic = xp.zeros_like(Mach)
    CL_y              = conditions.aerodynamics.coefficients.lift.spanwise *geometry.wings.main_wing.areas.projected/S_ref

    chords   = vortex_distribution.strip_chord_lengths
    delta    = vortex_distribution.leading_edge_sweeps 
    dy       = vortex_distribution.chord_widths
    
    CD_wave_transonic = xp.zeros_like(Mach)

    # ------------------------------------------------------------------
    # Cp Data (as function of CL) from "The Prediciton of the Drag of Aerofoils and Wings at High Subsonic Speeds" by R.C. Lock, 1986, Aeronautical journal and NASA TP 2969, NASA Supercritical Airfoils by Charles D. Harris
    # ------------------------------------------------------------------
                
    Cp_shock =  0.9825 *(CL_y**2)  - 2.5132 *(CL_y) + 0.0279 # Cp vlaue right before the shock wave 
    # ------------------------------------------------------------------
    # Wave Drag Calculation
    # ------------------------------------------------------------------

    # Local Mach number right before the shock wave, from the local pressure (isentropic, normal to the sweep).
    # A normal shock needs a supersonic upstream Mach number: for M1 < 1 the entropy would decrease across it
    # (Anderson, Modern Compressible Flow, Sec. 3.6, Eq. 3.60). Where M1 <= 1 there is no shock and no wave drag;
    # M1 = 1 there keeps the unused form finite, and the wave drag goes to zero smoothly at M1 = 1. The local to
    # freestream pressure ratio 1 + 0.7 M^2 Cp must be positive for the isentropic relation; where it is not (high
    # Mach with a strong suction peak) there is no shock either, and a unit ratio keeps the unused form finite.
    pressure_ratio = 1+0.7*Mach**2*Cp_shock
    physical       = pressure_ratio > 0
    M1_squared     = (5+Mach**2*xp.cos(delta[0])**2)/xp.where(physical, pressure_ratio, 1.)**(2/7) - 5
    shock          = physical & (M1_squared > 1)
    M1_0_star  = xp.sqrt(xp.where(shock, M1_squared, 1.))
    
    # Calculate the wave drag coefficient
    # the freestream factor of Lock's formula, ((1 + 0.2 M^2)/M)^3 (Lock [1] Eq. 12a and Figure 1; the square is missing
    # from Eq. 16 as printed), at the Mach number normal to the sweep (Eq. 22)
    normal_mach = Mach*xp.cos(delta[0])   # note, delta is assumed to remain constant across all conditions.
    constant    = (xp.cos(delta[0])**4)/surface_curvature * 0.243*((1+0.2*normal_mach**2)/normal_mach)**3
    CD_wave_segment = constant*(M1_0_star - 1)**4*(2-M1_0_star)/(M1_0_star*(1+0.2*M1_0_star**2))
    
    # no wave drag without a shock
    CD_wave_segment = xp.where(shock, CD_wave_segment, 0.0)

    # strip sum over both wing halves, Lock [1] Eq. (24)
    S_segment        = chords[0]*dy[0]
    CD_wave_transonic = xp.sum(CD_wave_segment*S_segment/S_ref, axis=1, keepdims=True) 
        
    CD_wave_transonic = xp.where(Mach > 1, 0.0, CD_wave_transonic)
    return CD_wave_transonic 
 
# ---------------------------------------------------------------------------------------------------------------------- 
# supersonic_lift_wave_drag
# ---------------------------------------------------------------------------------------------------------------------- 
def supersonic_lift_wave_drag(conditions,configuration,geometry):
    """
    Computes supersonic lift wave drag coefficient using JAXA methodology.

    Parameters
    ----------
    conditions : Data
        Flight conditions containing:
            - freestream.mach_number : float
                Freestream Mach number [unitless]
            - aerodynamics.coefficients.lift.total : float
                Total lift coefficient [unitless]
    configuration : dict
        Aircraft configuration settings
    geometry : Data
        Aircraft geometry containing:
            - wings : list
                List of wing objects containing:
                    - chords.root : float
                        Root chord length [m]
                    - spans.projected : float
                        Projected span [m]
                    - aspect_ratio : float
                        Aspect ratio [unitless]

    Returns
    -------
    cd_lift_wave : float
        Supersonic lift wave drag coefficient [unitless]

    Notes
    -----
    This function calculates the supersonic lift wave drag using the JAXA methodology
    based on wing geometry and lift coefficient.
    
    **Major Assumptions**
        * JAXA methodology is valid for supersonic speeds
        * Only main wing contributes to lift wave drag
        * Wing geometry parameters are sufficient for calculation
        * Empirical correlation is valid for typical supersonic aircraft
    
    **Theory**

    The supersonic lift wave drag coefficient is:

    :math:`C_{D,wave,lift} = C_L^2 \\cdot \\frac{\\beta^2}{\\pi} \\cdot p \\cdot \\frac{s}{l} \\cdot K_w`

    where:
        - :math:`\\beta = \\sqrt{M^2-1}` is the Prandtl-Glauert factor
        - :math:`p = \\frac{2}{AR} \\cdot \\frac{s}{l}` is the wing parameter
        - :math:`x = \\beta \\cdot \\frac{s}{l}` is the normalized span parameter
        - :math:`K_w` is the wave drag factor calculated from empirical correlation
    
    **Definitions**

    'Supersonic Wave Drag'
        Wave drag occurring at supersonic speeds (M > 1.0).
    
    'JAXA Methodology'
        Empirical method for calculating supersonic wave drag developed by JAXA.
    
    'Prandtl-Glauert Factor'
        Compressibility correction factor for supersonic flow.

    References
    ----------
    [1] Yoshida, K. "Supersonic drag reduction technology in the scaled supersonic experimental airplane project by JAXA."
    """
    # Initalize cd arrays 
    Mach         = conditions.freestream.mach_number
    xp           = array_namespace(Mach, conditions.aerodynamics.coefficients.lift.total)
    cd_lift_wave = xp.zeros_like(Mach)
    supersonic   = Mach > 1
    M_sup        = xp.where(supersonic, Mach, 2.)   # a supersonic stand-in keeps the unused form finite for gradients
    
    for wing in  geometry.wings:
        if isinstance(wing, Main_Wing):   
            # Lift coefficient  
            CL = conditions.aerodynamics.coefficients.lift.total 
            l  = wing.chords.root  
        
            # JAXA method
            s    = wing.spans.projected / 2
            AR   = wing.aspect_ratio
            p    = 2/AR*s/l
            beta = xp.sqrt(M_sup**2-1) 
            x    =  beta*s/l
        
            ret = xp.zeros_like(x) 
            ret = xp.where(x > 0.178, 0.4935 - 0.2382*x + 1.6306*x**2 - 0.86*x**3 + 0.2232*x**4 - 0.0365*x**5 - 0.5, ret)
            
            Kw           = (1+1/p)*ret/(2*beta**2*(s/l)**2) 
            cd_lift_wave = xp.where(supersonic, CL**2 * (beta**2/np.pi*p*(s/l)*Kw), 0.) 
    
    cd_lift_wave = xp.where(cd_lift_wave < 0, 0., cd_lift_wave)
    cd_lift_wave = xp.where(xp.isnan(cd_lift_wave), 0., cd_lift_wave)  
    return cd_lift_wave

def supersonic_volume_wave_drag(conditions, settings, vehicle):
    """
    Computes supersonic volume wave drag coefficient based on aircraft geometry.

    Parameters
    ----------
    conditions : Data
        Flight conditions (not used in calculation)
    settings : dict
        Analysis settings (not used in calculation)
    vehicle : Data
        Aircraft geometry containing:
            - reference_area : float
                Reference area for drag coefficient [m²]
            - length : float
                Total aircraft length [m]
            - maximum_cross_sectional_area : float
                Maximum cross-sectional area [m²]
            - fuselages : list
                List of fuselage objects containing:
                    - width : float
                        Width of the fuselage [m]

    Returns
    -------
    CD_wave_vol : float
        Supersonic volume wave drag coefficient [unitless]

    Notes
    -----
    This function calculates the supersonic volume wave drag based on aircraft
    geometry using empirical correlations from Wright Laboratory procedures.
    
    **Major Assumptions**
        * Volume wave drag is independent of Mach number
        * Aircraft volume can be approximated by cylindrical geometry
        * Maximum fuselage width represents the characteristic dimension
        * Empirical correlation is valid for typical supersonic aircraft
    
    **Theory**

    The volume wave drag coefficient is:

    :math:`C_{D,wave,volume} = C_{D,wave,volume,frontal} \\cdot \\frac{A_{max}}{S_{ref}}`

    where the frontal area wave drag is:
    :math:`C_{D,wave,volume,frontal} = 24 \\cdot \\frac{V}{L^3}`

    The aircraft volume is approximated as:
    :math:`V = \\frac{3}{16} \\pi^2 R_{max}^2 L`

    where:
        - :math:`R_{max}` is the maximum fuselage radius
        - :math:`L` is the total aircraft length
        - :math:`A_{max}` is the maximum cross-sectional area
        - :math:`S_{ref}` is the reference area
    
    **Definitions**

    'Volume Wave Drag'
        Wave drag caused by aircraft volume in supersonic flow.
    
    'Frontal Area Wave Drag'
        Volume wave drag normalized by frontal area.
    
    'Characteristic Length'
        Representative length scale for volume wave drag calculation.

    References
    ----------
    [1] Sieron, T. R., et al. (1993). "Procedures and design data for the formulation of aircraft configurations." WRIGHT LAB WRIGHT-PATTERSON AFB OH.
    """
   
    S_ref = vehicle.reference_area
    L     = vehicle.length
    Amax  = vehicle.maximum_cross_sectional_area
     
    # compute volume drag referenced to frontal area
    xp   = array_namespace(L, S_ref, *[fuselage.width for fuselage in vehicle.fuselages])
    Rmax = 0
    for fuselage in vehicle.fuselages:
        Rmax =  xp.maximum(Rmax, fuselage.width)
    volume      =  (3 / 16) * (np.pi ** 2) * (Rmax ** 2)  *  L 
    CD_wave_vol_frontal = 24 *volume /(L **3)
    
    CD_wave_vol =  CD_wave_vol_frontal * ( Amax / S_ref) *  array_namespace(conditions.freestream.mach_number).ones_like(conditions.freestream.mach_number) 
    return CD_wave_vol
 


