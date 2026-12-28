# RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Conventional/General_Aviation/FLOPS/compute_wing_weight.py
# 
# Created:  Sep 2024, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE
import  RCAIDE 
from RCAIDE.Framework.Core    import Units, array_namespace
from RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Conventional.Common.compute_control_surface_area import compute_control_surface_area

# python imports 
import  numpy as  np
 
# ----------------------------------------------------------------------------------------------------------------------
# Main Wing Weight 
# ----------------------------------------------------------------------------------------------------------------------
def compute_wing_weight(vehicle, wing, WPOD, fidelity  , settings, num_main_wings, number_of_integration_stations=50):
    """
    Calculate the wing weight using FLOPS methodology for general aviation aircraft. The wing weight consists of:
        - Bending Material Weight
        - Shear Material and Control Surface Weight
        - Miscellaneous Items Weight

    Parameters
    ----------
    vehicle : RCAIDE.Vehicle()
        Vehicle data structure containing:
            - reference_area : float
                Wing surface area [m^2]
            - mass_properties.max_takeoff : float
                Maximum takeoff weight [kg]
            - flight_envelope.ultimate_load : float
                Ultimate load factor
            - fuselages.width : float
                Width of the fuselage [m]
            - networks : list
                List of propulsion networks
    wing : RCAIDE.Component()
        Wing data structure containing:
            - taper : float
                Wing taper ratio
            - sweeps.quarter_chord : float
                Quarter chord sweep angle [deg]
            - thickness_to_chord : float
                Thickness to chord ratio
            - spans.projected : float
                Wing span [m]
            - chords.root : float
                Root chord [m]
            - chords.tip : float
                Tip chord [m]
            - twists.root : float
                Wing twist at root [deg]
            - twists.tip : float
                Wing twist at tip [deg]
    WPOD : float
        Weight of engine pod including nacelle [kg]
    fidelity   : str
        Wing weight method, either "simple" or "complex"
    settings : Data()
        Settings containing:
            - FLOPS.aeroelastic_tailoring_factor : float
                Aeroelastic tailoring factor [0-1]
            - FLOPS.strut_braced_wing_factor : float
                Strut braced wing factor [0-1]
            - advanced_composites : bool
                Flag for composite construction
            - FLOPS.composite_utilization_factor : float or None
                Composite utilization factor [0-1]; None uses advanced_composites (1 if True, 0 if False)
    num_main_wings : int
        Number of main wings
    number_of_integration_stations : int
        Spanwise stations of the detailed wing (Aviary default 50)

    Returns
    -------
    wing_weight : float
        Total wing weight [kg]

    Notes
    -----
    The function implements two FLOPS methods: a simple and a complex approach.
    The complex method uses detailed spanwise integration for more accurate results.
    
    **Major Assumptions**
        * Wing is elliptically loaded
        * Gloved wing area is 0
        * Load between multiple main wings is distributed equally
        * Wing sweep is fixed
        * Complex method: each segment's quarter chord sweep is the load path sweep of the panel outboard of it
    
    **Theory**

    Simple Method:
    .. math::
        W_w = W_1 + W_2 + W_3

    Where:
        W_1 (Bending material):
    .. math::
        W_1 = \\frac{DG * CAYE * W_{1NIR} + W_2 + W_3}{1 + W_{1NIR}} - W_2 - W_3

    W_2 (Shear material):
    .. math::
        W_2 = A_2 * (1 - 0.17F_{comp}) * S_{flap}^{A_3} * DG^{A_4}

    W_3 (Miscellaneous):
    .. math::
        W_3 = A_5 * (1 - 0.3F_{comp}) * S_w^{A_6}

    Where:
        - W_w is total wing weight [lb]
        - DG is design gross weight [lb]
        - CAYE is engine weight relief factor
        - F_comp is composite utilization factor
        - S_flap is flap area [ft^2]
        - S_w is wing area [ft^2]
        - A_i are empirical constants

    Complex Method:
    FLOPS detailed wing as in NASA Aviary flops_based wing_detailed.py, integrated from the centerline over the
    segment stations. The complex method accounts for:
        - Actual wing geometry through detailed station data
        - Engine weight relief effects
        - Sweep angle variations
        - Thickness distribution
        - Chord distribution
        - Actual load distribution
    
    The process follows:

    1. Spanwise Load Distribution:
    .. math::
        P(y) = \\sqrt{1 - (\\frac{y}{b/2})^2}

    2. Local Loads and Moments:
    .. math::
        \\Delta P = \\frac{\\Delta y}{6}[c_0(2P_0 + P_1) + c_1(2P_1 + P_0)]
        
        \\Delta M = \\frac{\\Delta y^2}{12}[c_0(3P_0 + P_1) + c_1(P_1 + P_0)]

    3. Cumulative Loads:
    .. math::
        L(y) = \\sum_{i=y}^{b/2} \\Delta P_i
        
        M(y) = \\sum_{i=y}^{b/2} (\\Delta M_i + \\Delta y L_i) \\sec(\\Lambda_i)

    4. Bending Material Area:
    .. math::
        BMA(y) = \\frac{M(y)}{c(y)t(y)} \\sec(\\Lambda)

    5. Engine Effects:
    .. math::
        M_e(y) = \\sum_{i=y}^{b/2} \\Delta y_i E(y_i) \\sec(\\Lambda_i)
        
        BMA_e(y) = \\frac{M_e(y)}{c(y)t(y)} \\sec(\\Lambda)

    6. Final Wing Weight:
    .. math::
        W_w = W_1 + W_2 + W_3

    Where:
        - y is spanwise station location
        - b is wing span
        - c is local chord
        - t is local thickness
        - P is normalized pressure loading
        - Λ is local sweep angle
        - E(y) is engine weight relief
        - W_1 is bending material weight
        - W_2 is shear material weight
        - W_3 is miscellaneous items weight

    References
    ----------
    [1] NASA. (1979). The Flight Optimization System Weights Estimation Method. 
        NASA Technical Report.
    """
    SW          = wing.areas.reference / (Units.ft ** 2)  # Reference wing area, ft^2
    GLOV        = 0 
    SX          = SW - GLOV  # Wing trapezoidal area
    SPAN        = wing.spans.projected / Units.ft  # Wing span, ft
    SEMISPAN    = SPAN / 2
    AR          = SPAN ** 2 / SX  # Aspect ratio
    TR          = wing.taper  # Taper
    
    aeroelastic_tailoring_factor = settings.FLOPS.aeroelastic_tailoring_factor
    strut_braced_wing_factor     = settings.FLOPS.strut_braced_wing_factor
    composite_utilization_factor = getattr(settings.FLOPS, 'composite_utilization_factor', None)
    if composite_utilization_factor is None: # full or no composite construction from the advanced_composites flag
        composite_utilization_factor = 1.0 if settings.advanced_composites else 0.0
    
    xp          = array_namespace(SW, SPAN, TR, wing.sweeps.quarter_chord, wing.thickness_to_chord, WPOD)
    CAYA        = xp.maximum(AR - 5, 0.)
    # Aeroelastic tailoring factor [0 no aeroelastic tailoring, 1 maximum aeroelastic tailoring]
    FAERT           = aeroelastic_tailoring_factor  
    # Wing strut bracing factor [0 for no struts, 1 for struts]
    FSTRT           = strut_braced_wing_factor 
    
    NENG = 0
    NEW  = 0
    for network in  vehicle.networks:
        for propulsor in network.propulsors:
            if isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turbofan) or\
               isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turbojet) or \
               isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turboprop): 
                NENG += 1  
                if propulsor.wing_mounted: 
                    NEW += 1
                        
    DG              = vehicle.mass_properties.max_takeoff / Units.lbs  # Design gross weight in lb

    if fidelity not in ['Simple', 'Complex']:
        raise ValueError(f"FLOPS wing weight fidelity is 'Simple' or 'Complex', not '{fidelity}'")
    if fidelity   == 'Simple':
        EMS  = 1 - 0.25 * FSTRT  # Wing strut bracing factor
        TLAM = xp.tan(wing.sweeps.quarter_chord) \
               - 2 * (1 - TR) / (AR * (1 + TR))  # Tangent of the 3/4 chord sweep angle
        SLAM = TLAM / xp.sqrt(1 + TLAM ** 2)  # sine of 3/4 chord wing sweep angle
        C6   = 0.5 * FAERT - 0.16 * FSTRT
        C4   = 1 - 0.5 * FAERT
        CAYL = (1.0 - SLAM ** 2) * \
               (1.0 + C6 * SLAM ** 2 + 0.03 * CAYA * C4 * SLAM)  # Wing sweep factor due to aeroelastic tailoring
        TCA  = wing.thickness_to_chord
        BT   = 0.215 * (0.37 + 0.7 * TR) * (SPAN ** 2 / SW) ** EMS / (CAYL * TCA)  # Bending factor
        CAYE = 1 - 0.03 * NEW

    else:
        # FLOPS detailed wing (Aviary flops_based wing_detailed.py, elliptical load): bending material and engine
        # inertia relief integrated from the centerline over the segment stations, eta = y / semispan
        segments = list(wing.segments.values())
        if len(segments) < 2:
            raise ValueError(f"wing {wing.tag} has no segments: run the geometry pre-processing (wing_planform) before the weights")
        eta   = np.array([segment.percent_span_location for segment in segments])
        chord = np.array([segment.root_chord_percent for segment in segments]) * wing.chords.root / Units.ft / SEMISPAN
        t_c   = np.array([segment.thickness_to_chord if segment.thickness_to_chord > 0 else wing.thickness_to_chord
                          for segment in segments])
        sweep = np.array([segment.sweeps.quarter_chord for segment in segments[:-1]])  # load path sweep of each panel

        # integration stations: about the same spacing in every panel, the tip included
        stations_per_panel     = np.floor(np.abs(np.diff(eta) / ((eta[-1] - eta[0]) / number_of_integration_stations) + 0.5)).astype(int)
        stations_per_panel[-1] += 1
        Y   = np.concatenate([np.linspace(eta[i], eta[i + 1], stations_per_panel[i], endpoint=(i == len(eta) - 2))
                              for i in range(len(eta) - 1)])
        SWP = np.concatenate([sweep[i] * np.ones(stations_per_panel[i]) for i in range(len(eta) - 1)])
        DY  = np.diff(Y)
        C   = np.interp(Y, eta, chord)
        T   = np.interp(Y, eta, t_c)
        P   = np.sqrt(1. - Y ** 2)

        # load, moment and bending material area from the tip inward
        DELP   = DY * (C[:-1] * (2 * P[:-1] + P[1:]) + C[1:] * (2 * P[1:] + P[:-1])) / 6
        DELM   = DY ** 2 * (C[:-1] * (P[:-1] + P[1:]) + C[1:] * (3 * P[1:] + P[:-1])) / 12
        EL     = np.sum(DELP)
        EL_out = np.flip(np.append(0, np.cumsum(np.flip(DELP)[:-1])))  # load outboard of each interval
        CSW    = 1 / np.cos(SWP[:-1])
        EM     = np.cumsum(((DELM + DY * EL_out) * CSW)[::-1])[::-1]
        BMA    = EM * CSW / (C[:-1] * T[:-1])
        PM     = np.sum((BMA[:-1] + BMA[1:]) * DY[:-1] * 0.5)
        SA     = np.sin(np.sum((DY[1:] + 2 * Y[1:-1]) * DY[1:] * SWP[1:-1]))  # sine of the span-weighted sweep
        DEN    = AR ** (.25 * FSTRT) * (1.0 + (.50 * FAERT - .160 * FSTRT) * SA ** 2 + .03 * CAYA * (1.0 - .50 * FAERT) * SA)
        BT     = 4 * PM / EL / DEN

        # engine inertia relief from the innermost wing engine, bounded below by 0.84
        CAYE = 1.0
        EETA = [abs(propulsor.origin[0][1]) / Units.ft / SEMISPAN for network in vehicle.networks for propulsor in network.propulsors
                if propulsor.wing_mounted and (isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turbofan) or
                                              isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turbojet) or
                                              isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turboprop))]
        if NEW > 1:
            EETA = min(EETA)
            if EETA >= Y[-1]:
                CAYE = 0.84
            elif EETA > Y[0]:
                inboard        = np.where(Y < EETA)[0]
                EEL            = np.zeros(len(Y))
                EEL[inboard]   = 1.0
                DELME          = DY * EEL[1:]
                DELME[inboard[-1]] = EETA - Y[inboard[-1]]
                EEM            = np.cumsum((DELME * CSW)[::-1])[::-1]
                EA             = EEM * CSW / (C[:-1] * T[:-1])
                BTE            = 8 * np.sum((EA[:-1] + EA[1:]) * DY[:-1] * 0.5)
                CAYE           = max(1 - BTE / BT * (WPOD / Units.lbs) / DG, 0.84)

    A       = wing_weight_constants_FLOPS()  # Wing weight constants
    # Composite utilization factor [0 no composite, 1 full composite]
    FCOMP   = composite_utilization_factor  
    ULF     = vehicle.flight_envelope.ultimate_load
    if len(vehicle.fuselages) <= 1:
        CAYF    = 1  # Multiple fuselage factor [1 one fuselage, 0.5 multiple fuselages]
    elif len(vehicle.fuselages) > 1:
        CAYF    = 0.5 
    VFACT   = 1  # Variable sweep factor, TODO: add equation to allow variable sweep penalty
    PCTL    = 1/num_main_wings  # Fraction of load carried by this wing
    W1NIR   = A[0] * BT * (1 + xp.sqrt(A[1] / SPAN)) * ULF * SPAN * (1 - 0.4 * FCOMP) * (
                1 - 0.1 * FAERT) * CAYF * VFACT * PCTL / 10.0 ** 6  # Wing bending material weight lb
    # FLOPS FLAPR: area of all movable control surfaces on the wing over its reference area
    SFLAP   = compute_control_surface_area(vehicle, wing) / wing.areas.reference * SX

    W2 = A[2] * (1 - 0.17 * FCOMP) * SFLAP ** (A[3]) * DG ** (A[4])  # shear material weight
    W3 = A[5] * (1 - 0.3 * FCOMP) * SW ** (A[6])  # miscellaneous items weight
    W1 = (DG * CAYE * W1NIR + W2 + W3) / (1 + W1NIR) - W2 - W3  # bending material weight
    WWING = W1 + W2 + W3  # Total wing weight

    return WWING * Units.lbs


def wing_weight_constants_FLOPS():
    """Defines wing weight constants as defined by FLOPS
        Inputs: ac_type - determines type of instruments, electronics, and operating items based on types:
                "short-range", "medium-range", "long-range", "business", "cargo", "commuter", "sst"
        Outputs: list of coefficients used in weight estimations

    """
    A = [30,0,0.25,0.5,0.5,0.16,1.2]
    return A
