# RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Conventional/Transport/FLOPS/compute_main_wing_weight.py
# 
# 
# Created:  Sep 2024, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE
import  RCAIDE 
from RCAIDE.Framework.Core    import Units
from RCAIDE.Library.Methods.Mass_Properties.Weight_Buildups.Conventional.Common.compute_control_surface_area import compute_control_surface_area

# python imports 
import  numpy as  np
 
# ----------------------------------------------------------------------------------------------------------------------
# Main Wing Weight 
# ----------------------------------------------------------------------------------------------------------------------
def compute_wing_weight(vehicle, wing, WPOD, fidelity  , settings, num_main_wings, number_of_integration_stations=50):
    """ Calculate the wing weight based on the flops method. The wing weight consists of:
        - Total Wing Shear Material and Control Surface Weight
        - Total Wing Miscellaneous Items Weight
        - Total Wing Bending Material Weight

        Assumptions:
            Wing is elliptically loaded
            Gloved wing area is 0
            Load between multiple main wings is distributed equally
            Wing sweep is fixed
            Detailed wing: each segment's quarter chord sweep is the load path sweep of the panel outboard of it

        Source:
            The Flight Optimization System Weight Estimation Method
            Detailed wing: NASA Aviary, aviary/subsystems/mass/flops_based/wing_detailed.py

       Inputs:
            vehicle - data dictionary with vehicle properties                   [dimensionless]
                -.reference_area: wing surface area                             [m^2]
                -.mass_properties.max_takeoff: MTOW                             [kilograms]
                -.flight_envelope.ultimate_load: ultimate load factor (default: 3.75)
                -.systems.accessories: type of aircraft (short-range, commuter
                                                        medium-range, long-range,
                                                        sst, cargo)
                -.fuselages.fuselage.width: width of the fuselage               [m]
             -wing: data dictionary with wing properties
                    -.taper: taper ratio
                    -.sweeps.quarter_chord: quarter chord sweep angle           [deg]
                    -.thickness_to_chord: thickness to chord
                    -.spans.projected: wing span                                [m]
                    -.chords.root: root chord                                   [m]
                    -.tip.root: tip chord                                       [m]
                    -.twists.root: twist of wing at root                        [deg]
                    -.twists.tip: twist of wing at tip                          [deg]
                    -.control_surfaces: movable surfaces, each with its area (wing_planform)
                 -.networks: data dictionary containing all propulsion properties
                    -.number_of_engines: number of engines
                    -.sealevel_static_thrust: thrust at sea level               [N]
            WPOD - weight of engine pod including the nacelle                   [kilograms]
            fidelity   - "simple" or "complex" depending on the wing weight method chosen
            number_of_integration_stations - spanwise stations of the detailed wing (Aviary default 50)

       Outputs:
            WWING - wing weight                                          [kilograms]

        Properties Used:
            N/A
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
    
    if AR <= 5:
        CAYA = 0
    else:
        CAYA = AR - 5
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
        TLAM = np.tan(wing.sweeps.quarter_chord) \
               - 2 * (1 - TR) / (AR * (1 + TR))  # Tangent of the 3/4 chord sweep angle
        SLAM = TLAM / np.sqrt(1 + TLAM ** 2)  # sine of 3/4 chord wing sweep angle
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
        eta      = np.array([segment.percent_span_location for segment in segments])
        chord    = np.array([segment.root_chord_percent for segment in segments]) * wing.chords.root / Units.ft / SEMISPAN
        t_c      = np.array([segment.thickness_to_chord if segment.thickness_to_chord > 0 else wing.thickness_to_chord
                             for segment in segments])
        sweep    = np.array([segment.sweeps.quarter_chord for segment in segments[:-1]])  # load path sweep of each panel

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
    

    num_fus = len(vehicle.fuselages)  
    if type(wing) == RCAIDE.Library.Components.Wings.Blended_Wing_Body:
        num_fus = 1
            
    if num_fus == 1:
        CAYF    = 1  # Multiple fuselage factor [1 one fuselage, 0.5 multiple fuselages]
    elif num_fus > 1:
        CAYF    = 0.5
    else:
        raise NotImplementedError
    VFACT   = 1  # Variable sweep factor, TODO: add equation to allow variable sweep penalty
    PCTL    = 1/num_main_wings  # Fraction of load carried by this wing
    W1NIR   = A[0] * BT * (1 + np.sqrt(A[1] / SPAN)) * ULF * SPAN * (1 - 0.4 * FCOMP) * (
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
    A = [8.8, 6.25, 0.68, 0.34, 0.6, 0.035, 1.5]
    return A
