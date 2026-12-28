# RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Conventional/Transport/Raymer/compute_propulsion_system_weight.py
# 
# 
# Created:  Sep 2024, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE 
import  RCAIDE 
from RCAIDE.Framework.Core    import Units, Data
# python imports 
import  numpy as  np
from RCAIDE.Library.Methods.Mass_Properties.mass_is_given import mass_is_given
 
# ----------------------------------------------------------------------------------------------------------------------
# Propulsion System Weight 
# ----------------------------------------------------------------------------------------------------------------------
def compute_propulsion_system_weight(vehicle, settings):
    """
    Calculates the total propulsion system weight using Raymer's method, including subsystems.

    Parameters
    ----------
    vehicle : RCAIDE.Vehicle()
        Vehicle data structure containing:
            - networks : list
                List of propulsion networks
            - fuselages : list
                List of fuselage components
            - flight_envelope : Data()
                Contains design_mach_number 
    settings : Data()
        Weights analysis settings

    Computed once for the whole vehicle over every network; each estimated engine gets its own engine group (its dry
    weight and its share of the starter and engine controls) as its mass.

    Returns
    -------
    output : Data()
        Propulsion system weight breakdown:
            - W_prop : float
                Total propulsion system weight [kg]
            - W_thrust_reverser : float
                Thrust reverser weight [kg]
            - W_starter : float
                Starter engine weight [kg]
            - W_engine_controls : float
                Engine controls weight [kg]
            - W_fuel_system : float
                Fuel system weight [kg]
            - W_nacelle : float
                Nacelle weight [kg]
            - W_engine : float
                Total dry engine weight [kg]
            - number_of_engines : int
                Number of engines
            - number_of_fuel_tanks : int
                Number of fuel tanks

    Notes
    -----
    This method calculates the complete propulsion system weight including engines,
    nacelles, fuel system, and all supporting systems using Raymer's correlations.

    **Major Assumptions**
        * Correlations based on conventional turbofan/turbojet installations
        * Engine controls scale with number of engines and fuselage length
        * Nacelle weight includes thrust reversers if applicable
        * Fuel system weight scales with fuel capacity and number of tanks
        * Starter weight scales with total engine weight

    **Theory**
    Key component weights are calculated using:
    .. math::
        W_{nacelle} = 0.6724K_{ng}L_n^{0.1}W_n^{0.294}N_{ult}^{0.119}W_{ec}^{0.611}N_{eng}^{0.984}S_n^{0.224}

    .. math::
        W_{fuel_sys} = 1.07W_{fuel}^{0.58}N_{eng}^{0.43}M_{max}^{0.34}

    .. math::
        W_{engine} = 0.084BPR^{1.1}W_{eng}^{0.5}N_{eng}^{0.5}

    .. math::
        W_{engine_controls} = 5N_{eng} + 0.8L_{eng}

    .. math::
        W_{starter} = 49.19  (\frac{W_{eng}}{1000} )^{0.541}
    
    where:
        * :math:`K_{ng}` is a factor for the engine mount type
        * :math:`L_n` is the length of the nacelle
        * :math:`W_n` is the diameter of the nacelle
        * :math:`N_{ult}` is the ultimate load factor
        * :math:`W_{ec}` is the engine control weight
        * :math:`N_{eng}` is the number of engines
        * :math:`BPR` is the bypass ratio
        * :math:`W_{eng}` is the dry engine weight
        * :math:`L_{eng}` is the length of the engine
        * :math:`N_{eng}` is the number of engines
        * :math:`W_{fuel}` is the fuel weight
        * :math:`M_{max}` is the maximum Mach number
        * :math:`S_n` is the nacelle surface area

    References
    ----------
    [1] Raymer, D., "Aircraft Design: A Conceptual Approach", AIAA 
        Education Series, 2018. 

    See Also
    --------
    RCAIDE.Library.Methods.Weights.Correlation_Buildups.FLOPS.compute_jet_engine_weight
    RCAIDE.Library.Methods.Weights.Correlation_Buildups.FLOPS.compute_piston_engine_weight
    """

    NENG            =  0 
    WENG            =  0
    NENG_user       =  0  # engines whose mass is given by the user
    WENG_user       =  0  # their given masses
    WENG_estimated  =  0  # Raymer dry weight of the other engines
    WNAC            =  0.0
    number_of_tanks =  0
    ref_nacelle     = None
    engine_weights  = []  # (propulsor, its Raymer dry weight, user-given or not)
    for network in  vehicle.networks:

        for source in  network.sources: 
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank): 
                number_of_tanks +=  1
        for propulsor in network.propulsors:
            W_dry = None
            if isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turbofan) or  isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turbojet): 
                BPR    =  propulsor.bypass_ratio
                W_dry  = 0.084 *  (propulsor.sealevel_static_thrust/Units.lbf)**1.1 * np.exp(-0.045*BPR) * Units.lbs # Raymer 3rd Edition eq. 10.4 
            if isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turboprop):
                W_dry  =  0.1448/(9.81)*(propulsor.sealevel_static_thrust/2)**1.1*np.e**(-0.045*5) 
            if W_dry is not None:
                NENG  += 1
                WENG  += W_dry
                user_mass = mass_is_given(propulsor)
                if user_mass:  # a user-given mass
                    NENG_user += 1
                    WENG_user += propulsor.mass_properties.mass
                else:
                    WENG_estimated += W_dry
                engine_weights.append([propulsor, W_dry, user_mass])
            if propulsor.nacelle != None:
                ref_nacelle =  propulsor.nacelle 
                    
    WFSYS           = compute_fuel_system_weight(vehicle, NENG,settings)
    
    if ref_nacelle != None: 
        WNAC = compute_nacelle_weight(vehicle,ref_nacelle, NENG, WENG)
    WEC, WSTART     = compute_misc_engine_weight(vehicle,NENG, WENG)
    WTHR            = 0
    # an engine mass given on the propulsor (engine, starter and engine controls of one engine, as RCAIDE reports it)
    # replaces those Raymer estimates for that engine; the nacelle and fuel system stay Raymer
    if NENG_user > 0:
        WEC    = WEC * (NENG - NENG_user) / NENG
        WSTART = WSTART * (NENG - NENG_user) / NENG
        WENG   = WENG_estimated + WENG_user
    WPRO            = WENG + WFSYS + WEC + WSTART + WTHR

    output                      = Data()
    output.W_prop               = WPRO
    output.W_thrust_reverser    = WTHR
    output.W_starter            = WSTART
    output.W_engine_controls    = WEC
    output.W_fuel_system        = WFSYS
    output.W_nacelle            = WNAC
    output.W_engine             = WENG 
    output.number_of_engines    = NENG
    output.number_of_fuel_tanks = number_of_tanks

    # each estimated engine gets its own dry weight and its share of the starter and controls of the estimated engines
    NENG_estimated = NENG - NENG_user
    for propulsor, W_dry, user_mass in engine_weights:
        if not user_mass:
            propulsor.mass_properties.mass            = (W_dry * NENG_estimated + WTHR + WSTART + WEC) / NENG_estimated
            propulsor.mass_properties.calculated_flag = True

    # nacelle weight shared over the engines
    if NENG > 0:
        for network in  vehicle.networks:
            for propulsor in network.propulsors:
                if propulsor.nacelle !=  None:               
                    propulsor.nacelle.mass_properties.mass = WNAC / NENG
    return output

def compute_nacelle_weight(vehicle,ref_nacelle, NENG, WENG):
    """ Calculates the nacelle weight based on the Raymer method
        Assumptions:
            1) All nacelles are identical
            2) The number of nacelles is the same as the number of engines 
            The engine weight is imported in Kg (The default RCAIDE mass unit)
        Source:
            Aircraft Design: A Conceptual Approach (2nd edition)

        Inputs:
            vehicle - data dictionary with vehicle properties                           [dimensionless]
                -.ultimate_load: ultimate load factor of aircraft
            nacelle  - data dictionary for the specific nacelle that is being estimated [dimensionless]
                -lenght: total length of engine                                         [m]
                -diameter: diameter of nacelle                                          [m]
            WENG    - dry engine weight                                                 [kg]


        Outputs:
            WNAC: nacelle weight                                                        [kg]

        Properties Used:
            N/A
    """ 
    Kng             = 1.017 # assuming the engine is pylon mounted
    Nlt             = ref_nacelle.length / Units.ft
    Nw              = ref_nacelle.diameter / Units.ft
    Wec             = 2.331 * (WENG/Units.lbs) ** 0.901 * 1.18
    Sn              = 2 * np.pi * Nw/2 * Nlt + np.pi * Nw**2/4 * 2
    WNAC            = 0.6724 * Kng * Nlt ** 0.1 * Nw ** 0.294 * vehicle.flight_envelope.ultimate_load ** 0.119 \
                      * Wec ** 0.611 * NENG ** 0.984 * Sn ** 0.224
    return WNAC * Units.lbs

def compute_misc_engine_weight(vehicle, NENG, WENG):
    """ Calculates the miscellaneous engine weight based on the Raymer method, electrical control system weight
        and starter engine weight
        Assumptions:

        Source:
            Aircraft Design: A Conceptual Approach

        Inputs:
            vehicle - data dictionary with vehicle properties                   [dimensionless]
                -.fuselages['fuselage'].lengths.total: length of fuselage   [m]
            network    - data dictionary for the specific network that is being estimated [dimensionless]
                -.number_of_engines: number of engines

        Outputs:
            WEC: electrical engine control system weight                    [kg]
            WSTART: starter engine weight                                   [kg]

        Properties Used:
            N/A
    """

    L =  0 
    for fuselage in vehicle.fuselages:
        if L < fuselage.lengths.total: 
            L = fuselage.lengths.total
            total_length = fuselage.lengths.total / 2 # approximately the distance from cockpit to engine           
    Lec     = NENG * total_length / Units.ft
    WEC     = 5 * NENG + 0.8 * Lec
    WSTART  = 49.19*((WENG/Units.lbs)/1000)**0.541
    return WEC * Units.lbs, WSTART * Units.lbs
 
def compute_fuel_system_weight(vehicle, NENG,settings):
    """ Calculates the weight of the fuel system based on the Raymer method
        Assumptions:

        Source:
            Aircraft Design: A Conceptual Approach

        Inputs:
            vehicle - data dictionary with vehicle properties                   [dimensionless] 

        Outputs:
            WFSYS: Fuel system weight                                       [kg]

        Properties Used:
            N/A
    """
    Nt = 0
    Vt = 0
    for network in vehicle.networks: 
        for source in  network.sources: 
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank): 
                Nt +=1
                Vt += source.volume_properties.net_volume / Units["gallon"]
    WFSYS = 2.405 * Vt**0.606 * 0.5 * Nt**0.5 
    return WFSYS * Units.lbs