# RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Conventional/BWB/FLOPS/compute_operating_items_weight.py
# 
# 
# Created:  Sep 2024, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE
import  RCAIDE 
from RCAIDE.Framework.Core    import Units ,  Data

# python imports 
import  numpy as  np
 
# ----------------------------------------------------------------------------------------------------------------------
#  Operating Items Weight 
# ----------------------------------------------------------------------------------------------------------------------
def compute_operating_items_weight(vehicle):
    """ Calculate the weight of operating items, including:
        - crew
        - baggage
        - unusable fuel
        - engine oil
        - passenger service
        - ammunition and non-fixed weapons
        - cargo containers

        Assumptions:
            If no tanks are specified, 5 fuel tanks are assumed (includes main and auxiliary tanks)
            If the number of coach seats is not defined, then it assumed that 5% of
                of the seats are first class and an additional 10 % are business class.
            If the number of coach seats is defined, then the additional seats are 1/4 first class
                and 3/4 business class

        Source:
            The Flight Optimization System Weight Estimation Method

        Inputs:
            vehicle - data dictionary with vehicle properties                   [dimensionless]
                -.networks: data dictionary containing all propulsion properties
                    -.number_of_engines: number of engines
                    -.sealevel_static_thrust: thrust at sea level               [N]
                -.reference_area: wing surface area                             [m^2]
                -.mass_properties.max_takeoff: MTOW                             [kilograms]
                -.passengers: number of passengers in aircraft
                -.design_mach_number: design mach number for cruise flight
                -.design_range: design range of aircraft                        [nmi] 

        Outputs:
            output - data dictionary with weights                               [kilograms]
                    - output.oper_items: unusable fuel, engine oil, passenger service weight and cargo containers
                    - output.flight_crew: flight crew weight
                    - output.flight_attendants: flight attendants weight
                    - output.total: total operating items weight

        Properties Used:
            N/A
    """ 
    NENG =  0 
    NPF  = vehicle.number_of_first_class_seats      
    NPB  = vehicle.number_of_business_class_seats   
    NPE  = vehicle.number_of_economy_class_seats  
    for network in  vehicle.networks:
        for propulsor in network.propulsors:
            if isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turbofan) or  isinstance(propulsor, RCAIDE.Library.Components.Powertrain.Propulsors.Turbojet):
                ref_propulsor = propulsor  
                NENG  += 1   
    
    THRUST          = ref_propulsor.sealevel_static_thrust * 1 / Units.lbf
    SW              = vehicle.reference_area / Units.ft ** 2
    FMXTOT          = vehicle.mass_properties.max_fuel / Units.lbs   # maximum fuel capacity (NASA/TM-2017-219627, Eq. 121)
    DESRNG          = vehicle.flight_envelope.design_range / Units.nmi
    VMAX            = vehicle.flight_envelope.maximum_mach_operational if vehicle.flight_envelope.maximum_mach_operational > 0 else vehicle.flight_envelope.design_mach_number   # FLOPS VMAX: maximum Mach number
    
    number_of_tanks = 0  
    for network in  vehicle.networks:
        for source in  network.sources: 
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank): 
                if source.xz_plane_symmetric:
                    number_of_tanks += 2
                else:
                    number_of_tanks += 1
    
    WUF   = 11.5 * NENG * THRUST ** 0.2 + 0.07 * SW + 1.6 * number_of_tanks * FMXTOT ** 0.28  # unusable fuel weight
    WOIL  = 0.082 * NENG * THRUST ** 0.65  # engine oil weight 
    WSRV  = (5.164 * NPF + 3.846 * NPB + 2.529 * NPE) * (DESRNG / VMAX) ** 0.225  # passenger service weight

    NPASS = vehicle.number_of_seats or vehicle.number_of_passengers
    if NPASS > 150:   # FLOPS: three flight crew and galley crew above 150 passengers (Aviary preprocessors.py)
        NFLCR = 3  # number of flight crew
        NGALC = 1 + np.floor(NPASS / 250.)  # number of galley crew
    else:
        NFLCR = 2
        NGALC = 0
    if NPASS < 51:
        NFLA = 1  # number of flight attendants, NSTU in FLOPS
    else:
        NFLA = 1 + np.ceil(NPASS / 40.)

    WFLAAB = NFLA * 155 + NGALC * 200  # flight attendant weight, WSTUAB in FLOPS
    WFLCRB = NFLCR * 225  # flight crew and baggage weight


    # cargo containers, FLOPS Eqs. 125-126: one 175 lb container per 950 lb of containerized cargo
    WCARGO = 0
    for cargo_bay in vehicle.cargo_bays:
        if cargo_bay.containerized:
            WCARGO += cargo_bay.mass_properties.mass / Units.lbs
    WCON = 175 * np.ceil(WCARGO / 950)
    
    output                           = Data()
    output.misc                      = WUF * Units.lbs + WOIL * Units.lbs
    output.flight_crew               = WFLCRB * Units.lbs
    output.flight_attendants         = WFLAAB * Units.lbs
    output.passenger_service         = WSRV   * Units.lbs
    output.cargo_containers          = WCON   * Units.lbs
    output.total                     = output.misc + output.flight_crew + \
                                       output.flight_attendants + output.passenger_service + output.cargo_containers
    return output