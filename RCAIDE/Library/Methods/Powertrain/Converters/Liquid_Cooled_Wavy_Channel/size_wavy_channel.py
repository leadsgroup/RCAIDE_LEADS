# RCAIDE/Library/Methods/Powertrain/Converters/Liquid_Cooled_Wavy_Channel/size_wavy_channel.py
#
# Created: Apr 2024 S. Shekar
# Modified: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE Imports
from RCAIDE.Framework.Core import Data

# Python package imports
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Size Wavy Channel
# ----------------------------------------------------------------------------------------------------------------------
def size_wavy_channel(HAS, battery):
    """
    Sizes a liquid-cooled wavy channel around the cells of a battery module, taken as a lumped mass.

    Parameters
    ----------
    HAS : RCAIDE.Library.Components.Powertrain.Converters.Liquid_Cooled_Wavy_Channel
        With coolant_flow_rate, channel_width, channel_side_thickness, channel_contact_angle,
        coolant_inlet_temperature, design_battery_operating_temperature and design_heat_removed set.
    battery : battery module
        Its cells and electrical and geometric configuration.

    Returns
    -------
    results : Data
        mass [kg], power_draw [W], heat_removed, heat_generated [W], coolant_outlet_temperature [K],
        coolant_pressure_drop [Pa], channel_area [m^2], heat_transfer_efficiency [-], parallel_spacing,
        normal_spacing [m]

    References
    ----------
    Zhao, C., Clarke, M., Kellermann H., Verstraete D., "Design of a Liquid Cooling System for Lithium-Ion Battery
    Packs for eVTOL Aircraft"
    """
    # ------------------------------------------------------------------------------------------------------------------------
    # Unpack paramters  
    # ------------------------------------------------------------------------------------------------------------------------
    
    # Coolant 
    m_coolant = HAS.coolant_flow_rate 
    coolant   = HAS.coolant
    T_i       = HAS.coolant_inlet_temperature  
    
    # Battery 
    d_cell    = battery.cell.diameter                    
    h_cell    = battery.cell.height                      
    A_cell    = np.pi*d_cell*h_cell    
    T_bat     = HAS.design_battery_operating_temperature
    Q_module  = HAS.design_heat_removed 
    
    # Channel 
    channel          = HAS.channel
    b                = HAS.channel_side_thickness                
    d                = HAS.channel_width                         
    theta            = HAS.channel_contact_angle    
    c                = battery.cell.height 
    a                = HAS.channel_top_thickness    
    AR               = d/c    
    channel_density  = channel.density
    k_chan           = channel.thermal_conductivity  

    # Pump
    n_pump           = 0.7 # Replce with Pump Class


    # Considering a lumped mass model  
    N_cells = battery.electrical_configuration.parallel*battery.electrical_configuration.series
    
    # Contact Surface area of the channel 
    A_chan = 2*N_cells*(theta)*A_cell 
    
    # Update Spacing of the battery pack
    new_normal_spacing  = 2 * (d_cell + d) * np.sin(theta/2)
    new_parllel_spacing  = (d_cell + d) * np.cos(theta/2)
    
    #Length of Channel   
    L_chan  = (battery.geometric_configuration.normal_count*new_normal_spacing)*battery.geometric_configuration.parallel_count
    L_extra  = 3*d_cell
    L_chan   = (N_cells*d_cell)+L_extra 

    # Hydraulic diameter    
    dh   = (4*c*d)/(2*(c+d))   

    # Thermophysical Properties of Coolant 
    rho  = coolant.compute_density(T_i)
    mu   = coolant.compute_absolute_viscosity(T_i)  
    cp   = coolant.compute_cp(T_i)
    Pr   = coolant.compute_prandtl_number(T_i) 
    k    = coolant.compute_thermal_conductivity(T_i)   

    #calculate the velocity of the fluid in the channel 
    v=rho*c*d*m_coolant

    # calculate the Reynolds Number 
    Re=(rho*dh*v)/mu

    # fanning friction factor (eq 32),  Nusselt Number (eq 12)   
    if Re< 2300:
        f= 24*(1-(1.3553*AR)+(1.9467*(AR**2))-(1.7012*(AR**3))+(0.9564*(AR**4))-(0.2537*(AR**5)))/Re
        Nu = 8.235*(1-(2.0421*AR)+(3.0853*(AR**2))-(2.4765*(AR**3))+(1.0578*(AR**4))-(0.1861*(AR**5)))   
    elif Re>=2300:
        f= (0.0791*(Re**(-0.25)))*(1.8075-0.1125*AR)
        Nu = ((f/2)*(Re-1000)*Pr)/(1+(12.7*((f/2)**0.5)*(Pr**(2/3)-1)))   

    # Calculate the pressure drop in the channel 
    dp     = 2*f*rho*v*v*L_chan/dh	

    # Calculate the Power consumed
    Power   = m_coolant * dp / (rho * n_pump)

    # Mass calculations - Channel  
    rho_line        = channel_density*(2*a*((2*b)+d)+(2*b*c))
    mass_channel    = rho_line*L_chan

    # Mass calculations - Liquid 
    mass_liquid  = rho*c*d 
    total_mass   = mass_channel+mass_liquid 

    # heat transfer coefficient of the channeled coolant (eq 11)
    h = k*Nu/dh

    # Overall Heat Transfer Coeffipackcient from battery surface to the coolant fluid (eq 10)
    U_total = 1/((1/h)+(b/k_chan))

    # Calculate NTU
    NTU = U_total*A_chan/(m_coolant*cp)
    
    # Effectiveness of the Channel 
    eff_HAS = 1 - np.exp(-NTU)

    # Calculate Outlet Temparture To ( eq 8)
    T_o = ((T_bat-T_i)*(1-np.exp(-NTU)))+T_i

    # Calculate the Log mean temperature 
    T_lm = ((T_bat-T_i)-(T_bat-T_o))/(np.log((T_bat-T_i)/(T_bat-T_o)))

    # Calculated Heat Convected 
    Q_convec = U_total*A_chan*T_lm*eff_HAS   

    results                            = Data()
    results.mass                       = total_mass
    results.power_draw                 = Power
    results.heat_removed               = Q_convec
    results.heat_generated             = Q_module
    results.coolant_outlet_temperature = T_o
    results.coolant_pressure_drop      = dp
    results.channel_area               = A_chan
    results.heat_transfer_efficiency   = eff_HAS
    results.parallel_spacing           = new_parllel_spacing
    results.normal_spacing             = new_normal_spacing
    return results
