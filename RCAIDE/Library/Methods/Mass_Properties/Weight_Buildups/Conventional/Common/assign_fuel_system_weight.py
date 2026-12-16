# RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Conventional/Common/assign_fuel_system_weight.py
#
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE

# ----------------------------------------------------------------------------------------------------------------------
#  Fuel System Weight
# ----------------------------------------------------------------------------------------------------------------------
def assign_fuel_system_weight(vehicle, W_fuel_system):
    """ Places the fuel system weight of a weight buildup on the fuel tanks, so the center of gravity and the moments
        of inertia include it

        Assumptions:
            1) The fuel system (tanks and plumbing) is at the fuel tanks, in equal shares
            2) Cryogenic and pressurized tanks keep the mass of their own tank models
            3) With no other tank on the vehicle the fuel system weight stays on no component

        Source:
            The Flight Optimization System Weight Estimation Method (fuel system weight, tanks and plumbing)

        Inputs:
            vehicle.networks      - their fuel tank sources
            W_fuel_system         - fuel system weight                              [kg]

        Outputs:
            fuel_tank.mass_properties.mass of every integral and non-integral tank [kg]

        Properties Used:
            N/A
    """
    Fuel_Tanks = RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks
    tanks      = []
    for network in vehicle.networks:
        for source in network.sources:
            if isinstance(source, Fuel_Tanks.Fuel_Tank) and not isinstance(source, Fuel_Tanks.Cryogenic_Tank) and not isinstance(source, Fuel_Tanks.Pressurized_Tank):
                tanks.append(source)
    for tank in tanks:
        tank.mass_properties.mass = W_fuel_system / len(tanks)
    return
