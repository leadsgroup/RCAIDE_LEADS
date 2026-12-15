# RCAIDE/Library/Methods/Powertrain/Distributors/Common/compute_component_bus_voltage.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from .compute_distributor_power_fraction import compute_distributor_power_fraction

# ----------------------------------------------------------------------------------------------------------------------
#  compute_component_bus_voltage
# ----------------------------------------------------------------------------------------------------------------------
def compute_component_bus_voltage(component, network, conditions):
    """
    Voltage that the electrical buses of a component supply to it.

    Parameters
    ----------
    component : Propulsor, Converter or Systems
        Component with assigned_distributors and distributor_power_fractions
    network : RCAIDE.Framework.Networks.Network
        The network the component belongs to
    conditions : Conditions
        Flight conditions, with the voltage of each bus in conditions.energy.distributors

    Returns
    -------
    voltage : array
        Voltage at the component [V]

    Notes
    -----
    With one electrical bus this is the voltage of that bus. With several it is the mean of their voltages weighted by
    the fraction of the component's power each carries.

    **Major Assumptions**
        * A component on several buses, such as a motor with one winding set and inverter on each, is modeled as one
          machine at the weighted mean voltage. This holds when the winding sets are identical and the bus voltages
          are close.
    """
    weighted_voltage = 0.0
    total_fraction   = 0.0
    for distributor_tag in component.assigned_distributors[0]:
        if network.distributors[distributor_tag].domain == 'electrical':
            fraction         = compute_distributor_power_fraction(component, distributor_tag, network)
            weighted_voltage = weighted_voltage + fraction * conditions.energy.distributors[distributor_tag].voltage
            total_fraction   = total_fraction + fraction
    return weighted_voltage / total_fraction
