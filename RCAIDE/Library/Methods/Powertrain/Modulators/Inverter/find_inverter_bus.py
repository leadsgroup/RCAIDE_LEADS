# RCAIDE/Library/Methods/Powertrain/Modulators/Inverter/find_inverter_bus.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  find_inverter_bus
# ----------------------------------------------------------------------------------------------------------------------
def find_inverter_bus(inverter, propulsor, network):
    """
    Tag of the electrical bus that feeds an inverter of a propulsor.

    Parameters
    ----------
    inverter : RCAIDE.Library.Components.Powertrain.Modulators.Inverter
        The inverter
    propulsor : RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor
        The propulsor that holds the inverter
    network : RCAIDE.Framework.Networks.Network
        The network the propulsor belongs to

    Returns
    -------
    bus_tag : str
        Tag of the bus

    Notes
    -----
    An inverter with assigned_distributors is fed by the bus named there. One without is fed by the electrical
    bus of its propulsor, which is the case of a motor with one inverter.
    """
    if inverter.assigned_distributors is not None:
        return inverter.assigned_distributors[0][0]

    for distributor_tag in propulsor.assigned_distributors[0]:
        if network.distributors[distributor_tag].domain == 'electrical':
            bus_tag = distributor_tag
    return bus_tag
