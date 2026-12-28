# RCAIDE/Methods/Powertrain/Distributors/Electrical_Bus/compute_electrical_bus_distribution_losses.py
#
# Created:  Mar 2026, M. Clarke
# Modified: Apr 2026, S. Sharma
#           Dec 2026, S. Sharma

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# imports
from RCAIDE.Framework.Core import array_namespace

# ----------------------------------------------------------------------------------------------------------------------
# compute_electrical_bus_distribution_losses
# ----------------------------------------------------------------------------------------------------------------------
def compute_electrical_bus_distribution_losses(bus, state):
    """
    Computes the resistive loss of an electrical bus's cable for the load the bus
    currently carries.

    Parameters
    ----------
    bus : RCAIDE.Library.Components.Powertrain.Distributors.Electrical_Bus
        Electrical bus whose cable loss is being computed, with the following
        attributes:
            - number_of_parallel_wires : int
                Number of parallel wires sharing the bus's power
            - conductor.resistance : float
                Electrical resistance of one sized wire [Ohm], from
                size_electrical_cable
    state : RCAIDE.Framework.Mission.Common.State
        Mission segment state, with the bus's conditions:
            - outputs.power.electrical : power drawn from the bus by its loads [W]
            - voltage : bus voltage [V]

    Returns
    -------
    P_loss : numpy.ndarray
        Cable loss of the whole bus [W]

    Notes
    -----
    The bus is one cable of number_of_parallel_wires wires, each carrying an equal
    share of the load. The current of one wire is the positive root of
    R*I^2 - V*I + P_wire = 0, where P_wire is the load divided by the number of
    wires, so the cable delivers the load and its suppliers provide the load plus
    the loss. The loss is number_of_parallel_wires * I^2 * R.

    See Also
    --------
    RCAIDE.Library.Components.Powertrain.Distributors.Electrical_Bus.compute_performance
    RCAIDE.Library.Methods.Powertrain.Distributors.Electrical_Bus.size_electrical_cable
    """
    bus_conditions = state.conditions.energy.distributors[bus.tag]
    if bus.conductor.resistance is None or bus.number_of_parallel_wires is None:
        return 0. * bus_conditions.outputs.power.electrical      # cable not sized: no cable loss
    n_wires        = bus.number_of_parallel_wires
    xp             = array_namespace(bus_conditions.outputs.power.electrical, bus_conditions.voltage)
    P_wire         = xp.abs(bus_conditions.outputs.power.electrical) / n_wires
    Voltage        = bus_conditions.voltage
    resistance     = bus.conductor.resistance

    discriminant   = Voltage**2 - 4*resistance*P_wire
    I_wire         = (Voltage - xp.sqrt(discriminant)) / (2*resistance)
    P_loss         = n_wires * I_wire**2 * resistance

    return P_loss
