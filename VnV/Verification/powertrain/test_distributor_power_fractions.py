# VnV/Verification/powertrain/test_distributor_power_fractions.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import compute_distributor_power_fraction
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import append_component_power_to_distributors
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import check_distributor_power_fractions

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A motor fed by two buses draws a set fraction of its power from each one
    check_no_fractions_gives_full_power()
    check_power_is_split_between_two_buses()
    check_bus_loss_uses_the_fraction()
    check_inconsistent_fractions_are_reported()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_no_fractions_gives_full_power():
    # a propulsor on a fuel line and a bus, with no fractions, draws all of its power in each domain
    propulsor                       = RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor()
    propulsor.assigned_distributors = [['fuel_line', 'bus']]

    assert propulsor.distributor_power_fractions is None
    assert compute_distributor_power_fraction(propulsor, 'fuel_line') == 1.0
    assert compute_distributor_power_fraction(propulsor, 'bus') == 1.0
    return


def check_power_is_split_between_two_buses():
    network, state = two_bus_network(2)

    propulsor                             = RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor()
    propulsor.tag                         = 'cruise_propulsor'
    propulsor.assigned_distributors       = [['bus_a', 'bus_b']]
    propulsor.distributor_power_fractions = [[0.7, 0.3]]

    # the propulsor draws 60 kW and 40 kW of electrical power at two control points
    power_drawn = np.array([[60e3], [40e3]])
    inputs      = Data(power=Data(electrical=power_drawn))
    outputs     = Data(power=Data(electrical=np.zeros((2, 1))))
    conditions  = Data(inputs=inputs, outputs=outputs)

    append_component_power_to_distributors(propulsor, conditions, inputs, outputs, state, network, compute_losses=False)

    bus_a = state.conditions.energy.distributors.bus_a
    bus_b = state.conditions.energy.distributors.bus_b
    assert np.allclose(bus_a.outputs.power.electrical, 0.7 * power_drawn, rtol=1e-14)
    assert np.allclose(bus_b.outputs.power.electrical, 0.3 * power_drawn, rtol=1e-14)

    # nothing is lost or counted twice
    assert np.allclose(bus_a.outputs.power.electrical + bus_b.outputs.power.electrical, power_drawn, rtol=1e-14)
    return


def check_bus_loss_uses_the_fraction():
    network, state = two_bus_network(1)

    propulsor                             = RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor()
    propulsor.tag                         = 'cruise_propulsor'
    propulsor.assigned_distributors       = [['bus_a', 'bus_b']]
    propulsor.distributor_power_fractions = [[0.5, 0.5]]

    power_drawn = np.array([[60e3]])
    inputs      = Data(power=Data(electrical=power_drawn))
    outputs     = Data(power=Data(electrical=np.zeros((1, 1))))
    conditions  = Data(inputs=inputs, outputs=outputs)

    append_component_power_to_distributors(propulsor, conditions, inputs, outputs, state, network)

    # cable carrying 30 kW at 460 V through 0.01 ohm: current from R I^2 - V I + P = 0, loss I^2 R
    voltage    = 460.
    resistance = 0.01
    current    = (voltage - np.sqrt(voltage**2 - 4 * resistance * 30e3)) / (2 * resistance)
    loss       = current**2 * resistance

    bus_a = state.conditions.energy.distributors.bus_a
    assert np.isclose(current, 65.3105, rtol=1e-5)
    assert np.allclose(bus_a.inputs.power.electrical, loss, rtol=1e-12)
    assert np.allclose(bus_a.outputs.power.thermal, loss, rtol=1e-12)
    return


def check_inconsistent_fractions_are_reported():
    network, state = two_bus_network(1)

    # consistent: fractions of the two buses sum to one
    propulsor                             = RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor()
    propulsor.tag                         = 'cruise_propulsor'
    propulsor.assigned_distributors       = [['bus_a', 'bus_b']]
    propulsor.distributor_power_fractions = [[0.5, 0.5]]
    network.propulsors.append(propulsor)
    assert check_distributor_power_fractions(network) == []

    # fractions that do not sum to one
    propulsor.distributor_power_fractions = [[0.5, 0.4]]
    messages = check_distributor_power_fractions(network)
    assert len(messages) == 1 and 'cruise_propulsor' in messages[0]

    # two buses and no fractions, the full power would be drawn from each
    propulsor.distributor_power_fractions = None
    messages = check_distributor_power_fractions(network)
    assert len(messages) == 1 and 'cruise_propulsor' in messages[0]
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helper
# ----------------------------------------------------------------------------------------------------------------------
def two_bus_network(control_points):
    # a network with two electrical buses at 460 V and the bus conditions the power is added to
    network      = RCAIDE.Framework.Networks.Electric()
    distributors = Data()
    for tag in ['bus_a', 'bus_b']:
        bus                          = RCAIDE.Library.Components.Powertrain.Distributors.Electrical_Bus()
        bus.tag                      = tag
        bus.number_of_parallel_wires = 1
        bus.conductor.resistance     = 0.01
        network.distributors.append(bus)

        bus_conditions         = Data()
        bus_conditions.voltage = 460. * np.ones((control_points, 1))
        bus_conditions.inputs  = Data(power=Data(electrical=np.zeros((control_points, 1)), thermal=np.zeros((control_points, 1))))
        bus_conditions.outputs = Data(power=Data(electrical=np.zeros((control_points, 1)), thermal=np.zeros((control_points, 1))))
        distributors[tag]      = bus_conditions

    state = Data(conditions=Data(energy=Data(distributors=distributors)))
    return network, state


if __name__ == '__main__':
    main()
    print('test_distributor_power_fractions passed')
