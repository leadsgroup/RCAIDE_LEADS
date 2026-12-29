# VnV/Verification/powertrain/test_distributor_power_fractions.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np
import sys
import os
from copy import deepcopy

import RCAIDE
from RCAIDE.Framework.Core import Data, Units
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import compute_distributor_power_fraction
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import append_distributor_power_fraction_conditions
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import append_component_power_to_distributors
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import check_distributor_power_fractions

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Vehicles'))
from NASA_X57 import vehicle_setup

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A motor fed by two buses draws a set fraction of its power from each one
    check_no_fractions_gives_full_power()
    check_power_is_split_between_two_buses()
    check_bus_loss_uses_the_fraction()
    check_pump_adds_no_distribution_loss()
    check_inconsistent_fractions_are_reported()

    # the same in a cruise segment of the X-57, with a second bus and pack added
    separate = fly_x57_cruise('separate')
    half     = fly_x57_cruise('half')
    uneven   = fly_x57_cruise('uneven')
    check_even_split_is_one_propulsor_on_each_bus(separate, half)
    check_uneven_split_loads_the_packs_by_the_fractions(uneven)
    check_stored_values(half, uneven)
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

    # the fractions are held in the conditions of the propulsor, by distributor
    segment = RCAIDE.Framework.Mission.Segments.Segment()
    append_distributor_power_fraction_conditions(propulsor, conditions, segment)
    assert np.all(conditions.distributor_power_fractions.bus_a == 0.7)
    assert np.all(conditions.distributor_power_fractions.bus_b == 0.3)

    append_component_power_to_distributors(propulsor, conditions, inputs, outputs, state, network)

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

    segment = RCAIDE.Framework.Mission.Segments.Segment()
    append_distributor_power_fraction_conditions(propulsor, conditions, segment)
    append_component_power_to_distributors(propulsor, conditions, inputs, outputs, state, network)

    # cable carrying 30 kW at 460 V through 0.01 ohm: current from R I^2 - V I + P = 0, loss I^2 R
    voltage    = 460.
    resistance = 0.01
    def cable_loss(power, wires=1):
        current = (voltage - np.sqrt(voltage**2 - 4 * resistance * power / wires)) / (2 * resistance)
        return wires * current**2 * resistance, current

    bus   = network.distributors.bus_a
    bus_a = state.conditions.energy.distributors.bus_a
    loss, current = cable_loss(30e3)
    assert np.isclose(current, 65.3105, rtol=1e-5)
    assert np.allclose(bus_a.outputs.power.electrical, 30e3, rtol=1e-14)
    assert np.all(bus_a.inputs.power.electrical == 0.0)                   # no loss is booked per component
    bus_inputs, bus_outputs = bus.compute_performance(state, network)
    assert np.allclose(bus_inputs.power.electrical, loss, rtol=1e-12)      # the bus draws its loss once
    assert np.allclose(bus_outputs.power.thermal, loss, rtol=1e-12)
    assert np.allclose(bus_a.outputs.power.thermal, loss, rtol=1e-12)

    # a second load on the same bus: the loss is that of the total current, not the sum of each load's loss
    append_component_power_to_distributors(propulsor, conditions, inputs, outputs, state, network)
    bus_inputs, _ = bus.compute_performance(state, network)
    assert np.allclose(bus_inputs.power.electrical, cable_loss(60e3)[0], rtol=1e-12)
    assert not np.isclose(cable_loss(60e3)[0], 2 * loss, rtol=1e-3)

    # two parallel wires each carry half of the load, and both lose power
    bus.number_of_parallel_wires = 2
    bus_inputs, _ = bus.compute_performance(state, network)
    assert np.allclose(bus_inputs.power.electrical, cable_loss(60e3, wires=2)[0], rtol=1e-12)
    return


def check_pump_adds_no_distribution_loss():
    # a pump on a bus adds the power it draws to the bus, and no cable loss of its own
    network, state = two_bus_network(1)

    pump                       = RCAIDE.Library.Components.Powertrain.Converters.Pump()
    pump.assigned_distributors = [['bus_a']]

    power_drawn = np.array([[5e3]])
    inputs      = Data(power=Data(electrical=power_drawn))
    outputs     = Data(power=Data(electrical=np.zeros((1, 1))))
    conditions  = Data(inputs=inputs, outputs=outputs)

    segment = RCAIDE.Framework.Mission.Segments.Segment()
    append_distributor_power_fraction_conditions(pump, conditions, segment)
    append_component_power_to_distributors(pump, conditions, inputs, outputs, state, network)

    bus_a = state.conditions.energy.distributors.bus_a
    assert np.allclose(bus_a.outputs.power.electrical, power_drawn, rtol=1e-14)
    assert np.all(bus_a.inputs.power.electrical == 0.0)
    assert np.all(bus_a.outputs.power.thermal == 0.0)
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

def check_even_split_is_one_propulsor_on_each_bus(separate, half):
    # the propulsors are identical and at the same throttle, so two propulsors each drawing half of its power from
    # each bus load the two packs as one propulsor on each bus does
    for key in ['angle of attack', 'throttle', 'propulsor power', 'pack power', 'pack energy', 'pack voltage']:
        assert np.allclose(half[key], separate[key], rtol=1e-10), key
    return


def check_uneven_split_loads_the_packs_by_the_fractions(uneven):
    # the buses carry 0.7 and 0.3 of the propulsors' power; the first bus also carries the 30 W of the avionics, and
    # each pack also pays the cable loss of its bus
    propulsor_power = np.sum(uneven['propulsor power'], axis=1)
    bus_loss        = uneven['bus loss']
    assert np.all(bus_loss > 0)
    assert np.allclose(uneven['pack power'][:, 0] - 30. - bus_loss[:, 0], 0.7 * propulsor_power, rtol=1e-12)
    assert np.allclose(uneven['pack power'][:, 1]       - bus_loss[:, 1], 0.3 * propulsor_power, rtol=1e-12)

    # each propulsor draws what its inverter draws, and its inverter rejects as heat the 5% it does not deliver
    assert np.allclose(uneven['inverter power'], uneven['propulsor power'], rtol=1e-12)
    assert np.allclose(uneven['inverter heat'], 0.05 * uneven['propulsor power'], rtol=1e-12)

    # the more heavily loaded pack ends the segment with less energy and a lower voltage
    assert uneven['pack energy'][-1, 0] < uneven['pack energy'][-1, 1]
    assert uneven['pack voltage'][-1, 0] < uneven['pack voltage'][-1, 1]
    return


def check_stored_values(half, uneven):
    values = {'propulsor power [W]':            half['propulsor power'][0, 0],
              'throttle':                       half['throttle'][0, 0],
              'final pack energy, even [J]':    half['pack energy'][-1, 0],
              'final pack energy, 0.7 [J]':     uneven['pack energy'][-1, 0],
              'final pack energy, 0.3 [J]':     uneven['pack energy'][-1, 1]}
    stored = {'propulsor power [W]':            25974.308510465744,
              'throttle':                       0.11836950656128477,
              'final pack energy, even [J]':    269265872.8378817,
              'final pack energy, 0.7 [J]':     263511359.65546167,
              'final pack energy, 0.3 [J]':     275036935.1482333}
    for name, value in values.items():
        assert np.isclose(value, stored[name], rtol=1e-6), (name, value, stored[name])
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def fly_x57_cruise(feed):
    """One cruise segment of the X-57 with a second bus and a second, identical pack. feed is 'separate' (the
    starboard propulsor on the first bus, the port propulsor on the second), 'half' (each propulsor on both buses,
    drawing half of its power from each) or 'uneven' (the same with power fractions of 0.7 and 0.3). Returns arrays
    by control point, with one column for each propulsor, pack or inverter."""
    vehicle = vehicle_setup('Actuator_Disk_Theory')
    network = list(vehicle.networks)[0]
    bus     = list(network.distributors)[0]
    pack    = list(network.sources)[0]

    second_bus                        = deepcopy(bus)
    second_bus.tag                    = 'second_bus'
    second_pack                       = deepcopy(pack)
    second_pack.tag                   = 'second_battery_pack'
    second_pack.assigned_distributors = [[second_bus.tag]]
    network.distributors.append(second_bus)
    network.sources.append(second_pack)

    # each propulsor is on one bus, or on both
    for propulsor in network.propulsors:
        if feed == 'separate':
            propulsor.assigned_distributors       = [[second_bus.tag]] if propulsor.tag == 'port_propulsor' else [[bus.tag]]
        if feed == 'half':
            propulsor.assigned_distributors       = [[bus.tag, second_bus.tag]]
            propulsor.distributor_power_fractions = [[0.5, 0.5]]
        if feed == 'uneven':
            propulsor.assigned_distributors       = [[bus.tag, second_bus.tag]]
            propulsor.distributor_power_fractions = [[0.7, 0.3]]

    configuration     = RCAIDE.Library.Components.Configs.Config(vehicle)
    configuration.tag = 'base'
    analyses          = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle  = configuration
    geometry          = RCAIDE.Framework.Analyses.Geometry.Geometry()
    geometry.settings.overwrite_reference = False
    analyses.append(geometry)
    analyses.append(RCAIDE.Framework.Analyses.Weights.Electric_General_Aviation())
    aerodynamics      = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings.number_of_spanwise_vortices  = 10
    aerodynamics.settings.number_of_chordwise_vortices = 5
    analyses.append(aerodynamics)
    analyses.append(RCAIDE.Framework.Analyses.Energy.Energy())
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    analyses.append(RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976())

    mission      = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag  = 'mission'
    Segments     = RCAIDE.Framework.Mission.Segments
    base_segment = Segments.Segment()
    base_segment.state.numerics.number_of_control_points = 4
    segment      = Segments.Cruise.Constant_Speed_Constant_Altitude(base_segment)
    segment.tag  = 'cruise'
    segment.analyses.extend(analyses)
    segment.initial_battery_conditions.state_of_charge              = 1.0
    segment.altitude                                                = 15000 * Units.feet
    segment.air_speed                                               = 130 * Units.kts
    segment.distance                                                = 20. * Units.nautical_mile
    segment.flight_dynamics.force_x                                 = True
    segment.flight_dynamics.force_z                                 = True
    segment.assigned_control_variables.throttle.active              = True
    segment.assigned_control_variables.throttle.assigned_propulsors = [['starboard_propulsor', 'port_propulsor']]
    segment.assigned_control_variables.pitch_angle.active           = True
    mission.append_segment(segment)

    cruise = mission.evaluate().segments.cruise
    assert cruise.converged
    energy     = cruise.conditions.energy
    propulsors = ['starboard_propulsor', 'port_propulsor']
    packs      = [pack.tag, second_pack.tag]
    results    = {'angle of attack': cruise.conditions.aerodynamics.angles.alpha,
                  'throttle':        np.hstack([energy.propulsors[tag].throttle for tag in propulsors]),
                  'propulsor power': np.hstack([energy.propulsors[tag].inputs.power.electrical for tag in propulsors]),
                  'pack power':      np.hstack([energy.sources[tag].power_draw for tag in packs]),
                  'pack energy':     np.hstack([energy.sources[tag].energy for tag in packs]),
                  'pack voltage':    np.hstack([energy.sources[tag].voltage_under_load for tag in packs]),
                  'bus loss':        np.hstack([energy.distributors[tag].outputs.power.thermal for tag in [bus.tag, second_bus.tag]]),
                  'inverter power':  np.hstack([energy.modulators[propulsor.inverter.tag].inputs.power.electrical for propulsor in network.propulsors]),
                  'inverter heat':   np.hstack([energy.modulators[propulsor.inverter.tag].outputs.power.thermal for propulsor in network.propulsors])}
    return results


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
    state.ones_row = lambda columns: np.ones((control_points, columns))
    return network, state


if __name__ == '__main__':
    main()
    print('test_distributor_power_fractions passed')
