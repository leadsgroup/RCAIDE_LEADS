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
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import append_component_power_to_distributors
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import check_distributor_power_fractions
from RCAIDE.Library.Methods.Powertrain.Distributors.Common import compute_component_bus_voltage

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
    check_inconsistent_fractions_are_reported()
    check_voltage_is_the_weighted_mean_of_the_buses()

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
    assert compute_distributor_power_fraction(propulsor, 'fuel_line', None) == 1.0
    assert compute_distributor_power_fraction(propulsor, 'bus', None) == 1.0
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

def check_voltage_is_the_weighted_mean_of_the_buses():
    network, state = two_bus_network(1)
    state.conditions.energy.distributors.bus_a.voltage = np.array([[460.]])
    state.conditions.energy.distributors.bus_b.voltage = np.array([[400.]])

    propulsor                       = RCAIDE.Library.Components.Powertrain.Propulsors.Propulsor()
    propulsor.assigned_distributors = [['bus_a']]
    assert compute_component_bus_voltage(propulsor, network, state.conditions)[0, 0] == 460.

    propulsor.assigned_distributors       = [['bus_a', 'bus_b']]
    propulsor.distributor_power_fractions = [[0.7, 0.3]]
    assert np.isclose(compute_component_bus_voltage(propulsor, network, state.conditions)[0, 0], 0.7 * 460. + 0.3 * 400., rtol=1e-14)
    return


def check_even_split_is_one_propulsor_on_each_bus(separate, half):
    # the propulsors are identical and at the same throttle, so two propulsors each drawing half of its power from
    # each bus load the two packs as one propulsor on each bus does
    for key in ['angle of attack', 'throttle', 'propulsor power', 'pack power', 'pack energy', 'pack voltage']:
        assert np.allclose(half[key], separate[key], rtol=1e-10), key
    return


def check_uneven_split_loads_the_packs_by_the_fractions(uneven):
    # the buses carry 0.7 and 0.3 of the propulsors' power; the first bus also carries the 30 W of the avionics
    propulsor_power = np.sum(uneven['propulsor power'], axis=1)
    assert np.allclose(uneven['pack power'][:, 0] - 30., 0.7 * propulsor_power, rtol=1e-12)
    assert np.allclose(uneven['pack power'][:, 1],       0.3 * propulsor_power, rtol=1e-12)

    # each propulsor draws what its inverters draw, and each inverter rejects as heat the 5% it does not deliver
    assert np.allclose(np.sum(uneven['inverter power'], axis=1), propulsor_power, rtol=1e-12)
    assert np.allclose(uneven['inverter heat'], 0.05 * uneven['inverter power'], rtol=1e-12)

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
    stored = {'propulsor power [W]':            25974.308510461637,
              'throttle':                       0.11836950656128542,
              'final pack energy, even [J]':    269266081.3053361,
              'final pack energy, 0.7 [J]':     263511767.9870826,
              'final pack energy, 0.3 [J]':     275037010.022594}
    for name, value in values.items():
        assert np.isclose(value, stored[name], rtol=1e-6), (name, value, stored[name])
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def fly_x57_cruise(feed):
    """One cruise segment of the X-57 with a second bus and a second, identical pack. feed is 'separate' (the
    starboard propulsor on the first bus, the port propulsor on the second, one inverter each), 'half' (each
    propulsor with an inverter on each bus, sharing its power equally) or 'uneven' (the same with power fractions of
    0.7 and 0.3). Returns arrays by control point, with one column for each propulsor, pack or inverter."""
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

    # the motor of each propulsor is driven by inverters with the efficiency of the speed controller they replace:
    # one inverter on one bus, or one on each bus
    for propulsor in network.propulsors:
        efficiency                            = propulsor.electronic_speed_controller.efficiency
        propulsor.electronic_speed_controller = None
        if feed == 'separate':
            buses                             = [second_bus.tag] if propulsor.tag == 'port_propulsor' else [bus.tag]
            fractions                         = [None]
        if feed == 'half':
            buses                             = [bus.tag, second_bus.tag]
            fractions                         = [None, None]
        if feed == 'uneven':
            buses                             = [bus.tag, second_bus.tag]
            fractions                         = [0.7, 0.3]
        propulsor.assigned_distributors       = [buses]
        for bus_tag, fraction in zip(buses, fractions):
            inverter                          = RCAIDE.Library.Components.Powertrain.Modulators.Inverter()
            inverter.tag                      = propulsor.tag + '_inverter_on_' + bus_tag
            inverter.efficiency               = efficiency
            inverter.assigned_distributors    = [[bus_tag]]
            inverter.power_fraction           = fraction
            propulsor.inverters.append(inverter)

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
                  'inverter power':  np.hstack([energy.modulators[inverter.tag].inputs.power.electrical for propulsor in network.propulsors for inverter in propulsor.inverters]),
                  'inverter heat':   np.hstack([energy.modulators[inverter.tag].outputs.power.thermal for propulsor in network.propulsors for inverter in propulsor.inverters])}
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
    return network, state


if __name__ == '__main__':
    main()
    print('test_distributor_power_fractions passed')
