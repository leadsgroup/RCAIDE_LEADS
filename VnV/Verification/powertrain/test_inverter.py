# VnV/Verification/powertrain/test_inverter.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter import compute_voltage_out_from_throttle
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter import compute_power_in_from_power_out
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter import compute_inverter_performance
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter import compute_motor_voltage_from_inverter

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # An inverter sets the motor voltage from the throttle and draws from its bus the power it delivers over its
    # efficiency; on a propulsor fed by two buses it sees their voltages weighted by the power fractions
    check_voltage_follows_the_throttle()
    check_power_and_current_drawn_from_the_bus()
    check_voltage_from_two_buses()
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_voltage_follows_the_throttle():
    # 460 V bus at throttles of 0.5, 1.0 and 1.2: the voltage at the motor cannot exceed that of the bus
    inverter, conditions = inverter_and_conditions(3)
    inverter_conditions                = conditions.energy.modulators[inverter.tag]
    inverter_conditions.throttle       = np.array([[0.5], [1.0], [1.2]])
    inverter_conditions.inputs.voltage = 460. * np.ones((3, 1))

    compute_voltage_out_from_throttle(inverter, conditions)
    assert np.allclose(inverter_conditions.outputs.voltage, [[230.], [460.], [460.]], rtol=1e-14)
    assert np.allclose(inverter_conditions.throttle, [[0.5], [1.0], [1.0]], rtol=1e-14)
    return


def check_power_and_current_drawn_from_the_bus():
    # 57 kW delivered at an efficiency of 0.95 from a 400 V bus: 60 kW and 150 A drawn, 3 kW of heat
    inverter, conditions = inverter_and_conditions(1)
    inverter.efficiency                          = 0.95
    inverter_conditions                          = conditions.energy.modulators[inverter.tag]
    inverter_conditions.inputs.voltage           = np.array([[400.]])
    inverter_conditions.outputs.power.electrical = np.array([[57e3]])

    compute_power_in_from_power_out(inverter, conditions)
    assert np.isclose(inverter_conditions.inputs.power.electrical[0, 0], 60e3, rtol=1e-14)
    assert np.isclose(inverter_conditions.inputs.current[0, 0], 150., rtol=1e-14)
    assert np.isclose(inverter_conditions.outputs.power.thermal[0, 0], 3e3, rtol=1e-12)

    # the whole inverter: at a throttle of 0.5 the motor side is at 200 V and 285 A
    inverter_conditions.throttle = np.array([[0.5]])
    state                        = Data(conditions=conditions)
    inputs, outputs, stored_results_flag, stored_modulator_tag = compute_inverter_performance(inverter, state)
    assert np.isclose(outputs.voltage[0, 0], 200., rtol=1e-14)
    assert np.isclose(outputs.current[0, 0], 285., rtol=1e-14)
    assert np.isclose(inputs.voltage[0, 0] * inputs.current[0, 0] * inverter.efficiency, outputs.voltage[0, 0] * outputs.current[0, 0], rtol=1e-14)
    assert stored_results_flag and stored_modulator_tag == inverter.tag
    return


def check_voltage_from_two_buses():
    # a propulsor drawing 0.7 of its power from a 400 V bus and 0.3 from a 380 V bus, at a throttle of 0.5: the
    # inverter sees 0.7 x 400 + 0.3 x 380 = 394 V and applies 197 V to the motor
    inverter, conditions = inverter_and_conditions(1)
    network = RCAIDE.Framework.Networks.Electric()
    conditions.energy.distributors = Data()
    for tag, voltage in [('bus_a', 400.), ('bus_b', 380.)]:
        bus     = RCAIDE.Library.Components.Powertrain.Distributors.Electrical_Bus()
        bus.tag = tag
        network.distributors.append(bus)
        conditions.energy.distributors[tag] = Data(voltage=np.array([[voltage]]))

    propulsor                       = RCAIDE.Library.Components.Powertrain.Propulsors.Electric_Rotor()
    propulsor.inverter              = inverter
    propulsor.assigned_distributors = [['bus_a', 'bus_b']]
    fractions                       = Data(bus_a=np.array([[0.7]]), bus_b=np.array([[0.3]]))
    conditions.energy.propulsors    = Data()
    conditions.energy.propulsors[propulsor.tag] = Data(throttle=np.array([[0.5]]), distributor_power_fractions=fractions)

    motor_voltage, throttle = compute_motor_voltage_from_inverter(propulsor, Data(conditions=conditions), network)
    assert np.isclose(conditions.energy.modulators[inverter.tag].inputs.voltage[0, 0], 394., rtol=1e-14)
    assert np.isclose(motor_voltage[0, 0], 197., rtol=1e-14)
    assert throttle[0, 0] == 0.5
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helper
# ----------------------------------------------------------------------------------------------------------------------
def inverter_and_conditions(control_points):
    # an inverter and the conditions its methods read and write
    inverter            = RCAIDE.Library.Components.Powertrain.Modulators.Inverter()
    zeros               = np.zeros((control_points, 1))
    inverter_conditions = Data(throttle=zeros.copy(),
                               inputs=Data(voltage=zeros.copy(), current=zeros.copy(), power=Data(electrical=zeros.copy())),
                               outputs=Data(voltage=zeros.copy(), current=zeros.copy(), power=Data(electrical=zeros.copy(), thermal=zeros.copy())))
    conditions          = Data(energy=Data(modulators=Data()))
    conditions.energy.modulators[inverter.tag] = inverter_conditions
    return inverter, conditions


if __name__ == '__main__':
    main()
    print('test_inverter passed')
