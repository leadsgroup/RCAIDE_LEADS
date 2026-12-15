# VnV/Verification/powertrain/test_inverter.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter import compute_inverter_power_shares
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter import compute_voltage_out_from_throttle
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter import compute_power_in_from_power_out
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter import compute_inverter_performance

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # An inverter sets the motor voltage from the throttle and draws from its bus the power it delivers over its
    # efficiency; the inverters of one motor share its power by their availability and power fraction
    check_voltage_follows_the_throttle()
    check_power_and_current_drawn_from_the_bus()
    check_current_margin()
    check_power_shares()
    check_lost_inverter_hands_its_share_to_the_others()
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


def check_current_margin():
    # 150 A through an inverter rated for 200 A leaves a quarter of the rating; derated to half it is 50% over
    inverter, conditions = inverter_and_conditions(1)
    inverter.efficiency                          = 0.95
    inverter.maximum_current                     = 200.
    inverter_conditions                          = conditions.energy.modulators[inverter.tag]
    inverter_conditions.inputs.voltage           = np.array([[400.]])
    inverter_conditions.outputs.power.electrical = np.array([[57e3]])

    compute_power_in_from_power_out(inverter, conditions)
    assert np.isclose(inverter_conditions.current_margin[0, 0], 0.25, rtol=1e-12)

    inverter.availability = 0.5
    compute_power_in_from_power_out(inverter, conditions)
    assert np.isclose(inverter_conditions.current_margin[0, 0], -0.5, rtol=1e-12)
    return


def check_power_shares():
    first, second = RCAIDE.Library.Components.Powertrain.Modulators.Inverter(), RCAIDE.Library.Components.Powertrain.Modulators.Inverter()

    # one inverter carries everything; two alike carry half each
    shares, total_availability = compute_inverter_power_shares([first])
    assert shares == [1.0] and total_availability == 1.0
    shares, total_availability = compute_inverter_power_shares([first, second])
    assert shares == [0.5, 0.5] and total_availability == 2.0

    # power fractions of 0.7 and 0.3
    first.power_fraction, second.power_fraction = 0.7, 0.3
    shares, total_availability = compute_inverter_power_shares([first, second])
    assert np.allclose(shares, [0.7, 0.3], rtol=1e-14)
    return


def check_lost_inverter_hands_its_share_to_the_others():
    first, second = RCAIDE.Library.Components.Powertrain.Modulators.Inverter(), RCAIDE.Library.Components.Powertrain.Modulators.Inverter()

    # the first inverter lost: the second carries the motor
    first.availability = 0.0
    shares, total_availability = compute_inverter_power_shares([first, second])
    assert shares == [0.0, 1.0] and total_availability == 1.0

    # the first inverter at half: it carries a third, and the shares still sum to one
    first.availability = 0.5
    shares, total_availability = compute_inverter_power_shares([first, second])
    assert np.allclose(shares, [1. / 3., 2. / 3.], rtol=1e-14) and total_availability == 1.5
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helper
# ----------------------------------------------------------------------------------------------------------------------
def inverter_and_conditions(control_points):
    # an inverter and the conditions its methods read and write
    inverter            = RCAIDE.Library.Components.Powertrain.Modulators.Inverter()
    zeros               = np.zeros((control_points, 1))
    inverter_conditions = Data(throttle=zeros.copy(), power_share=zeros.copy(), current_margin=zeros.copy(),
                               inputs=Data(voltage=zeros.copy(), current=zeros.copy(), power=Data(electrical=zeros.copy())),
                               outputs=Data(voltage=zeros.copy(), current=zeros.copy(), power=Data(electrical=zeros.copy(), thermal=zeros.copy())))
    conditions          = Data(energy=Data(modulators=Data()))
    conditions.energy.modulators[inverter.tag] = inverter_conditions
    return inverter, conditions


if __name__ == '__main__':
    main()
    print('test_inverter passed')
