# test_turbofan_nozzle_sizing.py
#
# Created: Dec 2026, M. Clarke

""" Verification of the nozzle exit diameters sized from continuity in design_turbofan: the sea-level static takeoff
thrust rebuilt from the sized exit areas must equal the engine model's thrust.
"""

# ----------------------------------------------------------------------
#   Imports
# ----------------------------------------------------------------------
import RCAIDE
from RCAIDE.Library.Methods.Powertrain import setup_operating_conditions

import numpy as np
import os
import sys

vehicles_path = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Vehicles"))
if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)
from Boeing_737 import vehicle_setup


# ----------------------------------------------------------------------
#   Main
# ----------------------------------------------------------------------
def main():
    turbofan = first_turbofan(vehicle_setup())
    check_momentum_thrust(turbofan)
    return


def first_turbofan(vehicle):
    for network in vehicle.networks:
        for propulsor in network.propulsors:
            return propulsor


def check_momentum_thrust(turbofan):
    # thrust = momentum + pressure terms with the sized exit areas, at the sea-level static takeoff rating
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976().compute_values(0.0, 0.0)
    V0         = atmosphere.speed_of_sound[0][0] * 0.01
    p0         = atmosphere.pressure[0][0]
    state      = setup_operating_conditions(turbofan, RCAIDE.Library.Components.Powertrain.Distributors.Fuel_Line(),
                                            velocity_range=np.array([V0]), altitude=0, angle_of_attack=0, temperature_deviation=0)
    state.conditions.energy.propulsors[turbofan.tag].throttle[:, 0] = 1.0
    state.unknowns.network['electrical_power'] = np.array([[turbofan.design_power_offtake]])
    turbofan.compute_performance(state, RCAIDE.Framework.Networks.Fuel())

    energy    = state.conditions.energy
    engine    = energy.propulsors[turbofan.tag]
    core_exit = energy.converters[turbofan.core_nozzle.tag].outputs
    fan_exit  = energy.converters[turbofan.fan_nozzle.tag].outputs
    m_core    = engine.core_mass_flow_rate[0][0]
    f         = engine.fuel_to_air_ratio[0][0]
    alpha     = engine.bypass_ratio[0][0]
    A_core    = np.pi / 4 * turbofan.core_nozzle.diameter**2
    A_fan     = np.pi / 4 * turbofan.fan_nozzle.diameter**2 - A_core

    thrust = (m_core * (1 + f) * core_exit.velocity[0][0] + m_core * alpha * fan_exit.velocity[0][0] - m_core * (1 + alpha) * V0
              + A_core * (core_exit.static_pressure[0][0] - p0) + A_fan * (fan_exit.static_pressure[0][0] - p0))
    print('Sized diameters (m): core', turbofan.core_nozzle.diameter, ' fan', turbofan.fan_nozzle.diameter)
    print('Rebuilt thrust (N): ', thrust, ' model thrust: ', engine.thrust[0][0])
    assert np.abs(thrust / engine.thrust[0][0] - 1) < 1e-3
    return


if __name__ == '__main__':
    main()
