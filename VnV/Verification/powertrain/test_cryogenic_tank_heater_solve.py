# test_cryogenic_tank_heater_solve.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import importlib
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Data
from RCAIDE.Framework.Mission.Common import Conditions
from RCAIDE.Library.Methods.Powertrain.Converters.Heater.append_heater_conditions import append_heater_conditions

from cryogenic_tank_performance_test import build_case

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # Network.evaluate runs the converters before the sources. A heater solves its tank for the heater power, so the
    # tank is solved there and the sources loop returns that solve's outputs instead of solving it again. Checked here:
    # with an active heater the tank is solved once, and the heater power is the tank's; with the heater off the tank
    # solves itself, once.
    check_solves(heater_active=True,  expected_solves=1)
    check_solves(heater_active=False, expected_solves=1)
    print('test_cryogenic_tank_heater_solve passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_solves(heater_active, expected_solves):
    tank, state = build_case(RCAIDE.Library.Attributes.Propellants.Liquid_Hydrogen(), 20.0, 2.0e5, 8, 2.0, 6.0, 2.0)

    heater               = RCAIDE.Library.Components.Powertrain.Converters.Heater()
    heater.tag           = 'tank_heater'
    heater.assigned_tank = tank.tag
    heater.design_power  = 5000.
    heater.active        = heater_active
    network              = RCAIDE.Framework.Networks.Network()
    network.converters.append(heater)
    network.sources.append(tank)
    state.conditions.energy.converters = Conditions()
    append_heater_conditions(heater, Data(state=state))

    # count the tank solves made by the heater and by the tank, which both call compute_cryogenic_tank_performance
    heater_module = importlib.import_module('RCAIDE.Library.Methods.Powertrain.Converters.Heater.compute_heater_performance')
    tank_module   = importlib.import_module('RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank')
    solve         = heater_module.compute_cryogenic_tank_performance
    solves        = []
    def counted_solve(*args, **kwargs):
        solves.append(1)
        return solve(*args, **kwargs)
    heater_module.compute_cryogenic_tank_performance = counted_solve
    tank_module.compute_cryogenic_tank_performance   = counted_solve
    try:
        # the converter loop, then the sources loop, of Network.evaluate
        if heater.active:
            heater.compute_performance(state, network)
        inputs, outputs, stored, tag = tank.compute_performance(state, network)
    finally:
        heater_module.compute_cryogenic_tank_performance = solve
        tank_module.compute_cryogenic_tank_performance   = solve

    tank_conditions = state.conditions.energy.sources[tank.tag]
    print(f'  heater {"on " if heater_active else "off"}: {len(solves)} tank solve(s), liquid mass at the end {tank_conditions.fuel_mass[-1, 0]:.4f} kg')
    assert len(solves) == expected_solves, f'the tank was solved {len(solves)} times, expected {expected_solves}'
    assert outputs is tank_conditions.outputs, 'the sources loop did not return the tank conditions'
    assert np.all(np.isfinite(tank_conditions.fuel_mass)), 'the tank solve left non-finite liquid masses'
    if heater_active:
        heater_power = state.conditions.energy.converters[heater.tag].outputs.power.thermal
        assert np.array_equal(heater_power, tank_conditions.heater_power), 'the heater power is not the tank solve\'s'
    return


if __name__ == '__main__':
    main()
