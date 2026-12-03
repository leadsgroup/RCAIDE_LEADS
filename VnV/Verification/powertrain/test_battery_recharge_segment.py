# VnV/Verification/powertrain/test_battery_recharge_segment.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Vehicles'))
from Battery_Cell import vehicle_setup, configs_setup
from battery_cell import analyses_setup

COOLING_TIME = 600.  # [s]

# ----------------------------------------------------------------------------------------------------------------------
#  Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    check_recharge_after_discharge()
    print('test_battery_recharge_segment passed')
    return

def check_recharge_after_discharge():
    # a recharge that follows a discharge lasts from the state of charge the discharge ends at to the cutoff, at the
    # pack's charging C-rate, plus the cooling time
    vehicle  = vehicle_setup(1.5, 0.5, 'lithium_ion_nmc', 'Series')
    analyses = analyses_setup(configs_setup(vehicle))
    mission  = mission_setup(analyses)
    results  = mission.evaluate()

    soc_end  = results.segments.discharge.conditions.energy.sources['battery_pack'].state_of_charge[-1, 0]
    c_rate    = battery_pack(vehicle).charging_c_rate
    cutoff    = mission.segments.recharge.cutoff_SOC
    expected  = (cutoff - soc_end) / c_rate * Units.hrs + COOLING_TIME
    time      = results.segments.recharge.conditions.frames.inertial.time[:, 0]
    duration  = time[-1] - time[0]
    error     = abs(duration - expected) / expected
    print(f"  end state of charge of the discharge {soc_end:.4f}, recharge {duration:.1f} s, expected {expected:.1f} s, relative error {error:.1e}")
    assert soc_end < 0.95, f"the discharge did not discharge the battery (state of charge {soc_end})"
    assert error < 1e-12, f"recharge duration {duration} s, expected {expected} s"
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Setup
# ----------------------------------------------------------------------------------------------------------------------
def battery_pack(vehicle):
    """The battery pack of the cell test vehicle."""
    for network in vehicle.networks:
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack):
                return source
    raise ValueError('the vehicle has no battery pack')

def mission_setup(analyses):
    """A discharge from full charge, then a recharge to full."""
    mission      = RCAIDE.Framework.Mission.Sequential_Segments()
    mission.tag  = 'discharge_recharge'
    Segments     = RCAIDE.Framework.Mission.Segments
    base_segment = Segments.Segment()

    segment     = Segments.Ground.Battery_Discharge(base_segment)
    segment.analyses.extend(analyses.discharge)
    segment.tag = 'discharge'
    segment.time = 0.4 * 3.8 / 1.5 * Units.hrs
    segment.initial_battery_conditions.state_of_charge = 1.0
    mission.append_segment(segment)

    segment              = Segments.Ground.Battery_Recharge(base_segment)
    segment.analyses.extend(analyses.charge)
    segment.tag          = 'recharge'
    segment.cutoff_SOC   = 1.0
    segment.cooling_time = COOLING_TIME
    mission.append_segment(segment)
    return mission

if __name__ == '__main__':
    main()
