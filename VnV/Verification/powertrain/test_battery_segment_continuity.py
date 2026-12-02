# VnV/Verification/powertrain/test_battery_segment_continuity.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import io
import contextlib
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'Vehicles'))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'network_vtol'))

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A segment starts from the battery state the segment before it ended at. On the tiltrotor verification mission,
    # the state of charge, energy and temperature at the first control point of each segment must equal those at the
    # last control point of the segment before, for the pack, for each module and for its cells. The reference is
    # the solved mission itself: the end of one segment and the start of the next are the same instant.
    # The power and current reported for the pack must also be those of its modules: the sum of the module powers,
    # and for modules in series the module current.
    mission = solved_mission()
    check_continuity(mission, tolerance=1e-9)
    check_pack_power_and_current(mission, tolerance=1e-9)
    print('test_battery_segment_continuity passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_continuity(mission, tolerance):
    segments = list(mission.segments.values())
    for previous, segment in zip(segments[:-1], segments[1:]):
        for battery_tag, battery in segment.conditions.energy.sources.items():
            if 'state_of_charge' not in battery:
                continue
            before  = previous.conditions.energy.sources[battery_tag]
            modules = [key for key, value in battery.items() if hasattr(value, 'keys') and 'cell' in value]
            places  = [('pack', before, battery)]
            places += [(key, before[key], battery[key]) for key in modules]
            places += [(key + ' cell', before[key].cell, battery[key].cell) for key in modules]
            for name, end, start in places:
                for quantity in ('state_of_charge', 'energy', 'temperature'):
                    if quantity not in start:
                        continue
                    last, first = float(end[quantity][-1, 0]), float(start[quantity][0, 0])
                    error       = abs(first - last) / max(1., abs(last))
                    assert error <= tolerance, (f"{segment.tag}: {name} {quantity} starts at {first} but the segment before "
                                                f"({previous.tag}) ended at {last}")
        print(f"  {segment.tag}: battery state continuous with the end of {previous.tag}")
    return

def check_pack_power_and_current(mission, tolerance):
    for segment in mission.segments.values():
        for battery_tag, battery in segment.conditions.energy.sources.items():
            if 'power_draw' not in battery:
                continue
            modules = [value for key, value in battery.items() if hasattr(value, 'keys') and 'cell' in value]
            power   = sum(np.asarray(module.power_draw, dtype=float) for module in modules)
            assert np.all(power > 0.), f"{segment.tag}: the modules draw no power"
            assert np.allclose(battery.power_draw, power, rtol=tolerance), f"{segment.tag}: pack power is not the sum of the module powers"
            assert np.allclose(battery.current_draw, modules[0].current, rtol=tolerance), f"{segment.tag}: pack current is not the module current"
            print(f"  {segment.tag}: pack power {float(np.min(power)) / 1e3:.1f} to {float(np.max(power)) / 1e3:.1f} kW, "
                  f"current {float(np.min(battery.current_draw)):.1f} to {float(np.max(battery.current_draw)):.1f} A")
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Mission
# ----------------------------------------------------------------------------------------------------------------------
def solved_mission():
    import vtol_aircraft_test as vtol
    start_folder = os.getcwd()
    os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'network_vtol'))
    with contextlib.redirect_stdout(io.StringIO()):
        vehicle  = vtol.TR_vehicle_setup(False)
        analyses = vtol.TR_analyses_setup(vtol.TR_configs_setup(vehicle))
        mission  = vtol.missions_setup(vtol.TR_mission_setup(analyses)).base_mission
        mission.evaluate()
    os.chdir(start_folder)
    return mission


if __name__ == '__main__':
    main()
