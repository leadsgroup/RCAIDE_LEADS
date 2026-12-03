# VnV/Verification/powertrain/test_compute_battery_properties.py
#
# Created:  Oct 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                      import Units
from RCAIDE.Library.Methods.Powertrain.Sources.Batteries.Common import compute_battery_properties
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Tests
# ----------------------------------------------------------------------------------------------------------------------
def check_module_energy_uses_nominal_voltage():
    # rated energy = cells x capacity x nominal voltage (not maximum voltage)
    module                                    = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules.Lithium_Ion_NMC()
    module.electrical_configuration.series    = 10
    module.electrical_configuration.parallel  = 20
    module.geometric_configuration.normal_count   = 10
    module.geometric_configuration.parallel_count = 20
    pack = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack()
    pack.append_module(module)
    compute_battery_properties(pack, None)
    expected = 10 * 20 * module.cell.nominal_capacity * module.cell.nominal_voltage * Units.Wh
    assert np.isclose(pack.maximum_energy, expected, rtol=1e-12)
    assert module.cell.maximum_voltage != module.cell.nominal_voltage


def sized_pack(design_capacity):
    # one NMC module sized from a pack design point that the capacity sets (not the power)
    module                               = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules.Lithium_Ion_NMC()
    module.BMS_additional_weight_factor  = 1.0
    module.cell.nominal_voltage          = 4.5
    module.cell.maximum_voltage          = 6.0
    module.cell.watt_hour_rating         = module.cell.nominal_capacity * module.cell.nominal_voltage
    module.cell.specific_energy          = 638. * Units.Wh / Units.kg
    module.cell.mass                     = module.cell.watt_hour_rating * Units.Wh / module.cell.specific_energy
    pack                                 = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack()
    pack.design_capacity                 = design_capacity
    pack.design_power                    = 200E3
    pack.design_voltage                  = 270.
    pack.append_module(module)
    compute_battery_properties(pack, None)
    return pack, module


def check_sized_pack_delivers_design_capacity():
    # the cell counts are not rounded, so the pack holds its design capacity and voltage exactly
    pack, module = sized_pack(700. * Units.kWh)
    assert np.isclose(pack.maximum_energy, pack.design_capacity, rtol=1e-12)
    assert np.isclose(pack.maximum_voltage, pack.design_voltage, rtol=1e-12)


def check_sized_pack_matches_counted_pack():
    # a design point that gives whole cells (45 in series, 200 in parallel) against the same pack given by its counts
    counted                                   = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules.Lithium_Ion_NMC()
    counted.BMS_additional_weight_factor      = 1.0
    counted.cell.nominal_voltage              = 4.5
    counted.cell.maximum_voltage              = 6.0
    counted.cell.specific_energy              = 638. * Units.Wh / Units.kg
    counted.cell.mass                         = counted.cell.nominal_capacity * counted.cell.nominal_voltage * Units.Wh / counted.cell.specific_energy
    counted.electrical_configuration.series   = 45
    counted.electrical_configuration.parallel = 200
    counted.geometric_configuration.normal_count   = 45
    counted.geometric_configuration.parallel_count = 200
    counted_pack = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack()
    counted_pack.append_module(counted)
    compute_battery_properties(counted_pack, None)

    pack, module = sized_pack(45 * 200 * counted.cell.mass * counted.cell.specific_energy)
    assert np.isclose(module.electrical_configuration.series, 45, rtol=1e-12)
    assert np.isclose(module.electrical_configuration.parallel, 200, rtol=1e-12)
    for name in ('maximum_energy', 'maximum_power', 'maximum_voltage', 'nominal_capacity'):
        assert np.isclose(pack[name], counted_pack[name], rtol=1e-12), name
    assert np.isclose(pack.mass_properties.mass, counted_pack.mass_properties.mass, rtol=1e-12)
    for name in ('length', 'width', 'height'):
        assert np.isclose(module[name], counted[name], rtol=1e-12), name


def check_sized_pack_follows_design_capacity():
    # a pack already sized is sized again when its design capacity changes, in proportion and without steps
    pack, module = sized_pack(700. * Units.kWh)
    energy, parallel = pack.maximum_energy, module.electrical_configuration.parallel
    pack.design_capacity = 700.007 * Units.kWh
    compute_battery_properties(pack, None)
    assert np.isclose(pack.maximum_energy / energy, 700.007 / 700., rtol=1e-12)
    assert np.isclose(module.electrical_configuration.parallel / parallel, 700.007 / 700., rtol=1e-12)


def check_module_without_counts_or_design_point_is_refused():
    module = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Modules.Lithium_Ion_NMC()
    pack   = RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack()
    pack.append_module(module)
    try:
        compute_battery_properties(pack, None)
    except ValueError:
        return
    raise AssertionError("a module with no cell counts and no pack design point was accepted")


def main():
    check_module_energy_uses_nominal_voltage()
    check_sized_pack_delivers_design_capacity()
    check_sized_pack_matches_counted_pack()
    check_sized_pack_follows_design_capacity()
    check_module_without_counts_or_design_point_is_refused()
    return


if __name__ == '__main__':
    main()
