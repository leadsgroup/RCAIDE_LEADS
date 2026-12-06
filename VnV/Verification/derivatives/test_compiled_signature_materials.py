# test_compiled_signature_materials.py
#
# The compiled residual is reused between segments with equal signatures. A material whose class only sets its
# properties is data: designs that differ only in tank materials must share one signature, and the material properties
# must reach the residual as inputs. A material with its own methods (Copper's temperature-dependent conductivity)
# stays part of the structure.

import RCAIDE
from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Mission.Solver.compiled_residual import collect_inputs

Materials = RCAIDE.Library.Attributes.Materials


def main():
    check_property_only_materials_share_a_signature()
    check_material_properties_are_inputs()
    check_materials_with_methods_keep_their_type()
    return


def tank(structure, insulation):
    """A tank-like container holding a structural and an insulation material, as a cryogenic tank does."""
    item                          = Data()
    item.inner_structure          = Data()
    item.inner_structure.material = structure
    item.insulation               = Data()
    item.insulation.material      = insulation
    return item


def inputs_of(item):
    references, static = [], []
    collect_inputs(item, 'tank', references, static, set())
    return references, static


def check_property_only_materials_share_a_signature():
    static_1 = inputs_of(tank(Materials.Aluminum_2219(), Materials.Vacuum_Cellular_Multilayer_Insulation()))[1]
    static_2 = inputs_of(tank(Materials.Cycom_5320(), Materials.Vacuum_Jacketed_Multilayer_Insulation()))[1]
    static_3 = inputs_of(tank(Materials.Stainless_Steel_304(), Materials.Vacuum_Jacketed_Multilayer_Insulation()))[1]
    print('signature entries of the insulation material:', [entry for entry in static_1 if entry[0] == 'tank.insulation.material'])
    assert static_1 == static_2 == static_3, 'tanks differing only in materials have different compiled signatures'
    assert ('tank.insulation.material', 'Solid') in static_1
    return


def check_material_properties_are_inputs():
    references = inputs_of(tank(Materials.Aluminum_2219(), Materials.Vacuum_Jacketed_Multilayer_Insulation()))[0]
    values     = {path: container[key] for container, key, kind, path in references}

    # stored values: the conductivities read by the tank heat leak [W/(m K)]
    truth = {'tank.inner_structure.material.thermal_conductivity': 25.0,
             'tank.insulation.material.thermal_conductivity'     : 0.0003}
    for path, expected in truth.items():
        print(f'{path}: {values[path]} (stored {expected})')
        assert values[path] == expected, f'{path} is not an input of the compiled residual with its stored value'
    return


def check_materials_with_methods_keep_their_type():
    static_copper   = inputs_of(tank(Materials.Copper(), Materials.Vacuum_Cellular_Multilayer_Insulation()))[1]
    static_aluminum = inputs_of(tank(Materials.Aluminum_2219(), Materials.Vacuum_Cellular_Multilayer_Insulation()))[1]
    print('signature entry of a copper structure:', [entry for entry in static_copper if entry[0] == 'tank.inner_structure.material'])
    assert ('tank.inner_structure.material', 'Copper') in static_copper
    assert static_copper != static_aluminum, 'a material with its own methods lost its type in the signature'
    return


if __name__ == '__main__':
    main()
