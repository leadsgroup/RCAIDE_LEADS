# VnV/Verification/powertrain/test_compression_nozzle_compressibility.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Methods.Powertrain.Converters.Compression_Nozzle.compute_compression_nozzle_performance import compute_compression_nozzle_performance

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A compression nozzle with compressibility effects on, at a subsonic and a supersonic inflow in the same call.
    # The subsonic point keeps its stagnation pressure and its Mach number. The supersonic point passes a normal
    # shock: at Mach 2 in air with a ratio of specific heats of 1.4 the Mach number behind the shock is 0.5774 and the
    # stagnation pressure ratio is 0.7209 (NACA Report 1135, "Equations, Tables, and Charts for Compressible Flow",
    # 1953, normal shock table).
    check_subsonic_and_supersonic_inflow()
    print('test_compression_nozzle_compressibility passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_subsonic_and_supersonic_inflow():
    nozzle = RCAIDE.Library.Components.Powertrain.Converters.Compression_Nozzle()
    nozzle.working_fluid           = RCAIDE.Library.Attributes.Gases.Air()
    nozzle.compressibility_effects = True

    mach      = np.array([[0.5], [2.0]])
    static_T  = 250. * np.ones((2, 1))
    static_P  = 50000. * np.ones((2, 1))
    gamma     = nozzle.working_fluid.compute_gamma(static_T, static_P)
    assert np.allclose(gamma, 1.4, atol=2e-3), f"the ratio of specific heats is {gamma[0, 0]}, not 1.4"
    total_T   = static_T * (1. + (gamma - 1.) / 2. * mach**2)
    total_P   = static_P * (1. + (gamma - 1.) / 2. * mach**2)**(gamma / (gamma - 1.))

    conditions = Data()
    conditions.freestream = Data(pressure=static_P, mach_number=mach)
    conditions.energy = Data()
    conditions.energy.converters = Data()
    conditions.energy.converters[nozzle.tag] = Data(inputs=Data(), outputs=Data())
    inputs = conditions.energy.converters[nozzle.tag].inputs
    inputs.stagnation_temperature, inputs.stagnation_pressure = total_T, total_P
    inputs.static_temperature, inputs.static_pressure, inputs.mach_number = static_T, static_P, mach

    compute_compression_nozzle_performance(nozzle, conditions)
    outputs = conditions.energy.converters[nozzle.tag].outputs

    # subsonic inflow: no loss of stagnation pressure, same Mach number
    assert np.isclose(outputs.stagnation_pressure[0, 0], total_P[0, 0], rtol=1e-12)
    assert np.isclose(outputs.mach_number[0, 0], 0.5, rtol=1e-10), f"subsonic point leaves at Mach {outputs.mach_number[0, 0]}"

    # supersonic inflow: the normal shock of the table
    mach_behind, pressure_ratio = float(outputs.mach_number[1, 0]), float(outputs.stagnation_pressure[1, 0] / total_P[1, 0])
    print(f"  Mach 2 inflow: Mach {mach_behind:.4f} behind the shock (table 0.5774), stagnation pressure ratio {pressure_ratio:.4f} (table 0.7209)")
    assert abs(mach_behind - 0.5774) <= 2e-3, f"Mach {mach_behind} behind the shock against 0.5774"
    assert abs(pressure_ratio - 0.7209) <= 2e-3, f"stagnation pressure ratio {pressure_ratio} against 0.7209"
    return


if __name__ == '__main__':
    main()
