# VnV/Verification/powertrain/test_cryogenic_tank_jax.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import array_namespace
from RCAIDE.Library.Methods.Powertrain.Sources.Fuel_Tanks.Cryogenic_Tank import compute_cryogenic_tank_performance

from cryogenic_tank_performance_test import build_case

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The cryogenic tank is integrated by a NumPy solve (SciPy), which a compiled mission residual calls as a host
    # function. Its values on JAX are then those of NumPy, and its derivative along a direction is a central
    # difference of two solves. Checked here on a liquid hydrogen tank over a two hour segment: the stored values,
    # NumPy against JAX and compiled JAX, and the forward-mode derivative against central differences of the NumPy
    # path, with respect to the fuel demand and the air temperature at every control point, the liquid temperature
    # at the start, and the gross volume of the tank (a value of the tank, not of the segment).
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)

    check_stored_values()
    check_values_and_derivatives()
    check_unevaluated_demand()
    check_jacobian_in_one_call()
    print('test_cryogenic_tank_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_stored_values():
    # liquid mass [kg], ullage mass [kg], liquid and ullage temperature [K], pressure [Pa], boil-off rate [kg/s] and
    # net mass flow out of the tank [kg/s] at the eight control points. The solve is integrated tightly (relative
    # tolerance 1e-11), where the outputs are converged to 2e-8: at 1e-8 the boil-off rate holds only five digits,
    # and the steps of the integrator, with them those digits, change with the platform
    stored  = np.array([871.4237879571887, 870.9641493254885, 869.256454187979, 866.503046967795, 863.2630067680018, 860.1888543563435, 857.9567931304643, 857.1253421297504,
                        1.5210416585229114, 1.3695167318904888, 1.2696339591000785, 1.2735403706002202, 1.309279118927386, 1.3589806405624987, 1.4029212295102467, 1.4194874856364996,
                        20.0, 20.055754969692792, 20.224316844175462, 20.39315475637444, 20.507317563508426, 20.57859571910004, 20.626023102930954, 20.642897035460173,
                        20.84280694807235, 22.60919288879466, 23.63269852381319, 23.714699210492093, 23.730796962804963, 23.771046192708223, 23.805952326762796, 23.816389513701438,
                        119920.37072277916, 120401.25891783612, 119179.29931141656, 119405.74624358989, 119958.49280404439, 121081.23501740351, 122431.6660725695, 122905.6196053336,
                        -0.0005672749538770879, -0.0002678326717712588, -2.106574017297512e-05, 1.554626070899546e-05, 2.7761309000151577e-05, 4.175972761249983e-05, 4.579606359618838e-05, 4.7231373401530394e-05,
                        0.0016666666677681745, 0.0017619047631082575, 0.0018571428584057638, 0.0019523809536430815, 0.002047619048856141, 0.0021428571440674665, 0.0022380952392896157, 0.0023333333345214803])
    values  = tightly_integrated_outputs(*base_inputs())
    names   = ('liquid mass', 'ullage mass', 'liquid temperature', 'ullage temperature', 'pressure', 'boil-off rate', 'mass flow rate')
    for k, name in enumerate(names):
        print(f'    {name}: {[float(value) for value in values[8 * k:8 * (k + 1)]]}')
    error = np.max(np.abs(values - stored) / np.maximum(np.abs(stored), 1e-12))
    assert error < 1e-6, f'cryogenic tank outputs moved from their stored values by {error:.1e}'
    print(f'  tank outputs equal their stored values to {error:.1e}')
    return


def check_values_and_derivatives():
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    # the central differences this is compared with are of solves integrated as tightly as the JAX path's own
    report = check_derivatives(tightly_integrated_outputs, base_inputs(), steps=(1e-4, 1e-5, 1e-6), value_tolerance=1e-12,
                               derivative_tolerance=1e-5, reverse=False)
    print(f'  NumPy against JAX {report.value_error:.1e}, compiled {report.compiled_error:.1e}, forward derivative against '
          f'central differences {report.jvp_error:.1e} (by direction and step: {report.jvp_errors})')
    assert report.passed, report
    return

def check_unevaluated_demand():
    # a fuel demand JAX could not evaluate (NaN at one control point) gives NaN tank outputs, as any JAX function does,
    # so the mission solver can see the Jacobian is not finite; the tank solve is not attempted and does not raise
    import jax.numpy as jnp
    chemical_power, air_temperature, liquid_temperature, gross_volume = base_inputs()
    chemical_power    = chemical_power.copy()
    chemical_power[0] = np.nan
    values = np.asarray(tank_outputs(jnp.asarray(chemical_power), jnp.asarray(air_temperature), jnp.asarray(liquid_temperature),
                                     jnp.asarray(gross_volume)))
    assert np.all(np.isnan(values)), 'tank outputs on JAX are not NaN for a demand that is NaN'
    print('  a NaN fuel demand on JAX gives NaN tank outputs')
    return

def check_jacobian_in_one_call():
    # the mission solver takes the tank's Jacobian with jacfwd, which hands the host function every direction in one
    # call: each column must equal the derivative along that single direction
    import jax
    import jax.numpy as jnp
    chemical_power, air_temperature, liquid_temperature, gross_volume = [jnp.asarray(value) for value in base_inputs()]
    function = lambda power: tank_outputs(power, air_temperature, liquid_temperature, gross_volume)
    jacobian = np.asarray(jax.jacfwd(function)(chemical_power))
    for j in (0, 3, 7):
        direction = jnp.zeros_like(chemical_power).at[j].set(1.0)
        column    = np.asarray(jax.jvp(function, (chemical_power,), (direction,))[1])
        assert np.array_equal(jacobian[:, j], column), f'jacfwd column {j} differs from the derivative along that direction'
    print(f'  jacfwd over {chemical_power.size} directions equals the single-direction derivatives')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Tank
# ----------------------------------------------------------------------------------------------------------------------
def base_inputs(n_nodes=8):
    tank, state = build_case(RCAIDE.Library.Attributes.Propellants.Liquid_Hydrogen(), 20.0, 2.0e5, n_nodes, 2.0, 6.0, 2.0)
    conditions  = state.conditions
    return (np.array(conditions.energy.distributors['fuel_line'].outputs.power.chemical[:, 0]) * np.linspace(1.0, 1.4, n_nodes),
            np.array(conditions.freestream.temperature[:, 0]),
            np.array([conditions.energy.sources[tank.tag].fuel_temperature[0, 0]]),
            np.array([tank.volume_properties.gross_volume]))


def tightly_integrated_outputs(chemical_power, air_temperature, liquid_temperature, gross_volume):
    return tank_outputs(chemical_power, air_temperature, liquid_temperature, gross_volume, rtol=1e-11, atol=1e-13)


def tank_outputs(chemical_power, air_temperature, liquid_temperature, gross_volume, rtol=1e-8, atol=1e-10):
    xp          = array_namespace(chemical_power, air_temperature, liquid_temperature, gross_volume)
    tank, state = build_case(RCAIDE.Library.Attributes.Propellants.Liquid_Hydrogen(), 20.0, 2.0e5, len(chemical_power), 2.0, 6.0, 2.0)
    conditions  = state.conditions
    source      = conditions.energy.sources[tank.tag]
    conditions.energy.distributors['fuel_line'].outputs.power.chemical = xp.reshape(chemical_power, (-1, 1))
    conditions.freestream.temperature = xp.reshape(air_temperature, (-1, 1))
    source.fuel_temperature           = liquid_temperature[0] + 0. * xp.reshape(chemical_power, (-1, 1))
    tank.volume_properties.gross_volume = gross_volume[0]
    compute_cryogenic_tank_performance(tank, state, network=None, rtol=rtol, atol=atol)
    return xp.concatenate([xp.ravel(source.fuel_mass), xp.ravel(source.ullage_mass), xp.ravel(source.fuel_temperature),
                           xp.ravel(source.ullage_temperature), xp.ravel(source.pressure), xp.ravel(source.boil_off_flow_rate),
                           xp.ravel(source.mass_flow_rate)])


if __name__ == '__main__':
    main()
