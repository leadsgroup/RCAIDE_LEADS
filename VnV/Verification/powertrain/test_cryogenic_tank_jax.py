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
    # net mass flow out of the tank [kg/s] at the eight control points
    stored  = np.array(STORED_VALUES)
    values  = tank_outputs(*base_inputs())
    names   = ('liquid mass', 'ullage mass', 'liquid temperature', 'ullage temperature', 'pressure', 'boil-off rate', 'mass flow rate')
    for k, name in enumerate(names):
        print(f'    {name}: {[float(value) for value in values[8 * k:8 * (k + 1)]]}')
    error = np.max(np.abs(values - stored) / np.maximum(np.abs(stored), 1e-12))
    assert error < 1e-7, f'cryogenic tank outputs moved from their stored values by {error:.1e}'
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


STORED_VALUES = [871.4237879571887, 870.9641495142454, 869.2564546815186, 866.5030474509198, 863.2630018146554, 860.188843804164, 857.9567918268825, 857.1253408211526,
                 1.5210416585229118, 1.3695167002289654, 1.2696339537138492, 1.2735403659832203, 1.3092791766766165, 1.3589807316505114, 1.4029212619257794, 1.419487515199688,
                 19.999999999999996, 20.055754955066625, 20.224316836809635, 20.393154747957304, 20.507317584220175, 20.57859575200694, 20.626023139261573, 20.642897071871406,
                 20.842806948072354, 22.609192584308527, 23.632698675555893, 23.71469932556562, 23.73079670320127, 23.771045157167528, 23.805952302474658, 23.816389515272277,
                 119920.37072277922, 120401.25451988095, 119179.30032707387, 119405.74707514569, 119958.4888389768, 121081.22090448347, 122431.66731757492, 122905.62075011406,
                 -0.0005672749538771042, -0.0002678320552956182, -2.1065815013569636e-05, 1.5546217951632087e-05, 2.776147325307873e-05, 4.1760007419231414e-05, 4.579605694185539e-05, 4.723137154427356e-05,
                 0.0016666666677681745, 0.0017619047631082575, 0.00185714285840575, 0.0019523809536430815, 0.002047619048856141, 0.0021428571440674665, 0.0022380952392896157, 0.0023333333345214803]


if __name__ == '__main__':
    main()
