# VnV/Verification/analysis_weights/test_update_moments_of_inertia.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Data
from RCAIDE.Library.Methods.Mass_Properties.Moment_of_Inertia.update_moments_of_inertia import update_fuel_tank_moment_of_inertia

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The moment of inertia of the fuel in a tank about the vehicle's center of gravity, at each control point of a
    # segment: the fuel's own tensor plus the parallel axis term m (|s|^2 E - s s^T), with s the arm from the fuel to
    # the center of gravity at that control point (Goldstein, Classical Mechanics, 3rd ed., Eq. 5.21 with Sec. 5.3
    # for the displaced axes). As fuel burns the center of gravity moves, so the arm differs from point to point.
    # Checked against the tensor of a point mass written out from its definition, and that the tensor is symmetric.
    check_against_definition()
    check_stored_values()
    print('test_update_moments_of_inertia passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_against_definition():
    mass, center_of_gravity = base_inputs()
    tensor = np.reshape(fuel_tensor(mass, center_of_gravity), (len(mass), 3, 3))
    fuel_center, own_tensor = fuel_properties()
    for i in range(len(mass)):
        arm      = center_of_gravity[i] - fuel_center
        expected = mass[i] * (own_tensor + np.dot(arm, arm) * np.eye(3) - np.outer(arm, arm))
        assert np.allclose(tensor[i], expected, rtol=1e-12, atol=1e-9), f"control point {i}: {tensor[i]} against {expected} from the definition"
        assert np.allclose(tensor[i], tensor[i].T, rtol=1e-12, atol=1e-9), f"control point {i}: the tensor is not symmetric, {tensor[i]}"
    print('  the fuel tensor equals the parallel axis theorem at every control point and is symmetric')
    return


def check_stored_values():
    # Ixx, Ixy, Ixz, Iyx, Iyy, Iyz, Izx, Izy, Izz [kg m^2] at the three control points
    stored = np.array([[43.000000000000014, -20.0, -30.0, -20.0, 129.0, -6.0, -30.0, -6.0, 124.0],
                       [34.39999999999999, -24.000000000000004, -36.0, -24.000000000000004, 203.2, -4.8, -36.0, -4.8, 199.2],
                       [30.00000000000001, -24.0, -48.0, -24.0, 261.6, -4.800000000000001, -48.0, -4.800000000000001, 254.4]])
    values = np.reshape(fuel_tensor(*base_inputs()), (3, 9))
    error  = np.max(np.abs(values - stored) / np.maximum(np.abs(stored), 1.))
    print(f'  fuel tensor by control point: {values.tolist()}')
    assert error < 1e-10, f'fuel tensor moved from its stored values by {error:.1e}'
    return


# ----------------------------------------------------------------------------------------------------------------------
#  Fuel tank and state
# ----------------------------------------------------------------------------------------------------------------------
def base_inputs():
    # fuel mass [kg] and vehicle center of gravity [m] at three control points
    return np.array([100., 80., 60.]), np.array([[11.0, 0.2, 0.3], [11.5, 0.2, 0.3], [12.0, 0.2, 0.4]])


def fuel_properties():
    # center of the fuel [m] and its own tensor per unit mass [m^2]
    return np.array([10., 0., 0.]), np.diag([0.3, 0.2, 0.2])


def fuel_tensor(mass, center_of_gravity):
    fuel_center, own_tensor = fuel_properties()

    fuel_tank          = RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank()
    fuel_tank.fuel     = RCAIDE.Library.Attributes.Propellants.Jet_A1()
    fuel_tank.fuel.tag = 'fuel'
    fuel_tank.fuel.origin                            = [[0., 0., 0.]]
    fuel_tank.fuel.mass_properties.center_of_gravity = [list(fuel_center)]
    fuel_tank.fuel.mass_properties.moments_of_inertia.non_dimensional_tensor = own_tensor

    names = ('moments_of_inertia_Ixx', 'moments_of_inertia_Ixy', 'moments_of_inertia_Ixz', 'moments_of_inertia_Iyx', 'moments_of_inertia_Iyy',
             'moments_of_inertia_Iyz', 'moments_of_inertia_Izx', 'moments_of_inertia_Izy', 'moments_of_inertia_Izz')
    state      = Data()
    state.numerics   = Data(number_of_control_points=len(mass))
    state.conditions = Data(weights=Data(vehicle=Data(global_center_of_gravity=center_of_gravity),
                                         components=Data(mass=Data(fuel=np.reshape(mass, (-1, 1))), global_center_of_gravity=Data())))
    for name in names:
        state.conditions.weights.components[name] = Data(fuel=np.zeros((len(mass), 1)))

    update_fuel_tank_moment_of_inertia(fuel_tank, state)
    return np.concatenate([state.conditions.weights.components[name].fuel for name in names], axis=1)


if __name__ == '__main__':
    main()
