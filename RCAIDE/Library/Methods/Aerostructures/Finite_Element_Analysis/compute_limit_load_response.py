# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_limit_load_response.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core                                                                    import Data, array_namespace
from RCAIDE.Library.Mission.Solver.compiled_residual                                          import collect_inputs, read_input, write_input, path_steps, value_at_steps
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution   import generate_vortex_distribution, vehicle_lattice_layouts
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.assign_component_masses    import assign_component_masses
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.converge_aeroelastic       import converge_aeroelastic_jax
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing            import discretize_wing, vehicle_structure_layouts
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.static_aeroelastic_model   import aerodynamic_conditions

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  limit_load_inputs
# ----------------------------------------------------------------------------------------------------------------------
def limit_load_inputs(vehicle):
    """Every float of a vehicle, as the inputs of compute_limit_load_response.

    Assumptions:
    N/A

    Source:
    N/A

    Inputs:
    vehicle      vehicle, set up (geometry_preprocess_routine)

    Outputs:
    values       the float entries of the vehicle now, as float arrays
    structure    everything of the vehicle that is not a float; two vehicles with the same structure have the same
                 entries in the same order
    paths        path of each entry from the vehicle (limit_load_inputs_at)
    """
    references, static = [], []
    collect_inputs(vehicle, 'vehicle', references, static, set())
    values = [np.asarray(read_input(reference), dtype=float) for reference in references]
    paths  = [path for container, key, kind, path in references]
    return values, tuple(static), paths


def limit_load_inputs_at(vehicle, paths):
    """The entries of limit_load_inputs read by their paths from a vehicle with the structure of the one the paths
    are of, as float arrays of the values it holds: NumPy or JAX."""
    values = []
    for path in paths:
        value = value_at_steps({'vehicle': vehicle}, path_steps(path))
        if value is None:
            raise ValueError(f'limit loads: {path} is not on the vehicle')
        values.append(array_namespace(value).asarray(value, dtype=float))
    return values


# ----------------------------------------------------------------------------------------------------------------------
#  compute_limit_load_response
# ----------------------------------------------------------------------------------------------------------------------
def compute_limit_load_response(values, case_values, fuel_values, analyses, fuel_tags, wing_tag='main_wing', tolerance=1e-8, maximum_iterations=200):
    """The wing structure at each limit-load case, on JAX: the exact flexible wing (vortex lattice and beams converged
    together) at the angle of attack at which the wing carries the lift of the case. It can be compiled with jax.jit
    and differentiated with respect to values, case_values and fuel_values.

    Assumptions:
    The wing carries the whole lift of the case; the tail load that balances the aircraft is not included
    The control surfaces are not deflected
    The tanks that hold one fuel hold the same mass of it in a case (as in size_wingbox_to_limit_loads)
    The iteration starts at an angle of attack of 0.05 rad with the sign of the load factor

    Source:
    N/A

    Inputs:
    values               the floats of the vehicle (limit_load_inputs), of analyses.vehicle or of a vehicle with its structure
    case_values          Mach number, dynamic pressure, density, gravity, load factor and mass of each case (limit_load_case_arrays)
    fuel_values          mass of each fuel in each of its tanks at each case (limit_load_case_arrays)
    analyses             analyses of the vehicle, with aerodynamics (vortex lattice) and aerostructures (beams); the
                         vehicle is in the configuration and has the geometry of the cases
    fuel_tags            tags of the fuels of fuel_values (limit_load_case_arrays)
    wing_tag             tag of the wing that carries the lift and whose response is returned
    tolerance            largest change of deflection over span in one pass at which a case is converged
    maximum_iterations   pass limit of a case

    Outputs (jax.jit cannot return a Data, so a compiled function returns the arrays it needs):
    response.utilization           smooth aggregate of load over allowable of the wing, at each case   (n_cases,)
    response.largest_utilization   largest load over allowable of the wing                              (n_cases,)
    response.tip_deflection        vertical deflection of the wing tip [m]                              (n_cases,)
    response.angle_of_attack       angle of attack at which the wing carries the lift [rad]             (n_cases,)
    response.lift_error            wing lift coefficient less that of the case                          (n_cases,)
    response.change                change of deflection over span in one more pass                      (n_cases,)
    """
    import jax

    def one_case(case, fuel):
        return limit_load_case(values, analyses, wing_tag, case, fuel_tags, fuel, tolerance, maximum_iterations)

    utilization, largest_utilization, tip_deflection, angle_of_attack, lift_error, change = jax.vmap(one_case)(case_values, fuel_values)
    response                     = Data()
    response.utilization         = utilization
    response.largest_utilization = largest_utilization
    response.tip_deflection      = tip_deflection
    response.angle_of_attack     = angle_of_attack
    response.lift_error          = lift_error
    response.change              = change
    return response


# ----------------------------------------------------------------------------------------------------------------------
#  compute_limit_load_gradients
# ----------------------------------------------------------------------------------------------------------------------
def compute_limit_load_gradients(values, case_values, fuel_values, analyses, fuel_tags, wing_tag='main_wing', tolerance=1e-8, maximum_iterations=200):
    """Gradients of the utilization and of the tip deflection of compute_limit_load_response with respect to every
    float of the vehicle and to the numbers of each case, in reverse mode.

    Assumptions:
    Those of compute_limit_load_response

    Source:
    N/A

    Inputs:
    as compute_limit_load_response

    Outputs:
    utilization_gradients, tip_deflection_gradients, each a tuple of
      for each entry of values, d(output of each case)/d(entry)        (n_cases, shape of the entry)
      d(output of each case)/d(case_values of that case)               (n_cases, 6)
      d(output of each case)/d(fuel_values of that case)               (n_cases, n_fuels)
    """
    import jax
    import jax.numpy as jnp

    def case_gradients(case, fuel):
        def utilization_and_tip_deflection(vehicle_values, case_row, fuel_row):
            result = limit_load_case(vehicle_values, analyses, wing_tag, case_row, fuel_tags, fuel_row, tolerance, maximum_iterations)
            return jnp.stack((result[0], result[2]))

        # the case is solved once and its two outputs are pulled back together
        outputs, pullback = jax.vjp(utilization_and_tip_deflection, values, case, fuel)
        return jax.vmap(pullback)(jnp.eye(2))

    # first axis the case, second axis the output: 0 utilization, 1 tip deflection
    vehicle_gradients, case_gradient, fuel_gradient = jax.vmap(case_gradients)(case_values, fuel_values)
    utilization_vehicle_gradients    = []
    tip_deflection_vehicle_gradients = []
    for entry in vehicle_gradients:
        utilization_vehicle_gradients.append(entry[:, 0])
        tip_deflection_vehicle_gradients.append(entry[:, 1])
    utilization_gradients    = (utilization_vehicle_gradients, case_gradient[:, 0], fuel_gradient[:, 0])
    tip_deflection_gradients = (tip_deflection_vehicle_gradients, case_gradient[:, 1], fuel_gradient[:, 1])
    return utilization_gradients, tip_deflection_gradients


# ----------------------------------------------------------------------------------------------------------------------
#  limit_load_case_arrays
# ----------------------------------------------------------------------------------------------------------------------
def wing_fuel_tanks(analyses):
    """{fuel tag: tags of the tanks of the wings that hold it}, found on the vehicle of analyses as it is."""
    vehicle  = analyses.vehicle
    settings = analyses.aerostructures.settings
    tanks_of_fuel = {}
    for wing in vehicle.wings.values():
        if wing.vertical:
            continue
        masses = assign_component_masses(vehicle, wing, discretize_wing(wing, settings.discretization, elements_by_segment=settings.discretization_by_segment))
        for point, fuel_tag, tank_mass, share, tank_tag in masses.fuel_points:
            if fuel_tag not in tanks_of_fuel:
                tanks_of_fuel[fuel_tag] = []
            tanks_of_fuel[fuel_tag].append(tank_tag)
        for fuel_tag, tank_mass, share, element_fraction, tank_tag in masses.fuel_spread:
            if fuel_tag not in tanks_of_fuel:
                tanks_of_fuel[fuel_tag] = []
            tanks_of_fuel[fuel_tag].append(tank_tag)
    return tanks_of_fuel


def limit_load_case_arrays(analyses, load_cases, tanks_of_fuel=None):
    """The load cases as arrays with one row for each case, as compute_limit_load_response takes them.

    Assumptions:
    N/A

    Source:
    N/A

    Inputs:
    analyses        analyses of the vehicle, with aerostructures
    load_cases      list of load cases (compute_maneuver_load_cases); their numbers can be JAX values
    tanks_of_fuel   wing_fuel_tanks of the vehicle; None finds them here

    Outputs:
    case_values   Mach number, dynamic pressure [Pa], density [kg/m^3], gravity [m/s^2], load factor, mass [kg]   (n_cases, 6)
    fuel_tags     tags of the fuels held by the tanks of the wings
    fuel_values   mass of each fuel in each of its tanks [kg]                                                     (n_cases, n_fuels)
    """
    if tanks_of_fuel is None:
        tanks_of_fuel = wing_fuel_tanks(analyses)
    fuel_tags = list(tanks_of_fuel.keys())

    case_rows, fuel_rows = [], []
    for case in load_cases:
        case_rows.append([case.mach_number, case.dynamic_pressure, case.density, case.gravity, case.load_factor, case.mass])
        fuel_row = []
        for fuel_tag in fuel_tags:
            tank_masses = [case.fuel_masses.get(tank_tag, 0.0) for tank_tag in tanks_of_fuel[fuel_tag]]
            if array_namespace(*tank_masses) is np and max(tank_masses) - min(tank_masses) > 1e-9 * max(max(tank_masses), 1.0):
                raise ValueError(f"load case '{case.tag}': the tanks that hold '{fuel_tag}' are given different fuel masses, which the "
                                 'coupled iteration cannot hold. Give them the same mass.')
            fuel_row.append(tank_masses[0])
        fuel_rows.append(fuel_row)
    xp          = array_namespace(*[value for row in case_rows + fuel_rows for value in row])
    case_values = xp.reshape(xp.asarray(case_rows, dtype=float), (len(load_cases), 6))
    fuel_values = xp.reshape(xp.asarray(fuel_rows, dtype=float), (len(load_cases), len(fuel_tags)))
    return case_values, fuel_tags, fuel_values


# ----------------------------------------------------------------------------------------------------------------------
#  limit_load_case
# ----------------------------------------------------------------------------------------------------------------------
def limit_load_case(values, analyses, wing_tag, case, fuel_tags, fuel, tolerance, maximum_iterations):
    """One limit-load case on JAX, with the vehicle holding values while the case is traced and its own numbers
    afterwards. Returns the utilization, the largest utilization, the tip deflection [m], the angle of attack [rad],
    the lift error and the change of deflection over span in one more pass.

    case: Mach number, dynamic pressure, density, gravity, load factor, mass; fuel: mass of each fuel of fuel_tags
    """
    import jax.numpy as jnp

    vehicle         = analyses.vehicle
    aerodynamics    = analyses.aerodynamics
    aerostructures  = analyses.aerostructures
    settings        = aerostructures.settings

    # the layouts of the lattice and of the beams, from the vehicle's own numbers
    lattice_layouts                  = vehicle_lattice_layouts(vehicle, aerodynamics.settings)
    aerostructures.structure_layouts = vehicle_structure_layouts(vehicle, settings.discretization, settings.discretization_by_segment)

    # where the vehicle holds its floats now, and what they are
    references, static               = [], []
    collect_inputs(vehicle, 'vehicle', references, static, set())
    vehicle_values                   = []
    for reference in references:
        vehicle_values.append(read_input(reference))
    load_factor_before               = settings.load_factor

    mach, dynamic_pressure, density, gravity, load_factor, mass = case
    try:
        # the vehicle holds the values of this call while the case is traced
        for i in range(len(references)):
            write_input(references[i], values[i])
        settings.load_factor = load_factor

        conditions                                 = aerodynamic_conditions(0.0, 0.0)
        conditions.freestream.mach_number          = jnp.reshape(mach, (1, 1))
        conditions.freestream.velocity             = jnp.reshape(jnp.sqrt(2 * dynamic_pressure / density), (1, 1))
        conditions.freestream.dynamic_pressure     = jnp.reshape(dynamic_pressure, (1, 1))
        conditions.freestream.density              = jnp.reshape(density, (1, 1))
        conditions.freestream.gravity              = jnp.reshape(gravity, (1, 1))
        conditions.aerodynamics.angles.alpha       = jnp.reshape(0.05 * jnp.sign(load_factor), (1, 1))
        conditions.aerostructures                  = Data()
        conditions.control_surfaces                = Data()
        conditions.weights                         = Data(components=Data(mass=Data()))
        for f, fuel_tag in enumerate(fuel_tags):
            conditions.weights.components.mass[fuel_tag] = jnp.reshape(fuel[f], (1, 1))

        jig_lattice      = generate_vortex_distribution(conditions, aerodynamics.settings, vehicle, lattice_layouts)
        lift_coefficient = load_factor * mass * gravity / (dynamic_pressure * vehicle.reference_area)
        lattice, structure, alpha, change = converge_aeroelastic_jax(conditions, aerodynamics.settings, vehicle, aerostructures, jig_lattice, tolerance, maximum_iterations,
                                                                    lift_coefficient=lift_coefficient, lifting_wing_tag=wing_tag)
        wing       = vehicle.wings[wing_tag]
        wing_lift  = lattice.CLift_wings[wing_tag][0, 0] * wing.areas.reference / vehicle.reference_area
        response   = structure[wing_tag]
        utilization         = response.utilization[0, 0]
        largest_utilization = response.largest_utilization[0, 0]
        tip_deflection      = response.deflection[0, -1, 2]
        lift_error          = wing_lift - lift_coefficient
        return utilization, largest_utilization, tip_deflection, alpha, lift_error, change
    finally:
        # the vehicle gets its own numbers back
        settings.load_factor = load_factor_before
        for i in range(len(references)):
            write_input(references[i], vehicle_values[i])
