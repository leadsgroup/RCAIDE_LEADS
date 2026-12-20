# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/compute_limit_load_response.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core                                                                    import Data
from RCAIDE.Library.Mission.Solver.compiled_residual                                          import collect_inputs, read_input, write_input
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution   import generate_vortex_distribution, vehicle_lattice_layouts
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.assign_component_masses    import assign_component_masses
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.converge_aeroelastic       import converge_aeroelastic_jax
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing            import discretize_wing, wing_structure_layout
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
    references   where each float entry of the vehicle is held, as collect_inputs gives them
    values       the entries now, as float arrays, in the order of references
    structure    everything of the vehicle that is not a float; two vehicles with the same structure have the same
                 references in the same order
    """
    references, static = [], []
    collect_inputs(vehicle, 'vehicle', references, static, set())
    values = [np.asarray(read_input(reference), dtype=float) for reference in references]
    return references, values, tuple(static)


# ----------------------------------------------------------------------------------------------------------------------
#  compute_limit_load_response
# ----------------------------------------------------------------------------------------------------------------------
def compute_limit_load_response(values, references, analyses, load_cases, wing_tag='main_wing', tolerance=1e-8, maximum_iterations=200):
    """The wing structure at each limit-load case, on JAX: the exact flexible wing (vortex lattice and beams converged
    together) at the angle of attack at which the wing carries the lift of the case.

    The function can be compiled with jax.jit as a function of values and differentiated. Every float of the vehicle
    is an input, so the lattice and the beams follow a change of the planform as they follow a change of the gauges.
    The cases are run by jax.vmap over one traced case.

    Assumptions:
    The wing carries the whole lift of the case; the tail load that balances the aircraft is not included
    The control surfaces are not deflected
    The tanks that hold one fuel hold the same mass of it in a case (as in size_wingbox_to_limit_loads)
    The iteration starts at an angle of attack of 0.05 rad with the sign of the load factor

    Source:
    N/A

    Inputs:
    values               the floats of the vehicle, in the order of references (limit_load_inputs)
    references           where each of them is held in analyses.vehicle (limit_load_inputs)
    analyses             analyses of the vehicle, with aerodynamics (vortex lattice) and aerostructures (beams)
    load_cases           list of load cases (compute_maneuver_load_cases)
    wing_tag             tag of the wing that carries the lift and whose response is returned
    tolerance            largest change of deflection over span in one pass at which a case is converged
    maximum_iterations   pass limit of a case

    Outputs:
    response.utilization           smooth aggregate of load over allowable of the wing, at each case   (n_cases,)
    response.largest_utilization   largest load over allowable of the wing                              (n_cases,)
    response.tip_deflection        vertical deflection of the wing tip [m]                              (n_cases,)
    response.angle_of_attack       angle of attack at which the wing carries the lift [rad]             (n_cases,)
    response.lift_error            wing lift coefficient less that of the case                          (n_cases,)
    response.change                change of deflection over span in one more pass                      (n_cases,)
    """
    import jax

    case_values, fuel_tags, fuel_values = limit_load_case_arrays(analyses, load_cases)

    def one_case(case, fuel):
        return limit_load_case(values, references, analyses, wing_tag, case, fuel_tags, fuel, tolerance, maximum_iterations)

    outputs                      = jax.vmap(one_case)(case_values, fuel_values)
    response                     = Data()
    response.utilization         = outputs[:, 0]
    response.largest_utilization = outputs[:, 1]
    response.tip_deflection      = outputs[:, 2]
    response.angle_of_attack     = outputs[:, 3]
    response.lift_error          = outputs[:, 4]
    response.change              = outputs[:, 5]
    return response


# ----------------------------------------------------------------------------------------------------------------------
#  compute_limit_load_gradients
# ----------------------------------------------------------------------------------------------------------------------
def compute_limit_load_gradients(values, references, analyses, load_cases, wing_tag='main_wing', tolerance=1e-8, maximum_iterations=200):
    """Gradients of the utilization and of the tip deflection of compute_limit_load_response with respect to every
    float of the vehicle, in reverse mode: each case is solved once and pulled back once for each of its two outputs,
    so the cost does not grow with the number of floats.

    Assumptions:
    Those of compute_limit_load_response

    Source:
    N/A

    Inputs:
    as compute_limit_load_response

    Outputs:
    utilization_gradients      for each entry of values, d(utilization of each case)/d(entry)      (n_cases, shape of the entry)
    tip_deflection_gradients   for each entry of values, d(tip deflection of each case)/d(entry)   (n_cases, shape of the entry)
    """
    import jax
    import jax.numpy as jnp

    case_values, fuel_tags, fuel_values = limit_load_case_arrays(analyses, load_cases)

    def case_gradients(case, fuel):
        def utilization_and_tip_deflection(vehicle_values):
            return limit_load_case(vehicle_values, references, analyses, wing_tag, case, fuel_tags, fuel, tolerance, maximum_iterations)[jnp.array([0, 2])]
        outputs, pullback = jax.vjp(utilization_and_tip_deflection, values)
        return jax.vmap(pullback)(jnp.eye(2))[0]

    both = jax.vmap(case_gradients)(case_values, fuel_values)
    return [gradient[:, 0] for gradient in both], [gradient[:, 1] for gradient in both]


# ----------------------------------------------------------------------------------------------------------------------
#  limit_load_case_arrays
# ----------------------------------------------------------------------------------------------------------------------
def limit_load_case_arrays(analyses, load_cases):
    """The load cases as arrays with one row for each case.

    Outputs:
    case_values   Mach number, dynamic pressure [Pa], density [kg/m^3], gravity [m/s^2], load factor, mass [kg]   (n_cases, 6)
    fuel_tags     tags of the fuels held by the tanks of the wings
    fuel_values   mass of each fuel in each of its tanks [kg]                                                     (n_cases, n_fuels)
    """
    vehicle  = analyses.vehicle
    settings = analyses.aerostructures.settings

    # the tanks of each fuel, found on the vehicle as it is
    tanks_of_fuel = {}
    for wing in vehicle.wings.values():
        if wing.vertical:
            continue
        masses = assign_component_masses(vehicle, wing, discretize_wing(wing, settings.discretization))
        for fuel_tag, tank_tag in [(entry[1], entry[4]) for entry in masses.fuel_points] + [(entry[0], entry[4]) for entry in masses.fuel_spread]:
            tanks_of_fuel.setdefault(fuel_tag, []).append(tank_tag)
    fuel_tags = list(tanks_of_fuel.keys())

    case_values = np.zeros((len(load_cases), 6))
    fuel_values = np.zeros((len(load_cases), len(fuel_tags)))
    for c, case in enumerate(load_cases):
        if len(case.control_surface_deflections) > 0:
            raise ValueError(f"load case '{case.tag}': control surface deflections are not carried by compute_limit_load_response")
        case_values[c] = [case.mach_number, case.dynamic_pressure, case.density, case.gravity, case.load_factor, case.mass]
        for f, fuel_tag in enumerate(fuel_tags):
            tank_masses = [case.fuel_masses.get(tank_tag, 0.0) for tank_tag in tanks_of_fuel[fuel_tag]]
            if max(tank_masses) - min(tank_masses) > 1e-9 * max(max(tank_masses), 1.0):
                raise ValueError(f"load case '{case.tag}': the tanks that hold '{fuel_tag}' are given different fuel masses, which the "
                                 'coupled iteration cannot hold. Give them the same mass.')
            fuel_values[c, f] = tank_masses[0]
    return case_values, fuel_tags, fuel_values


# ----------------------------------------------------------------------------------------------------------------------
#  limit_load_case
# ----------------------------------------------------------------------------------------------------------------------
def limit_load_case(values, references, analyses, wing_tag, case, fuel_tags, fuel, tolerance, maximum_iterations):
    """One limit-load case on JAX, with the vehicle holding values while the case is traced and its own numbers
    afterwards. Returns the utilization, the largest utilization, the tip deflection [m], the angle of attack [rad],
    the lift error and the change of deflection over span in one more pass, stacked.

    case: Mach number, dynamic pressure, density, gravity, load factor, mass; fuel: mass of each fuel of fuel_tags
    """
    import jax.numpy as jnp

    vehicle         = analyses.vehicle
    aerodynamics    = analyses.aerodynamics
    aerostructures  = analyses.aerostructures
    settings        = aerostructures.settings

    # what fixes the structure of the lattice and of the beams, found on the vehicle's own numbers
    lattice_layouts                  = vehicle_lattice_layouts(vehicle, aerodynamics.settings)
    aerostructures.structure_layouts = {wing.tag: wing_structure_layout(vehicle, wing, settings.discretization) for wing in vehicle.wings if not wing.vertical}
    vehicle_values                   = [np.asarray(read_input(reference), dtype=float) for reference in references]
    load_factor_before               = settings.load_factor

    mach, dynamic_pressure, density, gravity, load_factor, mass = case
    try:
        for reference, value in zip(references, values):
            write_input(reference, value)
        settings.load_factor = load_factor

        conditions                                 = aerodynamic_conditions(0.0, 0.0)
        conditions.freestream.mach_number          = jnp.reshape(mach, (1, 1))
        conditions.freestream.velocity             = jnp.reshape(mach * 340.0, (1, 1))   # the loads follow the dynamic pressure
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
        return jnp.stack((response.utilization[0, 0], response.largest_utilization[0, 0], response.deflection[0, -1, 2], alpha, wing_lift - lift_coefficient, change))
    finally:
        settings.load_factor = load_factor_before
        for reference, value in zip(references, vehicle_values):
            write_input(reference, value if value.ndim else float(value))
