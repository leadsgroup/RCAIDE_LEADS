# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/converge_aeroelastic.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core                                                    import Data, array_namespace
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM            import VLM
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.FEA        import FEA
from RCAIDE.Library.Methods.Aerostructures.Finite_Element_Analysis.discretize_wing import deform_vortex_distribution
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution import generate_vortex_distribution

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  converge_aeroelastic
# ----------------------------------------------------------------------------------------------------------------------
def converge_aeroelastic(conditions, settings, vehicle, aerostructural_analyses, jig_vd, tol, max_iter, initial_structural_results=None):
    """Iterates the VLM and FEA at one angle of attack and Mach number until the deflection converges.

    The iteration is a fixed point: the lattice is solved on the mesh moved with the beams, the beams under the
    loads of that lattice, until the deflection stops changing. Its solution does not depend on where it starts, so
    it may start from the deformed shape of a nearby condition (initial_structural_results), which takes fewer
    iterations than starting from the rigid wing.

    Assumptions:
    The starting solve is not part of the history

    Source:
    N/A

    Inputs:
    conditions               flight conditions of one case                 [-]
    settings                 VLM settings                                  [-]
    vehicle                  vehicle                                       [-]
    aerostructural_analyses  aerostructures analysis                       [-]
    jig_vd                   vortex distribution of the undeformed wing    [-]
    tol, max_iter            convergence tolerance and iteration limit     [-]
    initial_structural_results  FEA results of a nearby condition to start from, or None to start from the rigid wing

    Outputs:
    VLM_results              converged VLM results
    structural_results       converged FEA results, keyed by wing tag
    history                  largest deflection change over span at each iteration [-]
    """
    span = vehicle.reference_span

    # FEA returns conditions.aerostructures itself, so each result is copied to keep the previous iterate
    if initial_structural_results is None:
        VLM_results    = VLM(conditions, settings, vehicle, VD=jig_vd)
    else:
        VLM_results    = VLM(conditions, settings, vehicle, VD=deform_vortex_distribution(jig_vd, vehicle, initial_structural_results, ti=0))
    structural_results = Data(FEA(conditions, VLM_results, VLM_results.VD,
                                   aerostructural_analyses.settings, vehicle))

    history = []
    for it in range(max_iter):
        VD_deformed             = deform_vortex_distribution(jig_vd, vehicle, structural_results, ti=0)
        VLM_results_new         = VLM(conditions, settings, vehicle, VD=VD_deformed)
        structural_results_new  = Data(FEA(conditions, VLM_results_new, VLM_results_new.VD,
                                            aerostructural_analyses.settings, vehicle))

        delta = 0.0
        for wing_tag in structural_results_new.keys():
            d_old = structural_results[wing_tag].deflection
            d_new = structural_results_new[wing_tag].deflection
            delta = max(delta, float(np.max(np.abs(d_new - d_old))) / span)
        history.append(delta)

        VLM_results, structural_results = VLM_results_new, structural_results_new
        if delta < tol:
            break

    return VLM_results, structural_results, np.array(history)


# ----------------------------------------------------------------------------------------------------------------------
#  converge_aeroelastic_jax
# ----------------------------------------------------------------------------------------------------------------------
def converge_aeroelastic_jax(conditions, settings, vehicle, aerostructural_analyses, jig_vd, tol, max_iter, lift_coefficient=None,
                             lifting_wing_tag='main_wing'):
    """The converged lattice and beams of converge_aeroelastic on JAX, at the angle of attack of the conditions or at
    the angle of attack at which one wing carries a given lift. The state is the deflection and rotation of every
    beam node and the angle of attack, and the solution is the state that one pass returns unchanged.

    Assumptions:
    The coupled iteration converges
    With a lift coefficient given, the angle of attack of the conditions is where the iteration starts
    The derivatives are those of the converged equation, not of the iterations (implicit function theorem)
    The lift-curve slope that moves the angle of attack is taken over a step of 0.01 rad (a choice; it sets how fast
    the angle moves, not where it ends)

    Source:
    N/A

    Inputs:
    conditions               flight conditions of one case; its values may be JAX values
    settings                 VLM settings
    vehicle                  vehicle; its values may be JAX values
    aerostructural_analyses  aerostructures analysis
    jig_vd                   vortex distribution of the undeformed wing
    tol, max_iter            convergence tolerance and iteration limit
    lift_coefficient         lift coefficient the wing carries, on the vehicle's reference area, or None to hold the
                             angle of attack of the conditions
    lifting_wing_tag         tag of the wing that carries lift_coefficient

    Outputs:
    VLM_results              converged VLM results
    structural_results       converged FEA results, keyed by wing tag
    alpha                    angle of attack of the converged state [rad]
    delta                    change of deflection over span (and of the angle of attack) in one more pass at the
                             returned state [-]
    """
    import jax
    import jax.numpy as jnp

    span               = vehicle.reference_span
    structure_settings = aerostructural_analyses.settings
    structure_layouts  = aerostructural_analyses.structure_layouts
    start_alpha        = jnp.reshape(jnp.asarray(conditions.aerodynamics.angles.alpha), ())

    # the rigid wing gives the beam nodes and the size of the state
    rigid_conditions = conditions_at_angle_of_attack(conditions, start_alpha)
    rigid_lattice    = VLM(rigid_conditions, settings, vehicle, VD=jig_vd)
    rigid_structure  = Data(FEA(rigid_conditions, rigid_lattice, rigid_lattice.VD, structure_settings, vehicle, structure_layouts))
    start_state      = pack_state(rigid_structure, start_alpha)

    # lift-curve slope of the rigid wing, held constant in the derivatives
    if lift_coefficient is not None:
        angle_step    = 0.01
        moved_lattice = VLM(conditions_at_angle_of_attack(conditions, start_alpha + angle_step), settings, vehicle, VD=jig_vd)
        rigid_lift    = wing_lift_coefficient(rigid_lattice, vehicle, lifting_wing_tag)
        moved_lift    = wing_lift_coefficient(moved_lattice, vehicle, lifting_wing_tag)
        slope         = jax.lax.stop_gradient((moved_lift - rigid_lift) / angle_step)

    def one_pass(state):
        # the lattice on the mesh moved by the state, then the beams under its loads
        structure, alpha = unpack_state(state, rigid_structure)
        pass_conditions  = conditions_at_angle_of_attack(conditions, alpha)
        lattice          = VLM(pass_conditions, settings, vehicle, VD=deform_vortex_distribution(jig_vd, vehicle, structure, ti=0))
        new_structure    = Data(FEA(pass_conditions, lattice, lattice.VD, structure_settings, vehicle, structure_layouts))
        if lift_coefficient is None:
            new_alpha = start_alpha   # the angle of attack is held
        else:
            # the angle of attack moves by the lift still missing over the lift-curve slope
            new_alpha = alpha + (lift_coefficient - wing_lift_coefficient(lattice, vehicle, lifting_wing_tag)) / slope
        return lattice, new_structure, new_alpha

    # the four functions jax.lax.custom_root takes: the residual, its solve, and the solve of its linear system
    def residual(state):
        lattice, structure, alpha = one_pass(state)
        return pack_state(structure, alpha) - state

    def solve(function, guess):
        def next_state(state):
            return function(state) + state
        return accelerated_fixed_point(next_state, guess, tol * span, max_iter)

    def linear_solve(operator, right_hand_side):
        # operator(x) = (J - I) x = y, with J the derivative of one pass, is the fixed point x = operator(x) + x - y
        def next_solution(x):
            return operator(x) + x - right_hand_side
        # the floor keeps a zero right-hand side, already solved, from iterating to the limit
        scale = jnp.maximum(jnp.max(jnp.abs(right_hand_side)), 1e-300)
        return accelerated_fixed_point(next_solution, -right_hand_side, tol * scale, max_iter)

    def tangent_solve(linearized_residual, right_hand_side):
        return jax.lax.custom_linear_solve(linearized_residual, right_hand_side, linear_solve, transpose_solve=linear_solve)

    state                                  = jax.lax.custom_root(residual, start_state, solve, tangent_solve)
    VLM_results, structural_results, alpha = one_pass(state)
    delta                                  = jnp.max(jnp.abs(pack_state(structural_results, alpha) - state)) / span
    return VLM_results, structural_results, state[-1], delta


def conditions_at_angle_of_attack(conditions, alpha):
    """A copy of the conditions of one case at another angle of attack, with its own aerostructures to write into."""
    import jax.numpy as jnp

    local                           = Data(conditions)
    local.aerodynamics              = Data(conditions.aerodynamics)
    local.aerodynamics.angles       = Data(conditions.aerodynamics.angles)
    local.aerodynamics.angles.alpha = jnp.reshape(alpha, (1, 1))
    local.aerostructures            = Data()
    return local


def wing_lift_coefficient(lattice, vehicle, wing_tag):
    """Lift coefficient of one wing in a lattice solution of one case, on the vehicle's reference area."""
    wing = vehicle.wings[wing_tag]
    return lattice.CLift_wings[wing_tag][0, 0] * wing.areas.reference / vehicle.reference_area


def pack_state(structure, alpha):
    """The state of the coupled iteration as one vector: the deflection and rotation of the nodes of each wing, then
    the angle of attack."""
    import jax.numpy as jnp

    parts = []
    for tag in structure.keys():
        parts.append(jnp.ravel(structure[tag].deflection))
        parts.append(jnp.ravel(structure[tag].rotation))
    parts.append(jnp.reshape(alpha, (1,)))
    return jnp.concatenate(parts)


def unpack_state(state, rigid_structure):
    """The beam results by wing tag and the angle of attack held by a state vector (pack_state). The nodes are those
    of rigid_structure."""
    structure = Data()
    start     = 0
    for tag in rigid_structure.keys():
        n_nodes                             = rigid_structure[tag].deflection.shape[1]
        deflection_end                      = start + 3 * n_nodes
        rotation_end                        = start + 6 * n_nodes
        structure[tag]                      = Data()
        structure[tag].structural_node_data = rigid_structure[tag].structural_node_data
        structure[tag].deflection           = state[start:deflection_end].reshape(1, n_nodes, 3)
        structure[tag].rotation             = state[deflection_end:rotation_end].reshape(1, n_nodes, 3)
        start                               = rotation_end
    return structure, state[-1]


# ----------------------------------------------------------------------------------------------------------------------
#  accelerated_fixed_point
# ----------------------------------------------------------------------------------------------------------------------
def accelerated_fixed_point(step, start, tolerance, maximum_iterations, depth=8):
    """The state with step(state) = state, by the fixed-point iteration with Anderson acceleration, on JAX. Each pass
    evaluates step once; the next state is the combination of the last passes that makes their change smallest in
    the least-squares sense.

    Assumptions:
    Before the history is full its empty rows are zero and get no weight in the least-squares solution
    A depth of 8 passes is a choice, not taken from the source

    Source:
    Walker, H. F. and Ni, P., "Anderson Acceleration for Fixed-Point Iterations", SIAM Journal on Numerical Analysis,
    Vol. 49, No. 4, 2011, pp. 1715-1735 (the unconstrained least-squares form, their equations 1.1 and 1.2)

    Inputs:
    step                 function of the state that returns the state of the next pass
    start                state the iteration starts from                              (n,)
    tolerance            largest change of an entry of the state in one pass at which the iteration stops
    maximum_iterations   pass limit
    depth                number of past passes combined

    Outputs:
    state                the converged state, or that of the last pass               (n,)
    """
    import jax
    import jax.numpy as jnp

    def unfinished(carry):
        return (carry['change'] >= tolerance) & (carry['count'] < maximum_iterations)

    def advance(carry):
        state      = carry['state']
        count      = carry['count']
        moved      = step(state)
        difference = moved - state

        # from the second pass on, the change of this pass against the last goes into the next slot of the history
        slot               = jnp.mod(count - 1, depth)
        moved_history      = jnp.where(count > 0, carry['moved_history'].at[slot].set(moved - carry['last_moved']), carry['moved_history'])
        difference_history = jnp.where(count > 0, carry['difference_history'].at[slot].set(difference - carry['last_difference']), carry['difference_history'])

        # weights of the past passes that make the difference smallest, Walker and Ni (1.1), and the next state (1.2)
        weights    = jnp.linalg.lstsq(difference_history.T, difference)[0]
        next_state = moved - weights @ moved_history

        return {'state': next_state, 'change': jnp.max(jnp.abs(difference)), 'count': count + 1,
                'last_moved': moved, 'last_difference': difference,
                'moved_history': moved_history, 'difference_history': difference_history}

    history = jnp.zeros((depth, start.shape[0]))
    carry   = {'state': start, 'change': jnp.asarray(jnp.inf), 'count': 0,
               'last_moved': start, 'last_difference': start,
               'moved_history': history, 'difference_history': history}
    carry   = jax.lax.while_loop(unfinished, advance, carry)
    return carry['state']


# ----------------------------------------------------------------------------------------------------------------------
#  converge_aeroelastic_at_control_points
# ----------------------------------------------------------------------------------------------------------------------
def converge_aeroelastic_at_control_points(aerodynamic_conditions, settings, vehicle, aerostructural_analyses, mass_conditions,
                                           tolerance=1e-8, maximum_iterations=100, lattice_layouts=None):
    """Vortex lattice and beam results on the converged deformed wings at each control point.

    Each control point is converged on its own with converge_aeroelastic, since each has its own deformed mesh.
    The beams carry the masses of mass_conditions, which may differ from aerodynamic_conditions when those are a
    perturbation of the flight condition (a stability derivative) that holds no masses.

    Assumptions:
    A control point that does not converge within maximum_iterations returns its last iterate and is flagged in
    convergence.converged; nothing is raised

    Source:
    N/A

    Inputs:
    aerodynamic_conditions   conditions of the lattice at n control points: freestream, angles, rates, energy    [-]
    settings                 vortex lattice settings                                                             [-]
    vehicle                  vehicle, with the control surface deflections to solve at                           [-]
    aerostructural_analyses  aerostructures analysis                                                             [-]
    mass_conditions          conditions holding weights.components.mass at the same n control points             [-]
    tolerance                largest change of deflection over span between iterations                           [-]
    maximum_iterations       iteration limit                                                                     [-]
    lattice_layouts          lattice layout of each wing by its tag (wing_lattice_layout)                        [-]

    Outputs:
    VLM_results              vortex lattice results on the deformed wings, stacked over the control points
    structural_results       beam results by wing tag, stacked over the control points
    convergence.converged    True where the iteration converged                                 (n_cpts, 1)
    convergence.iterations   iterations taken (NumPy only)                                       (n_cpts, 1)
    convergence.delta        change of deflection over span at each iteration, zero past the last (n_cpts, maximum_iterations);
                             on JAX the change in one more pass at the solution                  (n_cpts, 1)
    """
    number_of_control_points = len(aerodynamic_conditions.aerodynamics.angles.alpha)
    xp                       = array_namespace(aerodynamic_conditions.aerodynamics.angles.alpha, aerodynamic_conditions.freestream.velocity,
                                               vehicle.reference_span)
    if xp is not np:
        return converge_aeroelastic_at_control_points_jax(aerodynamic_conditions, settings, vehicle, aerostructural_analyses, mass_conditions,
                                                          tolerance, maximum_iterations, lattice_layouts)

    convergence              = Data()
    convergence.converged    = np.zeros((number_of_control_points, 1), dtype=bool)
    convergence.iterations   = np.zeros((number_of_control_points, 1))
    convergence.delta        = np.zeros((number_of_control_points, maximum_iterations))

    lattice_rows   = []
    structure_rows = []
    jig_VD         = None
    for i in range(number_of_control_points):
        conditions = control_point_conditions(aerodynamic_conditions, i, number_of_control_points)

        # the beams carry the masses on board
        conditions.weights        = control_point_conditions(mass_conditions.weights, i, number_of_control_points)
        conditions.aerostructures = Data()

        # the undeformed mesh does not depend on the control point
        if jig_VD is None:
            jig_VD = generate_vortex_distribution(conditions, settings, vehicle, lattice_layouts)

        lattice, structure, history = converge_aeroelastic(conditions, settings, vehicle, aerostructural_analyses, jig_VD, tolerance, maximum_iterations)
        convergence.converged[i, 0]         = history[-1] < tolerance
        convergence.iterations[i, 0]        = len(history)
        convergence.delta[i, :len(history)] = history
        lattice_rows.append(lattice)
        structure_rows.append(structure)

    return stack_control_points(lattice_rows), stack_control_points(structure_rows), convergence


# ----------------------------------------------------------------------------------------------------------------------
#  control_point_conditions
# ----------------------------------------------------------------------------------------------------------------------
def control_point_conditions(conditions, i, number_of_control_points):
    """The conditions of control point i alone: every array with one row for each control point keeps row i, and
    everything else is kept as it is."""
    single = Data()
    for key, value in conditions.items():
        if isinstance(value, dict):
            single[key] = control_point_conditions(value, i, number_of_control_points)
        elif has_rows(value, number_of_control_points):
            single[key] = value[i:i + 1]
        else:
            single[key] = value
    return single


# ----------------------------------------------------------------------------------------------------------------------
#  stack_control_points
# ----------------------------------------------------------------------------------------------------------------------
def stack_control_points(rows):
    """Results of single control points joined into one set with a row for each: arrays with one row are stacked,
    and everything else (the mesh, the beam nodes) is that of the first control point."""
    stacked = Data()
    for key, value in rows[0].items():
        if isinstance(value, dict):
            stacked[key] = stack_control_points([row[key] for row in rows])
        elif has_rows(value, 1):
            values       = [row[key] for row in rows]
            stacked[key] = array_namespace(*values).concatenate(values, axis=0)
        else:
            stacked[key] = value
    return stacked


def has_rows(value, number_of_rows):
    """True for an array whose first dimension has number_of_rows entries."""
    return hasattr(value, 'ndim') and hasattr(value, 'shape') and value.ndim > 0 and value.shape[0] == number_of_rows


# ----------------------------------------------------------------------------------------------------------------------
#  converge_aeroelastic_at_control_points_jax
# ----------------------------------------------------------------------------------------------------------------------
def converge_aeroelastic_at_control_points_jax(aerodynamic_conditions, settings, vehicle, aerostructural_analyses, mass_conditions,
                                               tolerance, maximum_iterations, lattice_layouts):
    """converge_aeroelastic_at_control_points on JAX: one control point is traced with converge_aeroelastic_jax and
    jax.vmap runs it over the rows of every array of the conditions that has one row for each control point.
    Inputs and outputs are those of converge_aeroelastic_at_control_points."""
    import jax

    number_of_control_points = len(aerodynamic_conditions.aerodynamics.angles.alpha)
    merged                   = Data(aerodynamic_conditions)
    merged.weights           = mass_conditions.weights
    first                    = control_point_conditions(merged, 0, number_of_control_points)
    first.aerostructures     = Data()
    jig_VD                   = generate_vortex_distribution(first, settings, vehicle, lattice_layouts)

    # the arrays with one row for each control point, which jax.vmap takes row by row
    places     = control_point_arrays(merged, number_of_control_points)
    row_arrays = []
    for path, key in places:
        row_arrays.append(read_path(merged, path, key))

    # jax.vmap returns arrays only, so the results of the traced control point are kept here for everything else
    # they hold (the tags, the integers of the mesh)
    traced = Data()

    def one_control_point(*rows):
        conditions = control_point_conditions(merged, 0, number_of_control_points)
        for i in range(len(places)):
            path, key = places[i]
            write_path(conditions, path, key, rows[i][None])
        conditions.aerostructures = Data()
        lattice, structure, alpha, delta = converge_aeroelastic_jax(conditions, settings, vehicle, aerostructural_analyses, jig_VD, tolerance, maximum_iterations)
        traced.lattice   = lattice
        traced.structure = structure
        return traced_values(lattice), traced_values(structure), delta

    lattice_values, structure_values, deltas = jax.vmap(one_control_point)(*row_arrays)

    convergence           = Data()
    convergence.delta     = deltas[:, None]
    convergence.converged = convergence.delta < tolerance
    return stacked_control_points(traced.lattice, lattice_values), stacked_control_points(traced.structure, structure_values), convergence


def control_point_arrays(conditions, number_of_control_points, path=()):
    """(path, key) of every array of the conditions with one row for each control point."""
    found = []
    for key, value in conditions.items():
        if isinstance(value, dict):
            found += control_point_arrays(value, number_of_control_points, path + (key,))
        elif has_rows(value, number_of_control_points):
            found.append((path, key))
    return found


def read_path(conditions, path, key):
    """The value at a (path, key) of control_point_arrays."""
    container = conditions
    for name in path:
        container = container[name]
    return container[key]


def write_path(conditions, path, key, value):
    """Sets the value at a (path, key) of control_point_arrays."""
    container = conditions
    for name in path:
        container = container[name]
    container[key] = value
    return


def traced_arrays(results, path=()):
    """(path, value) of every JAX array of the results of one control point, in a fixed order."""
    import jax
    found = []
    for key, value in results.items():
        if isinstance(value, dict):
            found += traced_arrays(value, path + (key,))
        elif isinstance(value, jax.Array):
            found.append((path + (key,), value))
    return found


def traced_values(results):
    """The JAX arrays of the results of one control point, in the order of traced_arrays."""
    values = []
    for path, value in traced_arrays(results):
        values.append(value)
    return values


def stacked_control_points(one, values):
    """The results of one traced control point with each JAX array replaced by its batch over the control points:
    an array with one row gets a row for each control point, and any other array (the mesh, the beam nodes) is that
    of the first control point, as in stack_control_points."""
    # a copy of the containers, so that the traced results are not written into
    stacked = Data()
    for key, value in one.items():
        if isinstance(value, dict):
            stacked[key] = stacked_control_points(value, [])
        else:
            stacked[key] = value

    places = traced_arrays(one)
    for i in range(len(values)):
        path, single = places[i]
        batch        = values[i]
        container    = stacked
        for name in path[:-1]:
            container = container[name]
        if has_rows(single, 1):
            container[path[-1]] = batch.reshape((batch.shape[0],) + single.shape[1:])
        else:
            container[path[-1]] = batch[0]
    return stacked
