# RCAIDE/Library/Methods/Aerodynamics/Vortex_Lattice_Method/compiled_lattice_cases.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import copy
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Data, array_namespace
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.VLM import VLM, LATTICE_FIELDS
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_vortex_distribution import generate_vortex_distribution, repeat_vortex_distribution
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.generate_wing_vortex_distribution import (wing_lattice_layout, wing_lattice_inputs,
    write_wing_lattice_inputs)
from RCAIDE.Library.Methods.Aerodynamics.Vortex_Lattice_Method.train_VLM_surrogates import (angle_of_attack_conditions, reference_conditions,
    sideslip_and_rate_conditions, control_surface_conditions, high_lift_angle_conditions, stack_conditions,
    lattice_result_keys)

# ----------------------------------------------------------------------------------------------------------------------
#  Compiled_Lattice_Cases
# ----------------------------------------------------------------------------------------------------------------------
class Compiled_Lattice_Cases():
    """
    The flow cases of the surrogate training as compiled JAX functions. There are two sets of cases: 'clean', every
    case flown with the control surfaces undeflected, and 'deflected', the two cases flown with a control surface
    deflected.

    The compiled functions take the lattice as their input (the fields of the vortex distribution the solve reads),
    with the reference values, the center of gravity and the Mach number. The lattice has the same structure whichever
    control surface is deflected, so each set is compiled once and serves every Mach number and every deflected
    surface. Keeping the generator out of these functions keeps them small: the generator works station by station,
    and compiled with the solve it is most of the program.

    The lattice is a compiled function of its own, of the numbers of the wings it is computed from
    (wing_lattice_inputs), read from the vehicle as it is at each call. These are few and the lattice fields are many,
    so its derivative is its Jacobian, one forward pass per number; a reverse pass through the lattice is a product
    with that Jacobian.

    Parameters
    ----------
    aerodynamics : RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method
        Analysis with the vortex lattice settings and the training angles, sideslip angles and rates.
    vehicle : RCAIDE.Vehicle
        Vehicle after the geometry pre-process. Its structure (wings, segments, control surfaces, lattice) is fixed
        here; its values are read at each call.

    Notes
    -----
    The Mach numbers must be subsonic. compilations counts how often each set was traced. With the fuselages in the
    lattice (settings.model_fuselage) the lattice is generated from the vehicle directly, operation by operation.
    """
    def __init__(self, aerodynamics, vehicle):
        import jax
        settings          = aerodynamics.settings
        self.settings     = settings
        self.vehicle      = vehicle
        self.layouts      = {wing.tag: wing_lattice_layout(wing, settings.number_of_chordwise_vortices, settings.number_of_spanwise_vortices,
                                                           settings.spanwise_cosine_spacing) for wing in vehicle.wings}
        # the lattice as it is now gives the fields that hold its structure
        self.structure    = generate_vortex_distribution(control_surface_conditions(np.ones(1)), settings, vehicle, self.layouts)
        # the cases of each set at one Mach number, in the blocks the training reads them in
        one               = np.ones(1)
        self.blocks       = {'clean'    : [angle_of_attack_conditions(aerodynamics, one), reference_conditions(aerodynamics, one),
                                           sideslip_and_rate_conditions(aerodynamics, one), control_surface_conditions(one), high_lift_angle_conditions(one)],
                             'deflected': [control_surface_conditions(one), high_lift_angle_conditions(one)]}
        self.compilations = {'clean': 0, 'deflected': 0}
        # the lattice is traced on a copy of the vehicle, which holds the traced numbers of its wings during a trace
        self.lattice_vehicle  = copy.deepcopy(vehicle)
        self.lattice_fields   = jax.jit(self.fields_of_wing_numbers)
        self.lattice_jacobian = jax.jit(jax.jacfwd(self.fields_of_wing_numbers))
        self.lattice          = jax.custom_jvp(self.lattice_fields)
        self.lattice.defjvp(self.lattice_derivative)
        # checkpointed: a reverse pass keeps only each call's inputs and recomputes its solve, so the memory of a
        # derivative of the whole training is that of one set of cases at one Mach number
        self.value        = {'clean'    : jax.jit(jax.checkpoint(lambda fields, references, mach: self.evaluate('clean', fields, references, mach))),
                             'deflected': jax.jit(jax.checkpoint(lambda fields, references, mach: self.evaluate('deflected', fields, references, mach)))}

    def evaluate(self, name, fields, references, mach, speed_of_sound=343.):
        """The results of every case of a set for the lattice fields, the reference values and center of gravity, and
        the Mach number (traced by JAX)."""
        import jax.numpy as jnp
        self.compilations[name] += 1
        vehicle  = self.vehicle
        cases    = stack_conditions(self.blocks[name])
        n_cases  = len(cases.freestream.mach_number)
        # cases built with a velocity take the speed of the Mach number; the others the small velocity of the vortex lattice
        with_velocity = np.asarray(cases.freestream.velocity) != 0

        conditions                             = RCAIDE.Framework.Mission.Common.Results()
        conditions.freestream.mach_number      = jnp.ones((n_cases, 1)) * mach
        conditions.freestream.velocity         = jnp.where(with_velocity, mach * speed_of_sound, 1e-6)
        conditions.aerodynamics.angles.alpha   = cases.aerodynamics.angles.alpha
        conditions.aerodynamics.angles.beta    = cases.aerodynamics.angles.beta
        conditions.static_stability.pitch_rate = cases.static_stability.pitch_rate
        conditions.static_stability.roll_rate  = cases.static_stability.roll_rate
        conditions.static_stability.yaw_rate   = cases.static_stability.yaw_rate

        lattice = Data()
        for key in self.structure.keys():
            lattice[key] = self.structure[key]
        for key, value in zip(LATTICE_FIELDS, fields):
            lattice[key] = value

        # the vehicle holds the traced reference values and center of gravity only while the cases are traced
        places = reference_inputs(vehicle)
        stored = [container[key] for container, key in places]
        try:
            vehicle.reference_area, vehicle.reference_chord, vehicle.reference_span = references[0], references[1], references[2]
            vehicle.mass_properties.center_of_gravity = [[references[3], references[4], references[5]]]
            results = VLM(conditions, self.settings, vehicle, VD=repeat_vortex_distribution(lattice, n_cases))
            return {key: results[key] for key in lattice_result_keys()}
        finally:
            for (container, key), value in zip(places, stored):
                container[key] = value

    def fields_of_wing_numbers(self, numbers):
        """The lattice fields the solve reads, for the numbers of every wing (wing_lattice_inputs, one after another)
        as one vector (traced by JAX)."""
        import jax.numpy as jnp
        vehicle  = self.lattice_vehicle
        stored   = [wing_lattice_inputs(wing) for wing in vehicle.wings]
        position = 0
        try:
            for wing, values in zip(vehicle.wings, stored):
                write_wing_lattice_inputs(wing, numbers[position:position + len(values)])
                position += len(values)
            lattice = generate_vortex_distribution(control_surface_conditions(np.ones(1)), self.settings, vehicle, self.layouts)
            return tuple(jnp.asarray(lattice[key], dtype=float) for key in LATTICE_FIELDS)
        finally:
            for wing, values in zip(vehicle.wings, stored):
                write_wing_lattice_inputs(wing, values)

    def lattice_derivative(self, primals, tangents):
        """The lattice fields and their derivative along a direction of the wing numbers: the Jacobian times the direction."""
        import jax.numpy as jnp
        numbers,   = primals
        direction, = tangents
        jacobian   = self.lattice_jacobian(numbers)
        return self.lattice_fields(numbers), tuple(jnp.tensordot(block, direction, axes=1) for block in jacobian)

    def cases(self, name, vehicle, Mach):
        """
        The results of a set of cases at each Mach number, for the vehicle as it is now.

        Parameters
        ----------
        name : str
            'clean' or 'deflected'.
        vehicle : RCAIDE.Vehicle
            Vehicle with the structure this object was made for; its numbers can be JAX values.
        Mach : numpy.ndarray
            Subsonic Mach numbers.

        Returns
        -------
        results : list of Data
            One per block of the set, with the keys of lattice_result_keys; the rows are the cases of the first Mach number, then those of
            the second, and so on. NumPy arrays unless a number of the vehicle is a JAX value.
        """
        import jax.numpy as jnp
        numbers    = [number for wing in vehicle.wings for number in wing_lattice_inputs(wing)]
        if self.settings.model_fuselage:
            lattice = generate_vortex_distribution(control_surface_conditions(np.ones(1)), self.settings, vehicle, self.layouts)
            fields  = tuple(lattice[key] for key in LATTICE_FIELDS)
            numbers = fields
        else:
            fields  = self.lattice(jnp.stack([jnp.asarray(number, dtype=float) for number in numbers]))
        center     = vehicle.mass_properties.center_of_gravity
        references = [vehicle.reference_area, vehicle.reference_chord, vehicle.reference_span, center[0][0], center[0][1], center[0][2]]
        xp         = array_namespace(*numbers, *references)
        references = jnp.stack([jnp.asarray(value, dtype=float) for value in references])
        outputs    = [self.value[name](fields, references, jnp.asarray(mach, dtype=float)) for mach in Mach]

        results = []
        start   = 0
        for block in self.blocks[name]:
            end  = start + len(block.freestream.mach_number)
            part = Data()
            for key in lattice_result_keys():
                rows      = jnp.concatenate([output[key][start:end] for output in outputs], axis=0)
                part[key] = np.asarray(rows) if xp is np else rows
            results.append(part)
            start = end
        return results


def reference_inputs(vehicle):
    """Where the reference area, chord and span of a vehicle and its center of gravity are: (container, key) each."""
    return [(vehicle, 'reference_area'), (vehicle, 'reference_chord'), (vehicle, 'reference_span'), (vehicle.mass_properties, 'center_of_gravity')]
