# RCAIDE/Library/Methods/Mass_Properties/Moment_of_Inertia/compute_fuselage_moment_of_inertia.py
#
# Created:  September 2024, A. Molloy

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORTS
# ----------------------------------------------------------------------------------------------------------------------
# package imports
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Compute Fuselage Moment of Inertia
# ----------------------------------------------------------------------------------------------------------------------
def compute_fuselage_moment_of_inertia(fuselage,center_of_gravity=[[0, 0, 0]]):
    ''' computes the moment of inertia tensor of a generic fuselage about the centroid of its shell.

    Assumptions:
    - Fuselage can be approximated by a hemisphere (nose), cylinder (center) and cone (tail) on the fuselage axis.
    - The hemisphere's flat face and the cone's base sit at the ends of the cylinder.
    - Fuselage is hollow with the inner radius being 85% of the outer radius; the inner cone is scaled by the same ratio.
    - Fuselage is constant density. Each hollow shape is an outer solid minus an inner solid.
    - The tensor is about the shell's own centroid, so the component sum can move it to the fuselage center of gravity
      with the parallel axis theorem.

    Source:
    [1] Moulton, B. C., and Hunsaker, D. F., “Simplified Mass and Inertial Estimates for Aircraft with Components
    of Constant Density,” AIAA SCITECH 2023 Forum, January 2023, AIAA-2023-2432 DOI: 10.2514/
    6.2023-2432

    [2] Meriam, J. L., Kraige, L. G., and Bolton, J. N., Engineering Mechanics: Dynamics, 9th ed., Wiley, 2018,
    Appendix D, Table D/4 (solid cylinder, hemisphere and cone)

    Inputs:
    - Fuselage
    - Center of gravity (unused)

    Outputs:
    - Fuselage moment of inertia tensor about the centroid of the fuselage shell

    Properties Used:
    N/A
    '''

    # ----------------------------------------------------------------------------------------------------------------------
    # Setup
    # ----------------------------------------------------------------------------------------------------------------------
    mass_fuselage = fuselage.mass_properties.mass
    outer_radius  = fuselage.effective_diameter / 2
    inner_radius  = 0.85 * fuselage.effective_diameter / 2 # Assume the inner radius is 85 % of the outer radius
    nose_length   = fuselage.lengths.nose
    tail_length   = fuselage.lengths.tail
    center_length = fuselage.lengths.total - nose_length - tail_length     # Length of the cylinder (found by subtracting the tail and nose lengths from the total length)
    inner_tail_length = tail_length * inner_radius / outer_radius

    # Constant density of the fuselage shell
    volume_fraction = Volume_Fraction(outer_radius, inner_radius, center_length, tail_length) # output = [hemisphere, cylinder, cone]
    volume_shell    = (2 / 3 * np.pi * (outer_radius ** 3 - inner_radius ** 3)) / volume_fraction[0]
    density         = mass_fuselage / volume_shell

    # Each solid: [sign, mass, centroid x, moment of inertia about the axis, moment of inertia normal to the axis],
    # with both moments about the solid's own centroid. Inner solids are subtracted.
    solids = []

    # ----------------------------------------------------------------------------------------------------------------------
    # Hemisphere: flat face at the start of the cylinder, pointing forward. Centroid 3R/8 ahead of the face [2]
    # ----------------------------------------------------------------------------------------------------------------------
    for radius, sign in [[outer_radius, 1], [inner_radius, -1]]:
        mass = density * 2 / 3 * np.pi * radius ** 3
        solids.append([sign, mass, nose_length - 3 / 8 * radius, 2 / 5 * mass * radius ** 2, 83 / 320 * mass * radius ** 2])

    # ----------------------------------------------------------------------------------------------------------------------
    # Cylinder: centroid at the middle of the cylinder [1]
    # ----------------------------------------------------------------------------------------------------------------------
    for radius, sign in [[outer_radius, 1], [inner_radius, -1]]:
        mass = density * np.pi * radius ** 2 * center_length
        solids.append([sign, mass, nose_length + center_length / 2, 1 / 2 * mass * radius ** 2, 1 / 12 * mass * (3 * radius ** 2 + center_length ** 2)])

    # ----------------------------------------------------------------------------------------------------------------------
    # Cone: base at the end of the cylinder, pointing aft. Centroid a quarter of the cone length behind the base [2]
    # ----------------------------------------------------------------------------------------------------------------------
    for radius, length, sign in [[outer_radius, tail_length, 1], [inner_radius, inner_tail_length, -1]]:
        mass = density * np.pi * radius ** 2 * length / 3
        solids.append([sign, mass, nose_length + center_length + length / 4, 3 / 10 * mass * radius ** 2, mass * (3 / 20 * radius ** 2 + 3 / 80 * length ** 2)])

    # ----------------------------------------------------------------------------------------------------------------------
    # Sum the solids about the centroid of the shell with the parallel axis theorem
    # ----------------------------------------------------------------------------------------------------------------------
    shell_centroid = sum(sign * mass * x for sign, mass, x, _, _ in solids) / sum(sign * mass for sign, mass, _, _, _ in solids)

    I_total = np.zeros((3, 3)) # Initialize matrix to hold the entire fuselage inertia tensor
    for sign, mass, x, I_axial, I_normal in solids:
        offset   = x - shell_centroid
        I_total += sign * np.diag([I_axial, I_normal + mass * offset ** 2, I_normal + mass * offset ** 2])

    # Store moment of inertia tensor on component
    fuselage.mass_properties.moments_of_inertia.tensor = I_total

    return I_total,  mass_fuselage

def Volume_Fraction(outer_radius, inner_radius, center_length, tail_length):
    '''
    Calculate the volume fraction of each of the three components that make up the entire fuselage

    Assumptions:

    Source:

    Inputs:
    - Fuselage dimensions (radii, center length, tail length)

    Outputs:
    - Volume fraction of each fuselage component

    Properties Used:
    N/A
    '''
    # ----------------------------------------------------------------------------------------------------------------------
    # Individual Component Volumes
    # ----------------------------------------------------------------------------------------------------------------------

    volume_cone       = np.pi * outer_radius ** 2 * tail_length / 3 - np.pi * inner_radius ** 2 * (tail_length * inner_radius / outer_radius) / 3
    volume_hemisphere = 2 / 3 * np.pi * outer_radius ** 3 -2 / 3 * np.pi * inner_radius ** 3
    volume_cylinder   = np.pi * center_length * (outer_radius ** 2 - inner_radius ** 2)

    # ----------------------------------------------------------------------------------------------------------------------
    # Total Volume
    # ----------------------------------------------------------------------------------------------------------------------
    volume_total = volume_cone + volume_hemisphere + volume_cylinder

    # ----------------------------------------------------------------------------------------------------------------------
    # Volume Fractions
    # ----------------------------------------------------------------------------------------------------------------------
    volume_fraction = np.array([volume_hemisphere / volume_total, volume_cylinder / volume_total, volume_cone / volume_total])

    return volume_fraction
