# RCAIDE/Library/Methods/Geometry/Planform/wing_defining_numbers.py
#
# Created:  Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

from RCAIDE.Framework.Core import array_namespace

# ----------------------------------------------------------------------------------------------------------------------
#  wing_defining_numbers
# ----------------------------------------------------------------------------------------------------------------------
def wing_defining_numbers(wing):
    """
    The numbers that define a wing, from which wing_planform computes the rest of its geometry.

    Parameters
    ----------
    wing : Wing

    Returns
    -------
    names : tuple of str
    read : function
        read() gives the numbers as a tuple of float arrays, one per name, NumPy or JAX as the wing holds them.
    write : function
        write(*arrays) writes them to the wing; the values can be JAX arrays. Run wing_planform after it.

    Notes
    -----
    Every wing is defined by the thickness multiplier of each of its airfoils, the last of its numbers. Beside them,
    a wing given without segments is defined by its area, aspect ratio, taper, quarter-chord sweep, root and tip
    twists and its dihedral; wing_planform carries the twists onto its two segments. A wing given by segments is
    defined by its span and root chord and, per segment, its chord fraction and twist; for every segment but the tip,
    its dihedral and quarter-chord sweep; and for every segment between the root and the tip, its span fraction (the
    root is at 0 and the tip at 1).
    """
    segments = list(wing.segments.values())

    if wing.segments_from_planform:
        airfoils = [wing.airfoil] if wing.airfoil is not None else []
        names    = ('area', 'aspect ratio', 'taper', 'quarter-chord sweep', 'twists', 'dihedral', 'thickness multipliers')
        def read():
            return (float_array([wing.areas.reference]), float_array([wing.aspect_ratio]),
                    float_array([wing.taper]), float_array([wing.sweeps.quarter_chord]),
                    float_array([wing.twists.root, wing.twists.tip]), float_array([wing.dihedral]),
                    float_array([airfoil.thickness_multiplier for airfoil in airfoils]))
        def write(area, aspect_ratio, taper, sweep, twists, dihedral, thickness_multipliers):
            wing.areas.reference      = area[0]
            wing.aspect_ratio         = aspect_ratio[0]
            wing.taper                = taper[0]
            wing.sweeps.quarter_chord = sweep[0]
            wing.twists.root          = twists[0]
            wing.twists.tip           = twists[1]
            wing.dihedral             = dihedral[0]
            for i, airfoil in enumerate(airfoils):
                airfoil.thickness_multiplier = thickness_multipliers[i]
        return names, read, write

    airfoils = [segment.airfoil for segment in segments if segment.airfoil is not None]
    names    = ('span', 'root chord', 'chord fractions', 'twists', 'dihedrals', 'quarter-chord sweeps', 'span fractions', 'thickness multipliers')
    def read():
        return (float_array([wing.spans.projected]), float_array([wing.chords.root]),
                float_array([segment.root_chord_percent for segment in segments]),
                float_array([segment.twist for segment in segments]),
                float_array([segment.dihedral_outboard for segment in segments[:-1]]),
                float_array([segment.sweeps.quarter_chord for segment in segments[:-1]]),
                float_array([segment.percent_span_location for segment in segments[1:-1]]),
                float_array([airfoil.thickness_multiplier for airfoil in airfoils]))
    def write(span, root_chord, chord_fractions, twists, dihedrals, sweeps, span_fractions, thickness_multipliers):
        wing.spans.projected = span[0]
        wing.chords.root     = root_chord[0]
        for i, segment in enumerate(segments):
            segment.root_chord_percent = chord_fractions[i]
            segment.twist              = twists[i]
        for i, segment in enumerate(segments[:-1]):
            segment.dihedral_outboard    = dihedrals[i]
            segment.sweeps.quarter_chord = sweeps[i]
        for i, segment in enumerate(segments[1:-1]):
            segment.percent_span_location = span_fractions[i]
        for i, airfoil in enumerate(airfoils):
            airfoil.thickness_multiplier = thickness_multipliers[i]
    return names, read, write


def float_array(values):
    """The values of a list as one float array, NumPy or JAX."""
    return array_namespace(*values).asarray(values, dtype=float)
