# VnV/Verification/analysis_aerodynamics/test_vortex_strength_surrogate.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

from RCAIDE.Framework.Core import Data
from test_surrogate_inputs import coarse_mission, aerodynamics_of, first_segment

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The vortex strengths of the lattice are read only by the wing-on-rotor interaction, so their surrogate is built,
    # and the segments hold them, only when a network has wing_on_rotor_coupling. Checked on the coarse Boeing 737
    # mission of the turbofan network test: it has no rotors, so every other surrogate is the same with and without
    # the coupling.
    vnv_folder   = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    start_folder = os.getcwd()
    sys.path.insert(0, os.path.join(vnv_folder, "Vehicles"))
    os.chdir(os.path.join(vnv_folder, "Verification", "network_turbofan"))
    sys.path.insert(0, os.getcwd())

    mission   = coarse_mission()
    uncoupled = surrogate_values(mission, coupled=False)
    coupled   = surrogate_values(mission, coupled=True)
    check_vortex_strengths(uncoupled, coupled)
    check_other_surrogates_unchanged(uncoupled, coupled)

    os.chdir(start_folder)
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_vortex_strengths(uncoupled, coupled):
    assert uncoupled.gamma_surrogate is None, "the vortex strength surrogate was built without the wing-on-rotor coupling"
    assert not uncoupled.gamma_in_state, "the segment holds vortex strengths without the wing-on-rotor coupling"
    assert coupled.gamma_surrogate is not None, "the vortex strength surrogate was not built with the wing-on-rotor coupling"
    assert coupled.gamma_in_state, "the segment holds no vortex strengths with the wing-on-rotor coupling"
    print(f"  without the coupling: no vortex strength surrogate and none in the segment; with it: a surrogate of "
          f"{np.shape(coupled.gamma_surrogate)} values and the segment's vortex strengths")
    return


def check_other_surrogates_unchanged(uncoupled, coupled):
    assert set(uncoupled.tables) == set(coupled.tables), "the coupling changes which other surrogates are built"
    differ = [key for key in coupled.tables if not np.array_equal(uncoupled.tables[key], coupled.tables[key])]
    assert len(differ) == 0, f"surrogates that differ with the coupling on a vehicle without rotors: {differ}"
    print(f"  the other {len(coupled.tables)} subsonic surrogates identical with and without the coupling")
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Helpers
# ----------------------------------------------------------------------------------------------------------------------
def surrogate_values(mission, coupled):
    """The subsonic surrogate tables and the vortex strength surrogate after the mission setup, with the
    wing-on-rotor coupling of every network of every configuration set to coupled."""
    for segment in mission.segments.values():
        for network in segment.analyses.vehicle.networks:
            network.wing_on_rotor_coupling = coupled
    mission.process.initialize(mission)
    surrogates = aerodynamics_of(mission).surrogates.subsonic
    tables     = {key: np.array(value.values) for key, value in surrogates.items()
                  if key != 'gamma_alpha' and value is not None and hasattr(value, 'values')}
    gamma      = surrogates.gamma_alpha
    result                 = Data()
    result.tables          = tables
    result.gamma_surrogate = None if gamma is None else np.array(gamma.values)
    result.gamma_in_state  = 'gamma' in first_segment(mission).state.conditions.aerodynamics
    return result


if __name__ == '__main__':
    main()
