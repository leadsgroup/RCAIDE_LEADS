# VnV/Verification/analysis_aerodynamics/test_vortex_lattice_training_reuse.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import os
import sys
import numpy as np

import RCAIDE
from RCAIDE.Library.Mission.Common.Pre_Process.geometry import geometry_preprocess_routine

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # With settings.reuse_training_in_process, a vortex lattice analysis of a vehicle whose surrogate inputs equal those
    # of the last training in the process (another build of the same design, as a design sweep makes for each of its
    # passes) takes that training instead of training again. A vehicle that differs trains, and so does an analysis
    # without the setting. Checked on the Navion with a coarse mesh, with stored training values.
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "Vehicles")))
    import Navion

    first = analysis(reuse=True)
    first.initialize(build(Navion))
    check_stored_values(first)

    # another build of the same design: the training is taken, not made again
    second = analysis(reuse=True)
    second.initialize(build(Navion))
    assert second.training is first.training, 'an equal vehicle was trained again'
    print('  an equal vehicle takes the last training')

    # a different span: trained again, with different values
    changed = build(Navion)
    changed.wings.main_wing.spans.projected *= 1.05
    geometry_preprocess(changed)
    third = analysis(reuse=True)
    third.initialize(changed)
    assert third.training is not first.training, 'a different vehicle took the training of another'
    assert not np.allclose(third.training.subsonic.Clift_alpha, first.training.subsonic.Clift_alpha), 'a different vehicle has the same training values'
    print('  a different vehicle trains again')

    # without the setting every analysis trains
    fourth = analysis(reuse=False)
    fourth.initialize(build(Navion))
    assert fourth.training is not first.training, 'an analysis without reuse_training_in_process took a training'
    assert np.array_equal(fourth.training.subsonic.Clift_alpha, first.training.subsonic.Clift_alpha), 'training the same vehicle again gave other values'
    print('  without the setting the vehicle trains again, to the same values')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_stored_values(aerodynamics):
    # lift coefficient of the trained table at its last angle of attack and first Mach number
    computed = float(aerodynamics.training.subsonic.Clift_alpha[-1, 0])
    print(f'  trained lift coefficient at the last angle of attack, first Mach number: {computed}')
    stored   = STORED_LIFT_COEFFICIENT
    assert abs(computed - stored) < 1e-10 * abs(stored), f'trained lift coefficient moved from its stored value {stored}'
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Vehicle and analysis
# ----------------------------------------------------------------------------------------------------------------------
def analysis(reuse):
    aerodynamics = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method()
    aerodynamics.settings.number_of_spanwise_vortices  = 8
    aerodynamics.settings.number_of_chordwise_vortices = 3
    aerodynamics.settings.reuse_training_in_process    = reuse
    aerodynamics.training.Mach                         = np.array([0.1, 0.3])
    return aerodynamics


def build(Navion):
    vehicle = Navion.vehicle_setup()
    geometry_preprocess(vehicle)
    return vehicle


def geometry_preprocess(vehicle):
    analyses         = RCAIDE.Framework.Analyses.Vehicle()
    analyses.vehicle = vehicle
    analyses.append(RCAIDE.Framework.Analyses.Geometry.Geometry())
    geometry_preprocess_routine(analyses)
    return


STORED_LIFT_COEFFICIENT = 2.212255174976906   # Navion, 8 x 3 panels, Mach 0.1, angle of attack 45 deg (linear VLM)


if __name__ == '__main__':
    main()
