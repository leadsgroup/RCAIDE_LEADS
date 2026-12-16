# RCAIDE/Library/Methods/Mass_Properties/Weight_Buildups/Conventional/Transport/Common/compute_supersonic_wing_weight.py
#
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Framework.Core import Units

import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Supersonic Wing Weight
# ----------------------------------------------------------------------------------------------------------------------
def compute_supersonic_wing_weight(vehicle, wing, num_main_wings=1, variable_sweep_factor=1.0):
    """ Weight of the thin, highly swept, low aspect ratio wing of a supersonic transport, from the General Dynamics
        equation for the wings of USAF fighter and attack airplanes

        Assumptions:
            1) The subsonic transport wing equations (FLOPS, Raymer, Torenbeek) are fitted to aspect ratios of 4 to 12
               and thickness ratios of 0.08 to 0.15 and give a supersonic transport wing of about 7% of the takeoff
               weight. This equation is fitted to supersonic wings and, with the load factor of the transport, gives
               12.0% for the Concorde, against 12.2% for the Mach 2.2 transport of NASA TM X-73936 (Roskam, Part V,
               Table A12.1a).
            2) Roskam recommends the commercial transport equations for supersonic commercial airplanes; using the
               fighter wing equation instead is a choice made here for the reason above.
            3) Each main wing carries an equal share of the takeoff weight

        Source:
            Roskam, J., Airplane Design, Part V: Component Weight Estimation, 1985, Eq. 5.9 (GD method)

        Inputs:
            vehicle.mass_properties.max_takeoff                [kg]
            vehicle.flight_envelope.ultimate_load              [dimensionless]
            wing.areas.reference                               [m^2]
            wing.spans.projected                               [m]
            wing.taper                                         [dimensionless]
            wing.thickness_to_chord                            [dimensionless]
            wing.sweeps.leading_edge                           [radians]
            num_main_wings         - main wings sharing the load                         [dimensionless]
            variable_sweep_factor  - 1.0 for a fixed wing, 1.175 for a variable sweep wing [dimensionless]

        Outputs:
            weight - wing weight                               [kg]

        Properties Used:
            N/A
    """
    W_TO      = vehicle.mass_properties.max_takeoff / Units.lbs / num_main_wings
    n_ult     = vehicle.flight_envelope.ultimate_load
    S         = wing.areas.reference / Units.ft ** 2
    A         = (wing.spans.projected / Units.ft) ** 2 / S
    taper     = wing.taper
    t_c       = wing.thickness_to_chord
    sweep_LE  = wing.sweeps.leading_edge

    sweep_term = (np.tan(sweep_LE) - 2 * (1 - taper) / (A * (1 + taper))) ** 2 + 1.0
    weight     = 3.08 * ((variable_sweep_factor * n_ult * W_TO / t_c) * sweep_term * 1e-6) ** 0.593 * (A * (1 + taper)) ** 0.89 * S ** 0.741
    return weight * Units.lbs
