
# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------

#RCAIDE Imports
import RCAIDE
from RCAIDE.Framework.Core import Units,  Data
from RCAIDE.Library.Components import Wings

from RCAIDE.Library.Methods.Aerodynamics.Common.Lift.compute_slat_lift import compute_slat_lift
from RCAIDE.Library.Methods.Aerodynamics.Common.Lift.compute_flap_lift import compute_flap_lift

# ----------------------------------------------------------------------
#  compute_max_lift_coeff
# ----------------------------------------------------------------------

def compute_max_lift_coeff(state,settings,geometry):
    """
    Estimates the maximum lift coefficient of a configuration from the geometry of its main wings and the
    deflections of their slats and flaps.

    Parameters
    ----------
    state : State
        conditions.freestream.velocity, density and dynamic_viscosity, for the Reynolds number
    settings : Data
        maximum_lift_coefficient_factor, which multiplies the estimate
    geometry : Vehicle
        The configuration: reference_area, its main wings (thickness_to_chord, chords.mean_aerodynamic,
        sweeps.quarter_chord, taper, areas.reference, areas.affected, slat and flap), and its propulsors
        (wing_mounted)

    Returns
    -------
    Cl_max_ls : ndarray
        Maximum lift coefficient on the vehicle's reference area [unitless]

    Notes
    -----
    Main wings and blended wing bodies are counted; other surfaces are not.

    **Source**
    Inherited from SUAVE (2014). The source of its correlations is not identified, so every number below is
    ASSUMED and unverified against a reference:
        * section maximum lift from the thickness ratio (cubic in t/c), at a Reynolds number of 9 million
        * Reynolds number effect, (Re / 9e6) ** 0.1
        * wing over section maximum lift, a polynomial in taper and quarter-chord sweep
        * factor 1.1 from the 1-g maximum lift to that of the stall speed measured in a stall maneuver
        * 0.2 subtracted when engines are mounted on the wing
    The slat and flap increments are those of compute_slat_lift and compute_flap_lift.
    """    


    Cl_max_ls = 0
    vehicle = geometry
    conditions = state.conditions

    #unpack
    max_lift_coefficient_factor = settings.maximum_lift_coefficient_factor

    # engines on the wing interrupt the leading edge and the flap
    wing_mounted_engines = False
    for network in vehicle.networks:
        for propulsor in network.propulsors:
            if propulsor.wing_mounted:
                wing_mounted_engines = True
    for wing in vehicle.wings:
        
        if not (isinstance(wing, RCAIDE.Library.Components.Wings.Blended_Wing_Body) or isinstance(wing, RCAIDE.Library.Components.Wings.Main_Wing)): continue
        Sref       = vehicle.reference_area
        Swing      = wing.areas.reference
        tc         = wing.thickness_to_chord * 100
        chord_mac  = wing.chords.mean_aerodynamic
        sweep      = wing.sweeps.quarter_chord
        sweep_deg  = wing.sweeps.quarter_chord / Units.degree # convert into degrees
        taper      = wing.taper
        
        # conditions data
        V    = conditions.freestream.velocity
        roc  = conditions.freestream.density
        nu   = conditions.freestream.dynamic_viscosity

        #--cl max based on airfoil t_c
        Cl_max_ref = -0.0009*tc**3 + 0.0217*tc**2 - 0.0442*tc + 0.7005
        #-reynolds number effect
        Reyn     =  V * roc * chord_mac / nu
        Re_ref   = 9*10**6
        op_Clmax = Cl_max_ref * ( Reyn / Re_ref ) **0.1

        #wing cl_max to outer panel Cl_max
        w_Clmax = op_Clmax* ( 0.919729714285715 -0.044504761904771*taper \
                             -0.001835900000000*sweep_deg +  0.247071428571446*taper**2 +  \
                              0.003191500000000*taper*sweep_deg -0.000056632142857*sweep_deg**2  \
                             -0.279166666666676*taper**3 +  0.002300000000000*taper**2*sweep_deg + \
                              0.000049982142857*taper*sweep_deg**2  -0.000000280000000* sweep_deg**3)

        #---FAR stall speed effect---------------
        #should be optional based on aircraft being modelled
        Cl_max_FAA = 1.1 * w_Clmax

        #-----------wing mounted engine ----
        Cl_max_w_eng = Cl_max_FAA
        if wing_mounted_engines:
            Cl_max_w_eng = Cl_max_FAA - 0.2

        # Compute CL increment due to Flap
        if 'slat' in wing.control_surfaces.keys():
         # Compute CL increment due to Slat
            slat_angle = wing.control_surfaces.slat.deflection
            dcl_slat = compute_slat_lift(slat_angle, sweep)
        else:
            dcl_slat = 0.

        # Compute CL increment due to Flap
        if 'flap' in wing.control_surfaces.keys():
            flap_type  = wing.control_surfaces.flap.configuration_type
            flap_chord = wing.control_surfaces.flap.chord_fraction # correct !!! 
            flap_angle = wing.control_surfaces.flap.deflection
            # flapped wing area; the flap's spanwise share of the wing area when it is not set, as in compute_flap_profile_drag
            flap       = wing.control_surfaces.flap
            Swf        = wing.areas.affected if wing.areas.affected > 0 else wing.areas.reference * (flap.span_fraction_end - flap.span_fraction_start)
            dcl_flap   = compute_flap_lift(tc,flap_type,flap_chord,flap_angle,sweep,Sref,Swf)
        else:
            dcl_flap = 0.0

        #results
        Cl_max_ls += (Cl_max_w_eng + dcl_slat + dcl_flap) * Swing / Sref

    Cl_max_ls = Cl_max_ls * max_lift_coefficient_factor
    return Cl_max_ls
