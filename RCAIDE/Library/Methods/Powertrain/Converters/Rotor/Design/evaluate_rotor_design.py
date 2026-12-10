# RCAIDE/Library/Methods/Powertrain/Converters/Rotor/Design/evaluate_rotor_design.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core                                                        import Units, Data
from RCAIDE.Library.Methods.Aeroacoustics.Physics_Based_Frequency_Domain.Rotor    import compute_rotor_noise
from RCAIDE.Library.Methods.Powertrain.Converters.Rotor.compute_rotor_performance import compute_rotor_performance

# Python package imports
import numpy as np
import scipy as sp

# ----------------------------------------------------------------------------------------------------------------------
#  update_blade_geometry
# ----------------------------------------------------------------------------------------------------------------------
def update_blade_geometry(rotor):
    """
    Sets a rotor blade's chord and twist distributions from the design parameters chord_r .. chord_t and
    twist_r .. twist_t, and the blade values that follow from them.

    Parameters
    ----------
    rotor : Rotor
        With radius_distribution, airfoils and airfoil_polar_stations set by blade_geometry_setup.

    Returns
    -------
    None
        rotor.chord_distribution, twist_distribution, mid_chord_alignment, max_thickness_distribution and
        blade_solidity are set. thickness_to_chord, the airfoils' own, is kept from blade_geometry_setup.
    """
    airfoils = rotor.airfoils
    a_loc    = rotor.airfoil_polar_stations
    R        = rotor.tip_radius
    B        = rotor.number_of_blades
    r        = rotor.radius_distribution
    c        = updated_blade_geometry(r/R, rotor.chord_r, rotor.chord_p, rotor.chord_q, rotor.chord_t)
    beta     = updated_blade_geometry(r/R, rotor.twist_r, rotor.twist_p, rotor.twist_q, rotor.twist_t)

    # compute max thickness distribution
    blade_area = sp.integrate.cumulative_trapezoid(B*c, r-r[0])
    sigma      = blade_area[-1]/(np.pi*R**2)
    t_max      = np.zeros(len(c))
    if len(airfoils.keys())>0:
        for j,airfoil in enumerate(airfoils):
            a_geo         = airfoil.geometry
            locs          = np.where(np.array(a_loc) == j )
            t_max[locs]   = a_geo.max_thickness*c[locs]

    rotor.chord_distribution          = c
    rotor.twist_distribution          = beta
    rotor.mid_chord_alignment         = c/4. - c[0]/4.
    rotor.max_thickness_distribution  = t_max
    rotor.blade_solidity              = sigma
    return


def updated_blade_geometry(chi,c_r,p,q,c_t):
    """
    Planform function of the twist or chord distribution from its four parameters.

    Parameters
    ----------
    chi : array
        Radial stations over the tip radius [-].
    c_r, p, q, c_t : float
        Root value, the two shape exponents and the tip value.

    Returns
    -------
    x_lin : array
        The distribution at chi.

    References
    ----------
    Traub, Lance W., et al. "Effect of taper ratio at low reynolds number." Journal of Aircraft 52.3 (2015): 734-747.
    """
    n       = np.linspace(len(chi)-1,0,len(chi))
    theta_n = n*(np.pi/2)/len(chi)
    y_n     = chi[-1]*np.cos(theta_n)
    eta_n   = np.abs(y_n/chi[-1])
    x_cos   = c_r*(1 - eta_n**p)**q + c_t*eta_n
    x_lin   = np.interp(chi,eta_n, x_cos)
    return x_lin

# ----------------------------------------------------------------------------------------------------------------------
#  rotor_condition_performance
# ----------------------------------------------------------------------------------------------------------------------
def rotor_condition_performance(rotor, condition, noise):
    """
    Performance of a rotor at one design condition ('hover', 'oei' or 'cruise'), with its mean noise when asked.

    Parameters
    ----------
    rotor : Rotor
    condition : str
        rotor[condition] holds the freestream velocity, altitude, tip Mach number and blade pitch command.
    noise : bool
        True computes the mean SPL at the microphone of rotor.optimization_parameters.

    Returns
    -------
    results : Data
        thrust, torque, power, power_c, thurst_c, omega, max_sectional_cl, mean_CL, figure_of_merit, efficiency,
        mean_SPL
    """
    design                = rotor[condition]
    speed                 = design.design_freestream_velocity
    altitude              = np.array([design.design_altitude])
    atmosphere            = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    atmosphere_conditions = atmosphere.compute_values(altitude)

    segment                                             = RCAIDE.Framework.Mission.Segments.Segment()
    conditions                                          = RCAIDE.Framework.Mission.Common.Results()
    conditions.freestream.update(atmosphere_conditions)
    conditions.frames.inertial.velocity_vector          = np.array([[0.,0.,speed]])
    conditions.frames.body.transform_to_inertial        = np.array([[[1., 0., 0.],[0., 1., 0.],[0., 0., -1.]]])
    conditions.frames.wind.transform_to_inertial        = np.array([[[1., 0., 0.],[0., 1., 0.],[0., 0.,  1.]]])
    conditions.frames.planet.true_course                = np.array([[[1., 0., 0.],[0., 1., 0.],[0., 0.,  1.]]])
    segment.state.conditions                            = conditions

    rotor.append_operating_conditions(segment)
    rotor_conditions                            = segment.state.conditions.energy.converters[rotor.tag]
    rotor_conditions.omega                      = (atmosphere_conditions.speed_of_sound*design.design_tip_mach)/rotor.tip_radius
    rotor_conditions.blade_pitch_command[:,0]   = design.design_blade_pitch_command
    compute_rotor_performance(rotor,conditions)

    rotor_conditions         = segment.state.conditions.energy.converters[rotor.tag]
    results                  = Data()
    results.thrust           = -rotor_conditions.thrust[0,2]
    results.torque           = rotor_conditions.torque[0][0]
    results.power            = rotor_conditions.power[0][0]
    results.power_c          = rotor_conditions.power_coefficient[0][0]
    results.thurst_c         = rotor_conditions.thrust_coefficient[0][0]
    results.omega            = rotor_conditions.omega[0][0]
    results.max_sectional_cl = np.max(rotor_conditions.lift_coefficient[0])
    results.mean_CL          = np.mean(rotor_conditions.lift_coefficient[0])
    results.figure_of_merit  = rotor_conditions.figure_of_merit[0][0] if 'figure_of_merit' in rotor_conditions else 0.0
    results.efficiency       = rotor_conditions.efficiency[0][0]
    results.mean_SPL         = 0.0
    if not noise:
        return results

    # microphone location
    ctrl_pts      = 1
    theta         = rotor.optimization_parameters.noise_evaluation_angle
    S             = np.maximum(altitude[0],rotor.optimization_parameters.noise_evaluation_distance)
    # the noise model places the source at the microphone location plus the rotated rotor origin, so the rotor origin
    # is taken out to keep the microphone at S and theta from the hub wherever the rotor sits on the vehicle
    hub           = conditions.frames.body.transform_to_inertial[0] @ np.array(rotor.origin)[0]
    mic_positions = np.array([[0.0 , S*np.sin(theta)  ,S*np.cos(theta)]]) - hub

    # Run noise model, with the microphone locations as the aeroacoustics analysis passes them: (microphones, 3)
    conditions.aerodynamics.angles.alpha                     = np.ones((ctrl_pts,1))* 0. * Units.degrees
    segment                                                  = RCAIDE.Framework.Mission.Segments.Segment()
    segment.state.conditions                                 = conditions
    segment.state.conditions.expand_rows(ctrl_pts)
    noise_analysis                                           = RCAIDE.Framework.Analyses.Aeroacoustics.Physics_Based_Frequency_Domain()
    settings                                                 = noise_analysis.settings
    compute_rotor_noise(mic_positions,rotor,segment,settings)
    results.mean_SPL = np.mean(conditions.aeroacoustics.converters[rotor.tag].SPL_dBA)
    return results

# ----------------------------------------------------------------------------------------------------------------------
#  rotor_design_results
# ----------------------------------------------------------------------------------------------------------------------
def rotor_design_results(rotor):
    """
    Performance of a rotor at hover, one engine inoperative and, for a prop-rotor, cruise.

    Parameters
    ----------
    rotor : Rotor

    Returns
    -------
    results : Data
        results.hover, results.oei, results.cruise, each from rotor_condition_performance; cruise holds zeros for a
        lift rotor.
    """
    prop_rotor = type(rotor) == RCAIDE.Library.Components.Powertrain.Converters.Prop_Rotor
    noise      = rotor.optimization_parameters.multiobjective_aeroacoustic_weight != 1
    results        = Data()
    results.hover  = rotor_condition_performance(rotor, 'hover', noise)
    results.oei    = rotor_condition_performance(rotor, 'oei', False)
    if prop_rotor:
        results.cruise = rotor_condition_performance(rotor, 'cruise', noise)
    else:
        results.cruise = Data(thrust=0.0, torque=0.0, power=0.0, power_c=0.0, thurst_c=0.0, omega=0.0,
                              max_sectional_cl=0.0, mean_CL=0.0, efficiency=0.0, mean_SPL=0.0)
    return results

# ----------------------------------------------------------------------------------------------------------------------
#  rotor_design_outputs
# ----------------------------------------------------------------------------------------------------------------------
def rotor_design_outputs(rotor, print_iterations=False):
    """
    The aeroacoustic objective and the constraints of rotor design.

    Parameters
    ----------
    rotor : Rotor
    print_iterations : bool
        True prints the performance of the design.

    Returns
    -------
    outputs : dict
        objective, the thrust or power residuals at hover, OEI and cruise, blade taper and twist constraints, maximum
        sectional lift coefficients and the ratios of the shape exponents.
    """
    prop_rotor       = type(rotor) == RCAIDE.Library.Components.Powertrain.Converters.Prop_Rotor
    results          = rotor_design_results(rotor)
    alpha            = rotor.optimization_parameters.multiobjective_aeroacoustic_weight
    beta             = rotor.optimization_parameters.multiobjective_performance_weight
    gamma            = rotor.optimization_parameters.multiobjective_acoustic_weight
    ideal_SPL        = rotor.optimization_parameters.ideal_SPL_dBA
    ideal_efficiency = rotor.optimization_parameters.ideal_efficiency
    ideal_FoM        = rotor.optimization_parameters.ideal_figure_of_merit
    FM_hover         = np.nan_to_num(results.hover.figure_of_merit)

    outputs = {}
    outputs['max_sectional_cl_hover']  = results.hover.max_sectional_cl
    outputs['chord_p_to_q_ratio']      = rotor.chord_p/rotor.chord_q
    outputs['twist_p_to_q_ratio']      = rotor.twist_p/rotor.twist_q
    outputs['blade_taper_constraint']  = rotor.chord_distribution[-1]/rotor.chord_distribution[0]
    outputs['blade_twist_constraint']  = rotor.twist_distribution[0] - rotor.twist_distribution[-1]

    # thrust or power residuals
    if rotor.hover.design_thrust == None:
        outputs['hover_thrust_power_residual'] = abs(results.hover.power - rotor.hover.design_power) / rotor.hover.design_power
    else:
        outputs['hover_thrust_power_residual'] = abs(results.hover.thrust - rotor.hover.design_thrust) /rotor.hover.design_thrust
    if rotor.oei.design_thrust == None:
        outputs['oei_thrust_power_residual'] = abs(results.oei.power - rotor.oei.design_power) / rotor.oei.design_power
    else:
        outputs['oei_thrust_power_residual'] = abs(results.oei.thrust - rotor.oei.design_thrust) /rotor.oei.design_thrust
    if prop_rotor:
        if rotor.cruise.design_thrust == None:
            outputs['cruise_thrust_power_residual'] = abs(results.cruise.power - rotor.cruise.design_power) /rotor.cruise.design_power
        else:
            outputs['cruise_thrust_power_residual'] = abs(results.cruise.thrust - rotor.cruise.design_thrust) /rotor.cruise.design_thrust
        outputs['max_sectional_cl_cruise'] = results.cruise.max_sectional_cl

    # objective
    performance_objective = ((ideal_FoM - FM_hover)/ideal_FoM)*beta +  ((ideal_efficiency - results.cruise.efficiency)/ideal_efficiency)*(1-beta)
    acoustic_objective    = ((results.hover.mean_SPL  - ideal_SPL)/ideal_SPL)*gamma  + ((results.cruise.mean_SPL - ideal_SPL)/ideal_SPL)*(1-gamma)
    outputs['objective']  = performance_objective*alpha + acoustic_objective*(1-alpha)

    if print_iterations:
        print("Performance Obj              : " + str(performance_objective))
        print("Acoustic Obj                 : " + str(acoustic_objective))
        print("Aeroacoustic Obj             : " + str(outputs['objective']))
        print("Blade Taper                  : " + str(outputs['blade_taper_constraint']))
        print("Hover RPM                    : " + str(results.hover.omega/Units.rpm))
        print("Hover Thrust, Power          : " + str(results.hover.thrust) + ", " + str(results.hover.power))
        print("Hover Average SPL            : " + str(results.hover.mean_SPL))
        print("Hover Tip Mach               : " + str(rotor.hover.design_tip_mach))
        print("Hover Figure of Merit        : " + str(FM_hover))
        print("OEI Thrust, Power            : " + str(results.oei.thrust) + ", " + str(results.oei.power))
        if prop_rotor:
            print("Cruise RPM                   : " + str(results.cruise.omega/Units.rpm))
            print("Cruise Thrust, Power         : " + str(results.cruise.thrust) + ", " + str(results.cruise.power))
            print("Cruise Efficiency            : " + str(results.cruise.efficiency))
        print("\n")
    return outputs
