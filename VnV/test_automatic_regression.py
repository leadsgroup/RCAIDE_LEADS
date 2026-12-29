# test_automatic_regression.py
import pytest
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

import sys, os, traceback, time

# Adjust this path as needed so Python can see "Tests" and "Vehicles" directories:
sys.path.append(os.path.join(sys.path[0], 'Vehicles'))
sys.path.append(os.path.join(sys.path[0], 'Vehicles', 'Rotors'))

modules = [ 
    'Verification/analysis_aerodynamics/airfoil_panel_method_test.py',    
    'Verification/analysis_aerodynamics/test_flat_plate_skin_friction.py',
    'Verification/analysis_aerodynamics/test_transonic_lift_wave_drag.py',
    'Verification/analysis_aerodynamics/airfoil_panel_method_convergence.py', 
    'Verification/analysis_aerodynamics/VLM_moving_surface_test.py',   
    'Verification/analysis_aerodynamics/AVL_test.py',  
    'Verification/analysis_aerodynamics/VLM_aerodynamics_test.py',
    'Verification/analysis_aerodynamics/compound_control_surfaces_test.py',
    'Verification/analysis_aerodynamics/test_flap_profile_drag.py',
    'Verification/analysis_aerodynamics/test_high_lift_induced_drag.py',
    'Verification/analysis_aerodynamics/test_surrogate_body_axis_forces.py',
    'Verification/analysis_aerodynamics/test_lattice_continuity.py',
    'Verification/analysis_aerodynamics/test_lattice_panels_by_segment.py',
    'Verification/analysis_aerodynamics/test_landing_gear_drag.py',
    'Verification/analysis_aerodynamics/test_parasite_drag_nacelle.py',
    'Verification/analysis_aerodynamics/test_surrogate_inputs.py',
    'Verification/analysis_aerodynamics/test_vortex_strength_surrogate.py',
    'Verification/framework_core/test_declared_values.py',
    'Verification/framework_core/test_class_defaults.py',
    'Verification/framework_core/test_vehicle_methods_declare_values.py',
    'Verification/analysis_aerodynamics/test_vortex_lattice_memory.py',
    'Verification/analysis_aerodynamics/test_control_surface_span.py',
    'Verification/analysis_aerodynamics/test_surrogate_training_deflections.py',
    'Verification/analysis_aerodynamics/test_vortex_lattice_training_reuse.py',
    'Verification/analysis_aerodynamics/test_vertical_surface_control.py',
    'Verification/analysis_aerodynamics/test_induced_drag_nonplanar.py',
    'Verification/analysis_stability/test_compute_neutral_point.py',
    'Verification/network_turbofan/test_turbofan_matching_floor.py',
    'Verification/network_turbojet/test_turbojet_matching_floor.py',
    'Verification/network_turbofan/test_turbofan_offtake.py',
    'Verification/network_turbofan/test_solve_turbofan_offdesign_jax.py',
    'Verification/network_turbojet/test_solve_turbojet_offdesign_jax.py',
    'Verification/network_turboprop/test_solve_turboprop_offdesign_jax.py',
    'Verification/network_turbofan/test_turbofan_nozzle_sizing.py',
    'Verification/powertrain/test_compute_battery_properties.py',
    'Verification/powertrain/test_battery_segment_continuity.py',
    'Verification/powertrain/test_battery_recharge_segment.py',
    'Verification/powertrain/test_section_overlap.py',
    'Verification/powertrain/test_larminie_current_density.py',
    'Verification/powertrain/test_air_cooled_performance.py',
    'Verification/powertrain/test_compression_nozzle_compressibility.py',
    'Verification/powertrain/test_rotor_2d_analysis.py',
    'Verification/powertrain/test_rotor_sweep.py',
    'Verification/powertrain/test_lfp_cell_voltage.py',
    'Verification/powertrain/test_pem_current_density.py',
    'Verification/powertrain/test_fuel_cell_stack_sizing.py',
    'Verification/powertrain/test_compute_reformer_performance.py',
    'Verification/powertrain/test_design_optimal_motor.py',
    'Verification/powertrain/test_design_optimal_generator.py',
    'Verification/aircraft_performance/landing_field_length_test.py',
    'Verification/aircraft_performance/payload_range_test.py',
    'Verification/aircraft_performance/test_payload_range_with_stability.py',
    'Verification/aircraft_performance/take_off_field_length_test.py',
    'Verification/aircraft_performance/test_take_off_field_length_turboprop.py',
    'Verification/aircraft_performance/rate_of_climb_test.py',
    'Verification/aircraft_performance/take_off_weight_from_tofl_test.py',
    'Verification/aircraft_performance/noise_certification_test.py',
    'Verification/aircraft_performance/loading_and_trim_diagram_test.py',
    'Verification/aircraft_performance/V_n_diagram_test.py', 
    'Verification/atmosphere/atmosphere.py',
    'Verification/atmosphere/constant_temperature.py',
    'Verification/analysis_aerostructures/test_beam_closed_form.py',
    'Verification/analysis_aerostructures/test_component_masses.py',
    'Verification/analysis_aerostructures/test_spar_cutouts.py',
    'Verification/analysis_aerostructures/test_structural_surrogate.py',
    'Verification/analysis_aerostructures/test_static_aeroelastic_model.py',
    'Verification/analysis_aerostructures/test_flexible_wing_cruise.py',
    'Verification/analysis_aerostructures/test_maneuver_load_cases.py',
    'Verification/analysis_aerostructures/test_size_wingbox.py',
    'Verification/analysis_aerostructures/test_wing_beam_layout.py',
    'Verification/analysis_emissions/emissions_test.py',
    'Verification/analysis_emissions/LTO_Emissions.py',   
    'Verification/analysis_aeroacoustics/digital_elevation_test.py',  
    'Verification/analysis_aeroacoustics/frequency_domain_test.py', 
    'Verification/analysis_aeroacoustics/empirical_jet_noise_test.py',
    'Verification/analysis_aeroacoustics/test_EPNL_noise_metric.py',
    'Verification/analysis_stability/trimmed_flight_test.py', 
    'Verification/analysis_stability/untrimmed_flight_test.py', 
    'Verification/analysis_stability/test_lateral_derivative_signs.py',
    'Verification/analysis_stability/test_lift_carries_weight.py',
    'Verification/analysis_stability/test_crosswind_sideslip.py',
    'Verification/analysis_weights/operating_empty_weight_test.py',
    'Verification/analysis_weights/cg_and_moi_test.py',
    'Verification/analysis_weights/test_update_moments_of_inertia.py',
    'Verification/analysis_weights/test_evtol_operating_empty_weight.py',
    'Verification/analysis_weights/test_mass_properties_repeatable.py',
    'Verification/analysis_weights/test_flops_weights_vs_aviary.py',
    'Verification/analysis_weights/test_weight_bookkeeping.py',
    'Verification/analysis_weights/test_wing_weight_method.py',
    'Verification/analysis_weights/test_compute_wing_center_of_gravity.py',
    'Verification/analysis_weights/test_reference_wing.py',
    'Verification/analysis_weights/test_component_center_of_gravity_placement.py',
    'Verification/geometry/test_control_surface_area.py',
    'Verification/geometry/airfoil_import_test.py',
    'Verification/geometry/test_wing_planform_one_sided.py',
    'Verification/mission_segments/test_dynamic_pressure_segments.py',
    'Verification/external_interfaces/test_openvsp_import_scaling.py',
    'Verification/geometry/airfoil_interpolation_test.py',
    'Verification/geometry/fuselage_planform_compute.py',
    'Verification/geometry/populate_control_sections_test.py',
    'Verification/geometry/test_solids.py',
    'Verification/geometry/test_lopa_cabin_taper.py',
    'Verification/geometry/test_cabin_exits.py',
    'Verification/future_capability_coverage/coverage_test.py', 
    'Verification/network_vtol/vtol_aircraft_test.py',     
    'Verification/network_electric/battery_electric_aircraft_test.py',
    'Verification/network_electric/electric_ducted_fan_aircraft_test.py',
    'Verification/network_electric/test_identical_ducted_fan_reuse.py',
    'Verification/network_fuel_cell/hydrogen_fuel_cell_aircraft_test.py', 
    'Verification/network_hybrid/hybrid_network_test.py',
    'Verification/network_hybrid/dual_bus_power_split_test.py',
    'Verification/network_hydrogen/bwb_hydrogen_test.py',
    'Verification/network_hydrogen/bwb_hydrogen_boil_off_fidelity_test.py',
    'Verification/network_turbofan/turbofan_network_test.py',  
    'Verification/network_turbojet/turbojet_network_test.py',
    'Verification/network_turboprop/turboprop_network_test.py',
    'Verification/network_turboshaft/turboshaft_network_test.py',
    'Verification/network_turboshaft/test_identical_turboshaft_reuse.py',
    'Verification/network_internal_combustion_engine/ICE_test.py',
    'Verification/network_internal_combustion_engine/ICE_constant_speed_test.py',
    'Verification/network_internal_combustion_engine/test_identical_propulsor_reuse.py',
    'Verification/optimization/test_minimize.py',
    'Verification/solver_numerics/hp_decomposition_test.py',
    'Verification/solver_numerics/test_quadrature_weights.py',
    'Verification/solver_numerics/test_soft_max_power.py',
    'Verification/solver_numerics/test_segment_layout.py',
    'Verification/solver_numerics/test_compiled_jacobian_fallback.py',
    'Verification/derivatives/test_derivative_check.py',
    'Verification/derivatives/test_compiled_signature.py',
    'Verification/derivatives/test_compiled_program_sharing.py',
    'Verification/derivatives/test_core_functions_jax.py',
    'Verification/derivatives/test_mission_framework_jax.py',
    'Verification/derivatives/test_mission_derivative_jax.py',
    'Verification/derivatives/test_design_problem_jax.py',
    'Verification/derivatives/test_design_problem_compile_once_jax.py',
    'Verification/derivatives/test_mission_solver_jacobian_jax.py',
    'Verification/derivatives/test_vortex_lattice_jax.py',
    'Verification/derivatives/test_solids_jax.py',
    'Verification/derivatives/test_beam_jax.py',
    'Verification/derivatives/test_wing_response_jax.py',
    'Verification/derivatives/test_aeroelastic_coupling_jax.py',
    'Verification/derivatives/test_limit_load_response_jax.py',
    'Verification/derivatives/test_design_problem_limit_loads_jax.py',
    'Verification/derivatives/test_direct_lattice_segment_jax.py',
    'Verification/derivatives/test_segment_initialize_jax.py',
    'Verification/derivatives/test_segment_links_jax.py',
    'Verification/derivatives/test_performance_analyses_jax.py',
    'Verification/solver_numerics/test_segment_layout_vehicles.py',
    'Verification/solver_numerics/test_solver_layout_io.py',
    'Verification/framework_core/test_data_copy_values.py',
    'Verification/plots/test_generate_3d_wing_points.py',
    'Verification/framework_core/test_configurations.py',
    'Verification/plots/plot_test.py', 
    'Verification/powertrain/rotor_performance_test.py',
    'Verification/powertrain/test_compute_power_available.py',
    'Verification/powertrain/test_distributor_power_fractions.py',
    'Verification/powertrain/test_ducted_fan_conditions_schema.py',
    'Verification/powertrain/test_inverter.py',
    'Verification/powertrain/test_rotor_conditions_schema.py',
    'Verification/powertrain/propeller_non_uniform_inflow.py',
    'Verification/powertrain/propeller_wing_interaction_test.py',
    'Verification/powertrain/aero_propulsion_coupling_test.py',
    'Verification/powertrain/generator_test.py',
    'Verification/powertrain/motor_test.py',
    'Verification/powertrain/reformer_test.py',
    'Verification/powertrain/reformer_fuel_cell_test.py',
    'Verification/powertrain/battery_cell.py',
    'Verification/powertrain/fuel_cell.py',
    'Verification/powertrain/fuel_tank_volume_test.py',
    'Verification/powertrain/test_fuel_load_rules.py',
    'Verification/powertrain/cryogenic_tank_performance_test.py',
    'Verification/powertrain/test_cryogenic_tank_jax.py',
    'Verification/powertrain/test_cryogenic_tank_rates_jax.py',
    'Verification/powertrain/test_cryogenic_tank_march.py',
    'Verification/powertrain/test_cryogenic_tank_heater_solve.py',
    'Verification/powertrain/test_wake_model.py',
    'Validation/converters/test_dc_motor_validation.py',
    'Validation/converters/test_pmsm_motor_validation.py',
    'Validation/converters/test_rotor_validation.py',
    'Validation/propulsors/test_turbofan_validation.py',
    'Validation/aeroacoustics/test_Boeing_737_noise_certification.py',
    'Validation/aerodynamic_and_stability/test_CRM_aerodynamics.py',
    'Validation/aerodynamic_and_stability/test_navion_stability.py',
    'Validation/aircraft_performance/test_Boeing_787_payload_range.py',
    'Validation/powertrain/test_cryogenic_tank_self_pressurization.py',
]

def run_module_test(module_path):
    """
    Helper function to import the module, call module.main(), and
    return True (passed) or False (failed).
    """
    original_dir = os.getcwd()
    passed = False
    start_time = time.time()

    try:
        regression_dir = os.path.dirname(os.path.abspath(__file__))
        sys.path.append(regression_dir)

        full_module_path = os.path.join(regression_dir, module_path)
        test_dir = os.path.dirname(full_module_path)
        module_name = os.path.basename(module_path)

        print(f'# ---------------------------------------------------------------------')
        print(f'# Start Test: {full_module_path}')
        sys.stdout.flush()

        if not os.path.exists(full_module_path):
            raise FileNotFoundError(f'File {full_module_path} does not exist')

        # Change directory so the test can run as expected
        if test_dir:
            sys.path.append(test_dir)
            os.chdir(test_dir)

        name = os.path.splitext(module_name)[0]
        module = __import__(name)
        module.main()  # The test module must define a main()

        passed = True

    except Exception:
        sys.stderr.write('Test Failed:\n')
        sys.stderr.write(traceback.format_exc())
        sys.stderr.write('\n')
        sys.stderr.flush()

    finally:
        plt.close('all')
        os.chdir(original_dir)
        elapsed = (time.time() - start_time) / 60
        if passed:
            print(f'# Passed: {module_name}')
        else:
            print(f'# FAILED: {module_name}')
        print(f'# Test Duration: {elapsed:.4f} min\n')
        sys.stdout.flush()
        sys.stderr.flush()
        for fname in os.listdir(os.path.dirname(os.path.abspath(sys.argv[0]))):
            if fname.endswith(".pkl"):
                os.remove(os.path.join(os.path.dirname(os.path.abspath(sys.argv[0])), fname))

    return passed

@pytest.mark.parametrize("module_path", modules)
def test_each_module(module_path):
    """
    This creates one pytest test for each item in 'modules'.
    We'll simply assert that 'run_module_test()' returns True.
    """
    result = run_module_test(module_path)
    assert result, f"Module {module_path} failed!"

# If you also want the old "all-or-nothing" approach, keep it here but remove sys.exit
def regressions():
    """
    (Optional) A single function to run all modules in one go, if you want it.
    But remove 'sys.exit(...)' so it doesn't kill the whole pytest run.
    """
    results = {}
    print('# ---------------------------------------------------------------------')
    print('#   RCAIDE-UIUC Automatic Verification and Validation')
    print('#   {}'.format(time.strftime("%B %d, %Y - %H:%M:%S", time.gmtime())))
    print('# ---------------------------------------------------------------------\n')

    all_pass = True
    for module_path in modules:
        passed = run_module_test(module_path)
        results[module_path] = passed
        if not passed:
            all_pass = False
    
    # Final report
    print('# ---------------------------------------------------------------------')
    print('Final Results')
    for m, passed in results.items():
        print('Passed - ' + m if passed else 'FAILED - ' + m)

    return all_pass

if __name__ == '__main__':
    # If you run directly: use your single function approach (no sys.exit).
    all_passed = regressions()
    if all_passed:
        sys.exit(0)
    else:
        sys.exit(1)
