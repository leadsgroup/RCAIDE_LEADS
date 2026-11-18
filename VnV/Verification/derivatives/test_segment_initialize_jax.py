# VnV/Verification/derivatives/test_segment_initialize_jax.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units, Data, set_at
from RCAIDE.Framework.Mission import Segments

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # The initial conditions a segment's setup writes (velocity, position, altitude, time) from its settings, on
    # NumPy against closed-form profiles, then on JAX: values against NumPy and compiled, and forward and reverse
    # derivatives with respect to every setting against central differences. Setups written with in-place array
    # writes cannot be traced by JAX; these are written with set_at.
    check_values()
    try:
        import jax
    except ImportError:
        print("JAX is not installed (pip install RCAIDE[ad]); JAX checks skipped")
        return
    jax.config.update("jax_enable_x64", True)
    check_derivatives_of_setups()
    check_derivatives_of_other_setups()
    check_altitude_iteration()
    print('test_segment_initialize_jax passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_values():
    # each setup on NumPy against its profile written out from the segment's settings
    for name, make, expected in CASES:
        segment = set_up(make, *SETTINGS[name])
        t       = segment.state.numerics.dimensionless.control_points[:, 0]
        for path, values in expected(t, *SETTINGS[name]).items():
            computed = value_at(segment.state.conditions, path)
            error    = np.max(np.abs(computed - values)) / max(np.max(np.abs(values)), 1.)
            print(f"  {name} {path}: largest difference from the closed form {error:.1e}")
            assert error < 1e-12, f"{name} {path}: {computed} against {values}"
        # the starting guess of a ground roll's velocity unknowns: the speed profile after its first point
        if 'ground_velocity' in segment.state.unknowns.mission.keys():
            guess    = np.ravel(segment.state.unknowns.mission.ground_velocity)
            expected = expected(t, *SETTINGS[name])['frames.inertial.velocity_vector[:,0]'][1:]
            error    = np.max(np.abs(guess - expected)) / np.max(np.abs(expected))
            print(f"  {name} starting guess of the ground velocity: largest difference from the closed form {error:.1e}")
            assert error < 1e-12, f"{name}: starting guess {guess} against {expected}"
    return


def check_derivatives_of_setups():
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    for name, make, expected in CASES:
        settings = SETTINGS[name]
        paths    = list(expected(np.zeros(1), *settings).keys())

        def written(*values):
            segment = set_up(make, *[value[0] for value in values])
            return tuple(value_at(segment.state.conditions, path) for path in paths)

        report = check_derivatives(written, tuple(np.array([value], dtype=float) for value in settings), n_directions=2, compiled=True)
        print(f"  {name}: values {report.value_error:.1e}, compiled {report.compiled_error:.1e}, derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
        assert report.passed, f"{name}: {report}"
        reached = [float(np.max(np.abs(s))) for s in report.input_sensitivity]
        assert min(reached) > 0, f"{name}: settings that do not reach the conditions: {reached}"
    return

def check_derivatives_of_other_setups():
    # segment types checked on JAX only (NumPy against the previous code when they were converted): the conditions
    # they write against NumPy and compiled, and their derivatives with respect to every setting
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    for make, settings in OTHER_CASES:
        names = list(settings.keys())

        def written(*values):
            segment = make()
            segment.analyses.atmosphere = atmosphere
            segment.process.initialize.expand_state(segment)
            segment.process.initialize.differentials(segment)
            for name, value in zip(names, values):
                segment[name] = value[0]
            # a constant throttle climb's path angle follows from its angle of attack and pitch unknowns
            if make in (Segments.Climb.Constant_Throttle_Constant_Speed, Segments.Descent.Constant_Throttle_Constant_Speed):
                n = segment.state.numerics.number_of_control_points
                segment.state.unknowns.mission.angle_of_attack = np.linspace(2., 4., n)[:, None] * Units.deg
                segment.state.unknowns.mission.pitch_angle     = np.linspace(6., 9., n)[:, None] * Units.deg
            # segments with altitude unknowns get them from the mission pre-process, made here as it does
            if segment.assigned_control_variables.altitude.active:
                segment.state.unknowns.mission.altitude = 0. * segment.state.ones_row(1)
            # as does the set-throttle point its acceleration unknown
            if make is Segments.Single_Point.Set_Speed_Set_Throttle:
                segment.state.unknowns.mission.acceleration = np.array([[0.4]])
            run_setup_steps(segment)
            return tuple(value_of(segment.state.conditions, path) for path in WRITTEN if has_path(segment.state.conditions, path))

        report = check_derivatives(written, tuple(np.array([settings[name]], dtype=float) for name in names), n_directions=2, compiled=True)
        print(f"  {make.__name__}: values {report.value_error:.1e}, compiled {report.compiled_error:.1e}, derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
        assert report.passed, f"{make.__name__}: {report}"
        reached = {name: float(np.max(np.abs(s))) for name, s in zip(names, report.input_sensitivity)}
        assert min(reached.values()) > 0, f"{make.__name__}: settings that do not reach the conditions: {reached}"
    return

def check_altitude_iteration():
    # the shared iteration steps of segments with altitude unknowns: the duration, time and altitude integrated from the
    # vertical speed, and the altitude residual, on JAX against NumPy and central differences
    from RCAIDE.Library.Methods.Utilities.derivative_check import check_derivatives
    from RCAIDE.Library.Mission.Common.Update import time_and_altitude_from_vertical_speed
    from RCAIDE.Library.Mission.Common.Residuals import altitude as altitude_residual

    def iterated(altitude_start, altitude_end, vertical_speed, altitudes):
        segment = Segments.Climb.Constant_Mach_Constant_Angle()
        segment.process.initialize.expand_state(segment)
        segment.process.initialize.differentials(segment)
        segment.altitude_start, segment.altitude_end = altitude_start[0], altitude_end[0]
        segment.state.unknowns.mission.altitude      = altitudes[:, None]
        segment.state.residuals.mission.altitude     = 0. * segment.state.ones_row(1)
        inertial = segment.state.conditions.frames.inertial
        inertial.velocity_vector = set_at(inertial.velocity_vector, (slice(None), 2), -vertical_speed)
        time_and_altitude_from_vertical_speed(segment)
        altitude_residual(segment)
        return (inertial.time, segment.state.conditions.freestream.altitude, segment.state.residuals.mission.altitude,
                segment.state.numerics.time.integrate)

    n      = Segments.Climb.Constant_Mach_Constant_Angle().state.numerics.number_of_control_points
    inputs = (np.array([2000.]), np.array([8000.]), np.linspace(6., 9., n), np.linspace(2100., 7900., n))
    report = check_derivatives(iterated, inputs, n_directions=2, compiled=True)
    print(f"  altitude iteration steps: values {report.value_error:.1e}, compiled {report.compiled_error:.1e}, derivatives {report.jvp_error:.1e}, reverse {report.vjp_consistency_error:.1e}")
    assert report.passed, f"altitude iteration steps: {report}"
    return

# the conditions arrays a segment setup can write
WRITTEN = ['frames.inertial.velocity_vector', 'frames.inertial.position_vector', 'freestream.altitude', 'frames.inertial.time',
           'frames.body.inertial_rotations', 'frames.body.velocity_vector', 'frames.planet.true_heading', 'frames.inertial.acceleration_vector',
           'static_stability.roll_rate', 'static_stability.pitch_rate', 'static_stability.yaw_rate', 'ground.incline', 'ground.friction_coefficient']

# segment types and settings of check_derivatives_of_other_setups
OTHER_CASES = [
    (Segments.Climb.Constant_Speed_Constant_Angle,  dict(altitude_start=500., altitude_end=3000., air_speed=120., climb_angle=4. * Units.deg, sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Linear_Speed_Constant_Rate,     dict(altitude_start=500., altitude_end=3000., air_speed_start=110., air_speed_end=140., climb_rate=7., sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Constant_Speed_Linear_Altitude, dict(altitude_start=500., altitude_end=3000., air_speed=120., distance=40. * Units.km, sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Constant_Mach_Linear_Altitude,  dict(altitude_start=4000., altitude_end=9000., mach_number=0.7, distance=80. * Units.km, sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Linear_Mach_Constant_Rate,      dict(altitude_start=4000., altitude_end=9000., mach_number_start=0.5, mach_number_end=0.75, climb_rate=9., sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Constant_Mach_Constant_Rate,    dict(altitude_start=4000., altitude_end=9000., mach_number=0.7, climb_rate=9., sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Constant_EAS_Constant_Rate,     dict(altitude_start=1000., altitude_end=6000., equivalent_air_speed=140., climb_rate=8., sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Constant_CAS_Constant_Rate,     dict(altitude_start=1000., altitude_end=6000., calibrated_air_speed=150., climb_rate=8., sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Constant_Throttle_Constant_Speed, dict(air_speed=120., sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Constant_Acceleration_Constant_Pitchrate_Constant_Angle,
                                                   dict(altitude_start=500., altitude_end=1500., air_speed_start=80., acceleration=1.5, climb_angle=5. * Units.deg,
                                                        pitch_initial=2. * Units.deg, pitch_final=8. * Units.deg, sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Constant_Dynamic_Pressure_Constant_Rate, dict(altitude_start=1000., altitude_end=6000., dynamic_pressure=9000., climb_rate=8., sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Constant_Mach_Constant_Angle,   dict(altitude_start=2000., altitude_end=8000., mach_number=0.6, climb_angle=3. * Units.deg, sideslip_angle=1. * Units.deg)),
    (Segments.Climb.Constant_Dynamic_Pressure_Constant_Angle, dict(altitude_start=2000., altitude_end=8000., dynamic_pressure=8000., climb_angle=3. * Units.deg, sideslip_angle=1. * Units.deg)),
    (Segments.Descent.Constant_Speed_Constant_Angle, dict(altitude_start=4000., altitude_end=1000., air_speed=110., descent_angle=3. * Units.deg, sideslip_angle=1. * Units.deg)),
    (Segments.Descent.Linear_Mach_Constant_Rate,    dict(altitude_start=9000., altitude_end=4000., mach_number_start=0.7, mach_number_end=0.5, descent_rate=8., sideslip_angle=1. * Units.deg)),
    (Segments.Descent.Constant_EAS_Constant_Rate,   dict(altitude_start=6000., altitude_end=1500., equivalent_air_speed=130., descent_rate=7., sideslip_angle=1. * Units.deg)),
    (Segments.Descent.Constant_CAS_Constant_Rate,   dict(altitude_start=6000., altitude_end=1500., calibrated_air_speed=140., descent_rate=7., sideslip_angle=1. * Units.deg)),
    (Segments.Descent.Constant_Throttle_Constant_Speed, dict(air_speed=120., sideslip_angle=1. * Units.deg)),
    (Segments.Cruise.Constant_Speed_Constant_Altitude_Loiter, dict(altitude=9000., time=1800., air_speed=210., sideslip_angle=1. * Units.deg)),
    (Segments.Cruise.Constant_Acceleration_Constant_Altitude, dict(altitude=9000., air_speed_start=150., air_speed_end=180., acceleration=0.8, sideslip_angle=1. * Units.deg)),
    (Segments.Cruise.Constant_Mach_Constant_Altitude, dict(altitude=10000., distance=500. * Units.km, mach_number=0.78, sideslip_angle=1. * Units.deg)),
    (Segments.Cruise.Constant_Mach_Constant_Altitude_Loiter, dict(altitude=10000., time=1200., mach_number=0.7, sideslip_angle=1. * Units.deg)),
    (Segments.Cruise.Constant_Dynamic_Pressure_Constant_Altitude, dict(altitude=8000., distance=200. * Units.km, dynamic_pressure=9000., sideslip_angle=1. * Units.deg)),
    (Segments.Cruise.Constant_Dynamic_Pressure_Constant_Altitude_Loiter, dict(altitude=8000., time=900., dynamic_pressure=9000., sideslip_angle=1. * Units.deg)),
    (Segments.Cruise.Constant_Pitch_Rate_Constant_Altitude, dict(altitude=6000., pitch_initial=1. * Units.deg, pitch_final=5. * Units.deg, pitch_rate=0.5 * Units.deg)),
    (Segments.Cruise.Constant_Acceleration_Constant_Pitchrate_Constant_Altitude,
                                                   dict(altitude=9000., air_speed_start=150., air_speed_end=180., acceleration=0.8, pitch_initial=4. * Units.deg,
                                                        pitch_final=2. * Units.deg, sideslip_angle=1. * Units.deg)),
    (Segments.Cruise.Curved_Constant_Radius_Constant_Speed_Constant_Altitude,
                                                   dict(altitude=3000., air_speed=110., turn_radius=4000., turn_angle=90. * Units.deg, true_course=10. * Units.deg,
                                                        sideslip_angle=1. * Units.deg)),
    (Segments.Single_Point.Set_Speed_Set_Altitude, dict(altitude=3000., air_speed=180., sideslip_angle=1. * Units.deg, linear_acceleration_x=0.2, linear_acceleration_y=0.1,
                                                        linear_acceleration_z=-0.3, roll_rate=0.01, pitch_rate=0.02, yaw_rate=0.03)),
    (Segments.Single_Point.Set_Speed_Set_Altitude_AVL_Trimmed, dict(altitude=3000., air_speed=180., sideslip_angle=1. * Units.deg, linear_acceleration_x=0.2,
                                                        linear_acceleration_y=0.1, linear_acceleration_z=-0.3, roll_rate=0.01, pitch_rate=0.02, yaw_rate=0.03)),
    (Segments.Single_Point.Set_Speed_Set_Altitude_No_Propulsion, dict(altitude=3000., air_speed=180., sideslip_angle=1. * Units.deg, linear_acceleration_x=0.2,
                                                        linear_acceleration_y=0.1, linear_acceleration_z=-0.3, roll_rate=0.01, pitch_rate=0.02, yaw_rate=0.03)),
    (Segments.Single_Point.Set_Speed_Set_Throttle, dict(altitude=3000., air_speed=180., sideslip_angle=1. * Units.deg, linear_acceleration_z=-0.3, roll_rate=0.01,
                                                        pitch_rate=0.02, yaw_rate=0.03)),
    (Segments.Untrimmed.Untrimmed,                 dict(altitude=3000., air_speed=180., sideslip_angle=1. * Units.deg, linear_acceleration_x=0.2, linear_acceleration_y=0.1,
                                                        linear_acceleration_z=-0.3, roll_rate=0.01, pitch_rate=0.02, yaw_rate=0.03)),
    (Segments.Ground.Taxi,                         dict(altitude=10., air_speed=12., distance=800., ground_incline=0.01, friction_coefficient=0.03)),
    (Segments.Ground.Dormancy,                     dict(time=3600.)),
    (Segments.Vertical_Flight.Climb,               dict(altitude_start=20., altitude_end=150., climb_rate=3.)),
    (Segments.Vertical_Flight.Descent,             dict(altitude_start=300., altitude_end=20., descent_rate=2.)),
    (Segments.Vertical_Flight.Hover,               dict(altitude=100., time=60.)),
]

# ----------------------------------------------------------------------------------------------------------------------
#  Segments and their closed-form profiles
# ----------------------------------------------------------------------------------------------------------------------
def climb(segment, altitude_start, altitude_end, air_speed, climb_rate, sideslip):
    segment.altitude_start, segment.altitude_end, segment.air_speed, segment.climb_rate, segment.sideslip_angle = altitude_start, altitude_end, air_speed, climb_rate, sideslip

def climb_profile(t, altitude_start, altitude_end, air_speed, climb_rate, sideslip):
    altitude = altitude_start + t * (altitude_end - altitude_start)
    v_xy     = np.sqrt(air_speed ** 2 - climb_rate ** 2)
    return {'freestream.altitude[:,0]': altitude, 'frames.inertial.position_vector[:,2]': -altitude,
            'frames.inertial.velocity_vector[:,0]': np.cos(sideslip) * v_xy + 0 * t, 'frames.inertial.velocity_vector[:,1]': np.sin(sideslip) * v_xy + 0 * t,
            'frames.inertial.velocity_vector[:,2]': -climb_rate + 0 * t}

def descent(segment, altitude_start, altitude_end, air_speed, descent_rate, sideslip):
    segment.altitude_start, segment.altitude_end, segment.air_speed, segment.descent_rate, segment.sideslip_angle = altitude_start, altitude_end, air_speed, descent_rate, sideslip

def descent_profile(t, altitude_start, altitude_end, air_speed, descent_rate, sideslip):
    altitude = altitude_start + t * (altitude_end - altitude_start)
    v_xy     = np.sqrt(air_speed ** 2 - descent_rate ** 2)
    return {'freestream.altitude[:,0]': altitude, 'frames.inertial.position_vector[:,2]': -altitude,
            'frames.inertial.velocity_vector[:,0]': np.cos(sideslip) * v_xy + 0 * t, 'frames.inertial.velocity_vector[:,1]': np.sin(sideslip) * v_xy + 0 * t,
            'frames.inertial.velocity_vector[:,2]': descent_rate + 0 * t}

def linear_descent(segment, altitude_start, altitude_end, speed_start, speed_end, descent_rate, sideslip):
    segment.altitude_start, segment.altitude_end, segment.air_speed_start, segment.air_speed_end = altitude_start, altitude_end, speed_start, speed_end
    segment.descent_rate, segment.sideslip_angle = descent_rate, sideslip

def linear_descent_profile(t, altitude_start, altitude_end, speed_start, speed_end, descent_rate, sideslip):
    altitude = altitude_start + t * (altitude_end - altitude_start)
    v_xy     = np.sqrt((speed_start + t * (speed_end - speed_start)) ** 2 - descent_rate ** 2)
    return {'freestream.altitude[:,0]': altitude, 'frames.inertial.position_vector[:,2]': -altitude,
            'frames.inertial.velocity_vector[:,0]': np.cos(sideslip) * v_xy, 'frames.inertial.velocity_vector[:,1]': np.sin(sideslip) * v_xy,
            'frames.inertial.velocity_vector[:,2]': descent_rate + 0 * t}

def cruise(segment, altitude, distance, air_speed, sideslip, start_time):
    segment.altitude, segment.distance, segment.air_speed, segment.sideslip_angle = altitude, distance, air_speed, sideslip
    inertial      = segment.state.conditions.frames.inertial
    inertial.time = set_at(inertial.time, (0, 0), start_time)

def cruise_profile(t, altitude, distance, air_speed, sideslip, start_time):
    return {'freestream.altitude[:,0]': altitude + 0 * t, 'frames.inertial.position_vector[:,2]': -altitude + 0 * t,
            'frames.inertial.velocity_vector[:,0]': np.cos(sideslip) * air_speed + 0 * t, 'frames.inertial.velocity_vector[:,1]': np.sin(sideslip) * air_speed + 0 * t,
            'frames.inertial.time[:,0]': start_time + t * distance / air_speed}

def takeoff(segment, altitude, speed_start, speed_end, friction, mass):
    segment.altitude, segment.velocity_start, segment.velocity_end, segment.friction_coefficient = altitude, speed_start, speed_end, friction
    segment.analyses.vehicle = Data(mass_properties=Data(takeoff=mass))

def landing(segment, altitude, speed_start, speed_end, friction):
    segment.altitude, segment.velocity_start, segment.velocity_end, segment.friction_coefficient = altitude, speed_start, speed_end, friction

def landing_profile(t, altitude, speed_start, speed_end, friction):
    return {'frames.inertial.velocity_vector[:,0]': speed_start + t * (speed_end - speed_start), 'freestream.altitude[:,0]': altitude + 0 * t,
            'frames.inertial.position_vector[:,2]': -altitude + 0 * t, 'ground.friction_coefficient[:,0]': friction + 0 * t}

def takeoff_profile(t, altitude, speed_start, speed_end, friction, mass):
    return {'frames.inertial.velocity_vector[:,0]': speed_start + t * (speed_end - speed_start), 'freestream.altitude[:,0]': altitude + 0 * t,
            'frames.inertial.position_vector[:,2]': -altitude + 0 * t, 'ground.friction_coefficient[:,0]': friction + 0 * t,
            'weights.vehicle.mass[:,0]': mass + 0 * t}

CASES = [('climb at constant speed and rate',   Segments.Climb.Constant_Speed_Constant_Rate,     climb_profile),
         ('cruise at constant speed',           Segments.Cruise.Constant_Speed_Constant_Altitude, cruise_profile),
         ('descent at constant speed and rate', Segments.Descent.Constant_Speed_Constant_Rate,   descent_profile),
         ('descent at linear speed',            Segments.Descent.Linear_Speed_Constant_Rate,     linear_descent_profile),
         ('takeoff ground roll',                Segments.Ground.Takeoff,                         takeoff_profile),
         ('landing ground roll',                Segments.Ground.Landing,                         landing_profile)]
WRITERS  = {Segments.Climb.Constant_Speed_Constant_Rate: climb, Segments.Cruise.Constant_Speed_Constant_Altitude: cruise,
            Segments.Descent.Constant_Speed_Constant_Rate: descent, Segments.Descent.Linear_Speed_Constant_Rate: linear_descent,
            Segments.Ground.Takeoff: takeoff, Segments.Ground.Landing: landing}
SETTINGS = {'climb at constant speed and rate':   (500., 3000., 120., 8., 2. * Units.deg),
            'cruise at constant speed':           (9000., 400. * Units.km, 220., 1. * Units.deg, 600.),
            'descent at constant speed and rate': (6000., 2000., 150., 6., 1.5 * Units.deg),
            'descent at linear speed':            (4000., 1000., 160., 120., 5., 0.5 * Units.deg),
            'takeoff ground roll':                (100., 5., 75., 0.04, 70000.),
            'landing ground roll':                (50., 70., 5., 0.4)}


def set_up(make, *settings):
    """A segment of one class with its state expanded, its settings written, and its initial conditions set up."""
    segment = make()
    segment.process.initialize.expand_state(segment)
    segment.process.initialize.differentials(segment)
    WRITERS[make](segment, *settings)
    run_setup_steps(segment)
    return segment


def run_setup_steps(segment):
    """The starting guess and the conditions of a segment's setup, in the order the segment runs them."""
    for key in segment.process.initialize.keys():
        if key in ('unknowns', 'conditions'):
            segment.process.initialize[key](segment)
    return


def has_path(conditions, path):
    """Whether a segment's conditions hold an array named like 'frames.inertial.time'."""
    node = conditions
    for key in path.split('.'):
        if key not in node.keys():
            return False
        node = node[key]
    return True


def value_of(conditions, path):
    """The conditions array named like 'frames.inertial.time'."""
    node = conditions
    for key in path.split('.'):
        node = node[key]
    return node


def value_at(conditions, path):
    """The column of a conditions array named like 'frames.inertial.velocity_vector[:,0]'."""
    name, column = path.split('[:,')
    node = conditions
    for key in name.split('.'):
        node = node[key]
    return node[:, int(column[:-1])]


if __name__ == '__main__':
    main()
