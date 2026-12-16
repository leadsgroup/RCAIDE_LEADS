# VnV/Verification/mission_segments/test_dynamic_pressure_segments.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

import RCAIDE
from RCAIDE.Framework.Core import Units

# ----------------------------------------------------------------------------------------------------------------------
#  main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    # A segment flown at a set dynamic pressure q has the airspeed V = sqrt(2 q / rho), with rho the density at the
    # altitude of the segment. The three segment types are set up alone and their speed is checked against the
    # density of the US Standard Atmosphere 1976 at their own altitudes, taken from the atmosphere analysis directly.
    segments = RCAIDE.Framework.Mission.Segments
    cruise   = segments.Cruise.Constant_Dynamic_Pressure_Constant_Altitude()
    cruise.altitude, cruise.distance = 10. * Units.km, 100. * Units.km
    check_dynamic_pressure('cruise', cruise, 12000., [10. * Units.km] * 2)

    loiter   = segments.Cruise.Constant_Dynamic_Pressure_Constant_Altitude_Loiter()
    loiter.altitude, loiter.time = 4. * Units.km, 600.
    check_dynamic_pressure('loiter', loiter, 9000., [4. * Units.km] * 2)

    climb    = segments.Climb.Constant_Dynamic_Pressure_Constant_Rate()
    climb.altitude_start, climb.altitude_end, climb.climb_rate = 3. * Units.km, 8. * Units.km, 5.
    check_dynamic_pressure('climb', climb, 12000., [3. * Units.km, 8. * Units.km])
    print('test_dynamic_pressure_segments passed')
    return

# ----------------------------------------------------------------------------------------------------------------------
#  Checks
# ----------------------------------------------------------------------------------------------------------------------
def check_dynamic_pressure(name, segment, dynamic_pressure, end_altitudes, tolerance=1e-10):
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    analyses   = RCAIDE.Framework.Analyses.Vehicle()
    analyses.append(atmosphere)
    analyses.append(RCAIDE.Framework.Analyses.Planets.Earth())
    segment.analyses.extend(analyses)
    segment.dynamic_pressure = dynamic_pressure
    segment.process.initialize.expand_state(segment)
    segment.process.initialize.differentials(segment)
    segment.process.initialize.conditions(segment)

    conditions = segment.state.conditions
    speed      = np.linalg.norm(conditions.frames.inertial.velocity_vector, axis=1)
    for point, altitude in zip((0, -1), end_altitudes):
        assert abs(conditions.freestream.altitude[point, 0] - altitude) <= 1e-9 * altitude, f"{name}: altitude {conditions.freestream.altitude[point, 0]} m, not {altitude} m"
        density = atmosphere.compute_values(altitude).density[0, 0]
        flown   = 0.5 * density * speed[point]**2
        assert abs(flown - dynamic_pressure) <= tolerance * dynamic_pressure, \
               f"{name}: flies {flown} Pa at {altitude} m where {dynamic_pressure} Pa is set"
    print(f"  {name}: {dynamic_pressure:.0f} Pa set and flown, {speed[0]:.2f} m/s at {end_altitudes[0] / 1e3:.0f} km and {speed[-1]:.2f} m/s at {end_altitudes[1] / 1e3:.0f} km")
    return


if __name__ == '__main__':
    main()
