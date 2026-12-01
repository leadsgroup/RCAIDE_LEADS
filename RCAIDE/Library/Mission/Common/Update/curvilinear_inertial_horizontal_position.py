# RCAIDE/Library/Missions/Common/Update/curvilinear_inertial_horizontal_position.py
# 
# 
# Created:  September 2023, M. Clarke 

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
# RCAIDE imports 
import RCAIDE
from RCAIDE.Framework.Core import Units, array_namespace, set_at, gradient

# Package imports 
import numpy as np


# ----------------------------------------------------------------------------------------------------------------------
#  Integrate Position
# ---------------------------------------------------------------------------------------------------------------------- 
def curvilinear_inertial_horizontal_position(segment):
    """ Determines how far the airplane has traveled and calculates position. 
    
        Assumptions:
        Assumes a flat earth, this is planar motion.
        
        Inputs:
            segment.state.conditions:
                frames.inertial.position_vector [meters]
                frames.inertial.velocity_vector [meters/second]
            segment.state.numerics.time.integrate       [float]
            
        Outputs:
            segment.state.conditions:           
                frames.inertial.position_vector [meters]

        Properties Used:
        N/A
                                
    """        

    conditions  = segment.state.conditions 
    inertial    = conditions.frames.inertial
    psi         = conditions.frames.planet.true_heading
    x0          = inertial.position_vector[0, 0] 
    y0          = inertial.position_vector[0, 1]
    R0          = inertial.aircraft_range[0,None,0:1+1]
    vx          = inertial.velocity_vector[:,0:1+1]
    I           = segment.state.numerics.time.integrate 
    R           = segment.turn_radius
    xp          = array_namespace(psi, inertial.position_vector, vx, I, R, segment.turn_angle)
    sign        = xp.sign(segment.turn_angle) 

    # integrate
    speed       = xp.sqrt(vx[:, 0]**2+vx[:, 1]**2)
    arc_length  = xp.dot(I,speed)
    
    theta       = psi - sign * 90 * Units.degrees         # Angle from circle center to the flight trajectory
    beta        =  psi[0, 0] + sign * 90 * Units.degrees  # Angle to the center of the circle from the initial position
    
    delta_x     = R * xp.cos(beta) + R * xp.cos(theta) # vector addition with a vector from the starting point to the center and then from the center to the position
    delta_y     = R * xp.sin(beta) + R * xp.sin(theta)
    x_position  = x0 + delta_x
    y_position  = y0 + delta_y
    
    # pack
    inertial.position_vector = set_at(inertial.position_vector, np.s_[:,0], x_position[:,0])
    inertial.position_vector = set_at(inertial.position_vector, np.s_[:,1], y_position[:,0])

    # do not apply apply range credit for loiter  
    if type(segment) ==  RCAIDE.Framework.Mission.Segments.Cruise.Constant_Dynamic_Pressure_Constant_Altitude_Loiter or  \
       type(segment) ==  RCAIDE.Framework.Mission.Segments.Cruise.Constant_Mach_Constant_Altitude_Loiter or \
       type(segment) ==  RCAIDE.Framework.Mission.Segments.Cruise.Constant_Speed_Constant_Altitude_Loiter:
        
        inertial.aircraft_range = set_at(inertial.aircraft_range, np.s_[:,0], R0[0,0])
    else:

        inertial.aircraft_range = set_at(inertial.aircraft_range, np.s_[:,0], R0[0,0] + arc_length)
    
    # compute climb rate 
    inertial.climb_rate = set_at(inertial.climb_rate, np.s_[:,0], gradient(-inertial.position_vector[:,2], inertial.time[:,0]))
                
    return