# take_off_weight_from_tofl.py
#
# Created:  Feb 2020 , M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------

# SUave Imports
import RCAIDE
from RCAIDE.Framework.Core  import Data,Units 
from RCAIDE.Library.Methods.Performance.compute_take_off_weight_from_field_length import compute_take_off_weight_from_field_length

# package imports
import numpy as np
import pylab as plt 
import sys
import os
import numpy as np

# import vehicle file
base_dir = os.path.dirname(os.path.abspath(__file__))

vehicles_path = os.path.abspath(
    os.path.join(base_dir, "..", "..", "Vehicles")
)

if vehicles_path not in sys.path:
    sys.path.insert(0, vehicles_path)

from Embraer_190 import vehicle_setup, configs_setup 
import time

# ----------------------------------------------------------------------
#   Main
# ----------------------------------------------------------------------

def main():    
    ti = time.time()

    # define vehicle 
    vehicle   = vehicle_setup()   
  
    # Set up vehicle configs
    configs  = configs_setup(vehicle)

    # create analyses
    analyses = analyses_setup(configs)
    
    # specify target TOFL
    target_tofl= 1500
 
    # Compute take off weight given tofl
    MTOW = compute_take_off_weight_from_field_length(analyses = analyses.takeoff,
                                                     target_tofl =target_tofl).takeoff_weight[:, 0]
                                               

    truth_max_tow = 50696.72891363709
    max_tow_error = np.max(np.abs(MTOW[0]-truth_max_tow)) 
    print("Maximum takeoff weight (kg): ", MTOW[0])
    print("Range Error = %.4e" % max_tow_error)
    assert(max_tow_error   < 1e-6 )

    # a high, hot airport allows less weight, and the vehicle keeps its takeoff mass
    takeoff_mass  = analyses.takeoff.vehicle.mass_properties.takeoff
    MTOW_high_hot = compute_take_off_weight_from_field_length(analyses = analyses.takeoff, target_tofl = target_tofl,
                                                              altitude = 2000., delta_ISA = 20.).takeoff_weight[0, 0]
    print("Maximum takeoff weight at 2000 m, ISA + 20 K (kg): ", MTOW_high_hot)
    assert(np.abs(MTOW_high_hot - 37815.33148080717) < 1e-6)
    assert(analyses.takeoff.vehicle.mass_properties.takeoff == takeoff_mass)


    elapsed_time = time.time() - ti
    elapsed_time_min = elapsed_time / 60
    print('Elapsed time (min): ', elapsed_time_min)
    return  


def analyses_setup(configs):

    analyses = RCAIDE.Framework.Analyses.Analysis.Container()

    # build a base analysis for each config
    for tag,config in configs.items():
        analysis = base_analysis(config)
        analyses[tag] = analysis

    return analyses 

def base_analysis(vehicle):
    # ------------------------------------------------------------------
    #   Initialize the Analyses
    # ------------------------------------------------------------------     
    analyses = RCAIDE.Framework.Analyses.Vehicle() 
    analyses.vehicle =  vehicle
    
    #  Geometry
    geometry = RCAIDE.Framework.Analyses.Geometry.Geometry()   
    analyses.append(geometry)

     # ------------------------------------------------------------------
    #  Weights 
    weights = RCAIDE.Framework.Analyses.Weights.Conventional_Transport()    
    analyses.append(weights)

    # ------------------------------------------------------------------
    #  Aerodynamics Analysis  
    aerodynamics          = RCAIDE.Framework.Analyses.Aerodynamics.Vortex_Lattice_Method() 
    aerodynamics.settings.maximum_lift_coefficient_factor = 0.90
    analyses.append(aerodynamics) 

    # ------------------------------------------------------------------
    #  Energy
    energy          = RCAIDE.Framework.Analyses.Energy.Energy() 
    analyses.append(energy)

    # ------------------------------------------------------------------
    #  Planet Analysis
    planet = RCAIDE.Framework.Analyses.Planets.Earth()
    analyses.append(planet)

    # ------------------------------------------------------------------
    #  Atmosphere Analysis
    atmosphere = RCAIDE.Framework.Analyses.Atmospheric.US_Standard_1976()
    analyses.append(atmosphere)   

    # done!
    return analyses

# ----------------------------------------------------------------------        
#   Call Main
# ----------------------------------------------------------------------    
if __name__ == '__main__':
    main()
    plt.show()

