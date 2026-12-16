# RCAIDE/Library/Components/Powertrain/Modulators/Inverter.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------

# RCAIDE imports
from .Modulator                             import Modulator
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter.append_inverter_conditions   import append_inverter_conditions
from RCAIDE.Library.Methods.Powertrain.Modulators.Inverter.compute_inverter_performance import compute_inverter_performance

# ----------------------------------------------------------------------------------------------------------------------
#  Inverter Class
# ----------------------------------------------------------------------------------------------------------------------
class Inverter(Modulator):
    """
    Class for modeling the inverter that drives an electric motor from one or more electrical buses

    Attributes
    ----------
    tag : str
        Identifier for the inverter (default: 'inverter'). Each inverter of a vehicle needs its own tag.

    efficiency : float
        Power delivered to the motor over power drawn from the bus (default: 1.0)

    Notes
    -----
    An electric motor is driven by one inverter. The inverter sets the voltage at the motor from the throttle, and
    draws from the bus of its propulsor the power it delivers divided by its efficiency. A propulsor fed by several
    buses draws from each the fraction given by its distributor_power_fractions.

    See Also
    --------
    RCAIDE.Library.Components.Powertrain.Converters.DC_Motor
    RCAIDE.Library.Components.Powertrain.Converters.PMSM_Motor
    RCAIDE.Library.Methods.Powertrain.Modulators.Inverter
    """

    def __defaults__(self):
        """
        Sets default values for the inverter attributes
        """

        self.tag                   = 'inverter'

    def append_operating_conditions(self,segment):
        append_inverter_conditions(self,segment)
        return

    def compute_performance(self,state):

        inputs, outputs, stored_results_flag, stored_modulator_tag = compute_inverter_performance(self,state)
        return inputs, outputs, stored_results_flag, stored_modulator_tag
