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
    Class for modeling the inverter that drives one winding set of an electric motor from one electrical bus

    Attributes
    ----------
    tag : str
        Identifier for the inverter (default: 'inverter'). Each inverter of a vehicle needs its own tag.

    assigned_distributors : list
        Tag of the one electrical bus that feeds the inverter, [[bus.tag]] (default: None)

    efficiency : float
        Power delivered to the motor over power drawn from the bus (default: 1.0)

    availability : float
        Fraction of the inverter that is in service: 1.0 healthy, 0.0 lost, between the two for a derated
        inverter (default: 1.0)

    power_fraction : float
        Share of the motor's electrical power that the inverter delivers, relative to the other inverters of
        the motor. None gives every inverter of the motor the same share (default: None)

    maximum_current : float
        Continuous current rating on the bus side [A]. None leaves the inverter without a rating, and no
        current margin is reported (default: None)

    Notes
    -----
    An electric motor is driven by one inverter, or by several when it has several winding sets, each on its
    own bus. The inverter sets the voltage at the motor from the throttle, and draws from its bus the power it
    delivers divided by its efficiency. A lost feed is described by an availability of zero, so that the
    remaining inverters of the motor carry its power.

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
        self.availability          = 1.0
        self.power_fraction        = None
        self.maximum_current       = None

    def append_operating_conditions(self,segment):
        append_inverter_conditions(self,segment)
        return

    def compute_performance(self,state):

        inputs, outputs, stored_results_flag, stored_modulator_tag = compute_inverter_performance(self,state)
        return inputs, outputs, stored_results_flag, stored_modulator_tag
