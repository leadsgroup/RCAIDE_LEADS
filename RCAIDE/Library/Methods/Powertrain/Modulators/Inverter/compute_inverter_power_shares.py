# RCAIDE/Library/Methods/Powertrain/Modulators/Inverter/compute_inverter_power_shares.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  compute_inverter_power_shares
# ----------------------------------------------------------------------------------------------------------------------
def compute_inverter_power_shares(inverters):
    """
    Share of a motor's electrical power that each of its inverters delivers.

    Parameters
    ----------
    inverters : list
        The inverters of one motor, each with the attributes:
            - availability : float
                Fraction of the inverter in service [-]
            - power_fraction : float or None
                Share of the motor's power relative to the other inverters; None counts as one [-]

    Returns
    -------
    shares : list
        Share of each inverter, in the order of inverters; the shares sum to one [-]
    total_availability : float
        Sum of the availabilities of the inverters [-]

    Notes
    -----
    Each inverter is weighted by its availability times its power fraction, and the shares are the weights
    over their sum. An inverter that is lost (availability of zero) delivers nothing and the others take its
    share.

    **Major Assumptions**
        * At least one inverter of the motor is in service
    """
    weights            = []
    total_weight       = 0.0
    total_availability = 0.0
    for inverter in inverters:
        fraction           = 1.0 if inverter.power_fraction is None else inverter.power_fraction
        weight             = inverter.availability * fraction
        weights.append(weight)
        total_weight       = total_weight + weight
        total_availability = total_availability + inverter.availability

    shares = []
    for weight in weights:
        shares.append(weight / total_weight)
    return shares, total_availability
