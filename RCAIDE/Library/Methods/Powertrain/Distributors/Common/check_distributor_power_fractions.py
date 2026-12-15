# RCAIDE/Library/Methods/Powertrain/Distributors/Common/check_distributor_power_fractions.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  check_distributor_power_fractions
# ----------------------------------------------------------------------------------------------------------------------
def check_distributor_power_fractions(network):
    """
    Finds the components whose power is not divided consistently among their assigned distributors.

    Parameters
    ----------
    network : RCAIDE.Framework.Networks.Network
        The network to check

    Returns
    -------
    messages : list
        One message for each inconsistent component, empty when the network is consistent

    Notes
    -----
    Two cases are reported. A component on two or more distributors of one domain with no fractions set has its
    full power counted on each of them. A component with fractions set whose fractions in one domain do not sum to
    one draws more or less than its power. The mission continues in both cases.
    """
    messages = []
    for component in list(network.propulsors) + list(network.systems) + list(network.converters):
        if component.assigned_distributors is None:
            continue

        # a motor driven by inverters draws its electrical power through them, in shares that sum to one
        if 'inverters' in component and len(component.inverters) > 0:
            continue

        tags      = component.assigned_distributors[0]
        fractions = component.distributor_power_fractions

        # sum of the fractions and number of distributors in each domain
        total = {}
        count = {}
        for i, tag in enumerate(tags):
            domain        = network.distributors[tag].domain
            fraction      = 1.0 if fractions is None else fractions[0][i]
            total[domain] = total.get(domain, 0.0) + fraction
            count[domain] = count.get(domain, 0) + 1

        for domain in total:
            if fractions is None and count[domain] > 1:
                messages.append(component.tag + ' is on ' + str(count[domain]) + ' ' + domain + ' distributors with no '
                                'distributor_power_fractions, so its full power is drawn from each')
            elif fractions is not None and abs(total[domain] - 1.0) > 1e-9:
                messages.append(component.tag + ' has ' + domain + ' distributor_power_fractions that sum to '
                                + str(total[domain]) + ', not one')
    return messages
