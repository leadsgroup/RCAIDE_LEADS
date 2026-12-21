# RCAIDE/Library/Methods/Aerostructures/Finite_Element_Analysis/assign_component_masses.py
#
# Created: Nov 2026, M. Clarke

# ----------------------------------------------------------------------
#  Imports
# ----------------------------------------------------------------------
import RCAIDE
from RCAIDE.Framework.Core import Data, array_namespace
import numpy as np

# ----------------------------------------------------------------------
#  assign_component_masses
# ----------------------------------------------------------------------
def assign_component_masses(geometry, wing, node_data, carried_components=None):
    """
    Component masses carried by the FEA model of one wing.

    The FEA models one half of an xz-symmetric wing, so a component on the other side (y < 0 relative to the
    wing origin) belongs to the mirrored half and is skipped. Battery modules and fuel tanks are carried by the
    wing named by their wing_tag; propulsors have no wing tag, so wing-mounted propulsors are carried by main
    wings.

    An integral tank on a symmetric wing spans both halves, with its centre of gravity on the centreline. Each
    half carries half its fuel, spread over the elements between the tank's bounding segments in proportion to
    the local section area (chord times depth), which assumes a uniform fuel level across the tank. Other tanks
    are point masses at their centre of gravity. A tank with xz_plane_symmetric set stands for the left and right
    tanks together, with their combined mass, so each half of a symmetric wing carries half of it.

    A battery module with percent_span_bounds set fills the wing box between those span fractions and is spread
    over the elements there in proportion to the local section area, like the fuel of an integral tank. Without
    them it is a point mass at its centre of gravity.

    Which point components lie on the modelled half fixes the structure of the result. It is found from the
    present positions on NumPy; on JAX carried_components gives it (carried_components_of_wing on NumPy).

    Returns:
        Data with
          point_pts, point_masses : constant point masses [m], [kg]
          spread_masses           : list of (mass, element_fraction) of constant masses spread along the span
          fuel_points             : list of (point, fuel_tag, tank_mass, share, tank_tag)
          fuel_spread             : list of (fuel_tag, tank_mass, share, element_fraction, tank_tag)
    """
    symmetric = wing.xz_plane_symmetric
    y_origin  = wing.origin[0][1]
    xp        = array_namespace(node_data.Y_elems, y_origin)
    if carried_components is None and xp is not np:
        raise ValueError("on JAX the components on this half of the wing are needed: carried_components_of_wing(geometry, wing) on NumPy")

    # which point components lie on the modelled half, in the order of point_components
    components = point_components(geometry, wing)
    if carried_components is None:
        carried_components = [on_this_half(component_point(component), symmetric, y_origin) for component in components]
    carried_by_component = {id(component): flag for component, flag in zip(components, carried_components)}

    def carried(component, point):
        return carried_by_component[id(component)]

    point_pts    = []
    point_masses = []
    fuel_points  = []
    fuel_spread  = []
    spread_masses = []

    for network in geometry.networks:
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank):
                if source.wing_tag != wing.tag:
                    continue
                if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Integral_Tank):
                    share = 0.5 if symmetric else 1.0
                    fuel_spread.append((source.fuel.tag, source.mass_properties.mass, share,
                                        integral_tank_element_fraction(source, wing, node_data), source.tag))
                else:
                    point = component_point(source)
                    if carried(source, point):
                        # a symmetric tank is the left and right tanks together, so this half carries half of it
                        share = 0.5 if (symmetric and source.xz_plane_symmetric) else 1.0
                        fuel_points.append((point, source.fuel.tag, source.mass_properties.mass, share, source.tag))

            elif isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack):
                for battery_module in source.modules:
                    if battery_module.wing_tag != wing.tag:
                        continue
                    point = component_point(battery_module)
                    if carried(battery_module, point):
                        if battery_module.percent_span_bounds is None:
                            point_pts.append(point)
                            point_masses.append(battery_module.mass_properties.mass)
                        else:
                            y_inner = battery_module.percent_span_bounds[0] * node_data.total_span
                            y_outer = battery_module.percent_span_bounds[1] * node_data.total_span
                            spread_masses.append((battery_module.mass_properties.mass,
                                                  wing_box_element_fraction(node_data, y_inner, y_outer, battery_module.tag, wing.tag)))

        if isinstance(wing, RCAIDE.Library.Components.Wings.Main_Wing):
            for propulsor in network.propulsors:
                if not propulsor.wing_mounted:
                    continue
                point = component_point(propulsor)
                if carried(propulsor, point):
                    point_pts.append(point)
                    point_masses.append(propulsor.mass_properties.mass)

    return Data(point_pts    = xp.stack(point_pts) if len(point_pts) > 0 else np.zeros((0, 3)),
                point_masses = xp.stack(point_masses) if len(point_masses) > 0 else np.zeros(0),
                fuel_points  = fuel_points,
                fuel_spread  = fuel_spread,
                spread_masses = spread_masses)


def component_point(component):
    """Center of gravity of a component in vehicle axes [m]."""
    origin            = component.origin[0]
    center_of_gravity = component.mass_properties.center_of_gravity
    if hasattr(center_of_gravity[0], '__len__'):
        center_of_gravity = center_of_gravity[0]
    xp                = array_namespace(*origin, *center_of_gravity)
    return xp.asarray(origin) + xp.asarray(center_of_gravity)


def point_components(geometry, wing):
    """The components that assign_component_masses places on a wing as point masses if they lie on its modelled
    half, in a fixed order: the tanks that are not integral and the battery modules assigned to the wing, and for
    a main wing the wing-mounted propulsors."""
    components = []
    for network in geometry.networks:
        for source in network.sources:
            if isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Fuel_Tank):
                if source.wing_tag == wing.tag and not isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Fuel_Tanks.Integral_Tank):
                    components.append(source)
            elif isinstance(source, RCAIDE.Library.Components.Powertrain.Sources.Batteries.Battery_Pack):
                components += [battery_module for battery_module in source.modules if battery_module.wing_tag == wing.tag]
        if isinstance(wing, RCAIDE.Library.Components.Wings.Main_Wing):
            components += [propulsor for propulsor in network.propulsors if propulsor.wing_mounted]
    return components


def carried_components_of_wing(geometry, wing):
    """For each component of point_components, True if it lies on the modelled half of the wing (NumPy only)."""
    return [on_this_half(component_point(component), wing.xz_plane_symmetric, wing.origin[0][1]) for component in point_components(geometry, wing)]


def on_this_half(point, symmetric, y_origin):
    """True if a component at point is carried by the modelled half of the wing."""
    return (not symmetric) or (point[1] - y_origin >= 0.0)


def integral_tank_element_fraction(fuel_tank, wing, node_data):
    """
    Fraction of a half-wing's tank contents in each element: elements between the tank's bounding segments,
    weighted by section area (chord times depth) times element length.
    """
    inner_tag, outer_tag = fuel_tank.segments_bounding_tank[0], fuel_tank.segments_bounding_tank[-1]
    y_inner  = wing.segments[inner_tag].percent_span_location * node_data.total_span
    y_outer  = wing.segments[outer_tag].percent_span_location * node_data.total_span
    return wing_box_element_fraction(node_data, y_inner, y_outer, fuel_tank.tag, wing.tag)


def wing_box_element_fraction(node_data, y_inner, y_outer, component_tag, wing_tag):
    """
    Fraction of a mass filling the wing box between spanwise stations y_inner and y_outer [m] in each element,
    weighted by section area (chord times depth) times element length.
    """
    xp       = array_namespace(node_data.Y_elems, y_inner, y_outer)
    inside   = (node_data.Y_elems >= y_inner) & (node_data.Y_elems <= y_outer)
    # checked where the stations are numbers; a traced station was a number when the analysis was initialized
    if xp is np and not np.any(inside):
        raise ValueError(f"'{component_tag}' covers no elements of wing '{wing_tag}'")
    weight   = xp.where(inside, node_data.chord_elems * node_data.t_elems * node_data.Le, 0.0)
    return weight / xp.sum(weight)
