# RCAIDE/Library/Plots/Performance/plot_constraint_diagram.py
#
# Created:  Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
from RCAIDE.Library.Plots.Common import set_axes, plot_style

from matplotlib import pyplot as plt
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  Plot Constraint Diagram
# ----------------------------------------------------------------------------------------------------------------------
def plot_constraint_diagram(constraint_diagram,
                            save_figure = False,
                            show_legend = True,
                            save_filename = "Constraint_Diagram",
                            file_type = ".png",
                            width = 8, height = 6):
    """
    Plot power to weight against wing loading with the wing loading limits, the feasible region
    and the design point.

    Parameters
    ----------
    constraint_diagram : Data
        Output of compute_constraint_diagram.
    """
    ps = plot_style()
    plt.rcParams.update({'axes.labelsize': ps.axis_font_size,
                         'xtick.labelsize': ps.axis_font_size,
                         'ytick.labelsize': ps.axis_font_size})

    wing_loading = constraint_diagram.wing_loading
    envelope     = constraint_diagram.required_power_to_weight
    design_point = constraint_diagram.design_point
    colors       = plt.cm.viridis(np.linspace(0, 0.9, len(constraint_diagram.power_to_weight)))

    fig  = plt.figure(save_filename)
    fig.set_size_inches(width, height)
    axis = fig.add_subplot(1, 1, 1)

    # power to weight curves
    for color, (tag, curve) in zip(colors, constraint_diagram.power_to_weight.items()):
        axis.plot(wing_loading, curve, color = color, linewidth = ps.line_width, label = tag.replace('_', ' '))

    # wing loading limits
    y_max  = 2.5 * design_point.power_to_weight
    styles = ['--', ':', '-.']
    for style, (tag, limit) in zip(styles, constraint_diagram.wing_loading_limits.items()):
        axis.plot([limit, limit], [0, y_max], color = 'k', linestyle = style, linewidth = ps.line_width, label = tag.replace('_', ' '))

    # feasible region: above the envelope and left of the tightest wing loading limit
    feasible = wing_loading <= design_point.wing_loading
    axis.fill_between(wing_loading[feasible], envelope[feasible], y_max, color = 'gray', alpha = 0.2, label = 'feasible')

    axis.plot(design_point.wing_loading, design_point.power_to_weight, 'k*', markersize = 3 * ps.marker_size, label = 'design point')

    axis.set_xlim(0, 1.1 * max(constraint_diagram.wing_loading_limits.values()))
    axis.set_ylim(0, y_max)
    axis.set_xlabel('Wing loading (N/m$^2$)')
    axis.set_ylabel('Shaft power to weight (W/N)')
    set_axes(axis)
    if show_legend:
        axis.legend(fontsize = ps.legend_font_size, loc = 'upper left')
    fig.tight_layout()

    if save_figure:
        plt.savefig(save_filename + file_type)
    return fig
