# RCAIDE/Library/Attributes/Propellants/vapor_table_interpolator.py
#
# Created: Dec 2026, M. Clarke

# ----------------------------------------------------------------------------------------------------------------------
#  IMPORT
# ----------------------------------------------------------------------------------------------------------------------
import numpy as np

# ----------------------------------------------------------------------------------------------------------------------
#  vapor_table_arrays
# ----------------------------------------------------------------------------------------------------------------------
def vapor_table_arrays(table, prop_names):
    """
    Grid arrays of a real-gas vapor table (written by scripts/generate_cryogen_property_tables.py).

    Parameters
    ----------
    table : dict
        Loaded vapor table.
    prop_names : tuple of str
        Property names to stack, e.g. "Compressibility", "Cv (J/g*K)".

    Returns
    -------
    T_grid : ndarray (n_T,)
        Temperatures [K].
    s_grid : ndarray (n_s,)
        Density ratios rho / rho_ref(T) [-]; s = 1 is saturated vapor below the cap pressure's saturation
        temperature and the cap isobar above it.
    rho_ref : ndarray (n_T,)
        Reference density at each temperature [kg/m^3].
    values : ndarray (n_props, n_T, n_s)
        Property values in the units of the saturation tables.
    """
    T_grid  = np.ascontiguousarray(table["Temperature (K)"], dtype=float)
    s_grid  = np.ascontiguousarray(table["Density Ratio"], dtype=float)
    rho_ref = np.ascontiguousarray(table["Reference Density (kg/m3)"], dtype=float)
    values  = np.ascontiguousarray(np.stack([np.asarray(table[name], dtype=float) for name in prop_names]))
    return T_grid, s_grid, rho_ref, values


# ----------------------------------------------------------------------------------------------------------------------
#  vapor_table_set_interpolator
# ----------------------------------------------------------------------------------------------------------------------
def vapor_table_set_interpolator(T_grid, s_grid, rho_ref, values):
    """
    Bilinear interpolation of real-gas vapor properties in temperature and density ratio. Raises outside the
    temperature range. Density ratios are clamped to the table: above 1 (inside the dome, or above the cap
    pressure) properties hold their s = 1 values, so the pressure Z rho R T keeps rising linearly with density.

    Returns
    -------
    interpolate : callable
        interpolate(T, rho) -> list of n_props ndarrays, each shaped like the broadcast of T and rho.
    """
    T_min, T_max = T_grid[0], T_grid[-1]
    n_T, n_s     = len(T_grid), len(s_grid)

    def interpolate(T, rho):
        T, rho = np.broadcast_arrays(np.asarray(T, dtype=float), np.asarray(rho, dtype=float))
        if np.any(T < T_min):
            raise ValueError(f"A value ({np.min(T)}) is below the interpolation range's minimum value ({T_min}).")
        if np.any(T > T_max):
            raise ValueError(f"A value ({np.max(T)}) is above the interpolation range's maximum value ({T_max}).")
        s = np.clip(rho / np.interp(T, T_grid, rho_ref), s_grid[0], s_grid[-1])

        # cell indices and weights in each direction
        i = np.clip(np.searchsorted(T_grid, T, side='right') - 1, 0, n_T - 2)
        j = np.clip(np.searchsorted(s_grid, s, side='right') - 1, 0, n_s - 2)
        a = (T - T_grid[i]) / (T_grid[i + 1] - T_grid[i])
        b = (s - s_grid[j]) / (s_grid[j + 1] - s_grid[j])

        return [(1 - a) * (1 - b) * v[i, j] + a * (1 - b) * v[i + 1, j] + (1 - a) * b * v[i, j + 1] + a * b * v[i + 1, j + 1]
                for v in values]

    return interpolate
