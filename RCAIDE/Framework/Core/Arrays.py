# RCAIDE/Framework/Core/Arrays.py
#
# Modified: Nov 2026, M. Clarke

# ----------------------------------------------------------------------
#   Imports
# ----------------------------------------------------------------------
import numpy as np

def array_namespace(*arrays):
    """NumPy, or jax.numpy when any argument is a JAX array, including a traced value inside jax.jit."""
    for A in arrays:
        if type(A).__module__.startswith(('jax', 'jaxlib')):
            import jax.numpy as jnp
            return jnp
    return np

# ----------------------------------------------------------------------
#   Array
# ----------------------------------------------------------------------       

array_type  = np.ndarray
matrix_type = np.matrixlib.defmatrix.matrix

def array_namespace(*arrays):
    """NumPy, or jax.numpy when any argument is a JAX array, including a traced value inside jax.jit."""
    for A in arrays:
        if type(A).__module__.startswith(('jax', 'jaxlib')):
            import jax.numpy as jnp
            return jnp
    return np

def set_at(A, index, value):
    """A with A[index] = value: written in place for NumPy, a new array for JAX, whose arrays are immutable."""
    if isinstance(A, np.ndarray) and array_namespace(value) is np:
        A[index] = value
        return A
    import jax.numpy as jnp
    return jnp.asarray(A).at[index].set(value)

def add_at(A, index, value):
    """A with value added at A[index], repeated indices summed: in place for NumPy, a new array for JAX."""
    if isinstance(A, np.ndarray) and array_namespace(value) is np:
        np.add.at(A, index, value)
        return A
    import jax.numpy as jnp
    return jnp.asarray(A).at[index].add(value)

def value_is_set(value):
    """True for a value that is not zero, where zero means that the user or an earlier method has not set it. A JAX
    value is one a method computed, so it is set: it cannot be compared with zero while it is traced."""
    if array_namespace(value) is not np:
        return True
    return bool(np.any(np.asarray(value) != 0))

def divide_where_positive(numerator, denominator, otherwise):
    """numerator / denominator where the denominator is positive, and otherwise elsewhere, on NumPy or JAX. A float
    stays a float on NumPy. On JAX neither branch divides by a denominator that is not positive, so the derivative
    stays finite."""
    xp = array_namespace(numerator, denominator, otherwise)
    if xp is np and np.ndim(denominator) == 0:
        if denominator > 0:
            return numerator / denominator
        return otherwise
    positive = denominator > 0
    return xp.where(positive, numerator / xp.where(positive, denominator, 1.), otherwise)

def fori_loop(steps, body, carry, xp):
    """carry after body(step, carry) for step = 0 .. steps-1: a Python loop on NumPy, jax.lax.fori_loop on JAX."""
    if xp is np:
        for step in range(steps):
            carry = body(step, carry)
        return carry
    import jax
    return jax.lax.fori_loop(0, steps, body, carry)
 
def safe_sqrt(A):
    """Square root with a zero derivative at zero, where the exact one is infinite and makes JAX gradients NaN."""
    xp       = array_namespace(A)
    positive = A > 0
    return xp.where(positive, xp.sqrt(xp.where(positive, A, 1.)), 0.)

def gradient(f, x):
    """np.gradient(f, x) for samples f at unevenly spaced points x, both one-dimensional, on NumPy or JAX."""
    xp = array_namespace(f, x)
    if xp is np:
        return np.gradient(f, x)
    # second order inside, first order at the two ends, as np.gradient
    before   = x[1:-1] - x[:-2]
    after    = x[2:] - x[1:-1]
    inside   = (before**2 * f[2:] + (after**2 - before**2) * f[1:-1] - after**2 * f[:-2]) / (before * after * (before + after))
    first    = (f[1] - f[0]) / (x[1] - x[0])
    last     = (f[-1] - f[-2]) / (x[-1] - x[-2])
    return xp.concatenate([first[None], inside, last[None]])

def atleast_2d_col(A):
    """Makes a 2D array in column format

    Assumptions:
    None

    Source:
    N/A

    Inputs:
    A      [1-D Array]

    Outputs:
    A      [2-D Array]

    Properties Used:
    N/A
    """       
    return atleast_2d(A,'col')


def atleast_2d_row(A):
    """Makes a 2D array in row format

    Assumptions:
    None

    Source:
    N/A

    Inputs:
    A      [1-D Array]

    Outputs:
    A      [2-D Array]

    Properties Used:
    N/A
    """       
    return atleast_2d(A,'row')


def atleast_2d(A,oned_as='row'):
    """ensures A is an array and at least of rank 2

    Assumptions:
    Defaults as row

    Source:
    N/A

    Inputs:
    A      [1-D Array]

    Outputs:
    A      [2-D Array]

    Properties Used:
    N/A
    """       
    
    # not an array yet
    if not isinstance(A,(array_type,matrix_type)) and array_namespace(A) is np:
        if not isinstance(A,(list,tuple)):
            A = [A]
        A = np.array(A)
    elif A.ndim == 0:
        A = A.reshape(1)   # a rank-0 array is a scalar, as above
        
    # check rank
    if A.ndim < 2:
        # expand row or col
        if oned_as == 'row':
            A = A[None,:]
        elif oned_as == 'col':
            A = A[:,None]
        else:
            raise Exception("oned_as must be 'row' or 'col' ")
            
    return A