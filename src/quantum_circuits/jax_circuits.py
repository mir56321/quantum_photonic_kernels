import numpy as np
from sklearn import svm
import os
# JAX memory configuration - add before importing JAX
os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'  # Don't preallocate memory
os.environ['XLA_PYTHON_CLIENT_ALLOCATOR'] = 'platform'  # Use system allocator
os.environ['JAX_TRACEBACK_FILTERING'] = 'off'  # Better error messages
os.environ['JAX_ENABLE_X64'] = 'true'  # Use 64-bit precision if needed
# Optional: Limit JAX memory usage
os.environ['XLA_PYTHON_CLIENT_MEM_FRACTION'] = '0.7'  # Use only 70% of available memory

import jax
import jax.numpy as jnp

# Configure JAX to release memory more aggressively
jax.config.update('jax_enable_x64', True)
import itertools
import numpy as np # Still needed for some non-JAX parts like data conversion or sklearn interaction
import random # For set_random_seed
from functools import partial

def set_random_seed(seed=42):
    """
    Set random seeds for reproducibility for NumPy and random.
    JAX uses its own PRNG system (keys) which is handled differently.
    """
    np.random.seed(seed)
    random.seed(seed)

# JAX versions of helper functions
@jax.jit
def permanent_2x2_jax(matrix: jnp.ndarray) -> jnp.ndarray:
    """
    Calculate the permanent of a 2x2 matrix using JAX.
    """
    if matrix.shape != (2, 2):
        raise ValueError("Matrix must be 2x2")
    return matrix[0,0] * matrix[1,1] + matrix[0,1] * matrix[1,0]

@jax.jit
def permanent_3x3_jax(matrix: jnp.ndarray) -> jnp.ndarray:
    """
    Calculate the permanent of a 3x3 matrix using JAX.
    """
    if matrix.shape != (3, 3):
        raise ValueError("Matrix must be 3x3")
    
    # Permutations are fixed, so itertools is fine here.
    # JAX will effectively unroll or treat this as constant.
    perms = list(itertools.permutations(range(3)))
    
    perm_val = jnp.array(0.0, dtype=matrix.dtype)
    for p in perms:
        term = jnp.array(1.0, dtype=matrix.dtype)
        for i, j_idx in enumerate(p):
            term *= matrix[i, j_idx]
        perm_val += term
    
    return perm_val

@jax.jit
def calculate_amplitude_jax(U: jnp.ndarray, input_modes: list, output_modes: list) -> jnp.ndarray:
    """
    Calculate the probability amplitude using JAX.
    input_modes and output_modes are lists of indices.
    """
    # JAX requires indices for array slicing to be JAX arrays or Python lists/tuples of integers.
    # Using jnp.ix_ for constructing the submatrix.
    submatrix = U[jnp.ix_(jnp.array(output_modes), jnp.array(input_modes))]
    
    if len(input_modes) == 2:
        return permanent_2x2_jax(submatrix)
    elif len(input_modes) == 3:
        return permanent_3x3_jax(submatrix)
    else:
        # JAX tracing might have issues with raising exceptions like this inside.
        # Consider handling shape errors outside or ensuring valid inputs.
        raise ValueError("Only 2 or 3 photon calculations are supported")

def calculate_probabilities_jax(U: jnp.ndarray, input_vector: jnp.ndarray, output_vector: jnp.ndarray) -> jnp.ndarray:
    """
    Calculate the normalized probability for photon transition using JAX.
    """
    N = U.shape[0]
    # Validations can be kept, but be mindful they run at trace time if this function is JITted.
    if N not in [4, 6]:
        raise ValueError("Unitary matrix must be either 4x4 or 6x6")
        
    input_vector = jnp.asarray(input_vector)
    output_vector = jnp.asarray(output_vector)
    
    if len(input_vector) != N or len(output_vector) != N:
        raise ValueError(f"Input and output vectors must have length {N}")
    
    n_photons = jnp.sum(input_vector).astype(int)
    if n_photons not in [2, 3]:
        raise ValueError("Only 2 or 3 photon calculations are supported")
        
    if jnp.sum(output_vector) != n_photons:
        raise ValueError("Input and output must contain the same number of photons")
    
    input_modes = [i for i, val in enumerate(input_vector) if val > 0]
    output_modes = [i for i, val in enumerate(output_vector) if val > 0]
    
    specific_amplitude = calculate_amplitude_jax(U, input_modes, output_modes)
    specific_probability = jnp.abs(specific_amplitude) ** 2
    
    # This part might be slow if N is large. For N=6, n_photons=3, combinations(6,3) is 20.
    # Given fixed N and n_photons, pre-calculating all_output_modes is fine.
    all_output_modes = list(itertools.combinations(range(N), n_photons))
    
    total_probability = jnp.array(0.0, dtype=specific_probability.dtype)
    for modes in all_output_modes:
        total_probability += jnp.abs(calculate_amplitude_jax(U, input_modes, list(modes))) ** 2
    
    # Add small epsilon to prevent division by zero if total_probability can be zero.
    normalized_probability = specific_probability / (total_probability + 1e-9) 
    return normalized_probability

# Define the unitary operator for qubit
@jax.jit
def Uq_jax(theta: jnp.ndarray) -> jnp.ndarray:
    """JAX version of Uq."""
    phi, beta, omega = theta[0], theta[1], theta[2]
    return jnp.array([
        [jnp.exp(-1j*(phi+omega))*jnp.cos(beta), -jnp.exp(1j*(phi-omega))*jnp.sin(beta)],
        [jnp.exp(-1j*(phi-omega))*jnp.sin(beta),  jnp.exp(1j*(phi+omega))*jnp.cos(beta)]
    ], dtype=jnp.complex64)

@jax.jit
def f_jax(Ui: jnp.ndarray, Uj: jnp.ndarray) -> float:
    """
    Calculates the kernel element K(Ui, Uj) = | <0| Uj^dagger Ui |0> |^2
    which simplifies to | (Uj^dagger Ui)_{0,0} |^2.
    Ui, Uj: Unitary matrices (JAX arrays)
    """
    # Uj_dagger_Ui = jnp.dot(jnp.conjugate(Uj).T, Ui)
    Uj_dagger_Ui = jnp.conjugate(Uj).T @ Ui
    return jnp.abs(Uj_dagger_Ui[0, 0])**2

def pl_U6_jax(Matrix2: jnp.ndarray, p: str) -> jnp.ndarray:
    """JAX version of pl_U6.
    
        Parameters:
    -----------
    Matrix2 : numpy.ndarray
        2x2 unitary matrix to be embedded in a 6x6 matrix
    p : str, optional
        Position where the 2x2 matrix should be placed (default is '1')
        '1' - first position (operates on modes 1 and 2)
        '2' - second position (operates on modes 2 and 3)
        '3' - third position (operates on modes 3 and 4)
        '4' - fourth position (operates on modes 4 and 5)
        '5' - fifth position (operates on modes 5 and 6)
        """
    if p == '1':
        return jnp.block([[Matrix2, jnp.zeros((2, 4), dtype=Matrix2.dtype)],
                          [jnp.zeros((4, 2), dtype=Matrix2.dtype), jnp.eye(4, dtype=Matrix2.dtype)]])
    elif p == '2':
        return jnp.block([[jnp.eye(1, dtype=Matrix2.dtype), jnp.zeros((1, 5), dtype=Matrix2.dtype)],
                          [jnp.zeros((2, 1), dtype=Matrix2.dtype), Matrix2, jnp.zeros((2, 3), dtype=Matrix2.dtype)],
                          [jnp.zeros((3, 1), dtype=Matrix2.dtype), jnp.zeros((3, 2), dtype=Matrix2.dtype), jnp.eye(3, dtype=Matrix2.dtype)]])
    elif p == '3':
        return jnp.block([[jnp.eye(2, dtype=Matrix2.dtype), jnp.zeros((2, 4), dtype=Matrix2.dtype)],
                          [jnp.zeros((2, 2), dtype=Matrix2.dtype), Matrix2, jnp.zeros((2, 2), dtype=Matrix2.dtype)],
                          [jnp.zeros((2, 4), dtype=Matrix2.dtype), jnp.eye(2, dtype=Matrix2.dtype)]])
    elif p == '4':
        return jnp.block([[jnp.eye(3, dtype=Matrix2.dtype), jnp.zeros((3, 3), dtype=Matrix2.dtype)],
                          [jnp.zeros((2, 3), dtype=Matrix2.dtype), Matrix2, jnp.zeros((2, 1), dtype=Matrix2.dtype)],
                          [jnp.zeros((1, 5), dtype=Matrix2.dtype), jnp.eye(1, dtype=Matrix2.dtype)]])
    elif p == '5':
        return jnp.block([[jnp.eye(4, dtype=Matrix2.dtype), jnp.zeros((4, 2), dtype=Matrix2.dtype)],
                          [jnp.zeros((2, 4), dtype=Matrix2.dtype), Matrix2]])
    else:
        raise ValueError("Position parameter 'p' must be one of: '1', '2', '3', '4', '5'")

def pl_U4_jax(Matrix2: jnp.ndarray, p: str) -> jnp.ndarray:
    """JAX version of pl_U4.

    Parameters:
    -----------
        p : str, optional
        Position where the 2x2 matrix should be placed (default is 'u')
        'u' - upper (operates on modes 1 and 2)
        'm' - middle (operates on modes 2 and 3)
        'b' - bottom (operates on modes 3 and 4)
        """
    if p == 'u':
        return jnp.block([[Matrix2, jnp.zeros((2, 2), dtype=Matrix2.dtype)],
                          [jnp.zeros((2, 2), dtype=Matrix2.dtype), jnp.eye(2, dtype=Matrix2.dtype)]])
    elif p == 'm':
        return jnp.block([[jnp.eye(1, dtype=Matrix2.dtype), jnp.zeros((1, 3), dtype=Matrix2.dtype)],
                          [jnp.zeros((2, 1), dtype=Matrix2.dtype), Matrix2, jnp.zeros((2, 1), dtype=Matrix2.dtype)],
                          [jnp.zeros((1, 3), dtype=Matrix2.dtype), jnp.eye(1, dtype=Matrix2.dtype)]])
    elif p == 'b':
        return jnp.block([[jnp.eye(2, dtype=Matrix2.dtype), jnp.zeros((2, 2), dtype=Matrix2.dtype)],
                          [jnp.zeros((2, 2), dtype=Matrix2.dtype), Matrix2]])
    else:
        raise ValueError("Position parameter 'p' must be one of: 'u', 'm', 'b'")

# Helpers to compute Uf for a single data point. This can be JITted.
@partial(jax.jit, static_argnums=(2,))  # Make layers static
def _compute_Uf2_for_point_jax(point: jnp.ndarray, THETA: jnp.ndarray, layers: int) -> jnp.ndarray:
    Uf = jnp.eye(2, dtype=jnp.complex64)
    point_dim=len(point)

    for n in range(layers):  # Now this works because layers is static
        Usf = jnp.eye(2, dtype=jnp.complex64)
        for k in range(len(point)//3):
            U_theta_param = THETA[k*3 + n*point_dim : k*3 + n*point_dim + 3]
            U_theta = Uq_jax(U_theta_param)
            
            U_x_param = point[k*3 : k*3 + 3]
            U_x = Uq_jax(U_x_param)
            current_layer_transform = U_theta @ U_x
            Usf = current_layer_transform @ Usf
        Uf = Usf @ Uf
    return Uf

@partial(jax.jit, static_argnums=(2,))  # Make layers static
def _compute_Uf4_CNOT_for_point_jax(point: jnp.ndarray, THETA: jnp.ndarray, layers: int) -> jnp.ndarray:
    Uf = jnp.eye(4, dtype=jnp.complex64)
    CNOT_jax = jnp.array([[1, 0, 0, 0],
                        [0, 1, 0, 0],
                        [0, 0, 0, 1],
                        [0, 0, 1, 0]], dtype=jnp.int32)
    point_dim=len(point)

    for n in range(layers):
        Usf = jnp.eye(4, dtype=jnp.complex64)
        for k in range(len(point)//3):
            U_theta_param = THETA[k*3 + n*9 : k*3 + n*9 + 3]
            U_theta = Uq_jax(U_theta_param)
            
            U_x_param = point[k*3 : k*3 + 3]
            U_x = Uq_jax(U_x_param)
            
            # Operations are applied from right to left
            term_data_u = pl_U4_jax(U_x, 'u')
            term_data_b = pl_U4_jax(U_x, 'b')
            
            term_theta_u = pl_U4_jax(U_theta, 'u')
            term_theta_b = pl_U4_jax(U_theta, 'b')


            # Composition of transformations for the sub-layer
            # Note: @ is matrix multiplication (jnp.matmul)
            current_layer_transform =   CNOT_jax @ \
                                        term_theta_b @ term_theta_u @ \
                                        term_data_b @ term_data_u 
            Usf = current_layer_transform @ Usf
        Uf = Usf @ Uf # Original was np.dot(Usf, Uf), so Usf comes first
    return Uf

@partial(jax.jit, static_argnums=(2,))  # Make layers static
def _compute_Uf4_beamspl_for_point_jax(point: jnp.ndarray, THETA: jnp.ndarray, layers: int) -> jnp.ndarray:
    Uf = jnp.eye(4, dtype=jnp.complex64)
    U_bs = Uq_jax([jnp.pi/4, jnp.pi/4, -jnp.pi/4])
    point_dim=len(point)

    for n in range(layers):
        Usf = jnp.eye(4, dtype=jnp.complex64)
        for k in range(len(point)//3):
            U_theta_param = THETA[k*3 + n*point_dim : k*3 + n*point_dim + 3]
            U_theta = Uq_jax(U_theta_param)
            
            U_x_param = point[k*3 : k*3 + 3]
            U_x = Uq_jax(U_x_param)
            
            # Operations are applied from right to left
            term_data_u = pl_U4_jax(U_x, 'u')
            term_data_b = pl_U4_jax(U_x, 'b')
            
            term_theta_u = pl_U4_jax(U_theta, 'u')
            term_theta_b = pl_U4_jax(U_theta, 'b')

            term_bs_m = pl_U4_jax(U_bs, 'm')

            # Composition of transformations for the sub-layer

            # Note: @ is matrix multiplication (jnp.matmul)
            current_layer_transform =   term_bs_m @ \
                                        term_theta_b @ term_theta_u @ \
                                        term_data_b @ term_data_u 
            Usf = current_layer_transform @ Usf
        Uf = Usf @ Uf # Original was np.dot(Usf, Uf), so Usf comes first
    return Uf

@partial(jax.jit, static_argnums=(2,))  # Make layers static
def _compute_Uf6_beamspl_for_point_jax(point: jnp.ndarray, THETA: jnp.ndarray, layers: int) -> jnp.ndarray:
    Uf = jnp.eye(6, dtype=jnp.complex64)
    # beam_splitter_params should be pre-calculated Uq([jnp.pi/4, jnp.pi/4, -jnp.pi/4])
    U_bs = Uq_jax([jnp.pi/4, jnp.pi/4, -jnp.pi/4])
    point_dim=len(point)

    for n in range(layers):
        Usf = jnp.eye(6, dtype=jnp.complex64)
        for k in range(len(point)//3):
            U_theta_param = THETA[k*3 + n*point_dim : k*3 + n*point_dim + 3]
            U_theta = Uq_jax(U_theta_param)
            
            U_x_param = point[k*3 : k*3 + 3]
            U_x = Uq_jax(U_x_param)
            # Operations are applied from right to left
            term_data_1 = pl_U6_jax(U_x, '1')
            term_data_3 = pl_U6_jax(U_x, '3')
            term_data_5 = pl_U6_jax(U_x, '5')
            
            term_theta_1 = pl_U6_jax(U_theta, '1')
            term_theta_3 = pl_U6_jax(U_theta, '3')
            term_theta_5 = pl_U6_jax(U_theta, '5')

            term_bs_2 = pl_U6_jax(U_bs, '2')
            term_bs_4 = pl_U6_jax(U_bs, '4')

            # Composition of transformations for the sub-layer
            # Original: BS4 @ BS2 @ Th5 @ Th3 @ Th1 @ X5 @ X3 @ X1 @ Usf
            # Note: @ is matrix multiplication (jnp.matmul)
            current_layer_transform = term_bs_4 @ term_bs_2 @ \
                                      term_theta_5 @ term_theta_3 @ term_theta_1 @ \
                                      term_data_5 @ term_data_3 @ term_data_1
            Usf = current_layer_transform @ Usf
        Uf = Usf @ Uf # Original was np.dot(Usf, Uf), so Usf comes first
    return Uf

@partial(jax.jit, static_argnums=(2,))  # Make layers static
def _compute_Uf4_ladder_for_point_jax(point: jnp.ndarray, THETA: jnp.ndarray, layers: int) -> jnp.ndarray:
    Uf = jnp.eye(4, dtype=jnp.complex64)
    point_dim=len(point)

    for n in range(layers):
        Usf = jnp.eye(4, dtype=jnp.complex64)
        for k in range(len(point)//3):
            U_theta_param = THETA[k*3 + n*point_dim : k*3 + n*point_dim + 3]
            U_theta = Uq_jax(U_theta_param)
            
            U_x_param = point[k*3 : k*3 + 3]
            U_x = Uq_jax(U_x_param)
            
            # Operations are applied from right to left
            term_data_u = pl_U4_jax(U_x, 'u')
            term_data_m = pl_U4_jax(U_x, 'm')
            term_data_b = pl_U4_jax(U_x, 'b')
            
            term_theta_u = pl_U4_jax(U_theta, 'u')
            term_theta_m = pl_U4_jax(U_theta, 'm')
            term_theta_b = pl_U4_jax(U_theta, 'b')


            # Composition of transformations for the sub-layer
            # Note: @ is matrix multiplication (jnp.matmul)
            current_layer_transform =   term_theta_b @ term_theta_m @ term_theta_u @ \
                                        term_data_b @ term_data_m @ term_data_u 
            Usf = current_layer_transform @ Usf
        Uf = Usf @ Uf # Original was np.dot(Usf, Uf), so Usf comes first
    return Uf

@partial(jax.jit, static_argnums=(2,))  # Make layers static
def _compute_Uf6_ladder_for_point_jax(point: jnp.ndarray, THETA: jnp.ndarray, layers: int) -> jnp.ndarray:
    Uf = jnp.eye(6, dtype=jnp.complex64)
    point_dim=len(point)

    for n in range(layers):
        Usf = jnp.eye(6, dtype=jnp.complex64)
        for k in range(len(point)//3):
            U_theta_param = THETA[k*3 + n*point_dim : k*3 + n*point_dim + 3]
            U_theta = Uq_jax(U_theta_param)
            
            U_x_param = point[k*3 : k*3 + 3]
            U_x = Uq_jax(U_x_param)
            
            # Operations are applied from right to left
            term_data_1 = pl_U6_jax(U_x, '1')
            term_data_2 = pl_U6_jax(U_x, '2')
            term_data_3 = pl_U6_jax(U_x, '3')
            term_data_4 = pl_U6_jax(U_x, '4')
            term_data_5 = pl_U6_jax(U_x, '5')
            
            term_theta_1 = pl_U6_jax(U_theta, '1')
            term_theta_2 = pl_U6_jax(U_theta, '2')
            term_theta_3 = pl_U6_jax(U_theta, '3')
            term_theta_4 = pl_U6_jax(U_theta,'4')
            term_theta_5 = pl_U6_jax(U_theta, '5')

            # Composition of transformations for the sub-layer
            # Note: @ is matrix multiplication (jnp.matmul)
            current_layer_transform = term_theta_5 @ term_theta_4 @ term_theta_3 @ term_theta_2 @ term_theta_1 @ \
                                      term_data_5 @ term_data_4 @ term_data_3 @term_data_2 @ term_data_1
            Usf = current_layer_transform @ Usf
        Uf = Usf @ Uf # Original was np.dot(Usf, Uf), so Usf comes first
    return Uf

# Kernel function for one-photon case
@partial(jax.jit)  # Make layers static
def kernel_one_photon(Ui: jnp.ndarray, Uj: jnp.ndarray) -> jnp.ndarray:
    # Corresponds to U_j.H @ U_i in the original code's U_ij[i][j]
    # Ui is from data i, Uj is from data j
    # Gram_matrix[i,j] = abs((U_i[j].H @ U_i[i])[0,0])**2
    # So, if Ui = U_i[i] and Uj = U_i[j], then kernel is abs((Uj.T.conj() @ Ui)[0,0])**2
    prod = Uj.T.conj() @ Ui
    return jnp.abs(prod[0,0])**2

def kernel_many_photons(Ui: jnp.ndarray, Uj: jnp.ndarray, input_output_vec: jnp.ndarray) -> jnp.ndarray:
    """for 2 or 3 photons"""
    prod = Uj.T.conj() @ Ui
    # calculate_probabilities_jax expects JAX arrays for input/output vectors
    return calculate_probabilities_jax(prod, input_output_vec, input_output_vec)

@partial(jax.jit, static_argnums=(2,3,4)) # JIT compile, marking static arguments
def _compute_all_Uf_one_qubit(data_jax: jnp.ndarray, THETA_jax: jnp.ndarray, 
                               num_layers: int, num_sub_layers: int, params_per_unitary: int):
    """
    Computes the final unitary Uf for all data points using JAX.
    This function will be vmapped over the data points.
    """
    
    def _compute_Uf_for_single_point(point_features: jnp.ndarray):
        Uf = jnp.eye(2, dtype=jnp.complex64)
        # THETA_reshaped = THETA_jax.reshape((num_layers, num_sub_layers, params_per_unitary))
        # point_features_reshaped = point_features.reshape((num_sub_layers, params_per_unitary))

        for n in range(num_layers): # Main layers
            Usf_layer = jnp.eye(2, dtype=jnp.complex64)
            for k in range(num_sub_layers): # Sub-layers
                theta_params = jax.lax.dynamic_slice(
                    THETA_jax, 
                    (k * params_per_unitary + n * num_sub_layers * params_per_unitary,), 
                    (params_per_unitary,)
                )
                U_theta = Uq_jax(theta_params)
                
                x_params = jax.lax.dynamic_slice(
                    point_features,
                    (k * params_per_unitary,),
                    (params_per_unitary,)
                )
                U_x = Uq_jax(x_params)
                
                # Original logic: Usf = np.dot(np.dot(U_theta, U_x), Usf)
                # This means Usf_new = U_theta @ U_x @ Usf_old
                Usf_layer = U_theta @ U_x @ Usf_layer
            
            # Original logic: Uf = np.dot(Usf, Uf)
            # This means Uf_new = Usf_layer @ Uf_old
            Uf = Usf_layer @ Uf
        return Uf

    # Vmap over the first axis of data_jax (the data points)
    return jax.vmap(_compute_Uf_for_single_point)(data_jax)

@partial(jax.jit, static_argnums=(3,4,5)) # JIT compile, CNOT is passed as an argument
def _compute_all_Uf_two_qubits(data_jax: jnp.ndarray, THETA_jax: jnp.ndarray, 
                               CNOT_jax: jnp.ndarray,
                               num_layers: int, num_sub_layers: int, params_per_unitary: int):
    """
    Computes the final unitary Uf for all data points for the two-qubit circuit.
    """
    def _compute_Uf_for_single_point(point_features: jnp.ndarray):
        Uf = jnp.eye(4, dtype=jnp.complex64) # Two-qubit system

        for n in range(num_layers): # Main layers
            Usf_layer = jnp.eye(4, dtype=jnp.complex64) # Unitary for this layer
            for k in range(num_sub_layers): # Sub-layers
                theta_params = jax.lax.dynamic_slice(
                    THETA_jax, 
                    (k * params_per_unitary + n * num_sub_layers * params_per_unitary,), 
                    (params_per_unitary,)
                )
                U_theta_single = Uq_jax(theta_params)
                
                x_params = jax.lax.dynamic_slice(
                    point_features,
                    (k * params_per_unitary,),
                    (params_per_unitary,)
                )
                U_x_single = Uq_jax(x_params)

                # Apply parallel operations to both qubits using tensor product
                # Original: Usf = CNOT @ np.kron(U_theta, U_theta) @ np.kron(U_x, U_x) @ Usf
                # This accumulates CNOTs within the sub-layer loop for the layer's total Usf.
                U_op_sub_layer = CNOT_jax @ jnp.kron(U_theta_single, U_theta_single) @ jnp.kron(U_x_single, U_x_single)
                Usf_layer = U_op_sub_layer @ Usf_layer
            
            # Accumulate layer transformation
            # Original: Uf = np.dot(Usf, Uf)
            Uf = Usf_layer @ Uf
        return Uf

    return jax.vmap(_compute_Uf_for_single_point)(data_jax)

def one_qubit_circuit_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray,
                          train_size: int, join_size: int, layers: int=4, random_state: int = 42):
    THETA_jax = jnp.asarray(THETA)
    data_jax = jnp.asarray(data[:join_size]) # Process only up to join_size
    labels_np = np.asarray(labels) # Keep labels as numpy array for sklearn

    # Circuit parameters (these must be static for JIT if loops are unrolled,
    # or if used in shaping inside JITted functions not via lax.dynamic_slice)
    num_layers = layers
    num_sub_layers = len(data[0])//3
    params_per_unitary = 3

    # Compute all Uf matrices using JAX
    all_U_matrices_jax = _compute_all_Uf_one_qubit(data_jax, THETA_jax, 
                                                   num_layers, num_sub_layers, params_per_unitary)

    # Compute Kernel Matrix using JAX
    # K_ij = f_jax(U_i, U_j)
    # Vectorize f_jax over Uj for a fixed Ui
    vmap_f_row = jax.vmap(f_jax, in_axes=(None, 0)) 
    # Vectorize the row computation over Ui
    K1_jax = jax.vmap(vmap_f_row, in_axes=(0, None))(all_U_matrices_jax, all_U_matrices_jax)
    
    # Convert JAX kernel matrix to NumPy for sklearn
    K1_full_np = np.array(K1_jax)

    # SVM Classification (same as original)
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    gram_train = K1_full_np[:train_size, :train_size]
    clf1.fit(gram_train, labels_np[:train_size])
    
    predict_labels1 = np.array([])
    accuracy = 1.0 # Default if no test set

    if train_size < join_size:
        gram_test = K1_full_np[train_size:join_size, :train_size]
        predict_labels1 = clf1.predict(gram_test)
        accuracy = np.mean(predict_labels1 == labels_np[train_size:join_size])
    else:
        print("No test set to predict for one_qubit_circuit_jax.")
        
    return accuracy, predict_labels1

def two_qubits_circuit_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray,
                           train_size: int, join_size: int, layers: int=4, random_state: int = 42):
    THETA_jax = jnp.asarray(THETA)
    data_jax = jnp.asarray(data[:join_size])
    labels_np = np.asarray(labels)

    CNOT_jax = jnp.array([[1,0,0,0],
                          [0,1,0,0],
                          [0,0,0,1],
                          [0,0,1,0]], dtype=jnp.complex64)

    num_layers = layers
    num_sub_layers = len(data[0])//3
    params_per_unitary = 3

    all_U_matrices_jax = _compute_all_Uf_two_qubits(data_jax, THETA_jax, CNOT_jax,
                                                    num_layers, num_sub_layers, params_per_unitary)

    # Compute Kernel Matrix using JAX
    vmap_f_row = jax.vmap(f_jax, in_axes=(None, 0))
    K2_jax = jax.vmap(vmap_f_row, in_axes=(0, None))(all_U_matrices_jax, all_U_matrices_jax)
    
    K2_full_np = np.array(K2_jax)

    # SVM Classification
    clf2 = svm.SVC(kernel='precomputed', random_state=random_state)
    gram_train = K2_full_np[:train_size, :train_size]
    clf2.fit(gram_train, labels_np[:train_size])
    
    predict_labels2 = np.array([])
    accuracy = 1.0 # Default if no test set

    if train_size < join_size:
        gram_test = K2_full_np[train_size:join_size, :train_size]
        predict_labels2 = clf2.predict(gram_test)
        accuracy = np.mean(predict_labels2 == labels_np[train_size:join_size])
    else:
        print("No test set to predict for two_qubits_circuit_jax.")

    return accuracy, predict_labels2

def one_photon_two_modes_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                             train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a one-photon, two-mode photonic circuit.
    """
    set_random_seed(random_state)

    # Convert inputs to JAX arrays
    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32) # Ensure data is also jnp.array for vmap

    # Vectorize Uf computation over all data points
    # in_axes=(0, None, None) means:
    #   - map over the first dimension of the first argument (point in data_jax)
    #   - broadcast the second argument (THETA_jax)
    #   - broadcast the third argument (layers)
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf2_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    # This computes Uf for all points in `data_jax[:join_size]`
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 2, 2)

    # U_i matrices for the training set (first `train_size` points)
    U_train_matrices = all_U_matrices[:train_size]
    # U_j matrices are all `join_size` points (all_U_matrices)

    # Define how to compute one row of the Gram matrix: K(U_train_i, U_all_j) for all j
    # kernel_one_photon takes (Ui, Uj). Ui is fixed for a row, Uj varies over all_U_matrices.
    # in_axes=(None, 0) means: broadcast Ui, map over Uj
    compute_gram_row = jax.vmap(kernel_one_photon, in_axes=(None, 0), out_axes=0)
    
    # Define how to compute the full Gram matrix: K(U_train_i, U_all_j) for all i, j
    # The first argument to compute_gram_row (Ui_fixed) varies over U_train_matrices.
    # The second argument (all_U_join_matrices) is fixed as all_U_matrices.
    # in_axes=(0, None) means: map over U_train_matrices, broadcast all_U_matrices
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None), out_axes=0)

    # This results in a matrix of shape (train_size, join_size)
    # K_ij = K(X_train_i, X_all_j)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices)
    
    # Convert JAX array to NumPy array for scikit-learn
    Gram_matrix_np = np.array(Gram_matrix_jax)

    # Gram matrix for training: K(X_train_i, X_train_j)
    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    # Gram matrix for testing: K(X_test_i, X_train_j)
    # This corresponds to the columns from `train_size` to `join_size` of Gram_matrix_np,
    # Gram_matrix_np[:, train_size:] gives K(X_train_i, X_test_j)
    # So we take that part and transpose it.
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else: # No test set
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels) # Ensure labels are NumPy array

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        # print("Predicting with SVM...")
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else: # No test set means accuracy is typically not calculated or is 1.0 by convention
        print("No test set to predict.")
        accuracy = 1.0 # Or handle as appropriate for your reporting

    return accuracy, predict_labels_test

def one_photon_four_modes_cnot_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a one-photon, four-mode CNOT circuit.
    Assumes the kernel is K(i,j) = |<00| Uj^dagger Ui |00>|^2, extracted via the [0,0] element.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf4_CNOT_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 4, 4)

    U_train_matrices = all_U_matrices[:train_size]

    compute_gram_row = jax.vmap(kernel_one_photon, in_axes=(None, 0), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def two_photons_four_modes_cnot_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a two-photons, four-mode CNOT circuit.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf4_CNOT_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 4, 4)

    U_train_matrices = all_U_matrices[:train_size]

    # Input-output photon configuration for 2 photons in 4 modes (e.g., modes 0 and 2)
    input_output_vec_two_photon = jnp.array([1, 0, 1, 0], dtype=jnp.int32)

    # Use kernel_many_photons with in_axes allowing U_i and U_j to vary while broadcasting input_output_vec
    compute_gram_row = jax.vmap(kernel_many_photons, in_axes=(None, 0, None), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices, input_output_vec_two_photon)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def one_photon_four_modes_beamspl_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a one-photon, four-mode beamspl circuit.
    Assumes the kernel is K(i,j) = |<00| Uj^dagger Ui |00>|^2, extracted via the [0,0] element.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf4_beamspl_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 4, 4)

    U_train_matrices = all_U_matrices[:train_size]

    compute_gram_row = jax.vmap(kernel_one_photon, in_axes=(None, 0), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def two_photons_four_modes_beamspl_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a two-photons, four-mode beamspl circuit.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf4_beamspl_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 4, 4)

    U_train_matrices = all_U_matrices[:train_size]

    # Input-output photon configuration for 2 photons in 4 modes (e.g., modes 0 and 2)
    input_output_vec_two_photon = jnp.array([1, 0, 1, 0], dtype=jnp.int32)

    # Use kernel_many_photons with in_axes allowing U_i and U_j to vary while broadcasting input_output_vec
    compute_gram_row = jax.vmap(kernel_many_photons, in_axes=(None, 0, None), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices, input_output_vec_two_photon)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def one_photon_four_modes_ladder_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a one-photon, four-mode ladder circuit.
    Assumes the kernel is K(i,j) = |<00| Uj^dagger Ui |00>|^2, extracted via the [0,0] element.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf4_ladder_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 4, 4)

    U_train_matrices = all_U_matrices[:train_size]

    compute_gram_row = jax.vmap(kernel_one_photon, in_axes=(None, 0), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def two_photons_four_modes_ladder_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a two-photons, four-mode ladder circuit.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf4_ladder_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 4, 4)

    U_train_matrices = all_U_matrices[:train_size]

    # Input-output photon configuration for 2 photons in 4 modes (e.g., modes 0 and 2)
    input_output_vec_two_photon = jnp.array([1, 0, 1, 0], dtype=jnp.int32)

    # Use kernel_many_photons with in_axes allowing U_i and U_j to vary while broadcasting input_output_vec
    compute_gram_row = jax.vmap(kernel_many_photons, in_axes=(None, 0, None), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices, input_output_vec_two_photon)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def one_photon_six_modes_beamspl_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a one-photon, six-mode beamspl circuit.
    Assumes the kernel is K(i,j) = |<00| Uj^dagger Ui |00>|^2, extracted via the [0,0] element.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)
    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf6_beamspl_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 6, 6)

    U_train_matrices = all_U_matrices[:train_size]
    # print(f"All U matrices shape: {all_U_matrices.shape}")
    compute_gram_row = jax.vmap(kernel_one_photon, in_axes=(None, 0), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def two_photons_six_modes_beamspl_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a two-photons, six-mode beamspl circuit.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf6_beamspl_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 6, 6)

    U_train_matrices = all_U_matrices[:train_size]

    # Input-output photon configuration for 2 photons in 6 modes (e.g., modes 0 and 3)
    input_output_vec_two_photon = jnp.array([1, 0, 0, 1, 0, 0], dtype=jnp.int32)

    # Use kernel_many_photons with in_axes allowing U_i and U_j to vary while broadcasting input_output_vec
    compute_gram_row = jax.vmap(kernel_many_photons, in_axes=(None, 0, None), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices, input_output_vec_two_photon)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def three_photons_six_modes_beamspl_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a three-photons, six-mode beamspl circuit.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf6_beamspl_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 6, 6)

    U_train_matrices = all_U_matrices[:train_size]

    # Input-output photon configuration for 3 photons in 6 modes (e.g., modes 0 and 2 and 4)
    input_output_vec_three_photon = jnp.array([1, 0, 1, 0, 1, 0], dtype=jnp.int32)

    # Use kernel_many_photons with in_axes allowing U_i and U_j to vary while broadcasting input_output_vec
    compute_gram_row = jax.vmap(kernel_many_photons, in_axes=(None, 0, None), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices, input_output_vec_three_photon)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def one_photon_six_modes_ladder_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a one-photon, six-mode ladder circuit.
    Assumes the kernel is K(i,j) = |<00| Uj^dagger Ui |00>|^2, extracted via the [0,0] element.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf6_ladder_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 6, 6)

    U_train_matrices = all_U_matrices[:train_size]

    compute_gram_row = jax.vmap(kernel_one_photon, in_axes=(None, 0), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def two_photons_six_modes_ladder_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a two-photons, six-mode ladder circuit.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf6_ladder_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 6, 6)

    U_train_matrices = all_U_matrices[:train_size]

    # Input-output photon configuration for 2 photons in 6 modes (e.g., modes 0 and 3)
    input_output_vec_two_photon = jnp.array([1, 0, 0, 1, 0, 0], dtype=jnp.int32)

    # Use kernel_many_photons with in_axes allowing U_i and U_j to vary while broadcasting input_output_vec
    compute_gram_row = jax.vmap(kernel_many_photons, in_axes=(None, 0, None), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices, input_output_vec_two_photon)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test

def three_photons_six_modes_ladder_jax(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray, 
                                   train_size: int, join_size: int, layers: int = 4, random_state: int = 42):
    """
    JAX-accelerated kernel method for a three-photons, six-mode ladder circuit.
    """
    set_random_seed(random_state)

    THETA_jax = jnp.asarray(THETA, dtype=jnp.float32)
    data_jax = jnp.asarray(data, dtype=jnp.float32)

    # Vectorize Uf computation over all data points
    vectorized_compute_Uf = jax.vmap(
        partial(_compute_Uf6_ladder_for_point_jax, THETA=THETA_jax, layers=layers),
        in_axes=(0,)  # Only map over the first argument (data points)
    )
    all_U_matrices = vectorized_compute_Uf(data_jax[:join_size])
    # all_U_matrices shape: (join_size, 6, 6)

    U_train_matrices = all_U_matrices[:train_size]

    # Input-output photon configuration for 2 photons in 6 modes (e.g., modes 0 and 2 and 4)
    input_output_vec_three_photon = jnp.array([1, 0, 1, 0, 1, 0], dtype=jnp.int32)

    # Use kernel_many_photons with in_axes allowing U_i and U_j to vary while broadcasting input_output_vec
    compute_gram_row = jax.vmap(kernel_many_photons, in_axes=(None, 0, None), out_axes=0)
    compute_gram_matrix = jax.vmap(compute_gram_row, in_axes=(0, None, None), out_axes=0)
    Gram_matrix_jax = compute_gram_matrix(U_train_matrices, all_U_matrices, input_output_vec_three_photon)
    Gram_matrix_np = np.array(Gram_matrix_jax)

    gram_train_svm = Gram_matrix_np[:, :train_size]
    
    if train_size < join_size:
        gram_test_svm = Gram_matrix_np[:, train_size:].T
    else:
        gram_test_svm = np.empty((0, train_size))

    labels_np = np.asarray(labels)

    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    clf1.fit(gram_train_svm, labels_np[:train_size])
    
    accuracy = 0.0
    predict_labels_test = np.array([])

    if train_size < join_size:
        predict_labels_test = clf1.predict(gram_test_svm)
        accuracy = np.mean(predict_labels_test == labels_np[train_size:join_size])
    else:
        print("No test set to predict.")
        accuracy = 1.0 

    return accuracy, predict_labels_test
