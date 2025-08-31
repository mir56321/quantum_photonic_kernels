import numpy as np
import itertools
import random
from sklearn import svm


random_state=42



def permanent_2x2(matrix):
    """
    Calculate the permanent of a 2x2 matrix.
    For a 2x2 matrix [[a, b], [c, d]], the permanent is (a*d + b*c)
    """
    if matrix.shape != (2, 2):
        raise ValueError("Matrix must be 2x2")
    return matrix[0,0] * matrix[1,1] + matrix[0,1] * matrix[1,0]

def permanent_3x3(matrix):
    """
    Calculate the permanent of a 3x3 matrix using the definition formula.
    For a 3x3 matrix, sum over all permutations of column indices.
    
    Parameters:
    -----------
    matrix : numpy.ndarray
        3x3 matrix to calculate permanent for
        
    Returns:
    --------
    complex
        Permanent of the matrix
    """
    if matrix.shape != (3, 3):
        raise ValueError("Matrix must be 3x3")
    
    # Generate all permutations of [0,1,2]
    perms = list(itertools.permutations(range(3)))
    
    # Sum over all permutations
    perm = 0
    for p in perms:
        term = 1
        for i, j in enumerate(p):
            term *= matrix[i, j]
        perm += term
    
    return perm

def calculate_amplitude(U, input_modes, output_modes):
    """
    Calculate the probability amplitude for n photons through a unitary transformation U.
    
    Parameters:
    -----------
    U : numpy.ndarray
        NxN unitary transformation matrix (N=4 or N=6)
    input_modes : list
        List of mode numbers containing input photons
    output_modes : list
        List of mode numbers containing output photons
        
    Returns:
    --------
    complex
        Probability amplitude
    """
    # Extract the submatrix
    submatrix = U[np.ix_(output_modes, input_modes)]
    
    # Calculate permanent based on matrix size
    if len(input_modes) == 2:
        return permanent_2x2(submatrix)
    elif len(input_modes) == 3:
        return permanent_3x3(submatrix)
    else:
        raise ValueError("Only 2 or 3 photon calculations are supported")

def calculate_probabilities(U, input_vector, output_vector):
    """
    Calculate the normalized probability for photon transition.
    
    Parameters:
    -----------
    U : numpy.ndarray
        NxN unitary transformation matrix (N=4 or N=6)
    input_vector : list or numpy.ndarray
        N-element vector specifying input photon configuration
    output_vector : list or numpy.ndarray
        N-element vector specifying output photon configuration
        
    Returns:
    --------
    float
        Normalized probability for the specified transition
    """
    N = U.shape[0]
    if N not in [4, 6]:
        raise ValueError("Unitary matrix must be either 4x4 or 6x6")
        
    input_vector = np.asarray(input_vector)
    output_vector = np.asarray(output_vector)
    
    if len(input_vector) != N or len(output_vector) != N:
        raise ValueError(f"Input and output vectors must have length {N}")
    
    n_photons = int(np.sum(input_vector))
    if n_photons not in [2, 3]:
        raise ValueError("Only 2 or 3 photon calculations are supported")
        
    if np.sum(output_vector) != n_photons:
        raise ValueError("Input and output must contain the same number of photons")
    
    # Identify modes with photons
    input_modes = [i for i, val in enumerate(input_vector) if val > 0]
    output_modes = [i for i, val in enumerate(output_vector) if val > 0]
    
    # Calculate specific amplitude and probability
    specific_amplitude = calculate_amplitude(U, input_modes, output_modes)
    specific_probability = np.abs(specific_amplitude) ** 2
    
    # Calculate total probability for normalization
    all_output_modes = list(itertools.combinations(range(N), n_photons))
    total_probability = sum(
        np.abs(calculate_amplitude(U, input_modes, modes)) ** 2
        for modes in all_output_modes
    )
    
    # Normalize
    if total_probability == 0:
        raise ValueError("Total probability is zero - possible numerical error")
        
    normalized_probability = specific_probability / total_probability
    return normalized_probability

# Define the unitary operator for qubit
def Uq(theta):
    phi, beta, omega = theta
    return np.matrix([
        [np.exp(-1j*(phi+omega))*np.cos(beta), -np.exp(1j*(phi-omega))*np.sin(beta)],
        [np.exp(-1j*(phi-omega))*np.sin(beta), np.exp(1j*(phi+omega))*np.cos(beta)]
    ])


def set_random_seed(seed=42):
    """
    Set random seeds for reproducibility across all random number generators.
    
    Parameters:
    -----------
    seed : int
        Seed value for random number generators
    """
    np.random.seed(seed)
    random.seed(seed)

def f(i, j):
    """
    Calculates a specialized distance metric between two unitary matrices for kernel methods
    in quantum machine learning, specifically for single-qubit reuploading QNN (Quantum Neural Networks).

    The distance is defined as the squared absolute value of the first element of the matrix product
    between the Hermitian conjugate of j and i: |⟨j†|i⟩|²₁₁

    Parameters:
    -----------
    i : numpy.ndarray
        First unitary matrix
    j : numpy.ndarray
        Second unitary matrix, expected to have a getH() method for Hermitian conjugate
    Returns:
    --------
    float
        The squared absolute value of the (0,0) element of the matrix product j†i,
        representing the quantum state overlap/fidelity-based distance

    Notes:
    ------
    - This metric is related to the quantum state overlap between the states represented
      by the unitary matrices
    - The result is always real and between 0 and 1 due to the properties of unitary matrices
    - This metric is symmetric: f(i,j) = f(j,i)

    """
    return np.abs(np.dot(j.getH(), i)[0, 0])**2


def pl_U4(Matrix2, p='u'):
    """
    Places a 2x2 unitary matrix within a 4x4 matrix based on specified position.
    This function is used for quantum operations where a 2x2 unitary operation
    needs to be applied to specific modes in a 4-mode system.

    Parameters:
    -----------
    Matrix2 : numpy.ndarray
        2x2 unitary matrix to be embedded in a 4x4 matrix
    p : str, optional
        Position where the 2x2 matrix should be placed (default is 'u')
        'u' - upper (operates on modes 1 and 2)
        'm' - middle (operates on modes 2 and 3)
        'b' - bottom (operates on modes 3 and 4)

    Returns:
    --------
    numpy.ndarray
        4x4 matrix with the 2x2 unitary operation embedded at the specified position
    """
    if p == 'u':
        # Place unitary operation on modes 1 and 2
        return np.block([[Matrix2,np.zeros((2,2))],[np.zeros((2,2)),np.eye(2)]]) 
    elif p == 'm':
        # Place unitary operation on modes 2 and 3
        return np.block([[1,np.zeros((1,3))],[np.zeros((2,1)),Matrix2,np.zeros((2,1))],[np.zeros((1,3)),1]])
    elif p == 'b':
        # Place unitary operation on modes 3 and 4
        return np.block([[np.eye(2),np.zeros((2,2))],[np.zeros((2,2)),Matrix2]]) 
    else:
        raise ValueError("Position parameter 'p' must be one of: 'u', 'm', 'b'")     


def pl_U6(Matrix2, p='1'):
    """
    Places a 2x2 unitary matrix within a 6x6 matrix based on specified position.
    This function is used for quantum operations where a 2x2 unitary operation
    needs to be applied to specific modes in a 6-mode system.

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

    Returns:
    --------
    numpy.ndarray
        6x6 matrix with the 2x2 unitary operation embedded at the specified position

    Examples:
    --------
    >>> Matrix2 = np.array([[1, 0], [0, 1]])  # 2x2 identity matrix
    >>> pl_U6(Matrix2, '1')  # Places operation on first two modes
    """
    if p == '1':
        # Place unitary operation on modes 1 and 2
        return np.block([[Matrix2, np.zeros((2, 4))],[np.zeros((4, 2)), np.eye(4)]])
    
    elif p == '2':
        # Place unitary operation on modes 2 and 3
        return np.block([[1, np.zeros((1, 5))],[np.zeros((2, 1)), Matrix2, np.zeros((2, 3))],[np.zeros((3, 1)), np.zeros((3, 2)), np.eye(3)]])
    
    elif p == '3':
        # Place unitary operation on modes 3 and 4
        return np.block([[np.eye(2), np.zeros((2, 4))],[np.zeros((2, 2)), Matrix2, np.zeros((2, 2))],[np.zeros((2, 4)), np.eye(2)]])
    
    elif p == '4':
        # Place unitary operation on modes 4 and 5
        return np.block([[np.eye(3), np.zeros((3, 3))],[np.zeros((2, 3)), Matrix2, np.zeros((2, 1))],[np.zeros((1, 5)), 1]])
    
    elif p == '5':
        # Place unitary operation on modes 5 and 6
        return np.block([[np.eye(4), np.zeros((4, 2))],[np.zeros((2, 4)), Matrix2]])
    
    else:
        raise ValueError("Position parameter 'p' must be one of: '1', '2', '3', '4', '5'")
    
def one_qubit_circuit(THETA, data, labels, train_size, join_size, layers=4):
    """
    First method from presentation "Kernel methods"
    Implements a one-qubit quantum circuit for binary classification using quantum kernel methods.
    
    This function implements a quantum circuit consisting of multiple layers where each layer
    combines learned parameters (THETA) with input data features through unitary operations.
    The circuit outputs are used to construct a kernel matrix for SVM classification.
    
    Architecture:
    - 4 main layers
    - Each layer contains 3 sub-layers
    - Each sub-layer applies a combination of parameter-based (THETA) and data-based unitaries
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (36,) as it contains 4 layers * 3 sub-layers * 3 parameters per unitary.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    
    Returns
    -------
    tuple
        - accuracy (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 2x2 identity matrix as the starting state
        - Applies 4 layers of transformations
        - Each layer applies 3 sub-layers of unitary operations
        - Each sub-layer combines THETA parameters with data features
    2. Constructs a kernel matrix using the quantum state overlaps
    3. Trains an SVM classifier using the kernel matrix
    4. Makes predictions on the test set
    
    The quantum operations are performed using 2x2 unitary matrices (single-qubit operations).
    """
    # Initialize list to store unitary matrices for each data point
    U1_data = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as identity matrix
        Uf = np.eye(2, dtype=np.complex64)
        
        # Apply 4 layers of transformations
        for n in range(layers):
            # Initialize sub-layer unitary as identity matrix
            Usf = np.eye(2, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                # Combine unitaries: U_theta * U_x * previous_state
                Usf = np.dot(np.dot(U_theta, U_x), Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U1_data.append(Uf)

    # Initialize kernel matrix
    K1 = np.zeros((join_size, join_size))
    
    # Calculate upper triangular part of kernel matrix
    for i in range(join_size):
        for j in range(i, join_size):
            K1[i, j] = f(U1_data[i], U1_data[j])
    
    # Complete the kernel matrix using symmetry
    K1_full = K1 + K1.T - np.diag(np.diag(K1))
    
    # Initialize and train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy = np.mean(predict_labels1 == labels[train_size:])
    return accuracy, predict_labels1

def two_qubits_circuit(THETA, data, labels, train_size, join_size, layers=4):
    """
    Second method from presentation "Kernel methods"
    Implements a two-qubit quantum circuit for binary classification using quantum kernel methods.
    
    This function implements a quantum circuit with two qubits, where each qubit undergoes
    parallel unitary transformations followed by a CNOT gate that creates entanglement
    between the qubits. The circuit structure consists of multiple layers combining
    learned parameters (THETA) with input data features through unitary operations.
    
    Architecture:
    - 4 main layers
    - Each layer contains 3 sub-layers
    - Each sub-layer applies parallel unitary operations on both qubits
    - CNOT gate applied after each layer for entanglement
    - Total system dimension is 4x4 (tensor product of two 2x2 qubit spaces)
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (36,) as it contains 4 layers * 3 sub-layers * 3 parameters per unitary.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    
    Returns
    -------
    tuple
        - accuracy (float): Classification accuracy on the test set
        - predict_labels2 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. Defines CNOT gate for two-qubit entanglement
    2. For each data point:
        - Initializes a 4x4 identity matrix as the starting state
        - Applies 4 layers of transformations
        - Each layer applies 3 sub-layers of unitary operations
        - Unitary operations are applied in parallel to both qubits using tensor products
        - CNOT gate is applied after each layer
    3. Constructs a kernel matrix using the quantum state overlaps
    4. Trains an SVM classifier using the kernel matrix
    5. Makes predictions on the test set
    
    The quantum operations combine single-qubit operations through tensor products
    and two-qubit operations through the CNOT gate for entanglement.
    """
    # Define CNOT gate for entanglement
    CNOT = np.matrix([[1,0,0,0],
                      [0,1,0,0],
                      [0,0,0,1],
                      [0,0,1,0]])
    
    # Initialize list to store unitary matrices for each data point
    U2_data = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 4x4 identity matrix (two-qubit system)
        Uf = np.eye(4, dtype=np.complex64)
        
        # Apply 4 layers of transformations
        for n in range(layers):
            # Initialize sub-layer unitary as 4x4 identity matrix
            Usf = np.eye(4, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Apply parallel operations to both qubits using tensor product
                # U_total = CNOT @ (U_theta ⊗ U_theta) @ (U_x ⊗ U_x) @ previous_state
                Usf = CNOT @  np.kron(U_theta, U_theta) @ np.kron(U_x, U_x) @ Usf
            
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U2_data.append(Uf)

    # Initialize kernel matrix
    K2 = np.zeros((join_size, join_size))
    
    # Calculate upper triangular part of kernel matrix
    for i in range(join_size):
        for j in range(i, join_size):
            K2[i, j] = f(U2_data[i], U2_data[j])
    
    # Complete the kernel matrix using symmetry
    K2_full = K2 + K2.T - np.diag(np.diag(K2))
    
    # Initialize and train SVM classifier with precomputed kernel
    clf2 = svm.SVC(kernel='precomputed', random_state=random_state)
    gram_train = K2_full[:train_size, :train_size]
    clf2.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K2_full[train_size:, :train_size]
    predict_labels2 = clf2.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy = np.mean(predict_labels2 == labels[train_size:])
    return accuracy, predict_labels2


def one_photon_two_modes_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Third method from presentation "Kernel methods"
    Implements a one-photon two-mode quantum optical circuit for binary classification 
    using quantum kernel methods.
    
    This function implements a quantum optical circuit where a single photon can occupy
    two possible modes. The circuit applies a series of unitary transformations combining
    learned parameters (THETA) with input data features. The kernel is constructed based
    on the probability of finding the photon in the first mode after the transformation.
    
    Architecture:
    - 4 main layers
    - Each layer contains 3 sub-layers
    - Each sub-layer applies a combination of parameter-based (THETA) and data-based unitaries
    - Final measurement considers photon detection in the first mode
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (36,) containing 4 layers * 3 sub-layers * 3 parameters per unitary.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    
    Returns
    -------
    tuple
        - accuracy1 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 2x2 identity matrix (representing two modes)
        - Applies 4 layers of transformations
        - Each layer applies 3 sub-layers of unitary operations
        - Combines THETA parameters with data features in each operation
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Kernel element is the probability of finding the photon in the first mode
        - Probability calculated as |⟨0|U_ij|0⟩|²
    
    3. Classification:
        - Trains SVM using the constructed kernel
        - Makes predictions on test set
    
    The key difference from qubit-based circuits is the physical interpretation:
    here we're working with photonic modes and considering specific measurement
    outcomes for the kernel construction.
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 2x2 identity matrix (two modes)
        Uf = np.eye(2, dtype=np.complex64)
        
        # Apply 4 layers of transformations
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(2, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                # Combine unitaries: U_theta * U_x * previous_state
                Usf = np.dot(np.dot(U_theta, U_x), Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []  # List of lists containing U_ij matrices
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            # Calculate U_j† @ U_i
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with photon detection probabilities
    for i in range(train_size):
        for j in range(join_size):
            # Probability of finding photon in first mode: |⟨0|U_ij|0⟩|²
            Gram_matrix[i,j] = np.abs(U_ij[i][j][0,0])**2
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy1 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy1, predict_labels1

def one_photon_four_modes_CNOT_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Fourth method from presentation "Kernel methods"
    Implements a one-photon four-mode quantum optical circuit with CNOT operations
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where a single photon can occupy
    four possible modes. The circuit applies a series of unitary transformations combining
    learned parameters (THETA) with input data features, and includes CNOT operations
    for mode mixing. The kernel is constructed based on the probability of finding
    the photon in the first mode after the transformation.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Operations are applied to upper and lower mode pairs
    - CNOT gates provide interaction between mode pairs
    - Uses pl_U4 for positioning operations in the 4-mode space
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=4)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy2 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. Initializes CNOT gate for four-mode operations
    2. For each data point:
        - Initializes a 4x4 identity matrix (representing four modes)
        - Applies specified number of layers
        - Each layer combines:
            * Parameter-based unitaries (U_theta) at upper and lower positions
            * Data-based unitaries (U_x) at upper and lower positions
            * CNOT operations for mode mixing
    
    3. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Kernel element is the probability of finding the photon in the first mode
        - Probability calculated as |⟨0|U_ij|0⟩|²
    
    The circuit uses pl_U4 function to position 2x2 unitaries within the 4x4 space:
    - 'u': upper position (modes 0,1)
    - 'b': bottom position (modes 2,3)
    """
    # Define CNOT gate for four-mode operations
    CNOT = np.matrix([[1,0,0,0],
                      [0,1,0,0],
                      [0,0,0,1],
                      [0,0,1,0]])
    
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 4x4 identity matrix (four modes)
        Uf = np.eye(4, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(4, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation:
                # CNOT * (U_theta at bottom) * (U_theta at top) * (U_x at bottom) * (U_x at top) * previous_state
                Usf = (CNOT @ 
                      pl_U4(U_theta, p='b') @ 
                      pl_U4(U_theta, p='u') @ 
                      pl_U4(U_x, p='b') @ 
                      pl_U4(U_x, p='u') @ 
                      Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with photon detection probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Probability of finding photon in first mode: |⟨0|U_ij|0⟩|²
                Gram_matrix[i,j] = np.abs(U_ij[i][j][0,0])**2
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy2 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy2, predict_labels1

def two_photons_four_modes_CNOT_numpy(THETA, data, labels, train_size, join_size, layers=3):
    """
    Fifth method from presentation "Kernel methods"
    Implements a two-photon four-mode quantum optical circuit with CNOT operations
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where two photons can occupy
    four possible modes. The circuit applies a series of unitary transformations combining
    learned parameters (THETA) with input data features, and includes CNOT operations
    for mode mixing. The kernel is constructed based on the probability of maintaining
    the initial two-photon configuration after the transformation.
    
    Architecture:
    - Configurable number of layers (default 3)
    - Each layer contains 3 sub-layers
    - Operations are applied to upper and lower mode pairs
    - CNOT gates provide interaction between mode pairs
    - Uses pl_U4 for positioning operations in the 4-mode space
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=3)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy2 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. Initializes CNOT gate for four-mode operations
    2. For each data point:
        - Initializes a 4x4 identity matrix (representing four modes)
        - Applies specified number of layers
        - Each layer combines:
            * Parameter-based unitaries (U_theta) at upper and lower positions
            * Data-based unitaries (U_x) at upper and lower positions
            * CNOT operations for mode mixing
    
    3. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Uses calculate_probabilities function to compute transition probability
        - Initial and final states are [1,0,1,0] (two photons in modes 0 and 2)
    
    Key Differences from One-Photon Version:
    - Uses two photons instead of one
    - Different probability calculation method using calculate_probabilities
    - Initial state has photons in modes 0 and 2
    - Measures probability of maintaining the same configuration
    """
    # Define CNOT gate for four-mode operations
    CNOT = np.matrix([[1,0,0,0],
                      [0,1,0,0],
                      [0,0,0,1],
                      [0,0,1,0]])
    
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 4x4 identity matrix (four modes)
        Uf = np.eye(4, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(4, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation:
                # CNOT * (U_theta at bottom) * (U_theta at top) * (U_x at bottom) * (U_x at top) * previous_state
                Usf = (CNOT @ 
                      pl_U4(U_theta, p='b') @ 
                      pl_U4(U_theta, p='u') @ 
                      pl_U4(U_x, p='b') @ 
                      pl_U4(U_x, p='u') @ 
                      Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with two-photon transition probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Calculate probability of maintaining [1,0,1,0] configuration
                # (photons in modes 0 and 2)
                Gram_matrix[i,j] = calculate_probabilities(U_ij[i][j], 
                                                         [1,0,1,0], 
                                                         [1,0,1,0])
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy2 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy2, predict_labels1

def one_photon_four_modes_beamspl_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Sixth method from presentation "Kernel methods"
    Implements a one-photon four-mode quantum optical circuit with beam splitter architecture
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where a single photon can occupy
    four modes, with operations applied using a combination of parameterized unitaries
    and fixed 50:50 beam splitters. The architecture includes symmetric beam splitters
    positioned between parameterized operations for enhanced mode mixing.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Fixed symmetric 50:50 beam splitter in middle position
    - Parameterized operations in upper and lower positions
    - Uses pl_U4 for positioning operations in 4-mode space
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=4)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy4 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 4x4 identity matrix (representing four modes)
        - Applies specified number of layers
        - Each layer sequence:
            * Data-based unitaries (U_x) in upper and lower positions
            * Parameter-based unitaries (U_theta) in upper and lower positions
            * Fixed symmetric beam splitter in middle position
            * Beam splitter parameters: [π/4, π/4, -π/4] for 50:50 splitting
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Kernel element is the probability of finding the photon in the first mode
        - Probability calculated as |⟨0|U_ij|0⟩|²
    
    Key Differences from Ladder Architecture:
    - Fixed symmetric beam splitters in middle position
    - Specific beam splitter parameters for 50:50 splitting
    - Different mode mixing pattern
    - Enhanced interference effects through beam splitter operations
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 4x4 identity matrix (four modes)
        Uf = np.eye(4, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(4, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation with beam splitter:
                # 1. Apply data-based unitaries
                # 2. Apply parameter-based unitaries
                # 3. Apply fixed symmetric beam splitter
                Usf = (pl_U4(Uq([np.pi/4, np.pi/4, -np.pi/4]), p='m') @  # symmetric beam splitter
                       pl_U4(U_theta, p='b') @                            # bottom parameters
                       pl_U4(U_theta, p='u') @                            # upper parameters
                       pl_U4(U_x, p='b') @                               # bottom data
                       pl_U4(U_x, p='u') @                               # upper data
                       Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with photon detection probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Probability of finding photon in first mode: |⟨0|U_ij|0⟩|²
                Gram_matrix[i,j] = np.abs(U_ij[i][j][0,0])**2
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy4 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy4, predict_labels1

def two_photons_four_modes_beamspl_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Seventh method from presentation "Kernel methods"
    Implements a two-photon four-mode quantum optical circuit with beam splitter architecture
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where two photons can occupy
    four modes, combining symmetric beam splitters with parameterized operations.
    The architecture leverages both two-photon interference effects and beam splitter
    transformations for enhanced feature extraction.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Fixed symmetric 50:50 beam splitter in middle position
    - Parameterized operations in upper and lower positions
    - Two-photon initial state [1,0,1,0] (photons in modes 0 and 2)
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=4)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy5 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 4x4 identity matrix (representing four modes)
        - Applies specified number of layers
        - Each layer sequence:
            * Data-based unitaries (U_x) in upper and lower positions
            * Parameter-based unitaries (U_theta) in upper and lower positions
            * Fixed symmetric beam splitter in middle position
            * Beam splitter parameters: [π/4, π/4, -π/4] for 50:50 splitting
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Uses calculate_probabilities to compute transition probability
        - Measures probability of maintaining [1,0,1,0] configuration
    
    Key Features:
    - Hong-Ou-Mandel-type interference through beam splitters
    - Two-photon correlation effects
    - Combined parameterized and fixed operations
    - Enhanced feature space through multi-photon interference
    
    Differences from One-Photon Version:
    - Two-photon dynamics and interference
    - Different probability calculation using calculate_probabilities
    - Specific initial state configuration [1,0,1,0]
    - Richer interference patterns through beam splitters
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 4x4 identity matrix (four modes)
        Uf = np.eye(4, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(4, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation with beam splitter:
                # 1. Apply data-based unitaries
                # 2. Apply parameter-based unitaries
                # 3. Apply fixed symmetric beam splitter
                Usf = (pl_U4(Uq([np.pi/4, np.pi/4, -np.pi/4]), p='m') @  # symmetric beam splitter
                       pl_U4(U_theta, p='b') @                            # bottom parameters
                       pl_U4(U_theta, p='u') @                            # upper parameters
                       pl_U4(U_x, p='b') @                               # bottom data
                       pl_U4(U_x, p='u') @                               # upper data
                       Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with two-photon transition probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Calculate probability of maintaining [1,0,1,0] configuration
                Gram_matrix[i,j] = calculate_probabilities(U_ij[i][j], 
                                                         [1,0,1,0], 
                                                         [1,0,1,0])
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy5 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy5, predict_labels1

def one_photon_four_modes_ladder_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Eighth method from presentation "Kernel methods"
    Implements a one-photon four-mode quantum optical circuit with ladder architecture
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where a single photon can occupy
    four modes, with operations applied in a ladder pattern (upper, middle, lower modes
    in sequence). The circuit applies a series of unitary transformations combining
    learned parameters (THETA) with input data features in this ladder structure.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Operations applied in ladder sequence: upper -> middle -> lower
    - Uses pl_U4 for positioning operations in 4-mode space
    - No CNOT gates; relies on sequential operation overlap for mode mixing
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=3)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy4 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 4x4 identity matrix (representing four modes)
        - Applies specified number of layers
        - Each layer applies operations in ladder sequence:
            * Parameter-based unitaries (U_theta) in upper, middle, lower sequence
            * Data-based unitaries (U_x) in upper, middle, lower sequence
            * Adjacent operations overlap for mode interaction
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Kernel element is the probability of finding the photon in the first mode
        - Probability calculated as |⟨0|U_ij|0⟩|²
    
    Key Differences from CNOT-based Architecture:
    - Uses ladder structure instead of CNOT gates
    - Operations applied sequentially across adjacent modes
    - Mode mixing achieved through operation overlap
    - Includes middle mode operations
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 4x4 identity matrix (four modes)
        Uf = np.eye(4, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(4, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation in ladder sequence:
                # First apply data-based operations (U_x) in sequence
                # Then apply parameter-based operations (U_theta) in sequence
                Usf = (pl_U4(U_theta, p='b') @  # bottom position
                       pl_U4(U_theta, p='m') @  # middle position
                       pl_U4(U_theta, p='u') @  # upper position
                       pl_U4(U_x, p='b') @     # bottom position
                       pl_U4(U_x, p='m') @     # middle position
                       pl_U4(U_x, p='u') @     # upper position
                       Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with photon detection probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Probability of finding photon in first mode: |⟨0|U_ij|0⟩|²
                Gram_matrix[i,j] = np.abs(U_ij[i][j][0,0])**2
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy4 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy4, predict_labels1

def two_photons_four_modes_ladder_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Ninth method from presentation "Kernel methods"
    Implements a two-photon four-mode quantum optical circuit with ladder architecture
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where two photons can occupy
    four modes, with operations applied in a ladder pattern (upper, middle, lower modes
    in sequence). The circuit applies a series of unitary transformations combining
    learned parameters (THETA) with input data features in this ladder structure.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Operations applied in ladder sequence: upper -> middle -> lower
    - Uses pl_U4 for positioning operations in 4-mode space
    - Two-photon initial state [1,0,1,0] (photons in modes 0 and 2)
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=3)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy5 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 4x4 identity matrix (representing four modes)
        - Applies specified number of layers
        - Each layer applies operations in ladder sequence:
            * Parameter-based unitaries (U_theta) in upper, middle, lower sequence
            * Data-based unitaries (U_x) in upper, middle, lower sequence
            * Adjacent operations overlap for mode interaction
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Uses calculate_probabilities to compute transition probability
        - Measures probability of maintaining [1,0,1,0] configuration
    
    Key Differences from One-Photon Version:
    - Uses two photons instead of one
    - Different probability calculation using calculate_probabilities
    - Specific initial and final state configuration [1,0,1,0]
    - More complex interference effects due to two-photon dynamics
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 4x4 identity matrix (four modes)
        Uf = np.eye(4, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(4, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation in ladder sequence:
                # First apply data-based operations (U_x) in sequence
                # Then apply parameter-based operations (U_theta) in sequence
                Usf = (pl_U4(U_theta, p='b') @   # bottom position
                       pl_U4(U_theta, p='m') @   # middle position
                       pl_U4(U_theta, p='u') @   # upper position
                       pl_U4(U_x, p='b') @      # bottom position
                       pl_U4(U_x, p='m') @      # middle position
                       pl_U4(U_x, p='u') @      # upper position
                       Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with two-photon transition probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Calculate probability of maintaining [1,0,1,0] configuration
                Gram_matrix[i,j] = calculate_probabilities(U_ij[i][j], 
                                                         [1,0,1,0], 
                                                         [1,0,1,0])
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy5 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy5, predict_labels1


def one_photon_six_modes_beamspl_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Tenth method from presentation "Kernel methods"
    Implements a one-photon six-mode quantum optical circuit with beam splitter architecture
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where a single photon can occupy
    six modes, with operations applied using a combination of parameterized unitaries
    and multiple fixed beam splitters. The architecture features alternating beam splitters
    and parameterized operations for enhanced mode mixing across the extended space.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Two fixed symmetric 50:50 beam splitters at positions 2 and 4
    - Parameterized operations at positions 1, 3, and 5
    - Uses pl_U6 for positioning operations in 6-mode space
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=4)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy6 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 6x6 identity matrix (representing six modes)
        - Applies specified number of layers
        - Each layer sequence:
            * Data-based unitaries at positions 1, 3, 5
            * Parameter-based unitaries at positions 1, 3, 5
            * Fixed beam splitters at positions 2 and 4
            * Beam splitter parameters: [π/4, π/4, -π/4] for 50:50 splitting
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Kernel element is the probability of finding the photon in the first mode
        - Probability calculated as |⟨0|U_ij|0⟩|²
    
    Key Differences from Four-Mode Version:
    - Extended to six modes with more complex interference paths
    - Two beam splitters instead of one
    - Alternating pattern of beam splitters and parameterized operations
    - Enhanced mode mixing through multiple beam splitter interactions
    - Larger feature space due to additional modes
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 6x6 identity matrix (six modes)
        Uf = np.eye(6, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(6, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation with beam splitters:
                # 1. Apply data-based unitaries
                # 2. Apply parameter-based unitaries
                # 3. Apply fixed symmetric beam splitters
                Usf = (pl_U6(Uq([np.pi/4, np.pi/4, -np.pi/4]), p='4') @  # second beam splitter
                       pl_U6(Uq([np.pi/4, np.pi/4, -np.pi/4]), p='2') @  # first beam splitter
                       pl_U6(U_theta, p='5') @                            # position 5 parameters
                       pl_U6(U_theta, p='3') @                            # position 3 parameters
                       pl_U6(U_theta, p='1') @                            # position 1 parameters
                       pl_U6(U_x, p='5') @                               # position 5 data
                       pl_U6(U_x, p='3') @                               # position 3 data
                       pl_U6(U_x, p='1') @                               # position 1 data
                       Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with photon detection probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Probability of finding photon in first mode: |⟨0|U_ij|0⟩|²
                Gram_matrix[i,j] = np.abs(U_ij[i][j][0,0])**2
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy6 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy6, predict_labels1

def two_photons_six_modes_beamspl_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Eleventh method from presentation "Kernel methods"
    Implements a two-photon six-mode quantum optical circuit with beam splitter architecture
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where two photons can occupy
    six modes, combining multiple beam splitters with parameterized operations.
    The architecture leverages both two-photon interference effects and multiple
    beam splitter transformations for enhanced feature extraction.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Two fixed symmetric 50:50 beam splitters at positions 2 and 4
    - Parameterized operations at positions 1, 3, and 5
    - Two-photon initial state [1,0,0,1,0,0] (photons in modes 0 and 3)
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=4)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy7 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 6x6 identity matrix (representing six modes)
        - Applies specified number of layers
        - Each layer sequence:
            * Data-based unitaries at positions 1, 3, 5
            * Parameter-based unitaries at positions 1, 3, 5
            * Fixed beam splitters at positions 2 and 4
            * Beam splitter parameters: [π/4, π/4, -π/4] for 50:50 splitting
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Uses calculate_probabilities to compute transition probability
        - Measures probability of maintaining [1,0,0,1,0,0] configuration
    
    Key Features:
    - Multiple Hong-Ou-Mandel-type interference paths
    - Complex two-photon correlation effects
    - Cascaded beam splitter operations
    - Enhanced feature space through combined effects
    
    Differences from One-Photon Version:
    - Two-photon dynamics and interference
    - Different probability calculation using calculate_probabilities
    - Specific initial state configuration [1,0,0,1,0,0]
    - Richer interference patterns through multiple beam splitters
    - More complex quantum correlations
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 6x6 identity matrix (six modes)
        Uf = np.eye(6, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(6, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation with beam splitters:
                # 1. Apply data-based unitaries
                # 2. Apply parameter-based unitaries
                # 3. Apply fixed symmetric beam splitters
                Usf = (pl_U6(Uq([np.pi/4, np.pi/4, -np.pi/4]), p='4') @  # second beam splitter
                       pl_U6(Uq([np.pi/4, np.pi/4, -np.pi/4]), p='2') @  # first beam splitter
                       pl_U6(U_theta, p='5') @                            # position 5 parameters
                       pl_U6(U_theta, p='3') @                            # position 3 parameters
                       pl_U6(U_theta, p='1') @                            # position 1 parameters
                       pl_U6(U_x, p='5') @                               # position 5 data
                       pl_U6(U_x, p='3') @                               # position 3 data
                       pl_U6(U_x, p='1') @                               # position 1 data
                       Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with two-photon transition probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Calculate probability of maintaining [1,0,0,1,0,0] configuration
                Gram_matrix[i,j] = calculate_probabilities(U_ij[i][j], 
                                                         [1,0,0,1,0,0], 
                                                         [1,0,0,1,0,0])
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy7 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy7, predict_labels1

def three_photons_six_modes_beamspl_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Twelfth method from presentation "Kernel methods"
    Implements a three-photon six-mode quantum optical circuit with beam splitter architecture
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where three photons can occupy
    six modes, combining multiple beam splitters with parameterized operations.
    This represents the most complex configuration, featuring maximum quantum interference
    effects and the richest feature space for classification.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Two fixed symmetric 50:50 beam splitters at positions 2 and 4
    - Parameterized operations at positions 1, 3, and 5
    - Three-photon initial state [1,0,1,0,1,0] (photons in modes 0, 2, and 4)
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=4)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy11 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 6x6 identity matrix (representing six modes)
        - Applies specified number of layers
        - Each layer sequence:
            * Data-based unitaries at positions 1, 3, 5
            * Parameter-based unitaries at positions 1, 3, 5
            * Fixed beam splitters at positions 2 and 4
            * Beam splitter parameters: [π/4, π/4, -π/4] for 50:50 splitting
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Uses calculate_probabilities to compute transition probability
        - Measures probability of maintaining [1,0,1,0,1,0] configuration
    
    Key Features:
    - Multiple three-photon interference paths
    - Maximum quantum correlation effects
    - Cascaded beam splitter operations
    - Highest dimensional feature space
    - Complex multi-particle interference effects
    
    Differences from One/Two-Photon Versions:
    - Three-photon dynamics and interference
    - Richer quantum correlations
    - More complex interference patterns
    - Specific three-photon initial state [1,0,1,0,1,0]
    - Enhanced sensitivity to parameter variations
    - Maximum quantum advantage potential
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 6x6 identity matrix (six modes)
        Uf = np.eye(6, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(6, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation with beam splitters:
                # 1. Apply data-based unitaries
                # 2. Apply parameter-based unitaries
                # 3. Apply fixed symmetric beam splitters
                Usf = (pl_U6(Uq([np.pi/4, np.pi/4, -np.pi/4]), p='4') @  # second beam splitter
                       pl_U6(Uq([np.pi/4, np.pi/4, -np.pi/4]), p='2') @  # first beam splitter
                       pl_U6(U_theta, p='5') @                            # position 5 parameters
                       pl_U6(U_theta, p='3') @                            # position 3 parameters
                       pl_U6(U_theta, p='1') @                            # position 1 parameters
                       pl_U6(U_x, p='5') @                               # position 5 data
                       pl_U6(U_x, p='3') @                               # position 3 data
                       pl_U6(U_x, p='1') @                               # position 1 data
                       Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with three-photon transition probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Calculate probability of maintaining [1,0,1,0,1,0] configuration
                Gram_matrix[i,j] = calculate_probabilities(U_ij[i][j], 
                                                         [1,0,1,0,1,0], 
                                                         [1,0,1,0,1,0])
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy11 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy11, predict_labels1

def one_photon_six_modes_ladder_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Thirteenth method from presentation "Kernel methods"
    Implements a one-photon six-mode quantum optical circuit with ladder architecture
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where a single photon can occupy
    six modes, with operations applied in a ladder pattern across adjacent mode pairs.
    The circuit applies a series of unitary transformations combining learned parameters
    (THETA) with input data features across the extended mode space.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Operations applied in ladder sequence across 5 positions
    - Uses pl_U6 for positioning operations in 6-mode space
    - Operations overlap between adjacent mode pairs
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=4)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy6 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 6x6 identity matrix (representing six modes)
        - Applies specified number of layers
        - Each layer applies operations in ladder sequence:
            * Parameter-based unitaries (U_theta) across all 5 positions
            * Data-based unitaries (U_x) across all 5 positions
            * Operations on adjacent mode pairs (1-2, 2-3, 3-4, 4-5, 5-6)
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Kernel element is the probability of finding the photon in the first mode
        - Probability calculated as |⟨0|U_ij|0⟩|²
    
    Key Differences from Four-Mode Version:
    - Extended to six modes instead of four
    - Five operation positions instead of three
    - Larger unitary matrices (6x6 vs 4x4)
    - More complex mode mixing due to additional paths
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 6x6 identity matrix (six modes)
        Uf = np.eye(6, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(6, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation in ladder sequence:
                # Apply operations across all positions (5-4-3-2-1)
                # First parameter-based (U_theta), then data-based (U_x)
                Usf = (pl_U6(U_theta, p='5') @   # position 5 (modes 5-6)
                       pl_U6(U_theta, p='4') @   # position 4 (modes 4-5)
                       pl_U6(U_theta, p='3') @   # position 3 (modes 3-4)
                       pl_U6(U_theta, p='2') @   # position 2 (modes 2-3)
                       pl_U6(U_theta, p='1') @   # position 1 (modes 1-2)
                       pl_U6(U_x, p='5') @      # position 5 (modes 5-6)
                       pl_U6(U_x, p='4') @      # position 4 (modes 4-5)
                       pl_U6(U_x, p='3') @      # position 3 (modes 3-4)
                       pl_U6(U_x, p='2') @      # position 2 (modes 2-3)
                       pl_U6(U_x, p='1') @      # position 1 (modes 1-2)
                       Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with photon detection probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Probability of finding photon in first mode: |⟨0|U_ij|0⟩|²
                Gram_matrix[i,j] = np.abs(U_ij[i][j][0,0])**2
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy6 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy6, predict_labels1

def two_photons_six_modes_ladder_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Fourteenth method from presentation "Kernel methods"
    Implements a two-photon six-mode quantum optical circuit with ladder architecture
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where two photons can occupy
    six modes, with operations applied in a ladder pattern across adjacent mode pairs.
    The circuit applies a series of unitary transformations combining learned parameters
    (THETA) with input data features across the extended mode space.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Operations applied in ladder sequence across 5 positions
    - Uses pl_U6 for positioning operations in 6-mode space
    - Two-photon initial state [1,0,0,1,0,0] (photons in modes 0 and 3)
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=4)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy7 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 6x6 identity matrix (representing six modes)
        - Applies specified number of layers
        - Each layer applies operations in ladder sequence:
            * Parameter-based unitaries (U_theta) across all 5 positions
            * Data-based unitaries (U_x) across all 5 positions
            * Operations on adjacent mode pairs (1-2, 2-3, 3-4, 4-5, 5-6)
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Uses calculate_probabilities to compute transition probability
        - Measures probability of maintaining [1,0,0,1,0,0] configuration
        
    Key Differences from One-Photon Version:
    - Uses two photons instead of one
    - Different probability calculation using calculate_probabilities
    - Specific initial state [1,0,0,1,0,0]
    - More complex interference effects due to two-photon dynamics
    - Richer feature space due to two-photon correlations
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 6x6 identity matrix (six modes)
        Uf = np.eye(6, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(6, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation in ladder sequence:
                # Apply operations across all positions (5-4-3-2-1)
                # First parameter-based (U_theta), then data-based (U_x)
                Usf = (pl_U6(U_theta, p='5') @   # position 5 (modes 5-6)
                       pl_U6(U_theta, p='4') @   # position 4 (modes 4-5)
                       pl_U6(U_theta, p='3') @   # position 3 (modes 3-4)
                       pl_U6(U_theta, p='2') @   # position 2 (modes 2-3)
                       pl_U6(U_theta, p='1') @   # position 1 (modes 1-2)
                       pl_U6(U_x, p='5') @      # position 5 (modes 5-6)
                       pl_U6(U_x, p='4') @      # position 4 (modes 4-5)
                       pl_U6(U_x, p='3') @      # position 3 (modes 3-4)
                       pl_U6(U_x, p='2') @      # position 2 (modes 2-3)
                       pl_U6(U_x, p='1') @      # position 1 (modes 1-2)
                       Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with two-photon transition probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Calculate probability of maintaining [1,0,0,1,0,0] configuration
                # (photons in modes 0 and 3)
                Gram_matrix[i,j] = calculate_probabilities(U_ij[i][j], 
                                                         [1,0,0,1,0,0], 
                                                         [1,0,0,1,0,0])
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy7 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy7, predict_labels1

def three_photons_six_modes_ladder_numpy(THETA, data, labels, train_size, join_size, layers=4):
    """
    Fifteenth method from presentation "Kernel methods"
    Implements a three-photon six-mode quantum optical circuit with ladder architecture
    for binary classification using quantum kernel methods.
    
    This function implements a quantum optical circuit where three photons can occupy
    six modes, with operations applied in a ladder pattern across adjacent mode pairs.
    This represents the most complex configuration with the richest quantum interference
    effects and highest-dimensional feature space.
    
    Architecture:
    - Configurable number of layers (default 4)
    - Each layer contains 3 sub-layers
    - Operations applied in ladder sequence across 5 positions
    - Uses pl_U6 for positioning operations in 6-mode space
    - Three-photon initial state [1,0,1,0,1,0] (photons in modes 0, 2, and 4)
    
    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned parameters for the quantum circuit.
        Shape should be (layers*27,) containing layers * 3 sub-layers * 3 parameters per unitary * 3 operations.
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
        Each data point should contain 9 features (3 sub-layers * 3 parameters).
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples to use for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=4)
        Number of circuit layers to apply.
    
    Returns
    -------
    tuple
        - accuracy8 (float): Classification accuracy on the test set
        - predict_labels1 (numpy.ndarray): Predicted labels for the test set
    
    Notes
    -----
    The circuit implementation follows these steps:
    1. For each data point:
        - Initializes a 6x6 identity matrix (representing six modes)
        - Applies specified number of layers
        - Each layer applies operations in ladder sequence:
            * Parameter-based unitaries (U_theta) across all 5 positions
            * Data-based unitaries (U_x) across all 5 positions
            * Operations on adjacent mode pairs (1-2, 2-3, 3-4, 4-5, 5-6)
    
    2. Kernel Construction:
        - Computes U_ij matrices as U_j† @ U_i for all pairs of points
        - Uses calculate_probabilities to compute transition probability
        - Measures probability of maintaining [1,0,1,0,1,0] configuration
        
    Key Differences from One/Two-Photon Versions:
    - Uses three photons for maximum quantum interference
    - Higher-dimensional feature space from three-photon correlations
    - More complex quantum transitions and interference patterns
    - Specific three-photon initial state [1,0,1,0,1,0]
    - Enhanced sensitivity to parameter variations
    """
    # Set random seed for reproducibility
    set_random_seed(random_state)
    
    # Initialize list for unitary matrices U_i for each data point
    U_i = []
    
    # Process each data point through the quantum circuit
    for point in data:
        # Initialize the final unitary as 6x6 identity matrix (six modes)
        Uf = np.eye(6, dtype=np.complex64)
        
        # Apply specified number of layers
        for n in range(layers):
            # Initialize sub-layer unitary
            Usf = np.eye(6, dtype=np.complex64)
            
            # Apply 3 sub-layers of unitary operations
            for k in range(3):
                # Extract parameters for current operation
                U_theta = Uq(THETA[k*3 + n*9: k*3 + n*9 + 3])
                # Create unitary from input data
                U_x = Uq(point[k*3:k*3 + 3])
                
                # Build composite operation in ladder sequence:
                # Apply operations across all positions (5-4-3-2-1)
                # First parameter-based (U_theta), then data-based (U_x)
                Usf = (pl_U6(U_theta, p='5') @   # position 5 (modes 5-6)
                       pl_U6(U_theta, p='4') @   # position 4 (modes 4-5)
                       pl_U6(U_theta, p='3') @   # position 3 (modes 3-4)
                       pl_U6(U_theta, p='2') @   # position 2 (modes 2-3)
                       pl_U6(U_theta, p='1') @   # position 1 (modes 1-2)
                       pl_U6(U_x, p='5') @      # position 5 (modes 5-6)
                       pl_U6(U_x, p='4') @      # position 4 (modes 4-5)
                       pl_U6(U_x, p='3') @      # position 3 (modes 3-4)
                       pl_U6(U_x, p='2') @      # position 2 (modes 2-3)
                       pl_U6(U_x, p='1') @      # position 1 (modes 1-2)
                       Usf)
            
            # Accumulate layer transformation
            Uf = np.dot(Usf, Uf)
        
        # Store final unitary for this data point
        U_i.append(Uf)
    
    # Construct kernel matrix elements U_ij = U_j† @ U_i
    U_ij = []
    for i in range(train_size):
        U_ij_string = []
        for j in range(join_size):
            U_ij_string.append(U_i[j].H @ U_i[i])
        U_ij.append(U_ij_string)
    
    # Initialize Gram matrix
    Gram_matrix = np.zeros((train_size, join_size))
    
    # Fill Gram matrix with three-photon transition probabilities
    for i in range(train_size):
        for j in range(join_size):
            if Gram_matrix[i,j] == 0:
                # Calculate probability of maintaining [1,0,1,0,1,0] configuration
                # (photons in modes 0, 2, and 4)
                Gram_matrix[i,j] = calculate_probabilities(U_ij[i][j], 
                                                         [1,0,1,0,1,0], 
                                                         [1,0,1,0,1,0])
    
    # Train SVM classifier with precomputed kernel
    clf1 = svm.SVC(kernel='precomputed', random_state=random_state)
    K1_full = Gram_matrix.transpose()
    gram_train = K1_full[:train_size, :train_size]
    clf1.fit(gram_train, labels[:train_size])
    
    # Make predictions on test set
    gram_test = K1_full[train_size:, :train_size]
    predict_labels1 = clf1.predict(gram_test)
    
    # Calculate and return accuracy and predictions
    accuracy8 = np.mean(predict_labels1 == labels[train_size:])
    return accuracy8, predict_labels1