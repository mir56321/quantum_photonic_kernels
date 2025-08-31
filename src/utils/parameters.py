#function to collect parameters, corresponding to specific step in reuploading QNN training process

import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
import re  # Import regular expression module for parsing logs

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
from functools import partial

def load_weights_for_run(folder_name, run_number):
    """
    Load weights for a specific run from the weights folder.
    Returns weights array of shape (10, 36) - 10 steps, 36 parameters each.
    """
    weights_folder = os.path.join(folder_name, 'weights')
    weights_filename = os.path.join(weights_folder, f'weights_run_{run_number}.npy')
    
    if not os.path.exists(weights_filename):
        raise FileNotFoundError(f"Weights file not found: {weights_filename}")
    
    weights_all_steps = np.load(weights_filename)
    return weights_all_steps

def calculate_accuracies_for_weights(weights, x_train_jax, y_train_jax, x_test_jax, y_test_jax):
    """
    Calculate train and test accuracies for given weights using the existing eval_step_jax function.
    """
    # Calculate train accuracy
    num_correct_train, _ = eval_step_jax(weights, x_train_jax, y_train_jax)
    accuracy_train = float(num_correct_train / len(x_train_jax))
    
    # Calculate test accuracy
    num_correct_test, _ = eval_step_jax(weights, x_test_jax, y_test_jax)
    accuracy_test = float(num_correct_test / len(x_test_jax))
    
    return accuracy_train, accuracy_test

def analyze_single_run(folder_name, run_number, x_train_jax, y_train_jax, x_test_jax, y_test_jax):
    """
    Analyze a single run and return accuracies for all steps.
    """
    weights_all_steps = load_weights_for_run(folder_name, run_number)
    
    results = []
    for step in range(weights_all_steps.shape[0]):  # Should be 10 steps
        weights = jnp.array(weights_all_steps[step])
        train_acc, test_acc = calculate_accuracies_for_weights(
            weights, x_train_jax, y_train_jax, x_test_jax, y_test_jax
        )
        results.append({
            'step': step,
            'train_accuracy': train_acc,
            'test_accuracy': test_acc
        })
    
    return results

def generate_accuracy_logs_from_weights(folder_name, num_runs, start_run=0, save_logs=True):
    """
    Generate accuracy logs for all runs from saved weights.
    This recreates what would have been in your original training logs.
    """
    # Load data (same as in your original code)
    x_train = np.load('Tetromino_DS_300_x.npy')[0:200].reshape(200, 9)
    x_test = np.load('Tetromino_DS_300_x.npy')[200:300].reshape(100, 9)
    y_train = np.load('Tetromino_DS_300_labels.npy')[0:200]
    y_test = np.load('Tetromino_DS_300_labels.npy')[200:300]
    
    # Convert to JAX arrays
    x_train_jax = jnp.array(x_train)
    y_train_jax = jnp.array(y_train)
    x_test_jax = jnp.array(x_test)
    y_test_jax = jnp.array(y_test)
    
    all_results = {}
    all_log_lines = []
    
    for run_number in range(start_run, start_run + num_runs):
        print(f"Processing Run {run_number + 1}/{start_run + num_runs} (run_number id: {run_number})")
        
        try:
            run_results = analyze_single_run(
                folder_name, run_number, x_train_jax, y_train_jax, x_test_jax, y_test_jax
            )
            all_results[run_number] = run_results
            
            # Generate log lines similar to your original format
            for step_result in run_results:
                step = step_result['step']
                train_acc = step_result['train_accuracy']
                test_acc = step_result['test_accuracy']
                
                log_line = f"Run {run_number}, Step {step}: Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}"
                all_log_lines.append(log_line)
                print(f"  Step {step}: Train Acc: {train_acc:.4f}, Test Acc: {test_acc:.4f}")
            
            all_log_lines.append(f"--- End of Analysis for Run ID {run_number} ---")
            
        except FileNotFoundError as e:
            print(f"Skipping run {run_number}: {e}")
            continue
    
    if save_logs:
        # Save the accuracy log
        log_filename = os.path.join(folder_name, 'accuracy_log_from_weights.txt')
        with open(log_filename, 'w') as f:
            f.write('\n'.join(all_log_lines))
        print(f"Accuracy log saved to {log_filename}")
        
        # Save structured results as numpy file for easy analysis
        results_filename = os.path.join(folder_name, 'accuracy_results_from_weights.npy')
        np.save(results_filename, all_results)
        print(f"Structured results saved to {results_filename}")
    
    return all_results, all_log_lines

# folder_name = 'Tetromino_reuploading_results'
    
#     # Option 1: Analyze all your 1000 runs (from 669 to 1668, based on your start parameter)
# print("Generating accuracy logs from saved weights...")
# all_results, log_lines = generate_accuracy_logs_from_weights(
#         folder_name=folder_name,
#         num_runs=1000,  
#         start_run=0
# )



def collect_thetas_for_step(step=2, base_path='Tetromino_reuploading_results/weights', total_runs=100):
    """
    Collects parameters (thetas) from all available run files for a specific pretraining step.
    Handles missing files and provides information about data collection.

    Parameters:
    -----------
    step : int
        The pretraining step number (0-9) from which to collect parameters
    base_path : str, optional
        Base directory path where weight files are stored
        (default: 'Tetromino_reuploading_results/weights')
    total_runs : int, optional
        Total number of expected runs (default: 100)

    Returns:
    --------
    tuple
        (parameters_array, run_numbers, missing_runs)
        - parameters_array: numpy array of shape (N, 36) where N is number of successful runs
        - run_numbers: list of run numbers that were successfully loaded
        - missing_runs: list of run numbers that were missing or failed to load

    Notes:
    ------
    - Expects files named 'weights_run_i.npy' where i ranges from 0 to total_runs-1
    - Each file should contain 10 lists of 36 parameters (one list per pretraining step)
    - Will skip missing or corrupted files and continue processing

    Example:
    --------
    >>> params, runs, missing = collect_thetas_for_step(step=5)
    >>> print(f"Loaded {len(runs)} runs, Missing {len(missing)} runs")
    >>> print(f"Parameter array shape: {params.shape}")
    """
    # Lists to store results
    parameters = []
    successful_runs = []
    failed_runs = []
    
    # Ensure base path exists
    base_path = Path(base_path)
    if not base_path.exists():
        raise FileNotFoundError(f"Base path {base_path} does not exist")
    
    # Try to load each run file
    for run in range(total_runs):
        file_path = base_path / f'weights_run_{run}.npy'
        try:
            if file_path.exists():
                # Load parameters for the specified step
                run_params = np.load(file_path)[step]
                
                # Verify parameter array shape
                if len(run_params) == 36:
                    parameters.append(run_params)
                    successful_runs.append(run)
                else:
                    print(f"Warning: Run {run} has unexpected parameter count: {len(run_params)}")
                    failed_runs.append(run)
            else:
                failed_runs.append(run)
                
        except Exception as e:
            print(f"Error loading run {run}: {str(e)}")
            failed_runs.append(run)
    
    # Convert list of parameters to numpy array
    if parameters:
        parameters_array = np.array(parameters)
    else:
        parameters_array = np.array([])
    
    # Print summary
    print(f"\nData collection summary:")
    print(f"Successfully loaded {len(successful_runs)} runs")
    print(f"Missing or failed: {len(failed_runs)} runs")
    if parameters_array.size > 0:
        print(f"Parameter array shape: {parameters_array.shape}")
    
    return parameters_array, successful_runs, failed_runs


def collect_and_plot_accuracy_with_tests(step, log_file_path="trainings_log.txt"):
    """
    Collects test accuracy for a specific training step from a log file,
    plots a histogram, and adds the mean value to the plot.
    Parameters:
    -----------
    step : int
        The training step number (e.g., 5) from which to collect accuracy.
    log_file_path : str, optional
        The path to the log file (default: 'trainings_log.txt').
    Returns:
    --------
    None
    """
    accuracies = []
    errors = []
    log_file = Path(log_file_path)
    if not log_file.exists():
        print(f"Error: Log file '{log_file_path}' not found.")
        return
    # UPDATED PATTERN HERE:
    pattern = re.compile(rf"Step {step}:.*Test Acc: (\d+\.\d+)")
    
    print(f"\nCollecting accuracy for Step {step} from log file '{log_file_path}' using pattern: {pattern.pattern}") # Added pattern print for debugging
    try:
        with open(log_file, "r") as f:
            log_content = f.read()
        
        matches = pattern.findall(log_content)
        
        if not matches:
            errors.append(f"No accuracy data found for Step {step} using pattern '{pattern.pattern}' in the log file.")
        else:
            for idx, accuracy_str in enumerate(matches, start=1):
                try:
                    accuracy = float(accuracy_str)
                    if 0.0 <= accuracy <= 1.0:
                        accuracies.append(accuracy)
                    else:
                        errors.append(f"Invalid accuracy value at occurrence {idx} for Step {step}: {accuracy}")
                except ValueError:
                    errors.append(f"Failed to parse accuracy string '{accuracy_str}' at occurrence {idx} for Step {step}.")
    except Exception as e:
        errors.append(f"Error reading or processing log file '{log_file_path}': {e}")
    if errors:
        print("\nDebugging Information (Errors/Warnings):")
        for error in errors:
            print(f" - {error}")
            
    if accuracies:
        print(f"\nSuccessfully collected {len(accuracies)} accuracy values for Step {step}.")
        mean_accuracy = np.mean(accuracies)
        print(f"Calculated Mean Accuracy for Step {step}: {mean_accuracy:.4f}")
        
        plt.figure(figsize=(10, 8))
        plt.hist(accuracies, bins=10, edgecolor="black", alpha=0.7)
        plt.axvline(x=mean_accuracy, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_accuracy:.4f}')
        plt.title(f"Distribution of Test Accuracy for Step {step} (JAX-native)") # Updated title
        plt.xlabel("Test Accuracy (JAX-native)") # Updated label
        plt.ylabel("Frequency")
        plt.grid(axis="y", alpha=0.75)
        plt.legend()
        plt.tight_layout()
        plt.show()
    else:
        print(f"\nNo valid test accuracy data collected for Step {step} to plot a histogram.")


# step_to_run = 0
# collected_accuracies = collect_and_plot_accuracy_with_tests(step=step_to_run, log_file_path='Tetromino_reuploading_results_jax_MULTI_RUN_27052025/training_log_all.txt')
# params, successful_runs, missing_runs = collect_thetas_for_step(step=step_to_run, base_path='Tetromino_reuploading_results_jax_MULTI_RUN_27052025/weights')

# step_to_run = 0
# collected_accuracies = collect_and_plot_accuracy_with_tests(step=step_to_run, log_file_path='Tetromino_reuploading_results_jax_1000_27052025/accuracy_log_from_weights.txt')
# params, successful_runs, missing_runs = collect_thetas_for_step(step=step_to_run, base_path='Tetromino_reuploading_results_jax_1000_27052025/weights', total_runs=1000)


@jax.jit
def U_jax(theta):
    """Computes a 2x2 unitary matrix from 3 parameters."""
    term1 = theta[0] + theta[2]
    term2 = theta[0] - theta[2]
    c_beta = jnp.cos(theta[1])
    s_beta = jnp.sin(theta[1])
    return jnp.array([
        [jnp.exp(-1j*term1)*c_beta, -jnp.exp(1j*term2)*s_beta],
        [jnp.exp(-1j*term2)*s_beta,  jnp.exp(1j*term1)*c_beta]
    ], dtype=jnp.complex64)

@partial(jax.jit, static_argnums=(2))  # layers is the third argument (index 2)
def compute_Uf_jax_single(theta, x_single, layers):
    """Computes the final unitary for a single data sample."""
    Uf = jnp.eye(2, dtype=jnp.complex64)
    for n in range(layers):
        Usf = jnp.eye(2, dtype=jnp.complex64)
        for k in range(3):
            theta_slice = jax.lax.dynamic_slice_in_dim(theta, (k*3 + n*9), 3)
            x_slice = jax.lax.dynamic_slice_in_dim(x_single, (k*3), 3)
            U_theta_val = U_jax(theta_slice)
            U_x_val = U_jax(x_slice)
            Usf = U_theta_val @ U_x_val @ Usf
        Uf = Usf @ Uf
    return Uf

# Vectorize for batch processing
compute_Uf_jax_batch = jax.vmap(compute_Uf_jax_single, in_axes=(None, 0, None))

def calculate_test_accuracy(THETA: np.ndarray, data: np.ndarray, labels: np.ndarray,
                           train_size: int, join_size: int, layers: int=4):
    """
    Calculates the accuracy for the test data subset.

    Parameters
    ----------
    THETA : numpy.ndarray
        Array of learned or random parameters for the quantum circuit.
        Shape should be (layers*9,).
    data : numpy.ndarray
        Input data matrix where each row represents a data point.
    labels : numpy.ndarray
        Binary labels for classification.
    train_size : int
        Number of samples used for training.
    join_size : int
        Total number of samples to process (training + testing).
    layers : int, optional (default=4)
        Number of circuit layers to apply.

    Returns
    -------
    float
        The accuracy of the model on the test data.
    """
    # 1. Determine test set size and extract test data and labels
    test_size = join_size - train_size
    if test_size <= 0:
        raise ValueError("join_size must be greater than train_size")

    x_test = data[train_size:join_size]
    y_test = labels[train_size:join_size]

    # Ensure data is in JAX format
    x_test_jax = jnp.array(x_test)
    y_test_jax = jnp.array(y_test)
    theta_jax = jnp.array(THETA)

    # 2. Get model predictions for the test set
    # First, compute the batch of unitary matrices
    Uf_batch = compute_Uf_jax_batch(theta_jax, x_test_jax, layers)
    
    # Then, compute the probabilities |Uf_ij|^2
    all_results_probs = Uf_batch * jnp.conj(Uf_batch)

    # Extract probabilities for the two output states
    # P_output_1 corresponds to the top-left element |Uf_00|^2
    # P_output_0 corresponds to the top-right element |Uf_01|^2
    P_outputs_1_batch = jnp.real(all_results_probs[:, 0, 0])
    P_outputs_0_batch = jnp.real(all_results_probs[:, 0, 1])

    # 3. Determine predicted labels
    predicted_labels_batch = jnp.where(P_outputs_1_batch > P_outputs_0_batch, 1, 0)

    # 4. Calculate accuracy
    num_correct = jnp.sum(predicted_labels_batch == y_test_jax)
    accuracy = num_correct / test_size

    return float(accuracy)

import re
import pandas as pd
import logging
from pathlib import Path

class QNNAccuracyManager:
    """
    Loads and manages pre-trained QNN accuracy data from a master log file.

    This class parses a log file upon initialization and stores the results
    in a structured way (a dictionary or DataFrame) for fast lookups. This avoids
    reading from the disk repeatedly for each parameter set.
    """
    def __init__(self, log_file_path: str):
        self.log_file_path = Path(log_file_path)
        self.accuracies = {}
        self._load_and_parse_log()

    def _load_and_parse_log(self):
        """
        Parses the entire log file and populates the internal accuracy dictionary.
        The structure will be: {run_index: {step: (train_acc, test_acc)}}
        """
        logging.info(f"Initializing QNNAccuracyManager and parsing log: {self.log_file_path}")
        if not self.log_file_path.exists():
            logging.error(f"Log file not found at {self.log_file_path}. The lookup manager will be empty.")
            return

        # Regex to capture run, step, train accuracy, and test accuracy
        # Example line: "Run 5, Step 3: Train Acc: 0.8500, Test Acc: 0.8200"
        pattern = re.compile(r"Run (\d+), Step (\d+):.*?Train Acc: (\d+\.\d+),.*?Test Acc: (\d+\.\d+)")
        
        with open(self.log_file_path, 'r') as f:
            for line in f:
                match = pattern.search(line)
                if match:
                    run_id, step, train_acc, test_acc = match.groups()
                    run_id, step = int(run_id), int(step)
                    train_acc, test_acc = float(train_acc), float(test_acc)
                    
                    if run_id not in self.accuracies:
                        self.accuracies[run_id] = {}
                    self.accuracies[run_id][step] = (train_acc, test_acc)
        
        logging.info(f"Successfully parsed log and loaded accuracy data for {len(self.accuracies)} runs.")

    def get_accuracy(self, run_index: int, step: int) -> float | None:
        """
        Retrieves the pre-calculated test accuracy for a given run and step.

        Args:
            run_index: The index of the training run (e.g., 0 to 999).
            step: The training step number (e.g., 0 to 9).

        Returns:
            The test accuracy as a float, or None if not found.
        """
        try:
            # We are interested in the test accuracy, which is the second element of the tuple
            return self.accuracies[run_index][step][1]
        except KeyError:
            logging.warning(f"Could not find accuracy for run {run_index}, step {step} in the loaded log data.")
            return None