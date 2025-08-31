#function to collect parameters, corresponding to specific step in reuploading QNN training process

import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt
import re  # Import regular expression module for parsing logs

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

step_to_run = 0
collected_accuracies = collect_and_plot_accuracy_with_tests(step=step_to_run, log_file_path='Tetromino_reuploading_results_jax_1000_27052025/accuracy_log_from_weights.txt')
params, successful_runs, missing_runs = collect_thetas_for_step(step=step_to_run, base_path='Tetromino_reuploading_results_jax_1000_27052025/weights', total_runs=1000)


# step_to_run = 3
# collected_accuracies = collect_and_plot_accuracy_with_tests(step=step_to_run, log_file_path='Tetromino_reuploading_results_16052025/training_log_all.txt')
# params, successful_runs, missing_runs = collect_thetas_for_step(step=step_to_run, base_path='Tetromino_reuploading_results_16052025/weights')