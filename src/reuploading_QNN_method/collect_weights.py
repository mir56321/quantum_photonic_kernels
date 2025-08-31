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
import numpy as np
import os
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

folder_name = 'Tetromino_reuploading_results'
    
    # Option 1: Analyze all your 1000 runs (from 669 to 1668, based on your start parameter)
print("Generating accuracy logs from saved weights...")
all_results, log_lines = generate_accuracy_logs_from_weights(
        folder_name=folder_name,
        num_runs=1000,  
        start_run=0
)

