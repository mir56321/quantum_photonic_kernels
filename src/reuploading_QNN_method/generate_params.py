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
import optax # For optimizers
from jax import random
import numpy as np
from functools import partial # Add this import

base_dir = os.path.abspath('./quantum_photonic_kernels/src/data')

@jax.jit
def U_jax(theta):
    # Assuming theta is a JAX array of floats
    # JAX handles complex numbers naturally
    term1 = theta[0] + theta[2]
    term2 = theta[0] - theta[2]
    c_beta = jnp.cos(theta[1])
    s_beta = jnp.sin(theta[1])
    return jnp.array([
        [jnp.exp(-1j*term1)*c_beta, -jnp.exp(1j*term2)*s_beta],
        [jnp.exp(-1j*term2)*s_beta,  jnp.exp(1j*term1)*c_beta]
    ], dtype=jnp.complex64)

# --- JAX version of compute_Uf (calculates |Uf_ij|^2 directly) ---
# This is the function used for training and potentially faster JAX-native testing
@jax.jit
def compute_Uf_jax_single(theta, x_single):
    # theta: full weights (36,)
    # x_single: single data sample (9,)
    Uf = jnp.eye(2, dtype=jnp.complex64)
    for n in range(4): # JAX's jit can unroll small static loops
        Usf = jnp.eye(2, dtype=jnp.complex64)
        for k in range(3):
            # JAX slicing is similar to NumPy
            theta_slice = jax.lax.dynamic_slice_in_dim(theta, (k*3 + n*9), 3)
            x_slice = jax.lax.dynamic_slice_in_dim(x_single, (k*3), 3)
            
            U_theta_val = U_jax(theta_slice)
            U_x_val = U_jax(x_slice)
            Usf = U_theta_val @ U_x_val @ Usf # @ is matrix multiplication
        Uf = Usf @ Uf
    return Uf * jnp.conj(Uf) # Element-wise |Uf_ij|^2

# Vectorize compute_Uf_jax_single for batch processing
# Pass None for theta (broadcast) and 0 for x_batch (map over first axis)
compute_Uf_jax_batch = jax.vmap(compute_Uf_jax_single, in_axes=(None, 0))

# --- JAX version of compute_Ufq (returns the unitary, for SF "jax" backend) ---

@jax.jit
def compute_Ufq_jax_single(theta, x_single):
    # theta: full weights (36,)
    # x_single: single data sample (9,)
    Uf = jnp.eye(2, dtype=jnp.complex64)
    for n in range(4):
        Usf = jnp.eye(2, dtype=jnp.complex64)
        for k in range(3):
            theta_slice = jax.lax.dynamic_slice_in_dim(theta, (k*3 + n*9), 3)
            x_slice = jax.lax.dynamic_slice_in_dim(x_single, (k*3), 3)
            U_theta_val = U_jax(theta_slice)
            U_x_val = U_jax(x_slice)
            Usf = U_theta_val @ U_x_val @ Usf
        Uf = Usf @ Uf
    return Uf

compute_Ufq_jax_batch = jax.vmap(compute_Ufq_jax_single, in_axes=(None, 0))

# --- Loss Function (for a batch) ---
def loss_fn_jax(weights, x_batch, y_batch_actual):
    # x_batch: (batch_size, 9), y_batch_actual: (batch_size,)
    # all_results_probs will be (batch_size, 2, 2)
    all_results_probs = compute_Uf_jax_batch(weights, x_batch)
    # Extract probabilities corresponding to desired output states
    # P_output_1 for class 1 (e.g., |1,0> state, from results[0,0])
    # P_output_0 for class 0 (e.g., |0,1> state, from results[0,1])
    P_outputs_1_batch = jnp.real(all_results_probs[:, 0, 0])
    P_outputs_0_batch = jnp.real(all_results_probs[:, 0, 1])
    # Select the probability of the true class for each sample
    # y_batch_actual should be {0, 1}
    probs_for_true_class = jnp.where(y_batch_actual.astype(jnp.int32) == 1,
                                     P_outputs_1_batch,
                                     P_outputs_0_batch)
    
    # Loss: sum of (1 - probability of true class) - we want to minimize this
    loss = jnp.sum(1.0 - probs_for_true_class)
    
    # For accuracy calculation:
    predicted_labels_batch = jnp.where(P_outputs_1_batch > P_outputs_0_batch, 1, 0)
    num_correct = jnp.sum(predicted_labels_batch == y_batch_actual)
    
    return loss, num_correct

# --- JIT-compiled Training Step ---
@partial(jax.jit, static_argnames=['optimizer_jax']) # MODIFIED LINE
def train_step_jax(weights, opt_state, optimizer_jax, x_batch, y_batch_actual):
    # Calculate loss and gradients
    (loss_val, num_correct), grads = jax.value_and_grad(loss_fn_jax, has_aux=True)(weights, x_batch, y_batch_actual)
    
    # Update weights
    updates, opt_state = optimizer_jax.update(grads, opt_state, weights)
    new_weights = optax.apply_updates(weights, updates)
    
    return new_weights, opt_state, loss_val, num_correct
@jax.jit
def eval_step_jax(weights, x_batch, y_batch_actual):
    # all_results_probs will be (batch_size, 2, 2)
    all_results_probs = compute_Uf_jax_batch(weights, x_batch)
    
    P_outputs_1_batch = jnp.real(all_results_probs[:, 0, 0])
    P_outputs_0_batch = jnp.real(all_results_probs[:, 0, 1])
    
    predicted_labels_batch = jnp.where(P_outputs_1_batch > P_outputs_0_batch, 1, 0)
    num_correct = jnp.sum(predicted_labels_batch == y_batch_actual)
    
    return num_correct, predicted_labels_batch # Return labels if needed for other metrics

def train_quantum_network_jax(run_number, folder_name='training_results_jax'):
    # Convert data to JAX arrays
    x_train_jax = jnp.array(x_train)
    y_train_jax = jnp.array(y_train)
    x_test_jax = jnp.array(x_test)
    y_test_jax = jnp.array(y_test)

    batch_size = 25
    num_samples = len(x_train_jax)
    num_batches = num_samples // batch_size

    key = random.PRNGKey(run_number)
    key_init, key_loop = random.split(key)
    initial_theta_jax = random.uniform(key_init, [36], minval=-jnp.pi, maxval=jnp.pi, dtype=jnp.float32)
    weights_jax = initial_theta_jax

    learning_rate = 0.01
    optimizer_jax = optax.adam(learning_rate) # Optimizer defined here
    opt_state = optimizer_jax.init(weights_jax)

    weights_all_steps = [] # To store weights from each epoch
    training_log = []

    # Create folder structure once before the loop if it's specific to this function call,
    # or ensure it's handled by a higher-level function like run_multiple_trainings_jax
    # For clarity, let's assume folder_name is the main results directory for this run.
    # The 'weights' subdirectory will be handled at save time.

    for step in range(10): # Epochs
        total_loss_epoch = 0.0
        total_correct_train_epoch = 0

        key_loop, key_shuffle = random.split(key_loop)
        perm = random.permutation(key_shuffle, num_samples)
        x_train_shuffled = x_train_jax[perm]
        y_train_shuffled = y_train_jax[perm]

        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size
            x_batch = x_train_shuffled[start_idx:end_idx]
            y_batch = y_train_shuffled[start_idx:end_idx]

            # Pass optimizer_jax to the JITted function
            weights_jax, opt_state, loss_val, num_correct_batch = train_step_jax(
                weights_jax, opt_state, optimizer_jax, x_batch, y_batch
            )
            total_loss_epoch += loss_val
            total_correct_train_epoch += num_correct_batch
        
        avg_loss_epoch = total_loss_epoch / num_batches
        accuracy_train_epoch = total_correct_train_epoch / num_samples
        
        weights_all_steps.append(np.array(weights_jax)) # Store weights for this epoch

        num_correct_test, _ = eval_step_jax(weights_jax, x_test_jax, y_test_jax)
        accuracy_test_epoch = num_correct_test / len(x_test_jax)
        
        step_results = f"Step {step}: Loss: {avg_loss_epoch:.4f}, Train Acc: {accuracy_train_epoch:.4f}, Test Acc: {accuracy_test_epoch:.4f}"
        training_log.append(step_results)
        print(step_results)

    # --- CORRECTED SAVING LOGIC ---
    # Save weights ONCE after all steps for the current run are complete.
    # This ensures weights_all_steps contains weights from all 10 epochs.
    os.makedirs(folder_name, exist_ok=True) # Ensure base folder for the run exists
    weights_folder = os.path.join(folder_name, 'weights')
    os.makedirs(weights_folder, exist_ok=True) # Ensure 'weights' subfolder exists
    
    # Save all collected weights for this run.
    # np.array(weights_all_steps) will have shape (10, 36)
    # The filename should match what `collect_thetas_for_step` expects.
    final_weights_filename = os.path.join(weights_folder, f'weights_run_{run_number}.npy')
    np.save(final_weights_filename, np.array(weights_all_steps))
    print(f"Saved weights for run {run_number} to {final_weights_filename}")
    # --- END CORRECTED SAVING LOGIC ---
    
    return training_log, weights_all_steps

def run_multiple_trainings_jax(num_runs=100, num_to_start=0, folder_name='training_results_jax'):
    # Create the main folder and the 'weights' subfolder ONCE before any runs start
    os.makedirs(folder_name, exist_ok=True)
    weights_main_folder = os.path.join(folder_name, 'weights') # This is where individual run weights will go
    os.makedirs(weights_main_folder, exist_ok=True)

    all_runs_aggregated_log_lines = []

    # This loop will execute train_quantum_network_jax 'num_runs' times
    for i in range(num_to_start, num_runs): # Corrected to use 'i' as the run_number
        current_run_number = i # This will go from num_to_start to num_runs-1
        print(f"\nStarting JAX (JAX-native accuracy) Run {current_run_number + 1}/{num_runs} (run_number id: {current_run_number})")
        
        # Each call to train_quantum_network_jax is one complete training run.
        # It will save its weights to 'folder_name/weights/weights_run_{current_run_number}.npy'
        per_run_log_lines, _ = train_quantum_network_jax(
            run_number=current_run_number, # Pass the actual run number
            folder_name=folder_name         # Pass the main results folder
        )
        
        all_runs_aggregated_log_lines.extend(per_run_log_lines)
        # Optional: Add a separator for readability in the aggregated log
        all_runs_aggregated_log_lines.append(f"--- End of Training Log for Run ID {current_run_number} ---")

    # After all runs, save the aggregated log
    aggregated_log_filename = os.path.join(folder_name, 'training_log_all.txt')
    with open(aggregated_log_filename, 'w') as f:
        f.write('\n'.join(all_runs_aggregated_log_lines))
    print(f"Aggregated log saved to {aggregated_log_filename}")
    
    return all_runs_aggregated_log_lines



if __name__=='__main__':
    #1000 runs of reuploading QNN algorythm to collect parameters
    X = np.load(os.path.join(base_dir, 'Tetromino_DS_300_x.npy'))
    y = np.load(os.path.join(base_dir, 'Tetromino_DS_300_labels.npy'))

    x_train = X[0:200].reshape(200, 9)  # Flattens each 3x3 to 1x9
    x_test = X[200:300].reshape(100, 9) 
    y_train = y[0:200]
    y_test = y[200:300]

    results = run_multiple_trainings_jax(
        num_runs=1000, 
        num_to_start=0,
        folder_name='Tetromino_reuploading_results')