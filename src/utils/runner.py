import os
import logging
import pandas as pd
import glob
import signal
import numpy as np
import time
import multiprocessing as mp 
from multiprocessing import TimeoutError
from pebble import sighandler
from utils.parameters import *


# --- Set up dedicated loggers ---
logger = logging.getLogger('quantum_circuits')
if not logger.handlers:
    handler = logging.StreamHandler()
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)

interrupted_logger = logging.getLogger('interrupted_circuits')
if not interrupted_logger.handlers:
    interrupted_handler = logging.FileHandler('interrupted_circuits.log')
    interrupted_handler.setFormatter(logging.Formatter('%(asctime)s - %(message)s'))
    interrupted_logger.addHandler(interrupted_handler)
    interrupted_logger.setLevel(logging.INFO)

# This decorator is crucial for making the worker function responsive to timeouts
@sighandler((signal.SIGINT, signal.SIGTERM))
def process_single_theta_set_with_handler(*args, **kwargs):
    """
    A wrapper for the original processing function that allows Pebble
    to terminate it gracefully on timeout.
    """
    return process_single_theta_set(*args, **kwargs)

def process_single_theta_set(args):
    """
    Processes all circuit definitions for a single theta_set.
    (This function is the same as your version)
    """
    i, a_theta_set, circuit_definitions, data_loader, layers = args
    x_train, y_train, x_test, y_test = data_loader
    x_data = np.vstack((x_train, x_test))
    y_data = np.hstack((y_train, y_test))

    qnn_test_accuracy = calculate_test_accuracy(
        a_theta_set, x_data, y_data, train_size=len(x_train), join_size=len(x_data), layers=layers
    )

    result_row = {'set_index': i, 'qnn_accuracy': qnn_test_accuracy}

    for name, circuit_func in circuit_definitions.items():
        try:
            kernel_accuracy, _ = circuit_func(
                a_theta_set, x_data, y_data, train_size=len(x_train), join_size=len(x_data), layers=layers
            )
            result_row[f'kernel_acc_{name}'] = kernel_accuracy
        except Exception as e:
            error_msg = f"EXCEPTION in worker: Circuit '{name}' on set_index {i}. Error: {e}"
            interrupted_logger.error(error_msg)
            result_row[f'kernel_acc_{name}'] = None

    return result_row


def merge_results(source_directory, output_file):
    """
    Merges all individual CSV result files from a directory into a single file.
    """
    logger.info(f"Merging results from: {source_directory}")
    # csv_files = glob.glob(os.path.join(source_directory, 'result_set_*.csv'))
    csv_files = glob.glob(os.path.join(source_directory, '*.csv'))
    if not csv_files:
        logger.warning(f"No individual result CSVs found in '{source_directory}'.")
        return pd.DataFrame()

    logger.info(f"Found {len(csv_files)} individual result files to merge.")
    
    df_list = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            df_list.append(df)
        except Exception as e:
            logger.error(f"Could not read or process file {f}: {e}")

    if not df_list:
        logger.error("No dataframes could be loaded. Final merge failed.")
        return pd.DataFrame()

    # Concatenate and sort by the original index to ensure order
    merged_df = pd.concat(df_list, ignore_index=True)
    merged_df.sort_values(by='set_index', inplace=True)
    
    # Save the final, complete dataset
    merged_df.to_csv(output_file, index=False)
    logger.info(f"Successfully merged {len(merged_df)} total results into {output_file}")
    
    return merged_df


def run_experiment( 
    circuit_definitions,
    data_loader,
    results_path,
    theta_sets,
    layers=4,
    batch_size=250,
    watchdog_timeout=300
):
    """
    Final robust version using the 'spawn' start method to prevent cleanup deadlocks,
    while retaining the high-speed batching and watchdog timer.
    """
    logger = logging.getLogger('quantum_circuits')
    os.makedirs(results_path, exist_ok=True)
    temp_results_path = os.path.join(results_path, 'temp_batches')
    os.makedirs(temp_results_path, exist_ok=True)

    completed_results = []
    theta_sets_np = np.array(theta_sets)
    num_workers = mp.cpu_count()
    tasks_per_worker_lifetime = 200

    logger.info(f"--- Starting Final Experiment (spawn method) ---")
    logger.info(f"Total sets: {len(theta_sets_np)}, Workers: {num_workers}, Batch Size: {batch_size}")
    logger.info(f"Watchdog Timeout: {watchdog_timeout}s")

    tasks = [(i, theta_sets_np[i], circuit_definitions, data_loader, layers) for i in range(len(theta_sets_np))]

    # --- KEY CHANGE: Get a 'spawn' context ---
    ctx = mp.get_context('spawn')
    pool = ctx.Pool(processes=num_workers, maxtasksperchild=tasks_per_worker_lifetime)
    # --- END OF KEY CHANGE ---
    
    results_iterator = pool.imap_unordered(process_single_theta_set, tasks)
    
    total_tasks = len(tasks)
    processed_count = 0

    try:
        while processed_count < total_tasks:
            try:
                result = results_iterator.next(timeout=watchdog_timeout)
                if result:
                    processed_count += 1
                    completed_results.append(result)
                    logger.info(f"--- Completed Set {result['set_index']} ({processed_count}/{total_tasks}) ---")
                    
                    if len(completed_results) >= batch_size:
                        batch_num = (processed_count + batch_size - 1) // batch_size
                        completed_results.sort(key=lambda r: r['set_index'])
                        temp_file = os.path.join(temp_results_path, f'experiment_results_batch_{batch_num}.csv')
                        df_batch = pd.DataFrame(completed_results)
                        df_batch.to_csv(temp_file, index=False)
                        logger.info(f"--- SAVED BATCH {batch_num} ({len(df_batch)} results) ---")
                        completed_results = []

            except TimeoutError:
                logger.critical(f"WATCHDOG TIMEOUT after {watchdog_timeout}s. Forcing shutdown.")
                break
            except Exception as e:
                logger.error(f"Unexpected error in results loop: {e}", exc_info=True)
                break
    finally:
        logger.info("Proceeding to shutdown...")
        pool.terminate()
        pool.join()
        logger.info("Pool has been forcefully terminated.")

    if completed_results:
        logger.info(f"Saving final {len(completed_results)} results...")
        existing_batches = glob.glob(os.path.join(temp_results_path, '*.csv'))
        final_batch_num = len(existing_batches) + 1
        completed_results.sort(key=lambda r: r['set_index'])
        temp_file = os.path.join(temp_results_path, f'experiment_results_batch_{final_batch_num}.csv')
        df_batch = pd.DataFrame(completed_results)
        df_batch.to_csv(temp_file, index=False)
        logger.info(f"--- SAVED FINAL BATCH {final_batch_num} ---")

    logger.info("--- Merging results. ---")
    final_results_file = os.path.join(results_path, 'experiment_results.csv')
    final_df = merge_results(temp_results_path, final_results_file) 
    logger.info(f"--- Experiment Complete --- \nFinal results at: {final_results_file}")
    
    return final_df