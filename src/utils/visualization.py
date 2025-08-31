import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import seaborn as sns
from typing import Dict, Any, Callable, List, Tuple, Dict, Optional


def load_final_results(csv_filepath: str, drop_original_index: bool = True) -> pd.DataFrame:
    """
    Loads the final, merged experiment results from a single CSV file,
    creating a new, simple, and unique RangeIndex.
    Args:
        csv_filepath (str): The full path to the experiment_results.csv file.
        drop_original_index (bool): If True, removes the original 'set_index' 
                                    column after loading.
    Returns:
        pd.DataFrame: A DataFrame with a new, unique integer index.
    """
    try:
        # Load the CSV file. By default, pandas creates a new RangeIndex (0, 1, 2...).
        df = pd.read_csv(csv_filepath)
        
        # Optionally drop the now-redundant 'set_index' column
        if drop_original_index and 'set_index' in df.columns:
            df.drop(columns=['set_index'], inplace=True)
            print("Loaded data and dropped original 'set_index' column.")
        
        print(f"Successfully loaded {len(df)} results from '{csv_filepath}'.")
        return df
        
    except FileNotFoundError:
        print(f"Error: The file '{csv_filepath}' was not found.")
        return pd.DataFrame()
    except Exception as e:
        print(f"An error occurred while reading the CSV file: {e}")
        return pd.DataFrame()


def plot_combined_histograms(
        df: pd.DataFrame,
        columns: List[str] = None, 
        x_range: tuple[float,float] = (0.2,1.01)):
    
    if columns is None:
        columns = df.columns  # all columns if not specified
    else:
        columns = [col for col in columns if col in df.columns]  # filter valid only

    n_methods = len(columns)
    n_cols = 4
    n_rows = (n_methods + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4*n_rows))
    axes = axes.flatten()

    # Find global max for ylim
    hist_max = 0
    for method in columns:
        data = df[method]
        counts, bins = np.histogram(data, bins=10, range=(0.6, 1.01))
        hist_max = max(hist_max, counts.max())
    smart_ylim = int(np.ceil(hist_max / 5.) * 5)

    for i, method in enumerate(columns):
        ax = axes[i]
        data = df[method]
        mean = data.mean()
        std = data.std()
        min_val = data.min()
        max_val = data.max()
        ax.hist(data, bins=10, range=x_range, color='skyblue', edgecolor='black')
        ax.axvline(x=mean, color='red', linestyle='--', linewidth=2)
        stats_text = f'Std: {std:.3f}\nMin: {min_val:.3f}\nMax: {max_val:.3f}'
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        ax.text(0.02, 0.95, f'Mean: {mean:.3f}', transform=ax.transAxes,
                verticalalignment='top', horizontalalignment='left',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        ax.set_title(method, pad=10)
        ax.set_xlabel('Accuracy')
        ax.set_ylabel('Count')
        ax.grid(True, linestyle='--', alpha=0.7)
        ax.set_xlim(x_range)
        ax.set_xticks(np.arange(x_range[0], x_range[1], 0.1))
        ax.set_ylim(0, smart_ylim)

    # Remove unused axes
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])

    plt.tight_layout()
    return plt


def plot_separate_histograms(df):
    plots = []
    
    # Create separate figure for each method
    for method in df.columns:
        fig, ax = plt.subplots(figsize=(8, 6))
        data = df[method]
        
        # Calculate statistics
        mean = data.mean()
        std = data.std()
        min_val = data.min()
        max_val = data.max()
        
        # Create histogram
        ax.hist(data, bins=10, range=(0.6, 1.01), 
                color='skyblue', edgecolor='black')
        
        # Add mean line
        ax.axvline(x=mean, color='red', linestyle='--', linewidth=2)
        
        # Add statistics text
        stats_text = f'Std: {std:.3f}\nMin: {min_val:.3f}\nMax: {max_val:.3f}'
        ax.text(0.95, 0.95, stats_text,
                transform=ax.transAxes,
                verticalalignment='top',
                horizontalalignment='right',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        
        # Add mean text consistently on the left side
        ax.text(0.02, 0.95, f'Mean: {mean:.3f}',
                transform=ax.transAxes,
                verticalalignment='top',
                horizontalalignment='left',
                bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
        
        # Customize plot
        ax.set_title(f'{method} Accuracy Distribution', pad=10)
        ax.set_xlabel('Accuracy')
        ax.set_ylabel('Count')
        ax.grid(True, linestyle='--', alpha=0.7)
        
        # Set x-axis limits and ticks as specified
        ax.set_xlim(0.5, 1.01)
        ax.set_xticks(np.arange(0.5, 1.01, 0.1))
        # ax.set_xlim(0.4, .81)
        # ax.set_xticks(np.arange(0.4, .81, 0.1))
        
        # Set y-axis limits as specified
        ax.set_ylim(0, 60)
        
        plt.tight_layout()
        plots.append(plt)
    
    return plots


def plot_accuracy_differences(
    df: pd.DataFrame, 
    baseline_method_col: str, 
    comparison_methods_cols: List[str], 
    method_nicknames: Optional[Dict[str, str]] = None
):
    """
    Plots histograms of accuracy differences between a baseline method and other specified methods.

    Args:
        df (pd.DataFrame): DataFrame containing the accuracy results.
        baseline_method_col (str): The name of the column to be used as the baseline for comparison.
        comparison_methods_cols (List[str]): A list of column names for the methods to be compared against the baseline.
        method_nicknames (Optional[Dict[str, str]]): A dictionary mapping column names to user-friendly nicknames for plot titles.
    """
    # --- Input Validation ---
    if not isinstance(df, pd.DataFrame) or df.empty:
        print("Input must be a non-empty pandas DataFrame.")
        return

    all_cols = [baseline_method_col] + comparison_methods_cols
    for col in all_cols:
        if col not in df.columns:
            print(f"Error: Column '{col}' not found in the DataFrame.")
            return
        if not pd.api.types.is_numeric_dtype(df[col]):
            print(f"Error: Column '{col}' must contain numeric data.")
            return

    # --- Plotting Setup ---
    num_methods = len(comparison_methods_cols)
    n_cols = min(3, num_methods)
    n_rows = (num_methods + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows), squeeze=False)
    axes = axes.flatten()

    # Use original names if nicknames are not provided
    if method_nicknames is None:
        method_nicknames = {}

    baseline_nickname = method_nicknames.get(baseline_method_col, baseline_method_col)

    # --- Main Loop for Plotting ---
    for i, method_col in enumerate(comparison_methods_cols):
        ax = axes[i]
        
        # Calculate differences and statistics
        differences = df[method_col] - df[baseline_method_col]
        mean_diff = differences.mean()
        std_diff = differences.std()
        better_count = (differences > 0).sum()
        total_valid = differences.notna().sum()

        # Plot the histogram using seaborn
        sns.histplot(differences.dropna(), kde=False, ax=ax, color='skyblue', edgecolor='black')

        # Add mean difference line and legend
        ax.axvline(mean_diff, color='red', linestyle='--', linewidth=2, label=f'Mean Diff: {mean_diff:.3f}')
        ax.legend()
        
        # Add statistics text to the plot
        stats_text = f'Std Dev: {std_diff:.3f}\nBetter in: {better_count}/{total_valid} sets'
        ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, verticalalignment='top', 
                horizontalalignment='right', bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))

        # Set titles and labels
        method_nickname = method_nicknames.get(method_col, method_col)
        ax.set_title(f'Difference: ({method_nickname}) - ({baseline_nickname})')
        ax.set_xlabel('Accuracy Difference')
        ax.set_ylabel('Frequency')
        ax.grid(True, linestyle='--', alpha=0.6)

    # Hide any unused subplots
    for i in range(num_methods, len(axes)):
        fig.delaxes(axes[i])

    plt.tight_layout()
    plt.show()