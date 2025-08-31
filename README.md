# Quantum Kernel Methods for Photonic Circuits

This repository contains implementations and performance analysis of quantum kernel methods for machine learning, specifically applied to photonic circuits. It features a NumPy implementation for foundational understanding and a JAX-accelerated version for high-performance computation.

## Key Features
- **Multiple Architectures:** Implementation of various photonic circuit architectures, including single, two, and three-photon systems across two, four, and six-mode configurations.
- **Circuit Designs:** Explores multiple circuit designs, such as ladder, CNOT, and beam splitter layouts.
- **Performance Optimization:** Leverages JAX for significant Just-in-Time (JIT) compilation and vectorization speedups over the standard NumPy implementation.
- **Experimental Analysis:** Presents results on the Tetromino dataset classification task, achieving up to 100% accuracy.

---
## How to Use

### Viewing Results and Running Experiments
To see the primary results or to run new experiments on the Tetromino dataset, use the `notebooks/02_tetromino_jax.ipynb` notebook. This file contains the accuracy analysis and is the main entry point for launching new tests.
### Testing on a Custom Dataset
You can test the quantum kernel methods on your own dataset by following these steps in `02_tetromino_jax.ipynb`:
1.  **Load Data:** Load your custom data into `X_train`, `X_test`, `y_train`, and `y_test` variables.
2.  **Pad Features:** The data encoding requires that the length of a feature vector be divisible by 3. If your data does not meet this requirement, you must pad each vector with zeros until its length is a multiple of 3. (e.g., a vector of length 8 must be padded to length 9).
3.  **Configure Experiment:**
    *   Set the `number_of_sets` variable to your desired number of runs.
    *   Modify the list of photonic and quantum kernels to select the architectures you wish to test.
4.  **Run Notebook:** Execute the cells in the notebook to start the experiment.
### Pre-training Parameters with a QNN
If you wish to pre-train the theta parameters using a Quantum Neural Network (QNN) instead of using random values, you can use the `reuploading_QNN_method/generate_params.py` script.
Within this script, you can customize:
- The dataset used for training.
- The train/test data split.
- The number of `theta_sets` to generate.

---


## Setup and Installation

This project was developed and tested using **Python 3.12.10**.

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/mir56321/quantum-photonic-kernels.git
    cd quantum-photonic-kernels
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python3.12.10 -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## Project Structure

The repository is organized as follows to separate logic, data, and experimental notebooks.


