# Restricted Boltzmann Machines for the 2D Ising Model

This repository contains the final project for PHYS 449, which implements and analyzes Restricted Boltzmann Machines (RBMs) for modeling the 2D Ising model. The project reproduces and extends results from the paper [arXiv:1606.02718](https://arxiv.org/abs/1606.02718).

## Project Overview

The 2D Ising model is a fundamental model in statistical mechanics that exhibits a phase transition. This project uses machine learning to:

1. **Generate Training Data**: Create a dataset of Ising spin configurations at various temperatures using Monte Carlo methods.
2. **Train RBMs**: Implement and train RBMs on spin configurations to learn the underlying probability distribution.
3. **Calculate Physical Observables**: Use the trained RBMs to sample spin configurations and compute physical estimators like energy, magnetization, specific heat, and magnetic susceptibility.
4. **Compare Performance**: Analyze how RBM architecture (number of hidden units) affects the accuracy of physical predictions.

## Repository Structure

```
.
├── data/                   # Directory for generated datasets
│   └── ising_data.npz     # Monte Carlo generated spin data
├── checkpoints/            # Directory for trained model weights
│   └── *.pth              # Trained RBM models
├── src/                    # Core source code
│   ├── RBM1.py            # RBM implementation and training script
│   ├── numba_version.py   # Optimized Monte Carlo data generation
│   ├── reproduce_fig4.py  # Script to reproduce paper results
│   └── optional.py        # Additional analysis and plotting
├── requirements.txt        # Python dependencies
├── .gitignore             # Git ignore file
└── README.md              # This file
```

## Installation

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd 449-final-project
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### 1. Generate Training Data

Use the optimized Monte Carlo simulation to generate spin configurations:

```bash
python src/numba_version.py
```

This will:
- Run Monte Carlo simulations for temperatures T ∈ [1.0, 3.5]
- Generate spin configurations and compute physical observables
- Save the data to `data/ising_data.npz`
- Display plots of energy and specific heat vs temperature

### 2. Train RBM Models

Train RBMs with different numbers of hidden units:

```bash
python src/RBM1.py
```

This will:
- Load training data for temperatures T = {1.00, 2.269, 3.50}
- Train RBMs with hidden units H = {4, 16, 32}
- Save trained models to `checkpoints/`
- Display training loss and reconstruction error plots

### 3. Reproduce Results

Generate the main results plots comparing RBM predictions to exact Monte Carlo:

```bash
python src/reproduce_fig4.py
```

This will:
- Load trained RBM models from `checkpoints/`
- Generate samples using block Gibbs sampling
- Compute physical observables (E, M, Cv, χ)
- Create plots comparing RBM predictions to exact MC results

### 4. Additional Analysis

Run additional analysis and plotting:

```bash
python src/optional.py
```

## Key Features

- **Optimized Monte Carlo**: Uses Numba JIT compilation for fast data generation
- **Modular RBM Implementation**: Clean PyTorch implementation with configurable architecture
- **Block Gibbs Sampling**: Proper sampling procedure following the paper's methodology
- **Physical Observables**: Accurate computation of energy, magnetization, specific heat, and susceptibility
- **Comparative Analysis**: Systematic study of how hidden units affect model performance

## Results

The project successfully reproduces Figure 4 from the reference paper, showing:

- Energy per spin vs temperature for different RBM architectures
- Magnetization vs temperature
- Specific heat vs temperature  
- Magnetic susceptibility vs temperature

Key findings:
- RBMs with more hidden units better capture the physics near the critical temperature
- All models perform well in the ordered (T < Tc) and disordered (T > Tc) phases
- The critical temperature Tc ≈ 2.269 is correctly identified by all models

## Dependencies

- Python 3.7+
- PyTorch
- NumPy
- Matplotlib
- TQDM
- Numba

## References

1. [arXiv:1606.02718](https://arxiv.org/abs/1606.02718) - "Learning the Ising model with Restricted Boltzmann Machines"
2. PHYS 449 course materials, Fall 2025

## Author

[Your Name] - PHYS 449 Final Project