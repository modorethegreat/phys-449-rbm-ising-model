import torch
import numpy as np
import matplotlib.pyplot as plt
from RBM1 import RBM  # Import the RBM class definition
import torch.nn.functional as F

device = torch.device("cpu")

def load_rbm(path, n_vis, n_hid, k=7):
    model = RBM(n_vis, n_hid, k)
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    return model

def generate_samples(model, n_samples, n_steps=1000):
    # Start from random visible states
    v = torch.bernoulli(torch.rand(n_samples, model.n_vis)).to(device)
    
    with torch.no_grad():
        for _ in range(n_steps):
            _, h = model.sample_h(v)
            _, v = model.sample_v(h)
            
    return v

def calculate_observables(spins, L, J=1.0):

    # Convert {0, 1} -> {-1, 1}
    s = 2 * spins - 1
    s = s.view(-1, L, L)
    
    # Periodic boundary conditions: neighbors to the right and down
    right = torch.roll(s, shifts=-1, dims=2)  # shift in x
    down = torch.roll(s, shifts=-1, dims=1)   # shift in y
    
    E_per_sample = -J * torch.sum(s * (right + down), dim=(1, 2))
    
    mean_E = torch.mean(E_per_sample).item()
    mean_E2 = torch.mean(E_per_sample**2).item()
    
    return mean_E, mean_E2

if __name__ == "__main__":
    L = 16
    N = L*L

    n_hidden = 256 
    n_samples = 5000
    gibbs_steps = 2000 
    
    # 1. Load Ground Truth Data (for comparison)

    data = np.load("../data/ising_data.npz")
    true_temps = data['temperatures']
    true_E = data['avg_energies']
    true_C = data['specific_heats']
    print("Loaded ground truth data.")
 

    # 2. Load RBMs and Generate Data
    rbm_temps = [1.00, 2.269, 3.50]
    
    # Store results as (mean, std_err) tuples
    rbm_energies = [] 
    rbm_specific_heats = []
    
    print(f"Generating {n_samples} samples per RBM using Gibbs sampling...")
    
    n_blocks = 10 # Number of blocks for error estimation
    block_size = n_samples // n_blocks
    
    for T in rbm_temps:
        if T == 2.269:
            model_path = f"../checkpoints/rbm_T{T:.3f}.pth"
        else:
            model_path = f"../checkpoints/rbm_T{T:.2f}.pth"
        try:
            model = load_rbm(model_path, N, n_hidden)
            print(f"Loaded {model_path}")
            
            # Generate full batch
            samples = generate_samples(model, n_samples, gibbs_steps)
            
            # Block Jackknife / Blocking Method
            block_Es = []
            block_Cs = []
            
            for i in range(n_blocks):
                # Extract block
                block_samples = samples[i*block_size : (i+1)*block_size]
                
                # Calculate observables for this block
                mean_E, mean_E2 = calculate_observables(block_samples, L)
                
                # E per spin
                E_per_spin = mean_E / N
                
                # C per spin
                C_per_spin = (mean_E2 - mean_E**2) / (T**2 * N)
                
                block_Es.append(E_per_spin)
                block_Cs.append(C_per_spin)
            
            # Calculate Mean and Standard Error of the Mean (SEM)
            # SEM = std(blocks) / sqrt(n_blocks)
            
            avg_E = np.mean(block_Es)
            err_E = np.std(block_Es, ddof=1) / np.sqrt(n_blocks)
            
            avg_C = np.mean(block_Cs)
            err_C = np.std(block_Cs, ddof=1) / np.sqrt(n_blocks)
            
            rbm_energies.append((avg_E, err_E))
            rbm_specific_heats.append((avg_C, err_C))
            
            print(f"T={T}: <E>/N = {avg_E:.4f} +/- {err_E:.4f}, <C>/N = {avg_C:.4f} +/- {err_C:.4f}")
            
        except FileNotFoundError:
            print(f"Model {model_path} not found. Skipping.")
            rbm_energies.append(None)
            rbm_specific_heats.append(None)

    # 3. Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    valid_idxs = [i for i, e in enumerate(rbm_energies) if e is not None]
    valid_temps = [rbm_temps[i] for i in valid_idxs]
    
    # Unpack means and errors
    valid_E = [rbm_energies[i][0] for i in valid_idxs]
    valid_err_E = [rbm_energies[i][1] for i in valid_idxs]
    
    valid_C = [rbm_specific_heats[i][0] for i in valid_idxs]
    valid_err_C = [rbm_specific_heats[i][1] for i in valid_idxs]

    # --- Energy plot ---
    if true_temps is not None:
        ax1.plot(true_temps, true_E, "k--", label="MCMC (True)", alpha=0.6)

    ax1.errorbar(valid_temps, valid_E, yerr=valid_err_E, fmt='ro', markersize=8,
                 label="RBM Generated", markeredgecolor="k", capsize=5)
    ax1.set_xlabel("Temperature T")
    ax1.set_ylabel("Energy per spin ⟨E⟩/N")
    ax1.set_title("Internal Energy")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # --- Specific heat plot ---
    if true_temps is not None:
        ax2.plot(true_temps, true_C, "k--", label="MCMC (True)", alpha=0.6)

    ax2.errorbar(valid_temps, valid_C, yerr=valid_err_C, fmt='ro', markersize=8,
                 label="RBM Generated", markeredgecolor="k", capsize=5)
    ax2.set_xlabel("Temperature T")
    ax2.set_ylabel("Specific heat C/N")
    ax2.set_title("Specific Heat")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()
