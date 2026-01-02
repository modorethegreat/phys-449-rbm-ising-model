import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
from numba import njit  # The magic ingredient

@njit
def init_spins(L):
    # Numba handles numpy random generation very well
    # Generates a random array of -1 and 1
    spins = np.zeros((L, L), dtype=np.int8)
    for i in range(L):
        for j in range(L):
            if np.random.random() < 0.5:
                spins[i, j] = 1
            else:
                spins[i, j] = -1
    return spins

@njit
def get_energy(spins, L, J):
    E = 0.0
    for i in range(L):
        for j in range(L):
            # Periodic Boundary Conditions
            right = spins[i, (j + 1) % L]
            down = spins[(i + 1) % L, j]
            E += -J * spins[i, j] * (right + down)
    return E

@njit
def run_mcmc_fast(L, n_warmup, n_collect, temperature, J=1.0, thinning=1000):
    spins = init_spins(L)
    N = L * L
    
    # Calculate initial energy
    current_energy = get_energy(spins, L, J)
    
    # Arrays to store data
    # We save ALL energies for analysis (optional, but good for error bars)
    # We save THINNED spins for ML to save space and reduce correlation
    n_saved_spins = n_collect // thinning
    energies = np.zeros(n_collect)
    saved_spins = np.zeros((n_saved_spins, L, L), dtype=np.int8)
    
    # Pre-compute exponential factors
    w4 = np.exp(-4.0 * J / temperature)
    w8 = np.exp(-8.0 * J / temperature)

    # --- Warmup Phase ---
    for _ in range(n_warmup):
        for _ in range(N):
            x = np.random.randint(0, L)
            y = np.random.randint(0, L)
            S = spins[x, y]
            nb = (spins[(x + 1) % L, y] + spins[(x - 1) % L, y] +
                  spins[x, (y + 1) % L] + spins[x, (y - 1) % L])
            dE = 2 * J * S * nb
            
            accept = False
            if dE <= 0: accept = True
            elif dE == 4.0 * J: 
                if np.random.random() < w4: accept = True
            elif dE == 8.0 * J:
                if np.random.random() < w8: accept = True
            
            if accept:
                spins[x, y] *= -1
                current_energy += dE

    # --- Collection Phase ---
    spin_idx = 0
    for step in range(n_collect):
        for _ in range(N):
            x = np.random.randint(0, L)
            y = np.random.randint(0, L)
            S = spins[x, y]
            nb = (spins[(x + 1) % L, y] + spins[(x - 1) % L, y] +
                  spins[x, (y + 1) % L] + spins[x, (y - 1) % L])
            dE = 2 * J * S * nb
            
            accept = False
            if dE <= 0: accept = True
            elif dE == 4.0 * J: 
                if np.random.random() < w4: accept = True
            elif dE == 8.0 * J:
                if np.random.random() < w8: accept = True
            
            if accept:
                spins[x, y] *= -1
                current_energy += dE
        
        energies[step] = current_energy
        
        # Save spins every 'thinning' steps
        if step % thinning == 0:
            saved_spins[spin_idx] = spins
            spin_idx += 1

    return energies, saved_spins

# --- Main Analysis Script (Python side) ---

if __name__ == "__main__":
    L = 16
    N = L * L
    n_warmup = 50000
    n_collect = 1000000
    thinning = 100
    J = 1.0

    # Plot styling
    plt.style.use("classic")
    plt.rcParams["font.family"] = "serif"
    
    # Define temperatures
    temperatures = np.linspace(1.0, 3.5, 20)
    
    # Explicitly add the critical temperature
    Tc = 2.269
    temperatures = np.append(temperatures, Tc)
    temperatures = np.sort(temperatures) # Ensure it's sorted
    avg_energies = []
    err_energies = []
    specific_heats = []
    err_specific_heats = []
    
    # Data containers for ML
    all_spins = []
    all_labels = []

    print(f"Running Numba-optimized simulation with L={L}...")
    print(f"Collecting {n_collect} sweeps per temp, saving spins every {thinning} sweeps.")
    
    # Compile function once
    _ = run_mcmc_fast(L, 100, 100, 1.0, J, 10) 

    for T in tqdm(temperatures):
        # Call the JIT compiled function
        energies, spins = run_mcmc_fast(L, n_warmup, n_collect, T, J, thinning)
        
        # Store ML data
        all_spins.append(spins)
        # Create labels for this temperature (one per saved spin configuration)
        # --- CORRECTED LABEL HANDLING ---
        labels = np.round(np.full(len(spins), T), 4)
        all_labels.append(labels)
        
        # Analysis (Energy & Specific Heat)
        # We use the full energy array for better statistics
        mean_E = np.mean(energies)
        mean_E2 = np.mean(energies**2)
        cv = (mean_E2 - mean_E**2) / (T**2)
        
        avg_energies.append(mean_E / N)
        specific_heats.append(cv / N)
        
        # Block Jackknife for errors
        n_blocks = 20
        n_samples = len(energies)
        cutoff = (n_samples // n_blocks) * n_blocks
        energies_exact = energies[:cutoff]
        blocks = np.split(energies_exact, n_blocks)
        
        jk_energies = []
        jk_cvs = []
        
        total_sum = np.sum(energies_exact)
        total_sq_sum = np.sum(energies_exact**2)
        total_len = len(energies_exact)
        
        for i in range(n_blocks):
            block_sum = np.sum(blocks[i])
            block_sq_sum = np.sum(blocks[i]**2)
            block_len = len(blocks[i])
            
            jk_sum = total_sum - block_sum
            jk_sq_sum = total_sq_sum - block_sq_sum
            jk_len = total_len - block_len
            
            jk_mean_E = jk_sum / jk_len
            jk_mean_E2 = jk_sq_sum / jk_len
            jk_cv = (jk_mean_E2 - jk_mean_E**2) / (T**2)
            
            jk_energies.append(jk_mean_E / N)
            jk_cvs.append(jk_cv / N)
            
        err_E = np.sqrt((n_blocks - 1) * np.var(jk_energies))
        err_C = np.sqrt((n_blocks - 1) * np.var(jk_cvs))
            
        err_energies.append(err_E)
        err_specific_heats.append(err_C)

    # Convert lists to numpy arrays
    avg_energies = np.array(avg_energies)
    err_energies = np.array(err_energies)
    specific_heats = np.array(specific_heats)
    err_specific_heats = np.array(err_specific_heats)
    
    # Concatenate all ML data
    all_spins = np.concatenate(all_spins, axis=0) # Shape: (Total_Samples, L, L)
    all_labels = np.concatenate(all_labels, axis=0) # Shape: (Total_Samples,)

    # Save data to .npz file
    print(f"Saving data to ising_data.npz... (Spins shape: {all_spins.shape})")
    np.savez("data/ising_data.npz", 
             temperatures=temperatures, 
             avg_energies=avg_energies, 
             err_energies=err_energies, 
             specific_heats=specific_heats, 
             err_specific_heats=err_specific_heats,
             spins=all_spins,
             labels=all_labels)
    print("Data saved successfully.")

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.errorbar(temperatures, avg_energies, yerr=err_energies, color="#444444", 
                 fmt='o--', markersize=4, capsize=3)
    ax1.set_xlabel(r"$T$", fontsize=14)
    ax1.set_ylabel(r"$\frac{\langle E \rangle}{N}$", fontsize=16, rotation=0, labelpad=20)
    ax1.set_xticks([1.0, 2.25, 3.5])
    
    ax2.errorbar(temperatures, specific_heats, yerr=err_specific_heats, color="#444444", 
                 fmt='o--', markersize=4, capsize=3)
    ax2.set_xlabel(r"$T$", fontsize=14)
    ax2.set_ylabel(r"$\frac{\langle C \rangle}{N}$", fontsize=16, rotation=0, labelpad=20)
    ax2.set_xticks([1.0, 2.25, 3.5])

    plt.tight_layout()
    plt.show()


    