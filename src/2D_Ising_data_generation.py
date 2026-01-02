"""
Monte Carlo program for the 2D Ising model

"""

import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm


def init_spins(L):
    return np.random.choice([-1, 1], size=(L, L))


def total_energy(spins, L, J):
    E = 0
    for i in range(L):
        for j in range(L):
            E += spins[i, j] * spins[i, (j + 1) % L]
            E += spins[i, j] * spins[(i + 1) % L, j]
    return -J * E


def energy_difference(spins, L, J, x, y):
    sigma_old = spins[x, y]

    sum_neighbors = (
        spins[(x + 1) % L, y]  # Bottom
        + spins[(x - 1) % L, y]  # Top
        + spins[x, (y + 1) % L]  # Right
        + spins[x, (y - 1) % L]  # Left
    )

    dE = 2 * J * sigma_old * sum_neighbors
    return dE


def metropolis_accept(deltaE, T):
    if deltaE < 0:
        return True
    else:
        acceptance_prob = np.exp(-deltaE / T)
        return acceptance_prob > np.random.rand()


def run_mcmc(L, n_samples, temperature, J=1.0):
    spins = init_spins(L)
    N = L * L

    current_energy = total_energy(spins, L, J)

    energies = []
    # Removed samples list to save memory/time as we only need energies

    # Pre-compute exponential values for Metropolis to save time
    # Possible dE values are discrete: -8J, -4J, 0, 4J, 8J
    # But simpler to just optimize the random calls
    
    for sample in range(n_samples):
        # Vectorize random number generation for the whole sweep
        # Generate N pairs of (x, y) coordinates
        xs = np.random.randint(0, L, size=N)
        ys = np.random.randint(0, L, size=N)
        # Generate N random probabilities
        probs = np.random.rand(N)
        
        for k in range(N):
            x = xs[k]
            y = ys[k]
            dE = energy_difference(spins, L, J, x, y)
            
            if dE < 0 or np.exp(-dE / temperature) > probs[k]:
                spins[x, y] *= -1
                current_energy += dE
                
        energies.append(current_energy)

    return energies


if __name__ == "__main__":
    L = 16
    N = L * L
    # User requested ~10^6 samples after warmup
    # We'll do 1.05 * 10^6 total, discard first 50k
    n_warmup = 50000
    n_collect = 1000000
    n_sweeps = n_warmup + n_collect
    J = 1.0

    # Use a style that mimics the screenshot (classic/scientific)
    plt.style.use("classic")
    plt.rcParams["font.family"] = "serif"
    plt.rcParams["axes.grid"] = False
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"
    plt.rcParams["xtick.top"] = True
    plt.rcParams["ytick.right"] = True

    # Reduced number of points slightly to compensate for high sample count, 
    # but kept enough to show the curve.
    temperatures = np.linspace(1.0, 3.5, 20) 
    avg_energies = []
    err_energies = []
    specific_heats = []
    err_specific_heats = []

    print(f"Running simulation with L={L}, {n_sweeps} sweeps per temperature...")
    
    for T in tqdm(temperatures):
        energies = run_mcmc(L, n_sweeps, T, J)
        
        # Discard burn-in
        energies_equil = np.array(energies[n_warmup:])
        
        # Calculate observables
        mean_E = np.mean(energies_equil)
        mean_E2 = np.mean(energies_equil**2)
        cv = (mean_E2 - mean_E**2) / (T**2)
        
        avg_energies.append(mean_E / N)
        specific_heats.append(cv / N)
        
        # Bootstrap for errors (reduced iterations for speed)
        n_boot = 100 
        boot_means = []
        boot_cvs = []
        
        # Vectorized bootstrap resampling
        # Generate all indices at once: (n_boot, n_samples)
        # This might be memory heavy for 10^6 samples * 100 boots = 10^8 ints (400MB). 
        # Should be fine on modern machines.
        resample_indices = np.random.randint(0, len(energies_equil), size=(n_boot, len(energies_equil)))
        resampled_energies = energies_equil[resample_indices] # Shape (n_boot, n_samples)
        
        m = np.mean(resampled_energies, axis=1)
        m2 = np.mean(resampled_energies**2, axis=1)
        
        boot_means = m
        boot_cvs = (m2 - m**2) / T**2
            
        err_energies.append(np.std(boot_means) / N)
        err_specific_heats.append(np.std(boot_cvs) / N)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Plot Energy with Error Bars
    ax1.errorbar(temperatures, avg_energies, yerr=err_energies, color="#444444", 
                 fmt='o--', markersize=4, linewidth=1.5, capsize=3, label='Data')
    ax1.set_xlabel(r"$T$", fontsize=14)
    ax1.set_ylabel(r"$\frac{\langle E \rangle}{N}$", fontsize=16, rotation=0, labelpad=20)
    ax1.set_xticks([1.0, 2.25, 3.5])
    ax1.set_yticks([-2, -1])
    
    # Plot Specific Heat with Error Bars
    ax2.errorbar(temperatures, specific_heats, yerr=err_specific_heats, color="#444444", 
                 fmt='o--', markersize=4, linewidth=1.5, capsize=3, label='Data')
    ax2.set_xlabel(r"$T$", fontsize=14)
    ax2.set_ylabel(r"$\frac{\langle C \rangle}{N}$", fontsize=16, rotation=0, labelpad=20)
    ax2.set_xticks([1.0, 2.25, 3.5])
    ax2.set_yticks([0, 1])

    plt.tight_layout()
    plt.show()
