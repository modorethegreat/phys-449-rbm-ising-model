import torch
import numpy as np
import matplotlib.pyplot as plt

from RBM1 import RBM 
i:
device = torch.device("cpu")


# -----------------------------------------------------------
# (1) Gibbs Sampling (Correct Torlai-Melko Style)
# -----------------------------------------------------------

def rbm_generate_samples(rbm, n_samples=5000, burn_in=5000, thin=20):
    """Block Gibbs sampling as in Eq. (20) of the paper (page 5)."""
    
    v = torch.bernoulli(torch.rand(1, rbm.n_vis)).to(device)
    samples = []

    # Burn-in
    for _ in range(burn_in):
        _, h = rbm.sample_h(v)
        _, v = rbm.sample_v(h)

    # Collect decorrelated samples
    for step in range(n_samples * thin):
        _, h = rbm.sample_h(v)
        _, v = rbm.sample_v(h)

        if step % thin == 0:
            samples.append(v.clone().cpu())

    return torch.cat(samples, dim=0)  # shape: (n_samples, N)


# -----------------------------------------------------------
# (2) Compute Energy, Magnetization
# -----------------------------------------------------------

def ising_energy_magnetization(samples, L):
    """
    samples: (M, N) in {0,1}. Convert to ±1 and compute:
    - E: Eq (18), page 4
    - M: average magnetization
    """
    spins = 2 * samples - 1
    M, N = spins.shape

    S = spins.view(M, L, L)

    # energy
    E = torch.zeros(M)

    # Horizontal bonds
    E -= (S * torch.roll(S, shifts=-1, dims=2)).sum(dim=(1, 2))
    # Vertical bonds
    E -= (S * torch.roll(S, shifts=-1, dims=1)).sum(dim=(1, 2))

    # magnetization per configuration
    Mvals = spins.mean(dim=1)

    return E, Mvals


# -----------------------------------------------------------
# (3) Compute observables for one RBM
# -----------------------------------------------------------

def compute_observables(rbm, T, L=16):
    print(f"Sampling RBM at T={T} ...")

    samples = rbm_generate_samples(rbm, n_samples=3000, burn_in=5000, thin=20)

    Evals, Mvals = ising_energy_magnetization(samples, L)

    N = L * L

    # Mean observables
    E_mean = Evals.mean().item() / N
    M_mean = Mvals.mean().item()

    # Fluctuations: page 6 Fig. 4 caption
    Cv = (Evals.pow(2).mean() - Evals.mean().pow(2)) / (N * T * T)
    Ch = (Mvals.pow(2).mean() - Mvals.mean().pow(2)) / (N * T)

    return E_mean, M_mean, Cv.item(), Ch.item()


# -----------------------------------------------------------
# (4) Load RBMs
# -----------------------------------------------------------

def load_rbm(path, n_vis, n_hid, k=7):
    rbm = RBM(n_vis, n_hid, k)
    rbm.load_state_dict(torch.load(path, map_location=device))
    rbm.eval()
    return rbm


# -----------------------------------------------------------
# (5) Run for your RBMs
# -----------------------------------------------------------

L = 16
N = L * L

hidden_sizes = [4, 16, 32]
temperatures = [1.00, 2.269, 3.50]

# Store results: results[(n_hid, T)] = (E, Cv)
results = {}

for n_hid in hidden_sizes:
    for T in temperatures:
        filename = f"checkpoints/rbm_T{T:.3f}_H{n_hid}.pth"
        try:
            print(f"Loading {filename}...")
            rbm = load_rbm(filename, N, n_hid)
            
            # Note: compute_observables returns (E_mean, M_mean, Cv, Ch)
            # We only need E_mean and Cv for the plot
            E, M, Cv, Ch = compute_observables(rbm, T, L)
            results[(n_hid, T)] = (E, Cv)
            
        except FileNotFoundError:
            print(f"Warning: {filename} not found.")
            results[(n_hid, T)] = (None, None)


# -----------------------------------------------------------
# (6) Plot Fig. 4-like graphics
# -----------------------------------------------------------

fig, ax = plt.subplots(1, 2, figsize=(14,6))

linestyles = {4: '-', 16: '--', 32: ':'}
markers = {4: 'o', 16: 's', 32: '^'}

for n_hid in hidden_sizes:
    # Extract data for this hidden size
    temps = []
    Es = []
    Cvs = []
    
    for T in temperatures:
        e, c = results[(n_hid, T)]
        if e is not None:
            temps.append(T)
            Es.append(e)
            Cvs.append(c)
            
    if temps:
        label = f"H={n_hid}"
        ls = linestyles[n_hid]
        m = markers[n_hid]
        
        # Plot Energy
        ax[0].plot(temps, Es, linestyle=ls, marker=m, label=label, linewidth=2, markersize=8)
        
        # Plot Specific Heat
        ax[1].plot(temps, Cvs, linestyle=ls, marker=m, label=label, linewidth=2, markersize=8)

ax[0].set_title("Energy per spin vs Temperature")
ax[0].set_xlabel("Temperature (T)")
ax[0].set_ylabel("Energy <E>/N")
ax[0].legend()
ax[0].grid(True, alpha=0.3)

ax[1].set_title("Specific Heat vs Temperature")
ax[1].set_xlabel("Temperature (T)")
ax[1].set_ylabel("Specific Heat Cv/N")
ax[1].legend()
ax[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
