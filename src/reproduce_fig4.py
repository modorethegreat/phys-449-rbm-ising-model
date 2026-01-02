import torch
import numpy as np
import matplotlib.pyplot as plt
from RBM1 import RBM

device = torch.device("cpu")

# ==========================================================
# (1) RBM Block Gibbs Sampling  (Eq. 20 in paper, p. 5)
# ==========================================================
def rbm_generate_samples(rbm, n_samples=4000, burn_in=6000, thin=25):
    v = torch.bernoulli(torch.rand(1, rbm.n_vis)).to(device)
    samples = []

    # ---- burn-in ----
    for _ in range(burn_in):
        _, h = rbm.sample_h(v)
        _, v = rbm.sample_v(h)

    # ---- sample ----
    for step in range(n_samples * thin):
        _, h = rbm.sample_h(v)
        _, v = rbm.sample_v(h)

        if step % thin == 0:
            samples.append(v.clone().cpu())

    return torch.cat(samples, dim=0)    # shape: (n_samples, N)


# ==========================================================
# (2) Compute E, M, Cv, χ for Ising (Eq. 18, p. 4)
# ==========================================================
def ising_observables(samples, L, T):

    spins = 2 * samples - 1      # convert {0,1} → {−1,+1}
    M, N = spins.shape
    S = spins.view(M, L, L)

    # ----- energy -----
    E = torch.zeros(M)
    E -= (S * torch.roll(S, shifts=-1, dims=2)).sum(dim=(1,2))   # horizontal bonds
    E -= (S * torch.roll(S, shifts=-1, dims=1)).sum(dim=(1,2))   # vertical bonds

    # ----- magnetization -----
    Mvals = spins.mean(dim=1)
    M_total = spins.sum(dim=1)

    # ----- thermodynamic estimators -----
    E_mean = E.mean().item() / N
    M_mean = Mvals.mean().item()

    Cv = (E.pow(2).mean() - E.mean().pow(2)) / (N * T * T)
    # Chi = Var(M) / (N*T) = Var(N*m) / (N*T) = N * Var(m) / T
    Chi = (M_total.pow(2).mean() - M_total.mean().pow(2)) / (N * T)

    return E_mean, M_mean, Cv.item(), Chi.item()


# ==========================================================
# (3) Load RBM from disk
# ==========================================================
def load_rbm(path, n_vis, n_hid, k=7):
    rbm = RBM(n_vis, n_hid, k)
    rbm.load_state_dict(torch.load(path, map_location=device))
    rbm.eval()
    return rbm


# ==========================================================
# (4) Run for all (H, T)
# ==========================================================
L = 16      # Correct L=16 to match training data
N = L * L

hidden_sizes = [4, 16, 32]
temperatures = [1.00, 2.269, 3.50]      # Correct temperatures

results = {}    # results[(H, T)] = (E, M, Cv, Chi)

for H in hidden_sizes:
    for T in temperatures:
        filename = f"checkpoints/rbm_T{T:.3f}_H{H}.pth"
        print(f"Loading: {filename}")
        try:
            rbm = load_rbm(filename, N, H)
            samples = rbm_generate_samples(rbm, n_samples=4000, burn_in=6000, thin=25)

            E, M, Cv, Chi = ising_observables(samples, L, T)
            results[(H, T)] = (E, M, Cv, Chi)
        except FileNotFoundError:
            print(f"Missing model file: {filename}")
            results[(H, T)] = (None, None, None, None)


# ==========================================================
# (5) EXACT MC CURVES  (Loaded from your MC simulation)
# ==========================================================
mc_data = np.load("data/ising_data.npz")
mc_T = mc_data["temperatures"]
mc_E = mc_data["avg_energies"]
mc_Cv = mc_data["specific_heats"]
# Compute magnetization & χ from saved spin configurations:
spins = mc_data["spins"]
labels = mc_data["labels"]

mag_MC = []
chi_MC = []

for T in mc_T:
    # Relax tolerance because labels were rounded to 4 decimals
    mask = np.isclose(labels, T, atol=1e-3)
    S = spins[mask]          # (k, L, L)
    
    if len(S) == 0:
        # If no match, try exact rounding match
        mask = np.isclose(labels, round(T, 4), atol=1e-6)
        S = spins[mask]
    
    if len(S) == 0:
        print(f"Warning: No samples found for T={T:.4f}")
        mag_MC.append(np.nan)
        chi_MC.append(np.nan)
        continue

    S = S.reshape(len(S), -1)
    S = 2*S - 1              # convert to ±1

    Mvals = S.mean(axis=1)
    mag_MC.append(Mvals.mean())
    # Chi = N * Var(m) / T
    chi_MC.append(N * Mvals.var() / T)

mag_MC = np.array(mag_MC)
chi_MC = np.array(chi_MC)


# ==========================================================
# (6) High-quality Fig-4 plots
# ==========================================================
fig, ax = plt.subplots(2, 2, figsize=(14,10))

colors = {4: "#FF00FF", 16: "#FFAA33", 32: "#00CCEE"}
markers = {4: "o", 16: "s", 32: "^"}

# ---------------- Energy ----------------
ax[0,0].scatter(mc_T, mc_E, color="black", label="MC exact", s=25)
for H in hidden_sizes:
    Tlist = temperatures
    Elist = [results[(H,T)][0] for T in Tlist]
    ax[0,0].plot(Tlist, Elist, marker=markers[H], color=colors[H], label=f"nH={H}", linewidth=2)
ax[0,0].set_title("Energy per spin E")
ax[0,0].set_ylabel("E")

# ---------------- Magnetization ----------------
for H in hidden_sizes:
    ax[0,1].plot(temperatures, [results[(H,T)][1] for T in temperatures],
                 marker=markers[H], color=colors[H], label=f"nH={H}", linewidth=2)
# Use mag_MC instead of mc_M
ax[0,1].scatter(mc_T, mag_MC, color="black")
ax[0,1].set_title("Magnetization M")
ax[0,1].set_ylabel("M")

# ---------------- Specific Heat ----------------
ax[1,0].scatter(mc_T, mc_Cv, color="black", label="MC exact", s=25)
for H in hidden_sizes:
    ax[1,0].plot(temperatures, [results[(H,T)][2] for T in temperatures],
                 marker=markers[H], color=colors[H], linewidth=2)
ax[1,0].set_title("Specific Heat Cv")
ax[1,0].set_ylabel("Cv")

# ---------------- Susceptibility ----------------
for H in hidden_sizes:
    ax[1,1].plot(temperatures, [results[(H,T)][3] for T in temperatures],
                 marker=markers[H], color=colors[H], linewidth=2)
# Use chi_MC
ax[1,1].scatter(mc_T, chi_MC, color="black", s=25)
ax[1,1].set_title("Magnetic susceptibility χ")
ax[1,1].set_ylabel("χ")

for a in ax.flatten():
    a.set_xlabel("T")
    a.grid(alpha=0.2)
    a.legend()

plt.tight_layout()
plt.show()
