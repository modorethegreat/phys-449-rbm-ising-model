import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

class IsingDataset(Dataset):
    """
    Dataset for already-loaded 2D Ising samples: shape (N, L, L) with spins in {-1, 1}
    """
    def __init__(self, spins, device=device):
        data = torch.tensor(spins, dtype=torch.float32)
        # Convert {-1, +1} → {0, 1}
        if torch.min(data) < 0:
            data = (data + 1) / 2.0

        # Flatten (N, L, L) -> (N, L*L)
        if data.dim() == 3:
            N, L, _ = data.shape
            data = data.view(N, -1)

        self.data = data.to(device)

    def __len__(self):
        return self.data.size(0)

    def __getitem__(self, idx):
        return self.data[idx]


class RBM(nn.Module):
    """
    Restricted Boltzmann Machine with Binary Visible and Hidden units.
    """
    def __init__(self, n_vis, n_hid, k=1):
        super(RBM, self).__init__()
        self.n_vis = n_vis
        self.n_hid = n_hid
        self.k = k  # Number of Gibbs sampling steps (CD-k)

     
        self.W = nn.Parameter(torch.randn(n_hid, n_vis) * 0.01)
        self.v_bias = nn.Parameter(torch.zeros(n_vis))
        self.h_bias = nn.Parameter(torch.zeros(n_hid))

    def sample_h(self, v):
        """Sample hidden units given visible units."""
        activation = F.linear(v, self.W, self.h_bias)
        p_h_given_v = torch.sigmoid(activation)
        return p_h_given_v, torch.bernoulli(p_h_given_v)

    def sample_v(self, h):
        """Sample visible units given hidden units."""
        activation = F.linear(h, self.W.t(), self.v_bias)
        p_v_given_h = torch.sigmoid(activation)
        return p_v_given_h, torch.bernoulli(p_v_given_h)

    def free_energy(self, v):
        """
        Compute the free energy F(v) = - log sum_h exp(-E(v,h)).
        """
        v_term = torch.matmul(v, self.v_bias)
        wx_b = F.linear(v, self.W, self.h_bias)
        hidden_term = torch.sum(F.softplus(wx_b), dim=1)
        return -hidden_term - v_term

    def forward(self, v):
        """Get reconstruction of v (v -> h -> v')."""
        _, h_sample = self.sample_h(v)
        v_probs, _ = self.sample_v(h_sample)
        return v_probs


class RBMTrainer:
    def __init__(self, model, optimizer, batch_size):
        self.model = model
        self.optimizer = optimizer
        self.batch_size = batch_size

    def train_step(self, data_batch):
        v0 = data_batch

        # Positive phase
        p_h0, h0 = self.model.sample_h(v0)

        # Gibbs chain
        hk = h0
        for _ in range(self.model.k):
            p_vk, vk = self.model.sample_v(hk)
            p_hk, hk = self.model.sample_h(vk)

        vk = vk.detach()
        # loss same as before
        loss = torch.mean(self.model.free_energy(v0)) - torch.mean(self.model.free_energy(vk))

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # smoother recon error: compare to probabilities from ONE Gibbs step
        # or from forward pass
        with torch.no_grad():
            v_probs = self.model(v0)
            recon_err = torch.mean(torch.abs(v0 - v_probs))

        return loss.item(), recon_err.item()
        


def train_ising_rbm(temperature, n_hidden, L=16, epochs=100):

    print(f"\n{'='*20}\nTraining RBM for T = {temperature}, H = {n_hidden}\n{'='*20}")

    # 1. Hyperparameter Tuning based on Phase
    batch_size = 100
    lr = 0.001
    k_steps = 7
    
    # 2. Dataset Loading
    # Load the full dataset
    data = np.load("data/ising_data.npz")
    all_spins = data['spins']
    all_labels = data['labels']
    
    indices = np.isclose(all_labels, temperature, atol=1e-6)
    train_data = all_spins[indices]
    
    print(f"Loaded {len(train_data)} samples for T={temperature}")

    dataset = IsingDataset(train_data)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # 3. Setup Model
    rbm = RBM(n_vis=L*L, n_hid=n_hidden, k=k_steps).to(device)
    optimizer = optim.Adam(rbm.parameters(), lr=lr)
    trainer = RBMTrainer(rbm, optimizer, batch_size)

    # 4. Training Loop
    loss_history = []
    recon_history = []
    
    for epoch in range(epochs):
        epoch_loss = 0
        epoch_recon_err = 0
        for batch in dataloader:
            loss, recon_err = trainer.train_step(batch)
            epoch_loss += loss
            epoch_recon_err += recon_err
            
        avg_loss = epoch_loss / len(dataloader)
        avg_err = epoch_recon_err / len(dataloader)
        loss_history.append(avg_loss)
        recon_history.append(avg_err)
        
        if (epoch+1) % 100 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Free Energy Diff: {avg_loss:.4f} | Recon Error: {avg_err:.4f}")

    return rbm, loss_history, recon_history

if __name__ == "__main__":
    L = 16 
    epochs = 100
    
    hidden_sizes = [4, 16, 32]
    # Use the critical temperature from the dataset if possible, else hardcode
    # We know from previous steps it is 2.269
    temperatures = [1.00, 2.269, 3.50]
    
    histories = {}
    
    for n_hid in hidden_sizes:
        for T in temperatures:
            rbm, loss, recon = train_ising_rbm(temperature=T, n_hidden=n_hid, L=L, epochs=epochs)
            
            histories[(T, n_hid)] = (loss, recon)
            
            # Save model with T and H in filename
            filename = f"checkpoints/rbm_T{T:.3f}_H{n_hid}.pth"
            torch.save(rbm.state_dict(), filename)
            print(f"Saved model to {filename}")
    
    print("\nTraining Complete. Models saved. Plotting results...")
    
    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    colors = {1.00: 'blue', 2.269: 'green', 3.50: 'red'}
    linestyles = {4: '-', 16: '--', 32: ':'}
    
    for (T, n_hid), (loss, recon) in histories.items():
        c = colors.get(T, 'black')
        ls = linestyles.get(n_hid, '-')
        label = f'T={T:.3f}, H={n_hid}'
        
        # Plot Loss
        ax1.plot(loss, label=label, color=c, linestyle=ls, linewidth=1.5)
        
        # Plot Reconstruction Error
        ax2.plot(recon, label=label, color=c, linestyle=ls, linewidth=1.5)
        
    ax1.set_title("Training Loss (Free Energy Difference)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    # ax1.legend(fontsize='small') # Legend might be too crowded
    ax1.grid(True, alpha=0.3)
    
    ax2.set_title("Reconstruction Error (L1)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Mean Absolute Error")
    # Place legend outside or make it smaller
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()