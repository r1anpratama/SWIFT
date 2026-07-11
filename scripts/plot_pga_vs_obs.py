import os
import yaml
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sys
from sklearn.metrics import r2_score

# Add parent to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import get_dataloaders
from models.swift_model import SWIFT

def load_config(config_path="configs/swift.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

@torch.no_grad()
def plot_pga():
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")
    
    # Data
    _, _, test_loader, _, _ = get_dataloaders(
        hdf5_path=config["data"]["hdf5_path"],
        batch_size=config["training"]["batch_size"],
        num_workers=config["training"]["num_workers"]
    )
    
    # Model
    model = SWIFT(
        in_channels=config["model"]["in_channels"],
        cnn_out_dim=config["model"]["cnn_out_dim"],
        meta_dim=config["model"]["meta_dim"],
        meta_emb_dim=config["model"]["meta_emb_dim"],
        d_model=config["model"]["d_model"],
        num_heads=config["model"]["num_heads"],
        num_layers=config["model"]["num_layers"],
        num_inducing=config["model"]["num_inducing"],
        num_mix_components=config["model"]["num_mix_components"]
    ).to(device)
    
    checkpoint_path = "output/checkpoints/best_swift_model_final.pth"
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model.eval()

    masks = [3, 5, 7, 10, 13, 30] # 30 is full waveform (30s * 100Hz = 3000 samples)
    sampling_rate = 100
    
    results = {m: {"true": [], "pred": []} for m in masks}
    
    mmi_threshold = config["loss"]["mmi_threshold"]
    
    print("Running inference on test dataset with different time masks...")
    for acc, meta, pga, dom in test_loader:
        acc, meta, pga = acc.to(device), meta.to(device), pga.to(device)
        
        valid_mask = (pga != 0.0) # valid stations
        
        for m in masks:
            # Mask the waveform
            max_idx = int(m * sampling_rate)
            acc_masked = acc.clone()
            if max_idx < acc.shape[-1]:
                acc_masked[:, :, :, max_idx:] = 0.0
                
            pi_logits, mu, log_b, cls_logits = model(acc_masked, meta)
            
            pi = torch.softmax(pi_logits, dim=-1)
            expected_mu = torch.sum(pi * mu, dim=-1) # (B, S)
            
            results[m]["true"].append(pga[valid_mask].cpu().numpy())
            results[m]["pred"].append(expected_mu[valid_mask].cpu().numpy())
            
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    axes = axes.flatten()
    
    for i, m in enumerate(masks):
        y_true = np.concatenate(results[m]["true"])
        y_pred = np.concatenate(results[m]["pred"])
        
        ax = axes[i]
        ax.scatter(y_true, y_pred, alpha=0.3, s=5, c='blue', edgecolors='none')
        
        # Plot identity line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', label='Ideal (Actual = Predicted)')
        
        r2 = r2_score(y_true, y_pred)
        title_suffix = "s" if m < 30 else "s (Full Waveform)"
        
        ax.set_title(f"Mask: {m}{title_suffix} | R2: {r2:.3f}", fontsize=14, pad=10)
        ax.set_xlabel("Observed log10(PGA) ($cm/s^2$)", fontsize=12)
        ax.set_ylabel("Predicted log10(PGA) ($cm/s^2$)", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='lower right')
        
    plt.tight_layout()
    save_path = r"C:\Users\user\.gemini\antigravity\brain\2043fa5a-db63-42a9-95ed-338867663625\pga_vs_obs_masks.png"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot successfully saved to {save_path}")

if __name__ == "__main__":
    plot_pga()
