import torch
import numpy as np
import yaml
import os
from models.swift_model import SWIFT
from utils.data_loader import get_dataloaders
from sklearn.metrics import r2_score

with open("configs/swift.yaml", "r") as f:
    config = yaml.safe_load(f)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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

model.load_state_dict(torch.load("output/checkpoints/model_2.pth", map_location=device))
model.eval()

_, _, test_loader, _, _ = get_dataloaders(
    hdf5_path=config["data"]["hdf5_path"],
    batch_size=config["training"]["batch_size"],
    num_workers=0
)

all_preds = []
all_targets = []
all_gmpes = []
with torch.no_grad():
    for acc, meta, pga, _ in test_loader:
        acc, meta, pga = acc.to(device), meta.to(device), pga.to(device)
        pi_logits, mu, log_b, _ = model(acc, meta)
        pi = torch.softmax(pi_logits, dim=-1)
        expected_mu = torch.sum(pi * mu, dim=-1)
        
        valid = pga != 0.0
        all_preds.extend(expected_mu[valid].cpu().numpy())
        all_targets.extend(pga[valid].cpu().numpy())
        
        gmpe = meta[:, :, 13][valid].cpu().numpy()
        all_gmpes.extend(gmpe)

r2 = r2_score(all_targets, all_preds)
r2_gmpe = r2_score(all_targets, all_gmpes)
print(f"R2_Score Model: {r2:.4f}")
print(f"R2_Score GMPE: {r2_gmpe:.4f}")
