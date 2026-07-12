import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
import torch
import numpy as np
from sklearn.metrics import r2_score, f1_score, precision_score, recall_score, confusion_matrix
from utils.data_loader import get_dataloaders
from models.swift_model import SWIFT

def load_config(config_path="configs/swift.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

@torch.no_grad()
def evaluate_model():
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")
    
    # Data - get_dataloaders returns: (train, val, test, p2_train, p2_val)
    # test_loader = Indonesia 2023 data (held-out test set)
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
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("Warning: Checkpoint not found. Evaluating with random initialization.")
    
    model.eval()
    
    all_targets = []
    all_preds_mu = []
    all_cls_targets = []
    all_cls_preds = []
    
    mmi_threshold = config["loss"]["mmi_threshold"]
    
    for acc, meta, pga, dom in test_loader:
        acc, meta, pga = acc.to(device), meta.to(device), pga.to(device)
        
        pi_logits, mu, log_b, cls_logits = model(acc, meta)
        
        # 1. MDN Expected PGA
        pi = torch.softmax(pi_logits, dim=-1)
        expected_mu = torch.sum(pi * mu, dim=-1) # (B, S)
        
        # 2. Classification
        cls_target = (pga > mmi_threshold).float()
        cls_prob = torch.sigmoid(cls_logits)
        cls_pred = (cls_prob > 0.5).float()
        
        # Store for metrics
        # Filter out padding (pga == 0) if any, but our loader pads with zeros?
        # Actually our target PGA is heavily negative in log10 (e.g. -8.0). Zero is NOT padding in log10!
        # Wait, dynamic_padding_collate pads pga with exactly 0.0. Real log10 PGA is negative.
        # So we can filter out targets == 0.0
        mask = (pga != 0.0)
        
        all_targets.append(pga[mask].cpu().numpy())
        all_preds_mu.append(expected_mu[mask].cpu().numpy())
        all_cls_targets.append(cls_target[mask].cpu().numpy())
        all_cls_preds.append(cls_pred[mask].cpu().numpy())
        
    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds_mu)
    
    c_true = np.concatenate(all_cls_targets)
    c_pred = np.concatenate(all_cls_preds)
    
    r2 = r2_score(y_true, y_pred)
    prec = precision_score(c_true, c_pred, zero_division=0)
    rec = recall_score(c_true, c_pred, zero_division=0)
    f1 = f1_score(c_true, c_pred, zero_division=0)
    cm = confusion_matrix(c_true, c_pred)
    
    report_str = "--- Regression Metrics ---\n"
    report_str += f"R-squared (R2): {r2:.4f}\n"
    report_str += "\n--- Classification Metrics (MMI > 5) ---\n"
    report_str += f"Precision: {prec:.4f}\n"
    report_str += f"Recall:    {rec:.4f}\n"
    report_str += f"F1-Score:  {f1:.4f}\n"
    report_str += "Confusion Matrix:\n"
    report_str += str(cm) + "\n"

    print(report_str)

    output_dir = "output/evaluations/swift_v3"
    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, "report.txt"), "w") as f:
        f.write(report_str)
    print(f"\nEvaluation report saved to {output_dir}/report.txt")
    
if __name__ == "__main__":
    evaluate_model()
