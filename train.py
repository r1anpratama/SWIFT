import os
import yaml
import torch
import torch.optim as optim
from tqdm import tqdm
from utils.data_loader import get_dataloaders
from models.swift_model import SWIFT
from utils.physics_loss import MDNPhysicsInformedLoss, ClassificationLoss

def load_config(config_path="configs/swift.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_epoch(model, dataloader, optimizer, mdn_loss_fn, cls_loss_fn, mmi_threshold, device, clip_val):
    model.train()
    total_loss, total_nll, total_pinn, total_cls = 0, 0, 0, 0
    
    pbar = tqdm(dataloader, desc="Training", leave=False)
    for batch_idx, (acc, meta, pga, domain) in enumerate(pbar):
        acc, meta, pga = acc.to(device), meta.to(device), pga.to(device)
        
        # meta requires grad for PINN constraint
        meta.requires_grad = True
        
        optimizer.zero_grad()
        
        # Forward
        pi_logits, mu, log_b, cls_logits = model(acc, meta)
        
        # Target for Classification (MMI > 5)
        cls_target = (pga > mmi_threshold).float()
        
        # Losses
        loss_mdn, loss_dict = mdn_loss_fn(pi_logits, mu, log_b, pga, meta_input=meta)
        loss_cls = cls_loss_fn(cls_logits, cls_target)
        
        loss = loss_mdn + loss_cls
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
        optimizer.step()
        
        total_loss += loss.item()
        total_nll += loss_dict["nll_loss"]
        total_pinn += loss_dict["pinn_loss"]
        total_cls += loss_cls.item()
        
        pbar.set_postfix({"Loss": loss.item(), "NLL": loss_dict["nll_loss"], "CLS": loss_cls.item()})
        
    num_batches = len(dataloader)
    return total_loss / num_batches, total_nll / num_batches, total_pinn / num_batches, total_cls / num_batches

@torch.no_grad()
def validate_epoch(model, dataloader, mdn_loss_fn, cls_loss_fn, mmi_threshold, device):
    model.eval()
    total_loss, total_nll, total_cls = 0, 0, 0
    
    # Disable PINN penalty for validation since it requires grads
    original_lambda = mdn_loss_fn.lambda_pinn
    mdn_loss_fn.lambda_pinn = 0.0
    
    for acc, meta, pga, domain in dataloader:
        acc, meta, pga = acc.to(device), meta.to(device), pga.to(device)
        
        pi_logits, mu, log_b, cls_logits = model(acc, meta)
        cls_target = (pga > mmi_threshold).float()
        
        loss_mdn, loss_dict = mdn_loss_fn(pi_logits, mu, log_b, pga, meta_input=None)
        loss_cls = cls_loss_fn(cls_logits, cls_target)
        
        loss = loss_mdn + loss_cls
        total_loss += loss.item()
        total_nll += loss_dict["nll_loss"]
        total_cls += loss_cls.item()
        
    mdn_loss_fn.lambda_pinn = original_lambda
    num_batches = max(1, len(dataloader))
    return total_loss / num_batches, total_nll / num_batches, total_cls / num_batches

def main():
    config = load_config()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data
    train_loader, val_loader, test_loader = get_dataloaders(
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
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config["training"]["learning_rate"], 
        weight_decay=config["training"]["weight_decay"]
    )
    
    # Losses
    mdn_loss_fn = MDNPhysicsInformedLoss(
        num_components=config["model"]["num_mix_components"],
        lambda_underpred=config["loss"]["lambda_underpred"],
        lambda_pinn=config["loss"]["lambda_pinn"]
    )
    
    # For classification, we might have class imbalance (fewer destructive events). 
    # pos_weight > 1 helps penalize false negatives.
    cls_loss_fn = ClassificationLoss(pos_weight=torch.tensor([5.0]).to(device))
    mmi_threshold = config["loss"]["mmi_threshold"]
    clip_val = config["training"]["grad_clip"]
    
    os.makedirs("output/checkpoints", exist_ok=True)
    best_val_loss = float("inf")
    
    print("="*60)
    print("                 SWIFT TRAINING ENGINE")
    print("="*60)
    for epoch in range(1, config["training"]["epochs"] + 1):
        print(f"\n[Epoch {epoch:03d} / {config['training']['epochs']:03d}]")
        tr_loss, tr_nll, tr_pinn, tr_cls = train_epoch(
            model, train_loader, optimizer, mdn_loss_fn, cls_loss_fn, mmi_threshold, device, clip_val
        )
        
        val_loss, val_nll, val_cls = validate_epoch(
            model, val_loader, mdn_loss_fn, cls_loss_fn, mmi_threshold, device
        )
        
        print(f" -> Train | Loss: {tr_loss:.4f}  NLL: {tr_nll:.4f}  PINN: {tr_pinn:.4f}  CLS: {tr_cls:.4f}")
        print(f" -> Valid | Loss: {val_loss:.4f}  NLL: {val_nll:.4f}  CLS: {val_cls:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "output/checkpoints/best_swift_model.pth")
            print("  [✓] Best checkpoint saved successfully.")

if __name__ == "__main__":
    main()
