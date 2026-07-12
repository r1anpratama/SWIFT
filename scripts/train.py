import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
import torch
import torch.optim as optim
from tqdm import tqdm
import mlflow
import mlflow.pytorch
from utils.data_loader import get_dataloaders
from models.swift_model import SWIFT
from utils.physics_loss import MDNPhysicsInformedLoss, ClassificationLoss

def load_config(config_path="configs/swift.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_epoch(model, dataloader, optimizer, mdn_loss_fn, cls_loss_fn, mmi_threshold, device, clip_val):
    model.train()
    total_loss, total_nll, total_pinn, total_mse, total_cls = 0, 0, 0, 0, 0
    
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
        
        precision_mdn = torch.exp(-2 * model.log_sigma_mdn)
        precision_cls = torch.exp(-2 * model.log_sigma_cls)
        loss = (precision_mdn * loss_mdn + model.log_sigma_mdn +
                precision_cls * loss_cls + model.log_sigma_cls)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_val)
        optimizer.step()
        
        total_loss += loss.item()
        total_nll += loss_dict["nll_loss"]
        total_pinn += loss_dict["pinn_loss"]
        total_mse += loss_dict.get("mse_loss", 0.0)
        total_cls += loss_cls.item()
        
        pbar.set_postfix({"Loss": loss.item(), "NLL": loss_dict["nll_loss"], "MSE": loss_dict.get("mse_loss", 0.0)})
        
    num_batches = len(dataloader)
    return total_loss / num_batches, total_nll / num_batches, total_pinn / num_batches, total_mse / num_batches, total_cls / num_batches

@torch.no_grad()
def validate_epoch(model, dataloader, mdn_loss_fn, cls_loss_fn, mmi_threshold, device):
    model.eval()
    total_loss, total_nll, total_mse, total_cls = 0, 0, 0, 0
    
    # Disable PINN penalty for validation since it requires grads
    original_lambda = mdn_loss_fn.lambda_pinn
    mdn_loss_fn.lambda_pinn = 0.0
    
    for acc, meta, pga, domain in dataloader:
        acc, meta, pga = acc.to(device), meta.to(device), pga.to(device)
        
        pi_logits, mu, log_b, cls_logits = model(acc, meta)
        cls_target = (pga > mmi_threshold).float()
        
        loss_mdn, loss_dict = mdn_loss_fn(pi_logits, mu, log_b, pga, meta_input=None)
        loss_cls = cls_loss_fn(cls_logits, cls_target)
        
        precision_mdn = torch.exp(-2 * model.log_sigma_mdn)
        precision_cls = torch.exp(-2 * model.log_sigma_cls)
        loss = (precision_mdn * loss_mdn + model.log_sigma_mdn +
                precision_cls * loss_cls + model.log_sigma_cls)
        total_loss += loss.item()
        total_nll += loss_dict["nll_loss"]
        total_mse += loss_dict.get("mse_loss", 0.0)
        total_cls += loss_cls.item()
        
    mdn_loss_fn.lambda_pinn = original_lambda
    num_batches = max(1, len(dataloader))
    return total_loss / num_batches, total_nll / num_batches, total_mse / num_batches, total_cls / num_batches

def freeze_module(module):
    for param in module.parameters():
        param.requires_grad = False

def unfreeze_module(module):
    for param in module.parameters():
        param.requires_grad = True

def main():
    config = load_config()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Data
    train_loader, val_loader, test_loader, p2_train_loader, p2_val_loader = get_dataloaders(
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
    
    # Losses
    mdn_loss_fn = MDNPhysicsInformedLoss(
        num_components=config["model"]["num_mix_components"],
        lambda_underpred=config["loss"]["lambda_underpred"],
        lambda_pinn=config["loss"]["lambda_pinn"]
    )
    
    cls_loss_fn = ClassificationLoss(pos_weight=torch.tensor([5.0]).to(device))
    mmi_threshold = config["loss"]["mmi_threshold"]
    clip_val = config["training"]["grad_clip"]
    
    os.makedirs("output/checkpoints", exist_ok=True)
    
    mlflow_tracking = config["training"].get("mlflow_tracking", False)
    if mlflow_tracking:
        mlflow.set_experiment("SWIFT_EEW_Training")
        mlflow.start_run()
        mlflow.log_params(config["model"])
        mlflow.log_params(config["training"])
        mlflow.log_params(config["loss"])
        
    print("="*60)
    print("                 SWIFT TRAINING ENGINE")
    print("="*60)
    
    # ---------------------------------------------------------
    # PHASE 1: Universal Pre-training (Taiwan + Indonesia)
    # ---------------------------------------------------------
    print("\n>>> PHASE 1: UNIVERSAL PRE-TRAINING <<<")
    phase1_epochs = config["training"].get("phase1_epochs", 100)
    patience = config["training"].get("early_stopping_patience", 15)
    
    optimizer = optim.AdamW(
        model.parameters(), 
        lr=config["training"]["learning_rate"], 
        weight_decay=config["training"]["weight_decay"]
    )
    
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=phase1_epochs)
    
    best_val_loss_p1 = float("inf")
    best_p1_path = "output/checkpoints/best_swift_model_phase1_v4.pth"
    epochs_no_improve_p1 = 0
    
    if os.path.exists(best_p1_path):
        print(f"  [!] Phase 1 checkpoint found at {best_p1_path}. Skipping Phase 1.")
    else:
        for epoch in range(1, phase1_epochs + 1):
            print(f"\n[Phase 1 | Epoch {epoch:03d} / {phase1_epochs:03d}]")
            tr_loss, tr_nll, tr_pinn, tr_mse, tr_cls = train_epoch(
                model, train_loader, optimizer, mdn_loss_fn, cls_loss_fn, mmi_threshold, device, clip_val
            )
            
            val_loss, val_nll, val_mse, val_cls = validate_epoch(
                model, val_loader, mdn_loss_fn, cls_loss_fn, mmi_threshold, device
            )
            
            scheduler.step()
            
            print(f"Epoch {epoch}/{phase1_epochs} (Phase 1: CNN+MDN)")
            print(f" -> Train | Loss: {tr_loss:.4f}  NLL: {tr_nll:.4f}  MSE: {tr_mse:.4f}  PINN: {tr_pinn:.4f}  CLS: {tr_cls:.4f}")
            print(f" -> Valid | Loss: {val_loss:.4f}  NLL: {val_nll:.4f}  MSE: {val_mse:.4f}  CLS: {val_cls:.4f}")
            
            if mlflow_tracking:
                mlflow.log_metrics({
                    "p1_train_loss": tr_loss, "p1_train_nll": tr_nll, "p1_train_mse": tr_mse, "p1_train_pinn": tr_pinn, "p1_train_cls": tr_cls,
                    "p1_val_loss": val_loss, "p1_val_nll": val_nll, "p1_val_mse": val_mse, "p1_val_cls": val_cls,
                    "lr": scheduler.get_last_lr()[0]
                }, step=epoch)
            
            if val_loss < best_val_loss_p1:
                best_val_loss_p1 = val_loss
                epochs_no_improve_p1 = 0
                torch.save(model.state_dict(), best_p1_path)
                print("  [✓] Best Phase 1 checkpoint saved successfully.")
            else:
                epochs_no_improve_p1 += 1
                print(f"  [!] Early stopping counter: {epochs_no_improve_p1} / {patience}")
                if epochs_no_improve_p1 >= patience:
                    print("  [X] Early stopping triggered for Phase 1.")
                    break
    # ---------------------------------------------------------
    # PHASE 2: Gradual Unfreezing (Indonesia Only)
    # ---------------------------------------------------------
    print("\n>>> PHASE 2: GRADUAL UNFREEZING (INDONESIA ONLY) <<<")
    phase2_epochs = config["training"].get("phase2_epochs", 100)
    
    # Load best Phase 1 model
    print("Loading best Phase 1 model for Phase 2 initialization...")
    if os.path.exists(best_p1_path):
        model.load_state_dict(torch.load(best_p1_path))
    else:
        print("Warning: Best Phase 1 model not found. Continuing with current weights.")
        
    best_val_loss_p2 = float("inf")
    best_p2_path = "output/checkpoints/model_3.pth"
    epochs_no_improve_p2 = 0
    
    for epoch in range(1, phase2_epochs + 1):
        # Gradual Unfreezing Logic
        if epoch == 1:
            # Step 1: Freeze CNN & Transformer, Unfreeze MDN & Heads
            print("  [Unfreezing Step 1] Freezing CNN & Transformer, Unfreezing Heads. LR: 1e-4")
            freeze_module(model.cnn_encoder)
            freeze_module(model.meta_encoder)
            freeze_module(model.feature_proj)
            freeze_module(model.transformer)
            unfreeze_module(model.mdn_pi)
            unfreeze_module(model.mdn_mu)
            unfreeze_module(model.mdn_log_b)
            unfreeze_module(model.classifier)
            model.log_sigma_mdn.requires_grad = True
            model.log_sigma_cls.requires_grad = True
            
            optimizer = optim.AdamW([
                {'params': list(model.mdn_pi.parameters()) + list(model.mdn_mu.parameters()) + list(model.mdn_log_b.parameters()), 'lr': 1e-4},
                {'params': model.classifier.parameters(), 'lr': 1e-4},
                {'params': [model.log_sigma_mdn, model.log_sigma_cls], 'lr': 1e-4}
            ], weight_decay=config["training"]["weight_decay"])
            
        elif epoch == 21:
            # Step 2: Freeze CNN, Unfreeze Transformer & Heads
            print("  [Unfreezing Step 2] Freezing CNN, Unfreezing Transformer & Heads. Discriminative LR.")
            freeze_module(model.cnn_encoder)
            freeze_module(model.meta_encoder)
            freeze_module(model.feature_proj)
            unfreeze_module(model.transformer)
            unfreeze_module(model.mdn_pi)
            unfreeze_module(model.mdn_mu)
            unfreeze_module(model.mdn_log_b)
            unfreeze_module(model.classifier)
            model.log_sigma_mdn.requires_grad = True
            model.log_sigma_cls.requires_grad = True
            
            optimizer = optim.AdamW([
                {'params': model.transformer.parameters(), 'lr': 5e-5},
                {'params': list(model.mdn_pi.parameters()) + list(model.mdn_mu.parameters()) + list(model.mdn_log_b.parameters()), 'lr': 1e-4},
                {'params': model.classifier.parameters(), 'lr': 1e-4},
                {'params': [model.log_sigma_mdn, model.log_sigma_cls], 'lr': 1e-4}
            ], weight_decay=config["training"]["weight_decay"])
            
        elif epoch == 41:
            # Step 3: Unfreeze ALL
            print("  [Unfreezing Step 3] Unfreezing ALL layers. Discriminative LR.")
            unfreeze_module(model.cnn_encoder)
            unfreeze_module(model.meta_encoder)
            unfreeze_module(model.feature_proj)
            unfreeze_module(model.transformer)
            unfreeze_module(model.mdn_pi)
            unfreeze_module(model.mdn_mu)
            unfreeze_module(model.mdn_log_b)
            unfreeze_module(model.classifier)
            model.log_sigma_mdn.requires_grad = True
            model.log_sigma_cls.requires_grad = True
            
            optimizer = optim.AdamW([
                {'params': list(model.cnn_encoder.parameters()) + list(model.meta_encoder.parameters()) + list(model.feature_proj.parameters()), 'lr': 1e-5},
                {'params': model.transformer.parameters(), 'lr': 5e-5},
                {'params': list(model.mdn_pi.parameters()) + list(model.mdn_mu.parameters()) + list(model.mdn_log_b.parameters()), 'lr': 1e-4},
                {'params': model.classifier.parameters(), 'lr': 1e-4},
                {'params': [model.log_sigma_mdn, model.log_sigma_cls], 'lr': 1e-4}
            ], weight_decay=config["training"]["weight_decay"])

        print(f"\n[Phase 2 | Epoch {epoch:03d} / {phase2_epochs:03d}]")
        tr_loss, tr_nll, tr_pinn, tr_mse, tr_cls = train_epoch(
            model, p2_train_loader, optimizer, mdn_loss_fn, cls_loss_fn, mmi_threshold, device, clip_val
        )
        
        val_loss, val_nll, val_mse, val_cls = validate_epoch(
            model, p2_val_loader, mdn_loss_fn, cls_loss_fn, mmi_threshold, device
        )
        
        # scheduler.step(val_loss) # Optional: if using ReduceLROnPlateau
        
        print(f"Epoch {epoch}/{phase2_epochs} (Phase 2: Transformer)")
        print(f" -> Train | Loss: {tr_loss:.4f}  NLL: {tr_nll:.4f}  MSE: {tr_mse:.4f}  PINN: {tr_pinn:.4f}  CLS: {tr_cls:.4f}")
        print(f" -> Valid | Loss: {val_loss:.4f}  NLL: {val_nll:.4f}  MSE: {val_mse:.4f}  CLS: {val_cls:.4f}")
        
        if mlflow_tracking:
            mlflow.log_metrics({
                "p2_train_loss": tr_loss, "p2_train_nll": tr_nll, "p2_train_mse": tr_mse, "p2_train_pinn": tr_pinn, "p2_train_cls": tr_cls,
                "p2_val_loss": val_loss, "p2_val_nll": val_nll, "p2_val_mse": val_mse, "p2_val_cls": val_cls
            }, step=epoch + phase1_epochs) # Continue step numbering
        
        if val_loss < best_val_loss_p2:
            best_val_loss_p2 = val_loss
            torch.save(model.state_dict(), best_p2_path)
            print("  [✓] Best Phase 2 checkpoint saved successfully.")
            if epoch >= 41:
                epochs_no_improve_p2 = 0
        else:
            if epoch >= 41:
                epochs_no_improve_p2 += 1
                print(f"  [!] Early stopping counter: {epochs_no_improve_p2} / {patience}")
                if epochs_no_improve_p2 >= patience:
                    print("  [X] Early stopping triggered for Phase 2.")
                    break
            
    if mlflow_tracking:
        print("Logging final best model to MLFlow...")
        if os.path.exists(best_p2_path):
            model.load_state_dict(torch.load(best_p2_path))
        mlflow.pytorch.log_model(model, "model")
        mlflow.end_run()

if __name__ == "__main__":
    main()
