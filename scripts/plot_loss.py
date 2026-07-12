import re
import matplotlib.pyplot as plt

def plot_loss_from_log(log_path, output_png):
    with open(log_path, 'r') as f:
        log_content = f.read()

    # Regex to find Phase 2 training and validation loss
    train_pattern = r"-> Train \| Loss: ([\d.-]+)"
    val_pattern = r"-> Valid \| Loss: ([\d.-]+)"

    # We only care about Phase 2 (Transformer)
    # The log might have Phase 1 and Phase 2. We can just extract all "Train | Loss" and "Valid | Loss" 
    # but we should make sure they align.
    train_losses = []
    val_losses = []
    
    for line in log_content.split('\n'):
        if "-> Train | Loss:" in line:
            match = re.search(train_pattern, line)
            if match:
                train_losses.append(float(match.group(1)))
        elif "-> Valid | Loss:" in line:
            match = re.search(val_pattern, line)
            if match:
                val_losses.append(float(match.group(1)))
                
    if not train_losses or not val_losses:
        print("No loss data found in the log.")
        return

    # Ensure same length
    min_len = min(len(train_losses), len(val_losses))
    train_losses = train_losses[-min_len:] # Take the last min_len (Phase 2) if Phase 1 was skipped or included
    val_losses = val_losses[-min_len:]

    epochs = range(1, min_len + 1)

    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_losses, label='Train Loss', color='blue', alpha=0.7)
    plt.plot(epochs, val_losses, label='Validation Loss', color='red', linewidth=2)
    plt.xlabel('Epochs')
    plt.ylabel('Total Loss (NLL + MSE + PINN)')
    plt.title('Training and Validation Loss Curve (Phase 2)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_png)
    print(f"Loss curve saved to {output_png}")

if __name__ == "__main__":
    import sys
    log_file = sys.argv[1] if len(sys.argv) > 1 else "C:/Users/user/.gemini/antigravity/brain/2043fa5a-db63-42a9-95ed-338867663625/.system_generated/tasks/task-2196.log"
    out_file = sys.argv[2] if len(sys.argv) > 2 else "output/loss_curve_model3.png"
    plot_loss_from_log(log_file, out_file)
