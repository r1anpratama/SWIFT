import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import yaml
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.cm as cm
import matplotlib.patches as patches
import seaborn as sns
import pandas as pd
import h5py
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import confusion_matrix, r2_score
from models.swift_model import SWIFT

# MMI Thresholds (CISN/Wald 1999) -> convert %g to log10(m/s^2)
pctg_edges = np.array([0.1, 0.25, 0.5, 2.4, 6.7, 13.0, 24.0, 44.0, 83.0])
pga_thresholds_log = np.log10((pctg_edges / 100.0) * 9.80665)
mmi_labels = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X+"]

def load_config(config_path="configs/swift.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

class EEWEvalDataset(Dataset):
    """
    Custom Dataset class for correct time-masking and dynamic feature calculation
    during evaluation (no future leakage).
    """
    def __init__(
        self,
        hdf5_path: str,
        event_keys: list,
        domain_map: dict,
        max_stations: int = 50,
        sampling_rate: int = 100,
        meta_dim: int = 14,
        mask_sec: float = None
    ):
        self.hdf5_path = hdf5_path
        self.event_keys = event_keys
        self.domain_map = domain_map
        self.max_stations = max_stations
        self.sampling_rate = sampling_rate
        self.meta_dim = meta_dim
        self.mask_sec = mask_sec

        try:
            em = pd.read_hdf(hdf5_path, "metadata/event_metadata")
            self.event_metadata_dict = em.set_index("EQ_ID").to_dict(orient="index")
        except Exception as e:
            print(f"Warning: Failed to load event metadata: {e}")
            self.event_metadata_dict = {}

    def __len__(self) -> int:
        return len(self.event_keys)

    def __getitem__(self, idx: int):
        ev_id = self.event_keys[idx]
        domain_label = self.domain_map.get(ev_id, 0)
        
        eq_id_int = int(ev_id.split("_")[1]) if "_" in ev_id else int(ev_id)
        meta_row = self.event_metadata_dict.get(eq_id_int, {})
        Mw = float(meta_row.get("magnitude", 5.0) or 5.0)
        
        with h5py.File(self.hdf5_path, "r") as f:
            ed = f["data"][ev_id]
            n_sta = ed["acc_traces"].shape[0]
            take_n = min(n_sta, self.max_stations)
            indices = np.arange(take_n)

            acc = ed["acc_traces"][indices].astype(np.float32) # (S, L, 3)
            vel = ed["vel_traces"][indices].astype(np.float32)
            dis = ed["dis_traces"][indices].astype(np.float32)
            target_pga = ed["pga"][indices].astype(np.float32)
            vs30 = ed["Vs30"][indices].astype(np.float32)
            coords = ed["station_location"][indices].astype(np.float32)
            
            p_picks = ed["p_picks"][indices].astype(np.float32)

            # Time-Masking & Strict Station Blinding (mencegah data leak)
            blind_mask = np.zeros(take_n, dtype=bool)
            if self.mask_sec is not None:
                first_p_pick = np.min(p_picks)
                cutoff_index = int(first_p_pick + (self.mask_sec * self.sampling_rate))
                
                if cutoff_index < acc.shape[1]:
                    acc[:, cutoff_index:, :] = 0.0
                    vel[:, cutoff_index:, :] = 0.0
                    dis[:, cutoff_index:, :] = 0.0
                    
                blind_mask = p_picks > cutoff_index
                acc[blind_mask, :, :] = 0.0
                vel[blind_mask, :, :] = 0.0
                dis[blind_mask, :, :] = 0.0

            dt = 1.0 / self.sampling_rate
            ev_lat = float(meta_row.get("event_lat", meta_row.get("lat", 0)))
            ev_lon = float(meta_row.get("event_lon", meta_row.get("lon", 0)))
            depth = float(meta_row.get("depth", 10.0))

            # Hitung fitur fisik secara DYNAMIS dari waveform yang sudah di-masking
            Pd = np.max(np.abs(dis), axis=(1, 2))
            vel_mag = np.linalg.norm(vel, axis=2)
            CVAV = np.sum(vel_mag, axis=1) * dt
            
            dis_mag = np.linalg.norm(dis, axis=2)
            sum_dis_sq = np.sum(dis_mag ** 2, axis=1)
            sum_vel_sq = np.sum(vel_mag ** 2, axis=1)
            Tp = 2 * np.pi * np.sqrt(sum_dis_sq / (sum_vel_sq + 1e-8))

            # lowfreq_acc (Acceleration Predominant Period)
            acc_mag_unnorm = np.linalg.norm(acc, axis=2)
            sum_acc_sq = np.sum(acc_mag_unnorm ** 2, axis=1)
            lowfreq_acc = 2 * np.pi * np.sqrt(sum_vel_sq / (sum_acc_sq + 1e-8))

            Pd_log = np.log10(Pd + 1e-8)
            CVAV_log = np.log10(CVAV + 1e-8)
            
            event_mag = np.full(take_n, Mw, dtype=np.float32)
            event_depth = np.full(take_n, depth, dtype=np.float32)
            
            lon1, lat1 = np.radians(coords[:, 1]), np.radians(coords[:, 0])
            lon2, lat2 = np.radians(ev_lon), np.radians(ev_lat)
            dlon = lon2 - lon1
            dlat = lat2 - lat1
            a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
            c = 2 * np.arcsin(np.sqrt(a))
            epdis = (6371.0 * c).astype(np.float32)
            
            vs30_log = np.log10(vs30 + 1e-8)
            epdis_log = np.log10(epdis + 1e-8)
            
            # Calculate SNR before normalization
            noise_var = np.var(acc[:, :100, :], axis=(1,2)) + 1e-8
            signal_var = np.var(acc, axis=(1,2)) + 1e-8
            snr_db = 10 * np.log10(signal_var / noise_var).astype(np.float32)

            # Normalisasi waveform & Max amplitude dari masked waveform
            max_amp = np.max(np.abs(acc), axis=(1, 2), keepdims=True) + 1e-10
            
            # Arias Intensity dari masked acceleration
            AI = (np.pi / (2 * 980.665)) * np.sum(acc_mag_unnorm ** 2, axis=1) * dt
            AI_log = np.log10(AI + 1e-10)
            
            acc = acc / max_amp
            log_max_amp = np.log10(max_amp.reshape(-1))
            
            R_rup = np.sqrt(epdis**2 + depth**2)
            gmpe_pred = (0.4 * (Mw - 6.0) - 1.3 * np.log10(np.sqrt(R_rup**2 + 5.0**2)) + 0.3 * np.log10(vs30 + 1e-8) / np.log10(760.0) + 2.0).astype(np.float32)
            
            meta = np.column_stack([
                coords, vs30_log, Pd_log, CVAV_log, Tp, lowfreq_acc, event_mag, event_depth, epdis_log, log_max_amp, AI_log, gmpe_pred, snr_db
            ])
            
            if self.meta_dim < meta.shape[1]:
                meta = meta[:, :self.meta_dim]
                
            # Terapkan blinding ke metadata stasiun yang belum trigger
            if np.any(blind_mask):
                meta[blind_mask, :] = 0.0
                
            acc = np.transpose(acc, (0, 2, 1))

        return torch.tensor(acc), torch.tensor(meta), torch.tensor(target_pga), domain_label

def dynamic_padding_collate(batch):
    max_s = max(item[0].shape[0] for item in batch)
    meta_dim = batch[0][1].shape[1]

    b_acc, b_meta, b_pga, b_dom = [], [], [], []
    for acc, meta, pga, dom in batch:
        n = acc.shape[0]
        pa = torch.zeros(max_s, 3, 3000)
        pm = torch.zeros(max_s, meta_dim)
        pp = torch.zeros(max_s)
        
        pa[:n] = acc
        pm[:n] = meta
        pp[:n] = pga
        
        b_acc.append(pa)
        b_meta.append(pm)
        b_pga.append(pp)
        b_dom.append(dom)

    return (
        torch.stack(b_acc),
        torch.stack(b_meta),
        torch.stack(b_pga),
        torch.tensor(b_dom, dtype=torch.long)
    )

def pga_to_intensity(value):
    for i, threshold in enumerate(pga_thresholds_log):
        if value < threshold:
            return mmi_labels[i]
    return mmi_labels[-1]

def fraction_within_plus_minus_one(pred_labels, answer_labels) -> float:
    label_to_idx = {lab: i for i, lab in enumerate(mmi_labels)}
    within = 0
    for p, a in zip(pred_labels, answer_labels):
        within += int(abs(label_to_idx[p] - label_to_idx[a]) <= 1)
    return within / len(pred_labels)

def plot_intensity_confusion_matrix(matrix, mask_sec, exact_pct, within_pct, output_path):
    sns.set(rc={"figure.figsize": (8, 8)}, font_scale=1.2)
    fig, ax = plt.subplots()
    sns.heatmap(
        matrix,
        ax=ax,
        xticklabels=mmi_labels,
        yticklabels=mmi_labels,
        fmt="g",
        annot=True,
        annot_kws={"size": 12},
        cmap="Reds",
        cbar=True,
        cbar_kws={"label": "number of traces"},
        square=True,
    )
    ax.invert_yaxis()
    for i in range(len(mmi_labels)):
        ax.add_patch(
            plt.Rectangle((i, i), 1, 1, fill=False, edgecolor="gray", lw=2)
        )
    ax.set_xlabel("Predicted intensity", fontsize=16)
    ax.set_ylabel("Actual intensity", fontsize=16)
    cm_title = (
        f"{mask_sec} sec intensity confusion matrix\n"
        f"exact match {exact_pct:.1f}%  within ±1 {within_pct:.1f}%"
    )
    ax.set_title(cm_title, fontsize=14)
    fig.savefig(
        os.path.join(output_path, f"{int(mask_sec)} sec intensity confusion matrix.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

def add_mmi_top_axis(ax):
    edges_cm_s2 = (pctg_edges / 100.0) * 9.80665 * 100.0
    x_min, x_max = ax.get_xlim()
    grid_edges = np.concatenate([[x_min], edges_cm_s2, [x_max]])
    grid_edges = np.clip(grid_edges, x_min, x_max)
    grid_edges = np.unique(grid_edges)

    for x in edges_cm_s2:
        if x_min < x < x_max:
            ax.axvline(x, color="gray", linestyle="--", linewidth=0.8, alpha=0.35, zorder=0)

    ax_top = ax.twiny()
    ax_top.set_xlim(ax.get_xlim())
    ax_top.patch.set_alpha(0.0)
    ax_top.spines["left"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.spines["bottom"].set_visible(False)
    ax_top.spines["top"].set_visible(True)
    ax_top.spines["top"].set_color("black")
    ax_top.spines["top"].set_linewidth(1.0)

    tick_pos = []
    tick_lab = []
    edges_m_s2 = (pctg_edges / 100.0) * 9.80665
    for i in range(len(grid_edges) - 1):
        left = grid_edges[i]
        right = grid_edges[i + 1]
        if right - left <= 1e-6:
            continue
        center = 0.5 * (left + right)
        center_m_s2 = center / 100.0
        class_idx = 0
        for th in edges_m_s2:
            if center_m_s2 < th:
                break
            class_idx += 1
        class_idx = min(class_idx, len(mmi_labels) - 1)

        if class_idx < 2:
            continue
        tick_pos.append(center)
        tick_lab.append(mmi_labels[class_idx])

    if tick_pos:
        ax_top.set_xticks(tick_pos)
        ax_top.set_xticklabels(tick_lab, fontsize=10)
    ax_top.tick_params(axis="x", direction="in", pad=2, length=0)

def plot_scatter_true_vs_predict_single(y_true, y_pred, mask_sec, output_path):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.grid(False) # Disable default grid
    
    lims = [-3.5, 1.5]
    grid_edges = np.concatenate([[lims[0]], pga_thresholds_log, [lims[1]]])
    
    # Background colors
    COLOR_CORRECT = '#ffffff'
    COLOR_UNDERPREDICT = '#ffd5c2'
    COLOR_OVERPREDICT = '#dcebe9' # Soft premium teal-blue
    
    # Draw MMI grid background (solid colors without cell borders)
    for i in range(len(grid_edges) - 1):
        for j in range(len(grid_edges) - 1):
            x_min, x_max = grid_edges[i], grid_edges[i + 1]
            y_min, y_max = grid_edges[j], grid_edges[j + 1]

            alpha_val = 1.0
            if abs(i - j) <= 1:
                color = COLOR_CORRECT
            elif i > j:
                color = COLOR_UNDERPREDICT
            else:
                color = COLOR_OVERPREDICT
                alpha_val = 0.6
                
            rect = patches.Rectangle(
                (x_min, y_min), x_max - x_min, y_max - y_min,
                linewidth=0, edgecolor='none',
                facecolor=color, alpha=alpha_val, zorder=0,
            )
            ax.add_patch(rect)
            
    # Draw clean dashed grid lines matching MMI intensities exactly
    for edge in pga_thresholds_log:
        ax.axvline(edge, color='#b0b0b0', linestyle='--', linewidth=0.7, zorder=1)
        ax.axhline(edge, color='#b0b0b0', linestyle='--', linewidth=0.7, zorder=1)

    # Position MMI labels cleanly at the center of each intensity band
    for i in range(len(grid_edges) - 1):
        x_center = (grid_edges[i] + grid_edges[i + 1]) / 2.0
        # Top Labels
        ax.text(x_center, lims[1] + 0.02, mmi_labels[i], va='bottom', ha='center', fontsize=9, fontweight='semibold', color='#2c3e50', alpha=0.9)
        # Right Labels
        ax.text(lims[1] + 0.02, x_center, mmi_labels[i], va='center', ha='left', fontsize=9, fontweight='semibold', color='#2c3e50', alpha=0.9)

    # Calculate density counts for dots
    R = 0.15
    dist_sq = (y_true[:, np.newaxis] - y_true[np.newaxis, :])**2 + (y_pred[:, np.newaxis] - y_pred[np.newaxis, :])**2
    z = np.sum(dist_sq <= R**2, axis=1)
    norm = mcolors.Normalize(vmin=1, vmax=z.max() if z.max() > 0 else 1)
    
    idx = z.argsort()
    y_true_sorted = y_true[idx]
    y_pred_sorted = y_pred[idx]
    z_sorted = z[idx]

    # Scatter plot
    sc = ax.scatter(
        y_true_sorted, y_pred_sorted, c=z_sorted, cmap='turbo', norm=norm,
        s=12, alpha=0.6, zorder=2, edgecolors='none'
    )
    
    # 1:1 Reference Line
    ax.plot(lims, lims, color='black', linestyle='-', linewidth=1.2, zorder=3)
    
    ax.set_title(f"True vs Predicted PGA (Mask {mask_sec}s)", fontsize=14, pad=18)
    ax.set_xlabel("True PGA [$log_{10}(m/s^2)$]", fontsize=12)
    ax.set_ylabel("Predicted PGA [$log_{10}(m/s^2)$]", fontsize=12)
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_aspect('equal')
    
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    mae = np.mean(np.abs(y_true - y_pred))
    
    # Premium rounded transparent text box for metrics
    ax.text(
        0.04, 0.96, f'$R^2$ = {r2:.4f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}',
        transform=ax.transAxes, ha='left', va='top', fontsize=10,
        bbox=dict(boxstyle='round,pad=0.5', facecolor='white', alpha=0.85, edgecolor='#d0d0d0'), zorder=5,
    )
    
    fig.colorbar(sc, ax=ax, label='number of neighboring points', pad=0.08)
    fig.savefig(
        os.path.join(output_path, f"scatter_true_vs_predict_{int(mask_sec)}s.png"),
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

@torch.no_grad()
def evaluate_paper_style():
    config = load_config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on device: {device}")
    
    # Load HDF5 event metadata to extract test keys (Indonesia 2023)
    events_df = pd.read_hdf(config["data"]["hdf5_path"], key='metadata/event_metadata')
    
    d0_mean_nsta = events_df[events_df['domain'] == 0]['nsta'].mean()
    d1_mean_nsta = events_df[events_df['domain'] == 1]['nsta'].mean()
    tw_code = 0 if d0_mean_nsta > d1_mean_nsta else 1
    id_code = 1 - tw_code
    
    with h5py.File(config["data"]["hdf5_path"], 'r') as f:
        valid_keys = set(f['data'].keys())
        
    events_df['eq_str'] = 'eew_' + events_df['EQ_ID'].astype(str)
    events_df = events_df[events_df['eq_str'].isin(valid_keys)]
    
    test_mask = (events_df['domain'] == id_code) & (events_df['year'] == 2023)
    test_keys = events_df[test_mask]['eq_str'].values
    domain_map = dict(zip(events_df['eq_str'], events_df['domain']))
    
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
    
    checkpoint_path = "output/checkpoints/model_2.pth"
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"Loaded checkpoint: {checkpoint_path}")
    else:
        print("Error: Checkpoint not found.")
        return

    model.eval()
    
    masks = [3.0, 5.0, 7.0, 10.0, 13.0, 15.0, 30.0]
    results_by_mask = {}
    
    for mask_sec in masks:
        # Recreate test dataset with correct mask_sec to dynamically mask waveforms & calculate correct metadata
        test_dataset = EEWEvalDataset(
            hdf5_path=config["data"]["hdf5_path"],
            event_keys=test_keys,
            domain_map=domain_map,
            max_stations=config["data"]["max_stations"],
            sampling_rate=config["data"]["sampling_rate"],
            meta_dim=config["model"]["meta_dim"],
            mask_sec=None if mask_sec == 30.0 else mask_sec # 30s is full waveform
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=config["training"]["batch_size"],
            shuffle=False,
            num_workers=0, # Disable multiprocessing to avoid HDF5 concurrency deadlocks on Windows
            collate_fn=dynamic_padding_collate,
            pin_memory=True
        )
        
        print(f"Running inference on mask {mask_sec}s...")
        all_preds = []
        all_targets = []
        
        for acc, meta, pga, domain in test_loader:
            acc, meta, pga = acc.to(device), meta.to(device), pga.to(device)
            
            pi_logits, mu, log_b, cls_logits = model(acc, meta)
            
            pi = torch.softmax(pi_logits, dim=-1)
            expected_mu = torch.sum(pi * mu, dim=-1) # (B, S)
            
            valid_mask = (pga != 0.0)
            all_preds.append(expected_mu[valid_mask].cpu().numpy())
            all_targets.append(pga[valid_mask].cpu().numpy())
            
        results_by_mask[mask_sec] = {
            'preds': np.concatenate(all_preds),
            'targets': np.concatenate(all_targets)
        }
        
        from sklearn.metrics import r2_score
        r2 = r2_score(results_by_mask[mask_sec]['targets'], results_by_mask[mask_sec]['preds'])
        print(f"  -> Evaluated {len(results_by_mask[mask_sec]['targets'])} station-event pairs. R2 Score: {r2:.4f}")

    output_dir = "output/evaluations/model_2"
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Generate Confusion Matrix Analysis
    intensity_score_dict = {
        "second": [],
        "exact_match_pct": [],
        "within_plus_minus_1_pct": [],
    }
    
    # Curves setup
    f1_fig, f1_ax = plt.subplots(figsize=(8.5, 5.8))
    prec_fig, prec_ax = plt.subplots(figsize=(8.5, 5.8))
    rec_fig, rec_ax = plt.subplots(figsize=(8.5, 5.8))
    
    score_curve_threshold = np.linspace(np.log10(0.025), np.log10(1.4), 100)
    target_value = np.log10(0.8) # MMI VI edge approx
    performance_by_sec = {}
    
    for mask_sec in masks:
        y_pred = results_by_mask[mask_sec]['preds']
        y_true = results_by_mask[mask_sec]['targets']
        
        pred_intensities = [pga_to_intensity(val) for val in y_pred]
        true_intensities = [pga_to_intensity(val) for val in y_true]
        
        exact_match = sum(p == t for p, t in zip(pred_intensities, true_intensities)) / len(y_pred)
        within_pm1 = fraction_within_plus_minus_one(pred_intensities, true_intensities)
        
        exact_pct = 100.0 * exact_match
        within_pct = 100.0 * within_pm1
        
        intensity_score_dict["second"].append(int(mask_sec))
        intensity_score_dict["exact_match_pct"].append(round(exact_pct, 2))
        intensity_score_dict["within_plus_minus_1_pct"].append(round(within_pct, 2))
        
        intensity_cm = confusion_matrix(true_intensities, pred_intensities, labels=mmi_labels)
        plot_intensity_confusion_matrix(intensity_cm, mask_sec, exact_pct, within_pct, output_dir)
        
        # Calculate precision, recall, f1 over threshold range
        performance_score = {
            "pga_threshold (m/s^2)": [],
            "accuracy": [],
            "precision": [],
            "recall": [],
            "F1": [],
        }
        
        for thresh in score_curve_threshold:
            pred_bin = np.where(y_pred > thresh, 1, 0)
            true_bin = np.where(y_true > thresh, 1, 0)
            
            matrix = confusion_matrix(true_bin, pred_bin, labels=[1, 0])
            accuracy = np.sum(np.diag(matrix)) / np.sum(matrix)
            
            tp, fn, fp = matrix[0][0], matrix[0][1], matrix[1][0]
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            performance_score["pga_threshold (m/s^2)"].append(np.round((10**thresh), 3))
            performance_score["accuracy"].append(accuracy)
            performance_score["precision"].append(precision)
            performance_score["recall"].append(recall)
            performance_score["F1"].append(f1)
            
        performance_by_sec[mask_sec] = performance_score
        
        # Plot curves
        x_vals = 100 * (10 ** score_curve_threshold) # convert to cm/s^2
        f1_ax.plot(x_vals, performance_score["F1"], label=f"{int(mask_sec)}s")
        prec_ax.plot(x_vals, performance_score["precision"], label=f"{int(mask_sec)}s")
        rec_ax.plot(x_vals, performance_score["recall"], label=f"{int(mask_sec)}s")
        
        # Save per-mask csv
        pd.DataFrame(performance_score).to_csv(
            os.path.join(output_dir, f"{int(mask_sec)}sec_confusion_matrix_table.csv"), index=False
        )
        
        # Plot single scatter plot for key masks (3s, 5s, 7s, 10s, 13s, 30s)
        if mask_sec in [3.0, 5.0, 7.0, 10.0, 13.0, 30.0]:
            plot_scatter_true_vs_predict_single(y_true, y_pred, mask_sec, output_dir)
            
    # Finalize Curves
    for ax, title, score_type in [(f1_ax, "F1-Score Curve", "F1"), 
                                  (prec_ax, "Precision Curve", "precision"), 
                                  (rec_ax, "Recall Curve", "recall")]:
        ax.set_xlabel(r"PGA threshold (${cm/s^2}$)", fontsize=13)
        ax.set_ylabel("Score", fontsize=13)
        ax.set_title(title, fontsize=16)
        ax.set_ylim(0, 1.1)
        ax.set_facecolor("white")
        ax.set_frame_on(True)
        for spine in ["top", "right"]:
            ax.spines[spine].set_visible(False)
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("black")
            ax.spines[spine].set_linewidth(1.1)
        ax.grid(alpha=0.25)
        ax.legend()
        add_mmi_top_axis(ax)
        
    f1_fig.savefig(os.path.join(output_dir, "F1_curve.png"), dpi=300)
    prec_fig.savefig(os.path.join(output_dir, "precision_curve.png"), dpi=300)
    rec_fig.savefig(os.path.join(output_dir, "recall_curve.png"), dpi=300)
    
    plt.close(f1_fig)
    plt.close(prec_fig)
    plt.close(rec_fig)
    
    # Save Intensity Table & Score Curve
    intensity_table = pd.DataFrame(intensity_score_dict)
    intensity_table.to_csv(os.path.join(output_dir, "intensity_table.csv"), index=False)
    
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(intensity_table["second"], intensity_table["exact_match_pct"], marker="o", label="exact match")
    ax.plot(intensity_table["second"], intensity_table["within_plus_minus_1_pct"], marker="s", label="within ±1 level")
    ax.set_xlabel("Warning time after first trigger (sec)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Intensity classification accuracy vs warning time")
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    ax.set_ylim(0, 102)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "intensity_score_curve.png"), dpi=300)
    plt.close(fig)
    
    # Save optimal forecast time (sec) combined curve
    target_idx = int(np.argmin(np.abs(score_curve_threshold - target_value)))
    optimal_sec = None
    best_f1 = -1.0
    for sec, perf in performance_by_sec.items():
        f1_at_target = perf["F1"][target_idx]
        if f1_at_target > best_f1:
            best_f1 = f1_at_target
            optimal_sec = sec
            
    if optimal_sec is not None:
        perf = performance_by_sec[optimal_sec]
        x_vals = 100 * (10 ** score_curve_threshold)
        
        combo_fig, combo_ax = plt.subplots(figsize=(8.5, 5.8))
        combo_ax.plot(x_vals, perf["precision"], linewidth=2.0, label="Precision")
        combo_ax.plot(x_vals, perf["recall"], linewidth=2.0, label="Recall")
        combo_ax.plot(x_vals, perf["F1"], linewidth=2.2, label="F1-score")
        
        combo_ax.set_xlabel(r"PGA threshold (${cm/s^2}$)", fontsize=13)
        combo_ax.set_ylabel("score", fontsize=13)
        combo_ax.set_ylim(0, 1.02)
        combo_ax.grid(alpha=0.25)
        combo_ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=True)
        combo_ax.set_title(
            f"Combined score curve (optimal forecast time = {optimal_sec} s)",
            fontsize=14,
        )
        add_mmi_top_axis(combo_ax)
        combo_fig.tight_layout()
        combo_fig.savefig(os.path.join(output_dir, "optimal_forecast_time_combined_curve.png"), dpi=300)
        plt.close(combo_fig)
        
        summary = pd.DataFrame([
            {
                "optimal_forecast_time_sec": optimal_sec,
                "target_threshold_m_s2": float(10 ** target_value),
                "target_threshold_cm_s2": float(100 * (10 ** target_value)),
                "precision_at_target": perf["precision"][target_idx],
                "recall_at_target": perf["recall"][target_idx],
                "f1_at_target": perf["F1"][target_idx],
            }
        ])
        summary.to_csv(os.path.join(output_dir, "optimal_forecast_time_summary.csv"), index=False)
        
    print(f"Paper style evaluation completed. All plots and metrics saved in {output_dir}")

if __name__ == "__main__":
    evaluate_paper_style()
