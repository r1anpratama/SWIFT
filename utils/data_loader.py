import torch
from torch.utils.data import Dataset
import h5py
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional

class EEWDataset(Dataset):
    def __init__(
        self,
        hdf5_path: str,
        event_keys: List[str],
        domain_map: Dict[str, int],
        is_training: bool = False,
        max_stations: int = 50,
        sampling_rate: int = 100,
        meta_dim: int = 15,
        synthetic_sparse: bool = False,
        mask_sec: Optional[float] = None
    ):
        self.hdf5_path = hdf5_path
        self.event_keys = event_keys
        self.domain_map = domain_map
        self.is_training = is_training
        self.max_stations = max_stations
        self.sampling_rate = sampling_rate
        self.meta_dim = meta_dim
        self.synthetic_sparse = synthetic_sparse or is_training
        self.mask_sec = mask_sec

        # Load event metadata for fast lookup (magnitude, depth, lat, lon)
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
        domain_label = self.domain_map.get(ev_id, 0) # 0: Indonesia, 1: Taiwan
        
        eq_id_int = int(ev_id.split("_")[1]) if "_" in ev_id else int(ev_id)
        meta_row = self.event_metadata_dict.get(eq_id_int, {})
        Mw = float(meta_row.get("magnitude", 5.0) or 5.0)
        
        with h5py.File(self.hdf5_path, "r") as f:
            ed = f["data"][ev_id]
            n_sta = ed["acc_traces"].shape[0]
            take_n = min(n_sta, self.max_stations)

            indices = np.arange(take_n)
            
            # Synthetic Sparsification logic: Simulate Indonesia's sparsity during TW pre-training
            if self.synthetic_sparse and domain_label == 1 and take_n > 8:
                target_s = np.random.choice([8, 12, 16, 25])
                if take_n > target_s:
                    indices = np.sort(np.random.choice(take_n, target_s, replace=False))
                    take_n = target_s

            acc = ed["acc_traces"][indices].astype(np.float32)
            vel = ed["vel_traces"][indices].astype(np.float32)
            dis = ed["dis_traces"][indices].astype(np.float32)
            target_pga = ed["pga"][indices].astype(np.float32)
            vs30 = ed["Vs30"][indices].astype(np.float32)
            coords = ed["station_location"][indices].astype(np.float32) # [lat, lon, elev]
            
            p_picks = ed["p_picks"][indices].astype(np.float32) if "p_picks" in ed else np.zeros(take_n, dtype=np.float32)

            # --- Dynamic Time-Masking & Blinding ---
            current_mask_sec = self.mask_sec
            if self.is_training and self.mask_sec is None:
                # Random mask between 3.0s and 15.0s during training
                current_mask_sec = np.random.uniform(3.0, 15.0)
                
            blind_mask = np.zeros(take_n, dtype=bool)
            if current_mask_sec is not None:
                first_p_pick = np.min(p_picks)
                cutoff_index = int(first_p_pick + (current_mask_sec * self.sampling_rate))
                
                if cutoff_index < acc.shape[1]:
                    acc[:, cutoff_index:, :] = 0.0
                    vel[:, cutoff_index:, :] = 0.0
                    dis[:, cutoff_index:, :] = 0.0
                    
                blind_mask = p_picks > cutoff_index
                acc[blind_mask, :, :] = 0.0
                vel[blind_mask, :, :] = 0.0
                dis[blind_mask, :, :] = 0.0
            # ---------------------------------------
            
            # Feature engineering (Dynamic Extraction of EEW parameters)
            dt = 1.0 / self.sampling_rate
            
            ev_lat = float(meta_row.get("event_lat", meta_row.get("lat", 0)))
            ev_lon = float(meta_row.get("event_lon", meta_row.get("lon", 0)))
            depth = float(meta_row.get("depth", 10.0))

            # Pd (Peak displacement)
            Pd = np.max(np.abs(dis), axis=(1, 2))
            
            # CVAV (Cumulative Absolute Velocity)
            vel_mag = np.linalg.norm(vel, axis=2)
            CVAV = np.sum(vel_mag, axis=1) * dt
            
            # Tp (Predominant Period)
            dis_mag = np.linalg.norm(dis, axis=2)
            sum_dis_sq = np.sum(dis_mag ** 2, axis=1)
            sum_vel_sq = np.sum(vel_mag ** 2, axis=1)
            Tp = 2 * np.pi * np.sqrt(sum_dis_sq / (sum_vel_sq + 1e-8))
            
            # lowfreq_acc (Acceleration Predominant Period)
            acc_mag = np.linalg.norm(acc, axis=2)
            sum_acc_sq = np.sum(acc_mag ** 2, axis=1)
            lowfreq_acc = 2 * np.pi * np.sqrt(sum_vel_sq / (sum_acc_sq + 1e-8))

            Pd_log = np.log10(Pd + 1e-8)
            CVAV_log = np.log10(CVAV + 1e-8)
            
            # Broadcast event parameters
            event_mag = np.full(take_n, Mw, dtype=np.float32)
            event_depth = np.full(take_n, depth, dtype=np.float32)
            
            # Approximate Epicentral Distance (Haversine formula in km)
            lon1, lat1 = np.radians(coords[:, 1]), np.radians(coords[:, 0])
            lon2, lat2 = np.radians(ev_lon), np.radians(ev_lat)
            dlon = lon2 - lon1
            dlat = lat2 - lat1
            a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
            c = 2 * np.arcsin(np.sqrt(a))
            epdis = (6371.0 * c).astype(np.float32)
            
            # Synthetic features
            vs30_log = np.log10(vs30 + 1e-8)
            epdis_log = np.log10(epdis + 1e-8)
            
            # Calculate SNR BEFORE normalization
            noise_var = np.var(acc[:, :100, :], axis=(1,2)) + 1e-8
            signal_var = np.var(acc, axis=(1,2)) + 1e-8
            snr_db = 10 * np.log10(signal_var / noise_var).astype(np.float32)
            
            # Per-station waveform normalization
            max_amp = np.max(np.abs(acc), axis=(1, 2), keepdims=True) + 1e-10
            
            # Arias Intensity from ORIGINAL acceleration
            AI = (np.pi / (2 * 980.665)) * np.sum(acc_mag ** 2, axis=1) * dt
            AI_log = np.log10(AI + 1e-10)
            
            acc = acc / max_amp
            log_max_amp = np.log10(max_amp.reshape(-1))
            
            # Simple GMPE prior
            R_rup = np.sqrt(epdis**2 + depth**2)
            gmpe_pred = (0.4 * (Mw - 6.0) - 1.3 * np.log10(np.sqrt(R_rup**2 + 5.0**2)) + 0.3 * np.log10(vs30 + 1e-8) / np.log10(760.0) + 2.0).astype(np.float32)
            
            # Blind metadata for stations whose P-wave hasn't arrived
            if current_mask_sec is not None:
                # Features that shouldn't be known if station is blind:
                # Pd_log, CVAV_log, Tp, lowfreq_acc, log_max_amp, AI_log, snr_db
                Pd_log[blind_mask] = 0.0
                CVAV_log[blind_mask] = 0.0
                Tp[blind_mask] = 0.0
                lowfreq_acc[blind_mask] = 0.0
                log_max_amp[blind_mask] = 0.0
                AI_log[blind_mask] = 0.0
                snr_db[blind_mask] = 0.0
            
            # Build metadata matrix (15 features):
            # [lat, lon, elev, vs30_log, Pd_log, CVAV_log, Tp, lowfreq_acc, event_mag, event_depth, epdis_log, log_max_amp, AI_log, gmpe_pred, snr_db]
            meta = np.column_stack([
                coords, vs30_log, Pd_log, CVAV_log, Tp, lowfreq_acc, event_mag, event_depth, epdis_log, log_max_amp, AI_log, gmpe_pred, snr_db
            ])
            
            # Slice to requested meta_dim
            if self.meta_dim < meta.shape[1]:
                meta = meta[:, :self.meta_dim]
                
            # Permute acc to (Channels, Sequence_Length)
            acc = np.transpose(acc, (0, 2, 1))

        # Convert to PyTorch tensors
        acc_t = torch.tensor(acc)
        meta_t = torch.tensor(meta)
        pga_t = torch.tensor(target_pga)
        
        return acc_t, meta_t, pga_t, domain_label


def dynamic_padding_collate(batch):
    """Pad stations within a batch to uniform size (S_max)"""
    max_s = max(item[0].shape[0] for item in batch)
    meta_dim = batch[0][1].shape[1]

    b_acc, b_meta, b_pga, b_dom = [], [], [], []
    for acc, meta, pga, dom in batch:
        n = acc.shape[0]
        # Pad with zeros up to max_s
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

def get_dataloaders(hdf5_path, batch_size=32, num_workers=4):
    """
    Utility function to build train/val DataLoaders.
    Handles domain separation based on metadata.
    """
    import pandas as pd
    from torch.utils.data import DataLoader, Subset
    from sklearn.model_selection import train_test_split
    
    events_df = pd.read_hdf(hdf5_path, key='metadata/event_metadata')
    
    # Identify Domains
    d0_mean_nsta = events_df[events_df['domain'] == 0]['nsta'].mean()
    d1_mean_nsta = events_df[events_df['domain'] == 1]['nsta'].mean()
    tw_code = 0 if d0_mean_nsta > d1_mean_nsta else 1
    id_code = 1 - tw_code
    
    import h5py
    with h5py.File(hdf5_path, 'r') as f:
        valid_keys = set(f['data'].keys())
        
    events_df['eq_str'] = 'eew_' + events_df['EQ_ID'].astype(str)
    events_df = events_df[events_df['eq_str'].isin(valid_keys)]
    
    # 1. Extract Test Set: Indonesia AND Year 2023
    test_mask = (events_df['domain'] == id_code) & (events_df['year'] == 2023)
    test_keys = events_df[test_mask]['eq_str'].values
    
    # 2. Extract Remaining for Train/Val
    remaining_df = events_df[~test_mask]
    
    domain_map = dict(zip(events_df['eq_str'], events_df['domain']))
    
    # 3. Split remaining 80% Train, 20% Val
    train_keys, val_keys = train_test_split(
        remaining_df['eq_str'].values, 
        test_size=0.2, 
        stratify=remaining_df['domain'], 
        random_state=42
    )
    
    # 4. Extract Phase 2 Subset: Indonesia only (from remaining)
    phase2_df = remaining_df[remaining_df['domain'] == id_code]
    p2_train_keys, p2_val_keys = train_test_split(
        phase2_df['eq_str'].values, 
        test_size=0.2, 
        random_state=42
    )
    
    train_dataset = EEWDataset(
        hdf5_path=hdf5_path,
        event_keys=train_keys,
        domain_map=domain_map,
        is_training=True,
        synthetic_sparse=True,
        meta_dim=15
    )
    
    val_dataset = EEWDataset(
        hdf5_path=hdf5_path,
        event_keys=val_keys,
        domain_map=domain_map,
        is_training=False,
        synthetic_sparse=False,
        meta_dim=15
    )
    
    test_dataset = EEWDataset(
        hdf5_path=hdf5_path,
        event_keys=test_keys,
        domain_map=domain_map,
        is_training=False,
        synthetic_sparse=False, # True sparsity for test set
        meta_dim=15
    )
    
    p2_train_dataset = EEWDataset(
        hdf5_path=hdf5_path,
        event_keys=p2_train_keys,
        domain_map=domain_map,
        is_training=True,
        synthetic_sparse=False, # Phase 2 uses actual sparsity
        meta_dim=15
    )
    
    p2_val_dataset = EEWDataset(
        hdf5_path=hdf5_path,
        event_keys=p2_val_keys,
        domain_map=domain_map,
        is_training=False,
        synthetic_sparse=False,
        meta_dim=15
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=dynamic_padding_collate,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=dynamic_padding_collate,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=dynamic_padding_collate,
        pin_memory=True
    )
    
    p2_train_loader = DataLoader(
        p2_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=dynamic_padding_collate,
        pin_memory=True
    )
    
    p2_val_loader = DataLoader(
        p2_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=dynamic_padding_collate,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader, p2_train_loader, p2_val_loader
