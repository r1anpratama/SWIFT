import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiScaleCNNEncoder(nn.Module):
    def __init__(self, in_channels=3, out_dim=128):
        """
        Extracts temporal features from 3-component acceleration waveforms.
        Uses multi-scale 1D convolutions (kernels 7, 15, 31) to capture 
        different frequency bands of the seismic wave.
        """
        super().__init__()
        
        # Parallel convolutions for different frequency scales
        self.conv_k7 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.MaxPool1d(2)
        )
        self.conv_k15 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=15, stride=2, padding=7),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.MaxPool1d(2)
        )
        self.conv_k31 = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=31, stride=2, padding=15),
            nn.BatchNorm1d(32),
            nn.SiLU(),
            nn.MaxPool1d(2)
        )
        
        # Merge the 3 scales (32 * 3 = 96 channels)
        # Sequence length reduces significantly. Original: 3000 -> 1500 -> 750
        self.merged_conv = nn.Sequential(
            nn.Conv1d(96, 128, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.MaxPool1d(2),
            
            nn.Conv1d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.AdaptiveAvgPool1d(1) # Global Average Pooling to (B*S, 256, 1)
        )
        
        self.fc = nn.Sequential(
            nn.Linear(256, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU()
        )

    def forward(self, x):
        """
        Args:
            x: (B, S, C, L) where C=3, L=3000
        Returns:
            features: (B, S, out_dim)
        """
        B, S, C, L = x.shape
        x = x.view(B * S, C, L)
        
        # Multi-scale feature extraction
        out_k7 = self.conv_k7(x)
        out_k15 = self.conv_k15(x)
        out_k31 = self.conv_k31(x)
        
        # Concatenate along channel dimension
        out = torch.cat([out_k7, out_k15, out_k31], dim=1) # (B*S, 96, L/4)
        
        # Deep extraction
        out = self.merged_conv(out) # (B*S, 256, 1)
        out = out.squeeze(-1) # (B*S, 256)
        
        # Project
        out = self.fc(out) # (B*S, out_dim)
        
        return out.view(B, S, -1)
