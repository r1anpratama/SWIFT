import torch
import torch.nn as nn
from .cnn_extractor import MultiScaleCNNEncoder
from .transformer import EnhancedSetTransformer

class SwiftE4v2(nn.Module):
    def __init__(
        self, 
        in_channels=3, 
        cnn_out_dim=128, 
        meta_dim=10, 
        meta_emb_dim=64,
        d_model=256, 
        num_heads=8, 
        num_layers=3, 
        num_inducing=16,
        num_mix_components=3
    ):
        """
        SWIFT E4-v2 Model for Earthquake Early Warning.
        Integrates MultiScale 1D CNN for waveforms and Enhanced Set Transformer for spatial aggregation.
        Outputs parameters for a Mixture Density Network (MDN) and a Binary Classifier.
        """
        super().__init__()
        
        self.cnn_encoder = MultiScaleCNNEncoder(in_channels=in_channels, out_dim=cnn_out_dim)
        
        self.meta_encoder = nn.Sequential(
            nn.Linear(meta_dim, meta_emb_dim),
            nn.LayerNorm(meta_emb_dim),
            nn.SiLU()
        )
        
        # Projection to match Transformer d_model
        self.feature_proj = nn.Linear(cnn_out_dim + meta_emb_dim, d_model)
        
        self.transformer = EnhancedSetTransformer(
            d_model=d_model, 
            num_heads=num_heads, 
            num_layers=num_layers, 
            num_inducing=num_inducing
        )
        
        # --- Heads ---
        # 1. MDN Regression Head (Probabilistic PGA)
        # Outputs: mixture weights (pi), means (mu), and log-scales (log_b)
        self.mdn_pi = nn.Linear(d_model, num_mix_components)
        self.mdn_mu = nn.Linear(d_model, num_mix_components)
        self.mdn_log_b = nn.Linear(d_model, num_mix_components)
        
        # 2. Classification Head (MMI > 5)
        self.classifier = nn.Linear(d_model, 1)

    def forward(self, acc, meta, mask=None):
        """
        Args:
            acc: (B, S, C, L) 3-component acceleration
            meta: (B, S, meta_dim) 10-dimensional metadata
            mask: (B, S) boolean mask where False means padding station
        Returns:
            pi_logits: (B, S, K)
            mu: (B, S, K)
            log_b: (B, S, K)
            cls_logits: (B, S)
        """
        # 1. Extract Waveform Features
        cnn_feat = self.cnn_encoder(acc) # (B, S, cnn_out_dim)
        
        # 2. Encode Metadata
        meta_feat = self.meta_encoder(meta) # (B, S, meta_emb_dim)
        
        # 3. Concatenate and Project
        combined = torch.cat([cnn_feat, meta_feat], dim=-1)
        x = self.feature_proj(combined) # (B, S, d_model)
        
        # Format mask for Transformer: (B, 1, 1, S)
        attn_mask = None
        if mask is not None:
            attn_mask = mask.unsqueeze(1).unsqueeze(2)
            
        # 4. Spatial Aggregation
        # Output shape is identical to input: (B, S, d_model)
        out = self.transformer(x, mask=attn_mask, spatial_bias=None)
        
        # 5. Output Heads
        pi_logits = self.mdn_pi(out)
        mu = self.mdn_mu(out)
        log_b = self.mdn_log_b(out)
        
        cls_logits = self.classifier(out).squeeze(-1) # (B, S)
        
        return pi_logits, mu, log_b, cls_logits
