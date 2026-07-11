import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class SwiGLU(nn.Module):
    def __init__(self, in_features, hidden_features):
        super().__init__()
        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(in_features, hidden_features)
        self.w3 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        # SwiGLU(x) = (w1(x) * sigmoid(w1(x))) * w2(x)
        x1 = self.w1(x)
        x2 = self.w2(x)
        hidden = F.silu(x1) * x2
        return self.w3(hidden)

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.num_heads = num_heads
        self.d_model = d_model
        assert d_model % num_heads == 0
        
        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, d_model)
        
    def forward(self, q, k, v, mask=None, spatial_bias=None):
        B, n_q, d = q.shape
        B, n_k, _ = k.shape
        
        h = self.num_heads
        d_k = d // h
        
        q_ = self.q(q).view(B, n_q, h, d_k).transpose(1, 2)
        k_ = self.k(k).view(B, n_k, h, d_k).transpose(1, 2)
        v_ = self.v(v).view(B, n_k, h, d_k).transpose(1, 2)
        
        scores = torch.matmul(q_, k_.transpose(-2, -1)) / math.sqrt(d_k)
        
        if spatial_bias is not None:
            # spatial_bias shape: (B, 1, n_q, n_k) or (B, h, n_q, n_k)
            scores = scores + spatial_bias
            
        if mask is not None:
            # mask shape: (B, 1, 1, n_k)
            scores = scores.masked_fill(mask == 0, -1e9)
            
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_)
        
        out = out.transpose(1, 2).contiguous().view(B, n_q, d)
        return self.out(out)

class ISAB(nn.Module):
    """
    Induced Set Attention Block.
    Uses M inducing points to reduce attention complexity from O(N^2) to O(N M).
    This prevents overfitting to dense networks (like Taiwan N=40) and helps generalize to sparse (Indonesia N=8).
    """
    def __init__(self, d_model, num_heads, num_inducing=16):
        super().__init__()
        self.I = nn.Parameter(torch.Tensor(1, num_inducing, d_model))
        nn.init.xavier_uniform_(self.I)
        
        self.mha_1 = MultiHeadAttention(d_model, num_heads)
        self.norm_1 = nn.LayerNorm(d_model)
        self.ffn_1 = SwiGLU(d_model, d_model * 4)
        self.norm_ffn_1 = nn.LayerNorm(d_model)
        
        self.mha_2 = MultiHeadAttention(d_model, num_heads)
        self.norm_2 = nn.LayerNorm(d_model)
        self.ffn_2 = SwiGLU(d_model, d_model * 4)
        self.norm_ffn_2 = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None, spatial_bias=None):
        B, N, D = x.shape
        I_b = self.I.repeat(B, 1, 1)
        
        # Step 1: Inducing points attend to input set X
        H = self.mha_1(I_b, x, x, mask=mask) # (B, M, D)
        H = self.norm_1(I_b + H)
        H = self.norm_ffn_1(H + self.ffn_1(H))
        
        # Step 2: Input set X attends to updated inducing points H
        # Spatial bias isn't trivially applied between N and M, so we omit it here 
        # or it can be applied if spatial_bias maps (N, M). We'll keep it None for I-attention.
        out = self.mha_2(x, H, H) # (B, N, D)
        out = self.norm_2(x + out)
        out = self.norm_ffn_2(out + self.ffn_2(out))
        
        return out

class EnhancedSetTransformer(nn.Module):
    def __init__(self, d_model=256, num_heads=8, num_layers=3, num_inducing=16):
        super().__init__()
        self.layers = nn.ModuleList([
            ISAB(d_model, num_heads, num_inducing) for _ in range(num_layers)
        ])
        
    def forward(self, x, mask=None, spatial_bias=None):
        for layer in self.layers:
            x = layer(x, mask=mask, spatial_bias=spatial_bias)
        return x
