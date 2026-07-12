import torch
import torch.nn as nn
import torch.nn.functional as F

class MDNPhysicsInformedLoss(nn.Module):
    def __init__(self, num_components=3, lambda_underpred=2.0, lambda_pinn=0.5, lambda_mse=1.0):
        """
        MDN (Mixture Density Network) Physics-Informed Loss.
        Outputs a mixture of Laplace distributions for robust probabilistic PGA prediction.
        """
        super().__init__()
        self.num_components = num_components
        self.lambda_underpred = lambda_underpred
        self.lambda_pinn = lambda_pinn
        self.lambda_mse = lambda_mse

    def forward(self, pi_logits, mu, log_b, target, meta_input=None):
        """
        Args:
            pi_logits: (B, S, K) Logits for mixture weights.
            mu: (B, S, K) Means of the Laplace components.
            log_b: (B, S, K) Log-scales of the Laplace components.
            target: (B, S) Target log10 PGA.
            meta_input: (B, S, 10) Metadata input tensor (requires_grad=True).
        """
        B, S, K = mu.shape
        target = target.unsqueeze(-1).expand(B, S, K) # (B, S, K)

        # 1. MDN Laplace Negative Log-Likelihood
        # pi = softmax(pi_logits)
        log_pi = F.log_softmax(pi_logits, dim=-1) # (B, S, K)
        
        b = torch.exp(log_b)
        l1_dist = torch.abs(target - mu)
        
        # Log likelihood of each Laplace component: ln(1/(2b)) - |y - mu|/b
        # = -ln(2) - ln(b) - |y - mu|/b
        log_prob_comp = -torch.log(torch.tensor(2.0)) - log_b - (l1_dist / b)
        
        # Weighted log likelihood: log(pi * prob_comp) = log_pi + log_prob_comp
        weighted_log_prob = log_pi + log_prob_comp
        
        # LogSumExp across the K components
        log_prob_mix = torch.logsumexp(weighted_log_prob, dim=-1) # (B, S)
        nll_loss = torch.mean(-log_prob_mix)

        # 2. Asymmetric Under-prediction Penalty
        # We calculate the expected mu = sum(pi * mu)
        pi = torch.exp(log_pi)
        expected_mu = torch.sum(pi * mu, dim=-1) # (B, S)
        
        target_squeeze = target[:, :, 0] # (B, S)
        target_shifted = target_squeeze - target_squeeze.min()
        underpred_error = torch.relu(target_squeeze - expected_mu)
        underpred_loss = torch.mean(underpred_error * target_shifted) * self.lambda_underpred

        # 3. Soft-PINN Monotonicity Constraint
        pinn_loss = torch.tensor(0.0, device=mu.device)
        if self.lambda_pinn > 0.0 and meta_input is not None and meta_input.requires_grad:
            # Calculate gradients of expected_mu with respect to meta_input
            grad_meta = torch.autograd.grad(
                outputs=expected_mu.sum(),
                inputs=meta_input,
                create_graph=True,
                retain_graph=True,
                only_inputs=True
            )[0]
            
            # Index 7: event_mag. PGA should INCREASE with mag. d(PGA)/d(mag) > 0
            d_mu_d_mag = grad_meta[:, :, 7]
            penalty_mag = torch.relu(-d_mu_d_mag) 
            
            # Index 9: epdis. PGA should DECREASE with distance. d(PGA)/d(epdis) < 0
            d_mu_d_epdis = grad_meta[:, :, 9]
            penalty_epdis = torch.relu(d_mu_d_epdis) 
            
            # Index 3: vs30. PGA should DECREASE with vs30 (stiffer soil = less amplification). d(PGA)/d(vs30) < 0
            d_mu_d_vs30 = grad_meta[:, :, 3]
            penalty_vs30 = torch.relu(d_mu_d_vs30)
            
            pinn_loss = torch.mean(penalty_mag + penalty_epdis + penalty_vs30) * self.lambda_pinn

        # 4. Direct MSE Constraint on Expected Mean
        mse_loss = F.mse_loss(expected_mu, target_squeeze) * self.lambda_mse

        total_loss = nll_loss + underpred_loss + pinn_loss + mse_loss
        
        return total_loss, {
            "nll_loss": nll_loss.item(),
            "underpred_loss": underpred_loss.item(),
            "pinn_loss": pinn_loss.item() if isinstance(pinn_loss, torch.Tensor) else pinn_loss,
            "mse_loss": mse_loss.item()
        }


class ClassificationLoss(nn.Module):
    def __init__(self, pos_weight=None):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    def forward(self, pred_logits, target_labels):
        return self.bce(pred_logits, target_labels)
