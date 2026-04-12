"""
Physics-Informed LSTM Autoencoder v3

Improved over v2:
- True LSTM encoder + decoder (sequences, not point-in-time rows)
- Temporal attention over LSTM hidden states
- Orthogonal weight init + forget-gate bias trick
- Physics constraints log-scaled for numerical stability
- Physics warm-up annealing (starts at 0, ramps to physics_weight)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Tuple

MU_EARTH = 3.986004418e14   # m^3/s^2
R_EARTH  = 6.371e6          # m
EPS      = 1e-8


# ── Attention ────────────────────────────────────────────────────────────────
class TemporalAttention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.scale  = hidden_dim ** 0.5
        self.query  = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.key    = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.value  = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: (B, T, hidden)
        Q       = self.query(h)
        K       = self.key(h)
        V       = self.value(h)
        scores  = torch.bmm(Q, K.transpose(1, 2)) / self.scale
        weights = torch.softmax(scores, dim=-1)
        return torch.bmm(weights, V)   # (B, T, hidden)


# ── Encoder ──────────────────────────────────────────────────────────────────
class LSTMEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim, num_layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = input_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.attn      = TemporalAttention(hidden_dim)
        self.norm      = nn.LayerNorm(hidden_dim)
        self.fc_latent = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x must be 3D: (B, T, F)
        out, _ = self.lstm(x)
        out     = self.norm(out)
        context = self.attn(out)
        pooled  = context.mean(dim=1)
        return self.fc_latent(pooled)


# ── Decoder ──────────────────────────────────────────────────────────────────
class LSTMDecoder(nn.Module):
    def __init__(self, latent_dim, hidden_dim, output_dim, seq_len, num_layers, dropout):
        super().__init__()
        self.seq_len = seq_len
        self.fc_init = nn.Linear(latent_dim, hidden_dim)
        self.lstm = nn.LSTM(
            input_size  = hidden_dim,
            hidden_size = hidden_dim,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout if num_layers > 1 else 0.0,
        )
        self.norm   = nn.LayerNorm(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        init   = self.fc_init(z).unsqueeze(1).expand(-1, self.seq_len, -1)
        out, _ = self.lstm(init)
        out    = self.norm(out)
        return self.fc_out(out)   # (B, T, output_dim)


# ── Physics constraints ──────────────────────────────────────────────────────
class OrbitalPhysics(nn.Module):
    """
    TLE feature order (must match dataset.py):
        0  inclination   (deg)
        1  raan          (deg)
        2  eccentricity  (0-1)
        3  arg_perigee   (deg)
        4  mean_anomaly  (deg)
        5  mean_motion   (rev/day)
    """
    def forward(self, x_norm, recon_norm, scaler) -> Tuple[torch.Tensor, Dict]:
        mean = torch.tensor(scaler.mean_,  dtype=x_norm.dtype, device=x_norm.device)
        std  = torch.tensor(scaler.scale_, dtype=x_norm.dtype, device=x_norm.device)

        x     = x_norm     * std + mean
        recon = recon_norm * std + mean

        ecc = recon[..., 2].clamp(0.0, 1.0 - EPS)
        mm  = recon[..., 5].clamp(min=EPS)

        n      = mm * 2 * np.pi / 86400.0
        a      = (MU_EARTH / (n ** 2 + EPS)) ** (1.0 / 3.0)

        n_orig = x[..., 5].clamp(min=EPS) * 2 * np.pi / 86400.0
        a_orig = (MU_EARTH / (n_orig ** 2 + EPS)) ** (1.0 / 3.0)

        kepler_loss = F.mse_loss(torch.log1p(a / 1e6), torch.log1p(a_orig / 1e6))
        ecc_loss    = (F.relu(-ecc) + F.relu(ecc - 1.0 + EPS)).mean()
        alt_loss    = F.relu(200.0 - (a - R_EARTH) / 1000.0).mean()
        energy_loss = F.mse_loss(
            -MU_EARTH / (2 * a + EPS) / 1e6,
            -MU_EARTH / (2 * a_orig + EPS) / 1e6
        )
        h      = torch.sqrt((MU_EARTH * a      * (1 - ecc ** 2)).clamp(min=EPS))
        h_orig = torch.sqrt((MU_EARTH * a_orig * (1 - x[..., 2].clamp(0, 1 - EPS) ** 2)).clamp(min=EPS))
        angmom_loss = F.mse_loss(torch.log1p(h / 1e6), torch.log1p(h_orig / 1e6))

        components = {
            'kepler'          : kepler_loss,
            'eccentricity'    : ecc_loss,
            'energy'          : energy_loss,
            'angular_momentum': angmom_loss,
            'altitude'        : alt_loss,
        }
        total = (1.0 * kepler_loss + 2.0 * ecc_loss +
                 0.5 * energy_loss + 0.5 * angmom_loss + 2.0 * alt_loss)
        return total, components


# ── Full model ───────────────────────────────────────────────────────────────
class PhysicsInformedLSTMAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim      : int   = 6,
        hidden_dim     : int   = 128,
        latent_dim     : int   = 32,
        num_layers     : int   = 2,
        dropout        : float = 0.2,
        seq_len        : int   = 10,
        physics_weight : float = 0.05,
    ):
        super().__init__()
        self.seq_len        = seq_len
        self.physics_weight = physics_weight

        self.encoder = LSTMEncoder(input_dim, hidden_dim, latent_dim, num_layers, dropout)
        self.decoder = LSTMDecoder(latent_dim, hidden_dim, input_dim, seq_len, num_layers, dropout)
        self.physics = OrbitalPhysics()

        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(p)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(p)
            elif 'bias' in name:
                nn.init.zeros_(p)
                n = p.shape[0]
                if n % 4 == 0:
                    p.data[n // 4 : n // 2].fill_(1.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z     = self.encoder(x)
        recon = self.decoder(z)
        return recon, z

    def compute_loss(self, x, recon, scaler, epoch=0, max_epochs=60):
        recon_loss = F.mse_loss(recon, x)

        try:
            phys_loss, phys_components = self.physics(x, recon, scaler)
        except Exception:
            phys_loss = torch.tensor(0.0, device=x.device)
            phys_components = {k: torch.tensor(0.0, device=x.device)
                               for k in ['kepler', 'eccentricity', 'energy',
                                         'angular_momentum', 'altitude']}

        warmup = min(epoch / max(1, int(0.3 * max_epochs)), 1.0)
        total  = recon_loss + self.physics_weight * warmup * phys_loss
        return total, recon_loss, phys_loss, phys_components


# ── Anomaly scorer ───────────────────────────────────────────────────────────
class AnomalyScorer:
    def __init__(self, model: PhysicsInformedLSTMAutoencoder, threshold_percentile=95):
        self.model = model
        self.pct   = threshold_percentile
        self.recon_threshold = None
        self.phys_threshold  = None

    @torch.no_grad()
    def _score(self, x, scaler):
        self.model.eval()
        recon, _ = self.model(x)
        recon_err = ((recon - x) ** 2).mean(dim=-1).mean(dim=-1)
        phys_loss, _ = self.model.physics(x, recon, scaler)
        return recon_err, phys_loss.expand(x.shape[0])

    def fit_thresholds(self, dataloader, scaler):
        device = next(self.model.parameters()).device
        rs, ps = [], []
        for batch in dataloader:
            x = batch[0].to(device)
            r, p = self._score(x, scaler)
            rs.append(r.cpu())
            ps.append(p.cpu())
        self.recon_threshold = float(np.percentile(torch.cat(rs).numpy(), self.pct))
        self.phys_threshold  = float(np.percentile(torch.cat(ps).numpy(), self.pct))
        return self.recon_threshold, self.phys_threshold