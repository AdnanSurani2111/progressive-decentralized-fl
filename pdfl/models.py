# pdfl/models.py — the two lightweight regressors used in the paper.
import torch
import torch.nn as nn


class MLPRegressor(nn.Module):
    """Paper §3.4.1: 4 → h1 (ReLU) → h2 (ReLU) → 1 (linear).
    Defaults 64/32; h1/h2 are tunable by Phase-1 HPO."""

    def __init__(self, input_dim: int = 4, h1: int = 64, h2: int = 32,
                 dropout: float = 0.0):
        super().__init__()
        layers = [nn.Linear(input_dim, h1), nn.ReLU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers += [nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class MiniTabTransformerRegressor(nn.Module):
    """Paper §3.4.2, implemented as described:

    1. Per-feature embedding — each of the d continuous features is projected
       to its own embed_dim token (so self-attention operates over d tokens,
       not a single fused token, and can actually model inter-feature
       dependencies).
    2. 2 Transformer encoder layers, 4 heads.
    3. Mean pooling over the feature tokens.
    4. Linear regression head.

    Every feature is its own token, so self-attention acts across the d
    features (one d x d attention map per head).
    """

    def __init__(self, input_dim: int = 4, embed_dim: int = 32,
                 num_heads: int = 4, depth: int = 2, dropout: float = 0.1):
        super().__init__()
        self.input_dim = input_dim
        # one (weight, bias) pair per feature: e_i = w_i * x_i + b_i
        self.feature_weight = nn.Parameter(torch.randn(input_dim, embed_dim) * 0.02)
        self.feature_bias   = nn.Parameter(torch.zeros(input_dim, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=depth)
        self.head    = nn.Linear(embed_dim, 1)

    def forward(self, x):                       # x: (B, d)
        tokens = x.unsqueeze(-1) * self.feature_weight + self.feature_bias  # (B, d, E)
        z = self.encoder(tokens)                # (B, d, E)
        z = z.mean(dim=1)                       # column aggregation (mean pool)
        return self.head(z)


import json
import os


_HPO_CACHE = {}


def load_hpo_params(model_name: str) -> dict:
    """Best Phase-1 HPO hyperparameters (written by hpo.py), if present.
    Architecture params (arch_*) go to the model constructor; opt_* to the
    optimizer. Returns {} when HPO has not been run."""
    from . import config
    path = os.path.join(config.HPO_DIR, f"hpo_best_{model_name.lower()}.json")
    if path not in _HPO_CACHE:
        _HPO_CACHE[path] = {}
        if os.path.exists(path):
            with open(path) as f:
                _HPO_CACHE[path] = json.load(f)
    return dict(_HPO_CACHE[path])


def build_model(model_name: str, input_dim: int = None) -> nn.Module:
    from . import config
    if input_dim is None:                 # 4 (controlled) or 10 (NLR) inputs
        input_dim = len(config.FEATURES)
    name = model_name.lower()
    hp = load_hpo_params(name)
    arch = {k[5:]: v for k, v in hp.items() if k.startswith("arch_")}
    if name == "mlp":
        return MLPRegressor(input_dim, **arch)
    if name in ("minitab", "minitabtransformer"):
        return MiniTabTransformerRegressor(input_dim, **arch)
    raise ValueError(f"Unknown model: {model_name}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
