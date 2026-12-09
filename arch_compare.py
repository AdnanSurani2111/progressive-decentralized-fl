"""arch_compare.py - parameter counts of MiniTab vs reference tabular Transformers
built with the same per-feature numerical tokenizer (4 numerical inputs).
Writes results/tables/arch_compare.csv"""
import os, torch, torch.nn as nn, pandas as pd
from pdfl import config
from pdfl.models import MiniTabTransformerRegressor, build_model, count_params

class ReGLUFFN(nn.Module):
    def __init__(s, d, h):
        super().__init__(); s.l1 = nn.Linear(d, 2 * h); s.l2 = nn.Linear(h, d)
    def forward(s, x):
        a, b = s.l1(x).chunk(2, -1); return s.l2(a * torch.relu(b))

class FTBlock(nn.Module):
    def __init__(s, d, heads, h):
        super().__init__(); s.n1 = nn.LayerNorm(d); s.att = nn.MultiheadAttention(d, heads, batch_first=True)
        s.n2 = nn.LayerNorm(d); s.ffn = ReGLUFFN(d, h)
    def forward(s, x):
        y = s.n1(x); x = x + s.att(y, y, y)[0]; return x + s.ffn(s.n2(x))

class FTTransformer(nn.Module):
    """FT-Transformer default configuration (Gorishniy et al., 2021):
    d_token 192, 3 blocks, 8 heads, ReGLU FFN with hidden size 4/3 d, PreNorm, [CLS] token."""
    def __init__(s, n=4, d=192, L=3, heads=8):
        super().__init__()
        s.w = nn.Parameter(torch.randn(n, d)); s.b = nn.Parameter(torch.zeros(n, d))
        s.cls = nn.Parameter(torch.zeros(1, 1, d))
        s.blocks = nn.Sequential(*[FTBlock(d, heads, int(d * 4 / 3)) for _ in range(L)])
        s.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))
    def forward(s, x):
        t = x.unsqueeze(-1) * s.w + s.b
        t = torch.cat([s.cls.expand(len(x), -1, -1), t], 1)
        return s.head(s.blocks(t)[:, 0])

class TabTransformerSized(nn.Module):
    """Encoder and head sized as TabTransformer (Huang et al., 2020): d 32, 6 layers,
    8 heads, MLP head with hidden sizes 4l and 2l on the flattened tokens (l = 4*32)."""
    def __init__(s, n=4, d=32):
        super().__init__()
        s.w = nn.Parameter(torch.randn(n, d)); s.b = nn.Parameter(torch.zeros(n, d))
        layer = nn.TransformerEncoderLayer(d, 8, 4 * d, batch_first=True)
        s.enc = nn.TransformerEncoder(layer, 6); l = n * d
        s.head = nn.Sequential(nn.Linear(l, 4 * l), nn.ReLU(), nn.Linear(4 * l, 2 * l), nn.ReLU(), nn.Linear(2 * l, 1))
    def forward(s, x):
        t = x.unsqueeze(-1) * s.w + s.b
        return s.head(s.enc(t).flatten(1))

rows = []
for name, m, L, H, D, head, pool in [
    ("FT-Transformer (default)", FTTransformer(), 3, 8, 192, "LayerNorm, ReLU, linear", "[CLS] token"),
    ("TabTransformer-sized", TabTransformerSized(), 6, 8, 32, "MLP (512, 256)", "Flatten"),
    ("MiniTab (this work)", build_model("minitab"), 2, 4, 32, "Linear", "Mean pooling")]:
    p = count_params(m); x = torch.randn(2, 4); assert m(x).shape[-1] == 1
    rows.append({"Model": name, "Layers": L, "Heads": H, "Token_dim": D, "Pooling": pool,
                 "Head": head, "Params": p, "Size_MB": round(p * 4 / 1e6, 3)})
df = pd.DataFrame(rows); print(df.to_string(index=False))
df.to_csv(os.path.join(config.RESULTS_DIR, "tables", "arch_compare.csv"), index=False)
