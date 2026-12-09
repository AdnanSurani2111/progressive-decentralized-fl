# pdfl/node.py — one electrolyzer node: data handling, local training, evaluation.
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from . import config
from .models import build_model, load_hpo_params

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_REGIONS = None   # node_id -> (X_val tensor, y_val, voltage range); eval only


def _regions():
    """Every node's local validation split + raw voltage range, loaded once.
    Used ONLY for (a) labelling calibration rows by voltage band and (b) the
    forgetting instrumentation — never by any training/fusion decision."""
    global _REGIONS
    if _REGIONS is None:
        scaler = joblib.load(config.GLOBAL_SCALER_PATH)
        _REGIONS = {}
        for nid, path in config.DATA_PATHS.items():
            df = pd.read_csv(path)
            X = scaler.transform(df[config.FEATURES]).astype(np.float32)
            y = df[config.TARGET].values.astype(np.float32)
            if "split" in df.columns:       # NLR: explicit per-experiment split
                va = (df["split"] != "train").values
            else:
                va = np.arange(len(X)) >= int((1 - config.VAL_FRACTION) * len(X))
            v = df[config.VOLTAGE_COL]
            _REGIONS[nid] = (torch.tensor(X[va], device=DEVICE), y[va],
                             (v.min(), v.max()))
    return _REGIONS


def _band_labels(voltage):
    """Assign each calibration row to the node whose (disjoint) voltage band
    contains it — nearest band centre as a fallback."""
    reg = _regions()
    ids = list(reg)
    lo = np.array([reg[i][2][0] for i in ids]); hi = np.array([reg[i][2][1] for i in ids])
    out = []
    for v in voltage:
        inside = np.where((v >= lo) & (v <= hi))[0]
        k = inside[0] if len(inside) else int(np.argmin(np.abs((lo + hi) / 2 - v)))
        out.append(k)
    return np.array(out)


class ElectrolyzerNode:
    """A single electrolyzer node (data stays local).

    Scaling policy:
      * ONE StandardScaler, fit on the union of all nodes' TRAINING portions
        (create_global_scaler.py), is applied to every node's train/val data
        and to the global test set. In deployment this scaler can be built
        from shared per-node sufficient statistics (n, Σx, Σx²) without
        exchanging raw data, so it does not break the privacy model.
    """

    def __init__(self, node_id: str, model_name: str, seed: int = 0):
        self.node_id    = node_id
        self.model_name = model_name.lower()

        df     = pd.read_csv(config.DATA_PATHS[node_id])
        scaler = joblib.load(config.GLOBAL_SCALER_PATH)

        X = scaler.transform(df[config.FEATURES]).astype(np.float32)
        y = df[config.TARGET].values.astype(np.float32)

        if "split" in df.columns:
            # NLR data: chronological split made per experiment by
            # create_nrl_split.py (local validation = tail of each experiment)
            tr = (df["split"] == "train").values
            self.X_train, self.X_val = X[tr], X[~tr]
            self.y_train, self.y_val = y[tr], y[~tr]
        else:
            split        = int((1 - config.VAL_FRACTION) * len(X))
            self.X_train, self.X_val = X[:split], X[split:]
            self.y_train, self.y_val = y[:split], y[split:]

        gdf = pd.read_csv(config.GLOBAL_TEST_PATH)
        self.X_test = scaler.transform(gdf[config.FEATURES]).astype(np.float32)
        self.y_test = gdf[config.TARGET].values.astype(np.float32)

        # shared calibration set for fusion decisions (never trained on,
        # disjoint from the test set)
        vdf = pd.read_csv(config.GLOBAL_VAL_PATH)
        self.X_gval = scaler.transform(vdf[config.FEATURES]).astype(np.float32)
        self.y_gval = vdf[config.TARGET].values.astype(np.float32)
        self.gval_band = _band_labels(vdf[config.VOLTAGE_COL].values)
        self.forget_log = []

        torch.manual_seed(seed)
        self.model = build_model(self.model_name).to(DEVICE)
        self.reset_optimizer()

        # model selection: best snapshot by CALIBRATION-set R² (the shared
        # public calibration set; applied identically to every strategy;
        # the test set is never consulted)
        self.best_val_r2 = -float("inf")
        self.best_state  = None
        self.best_cal_r2    = -float("inf")
        self.best_cal_state = None

        self._Xtr = torch.tensor(self.X_train, device=DEVICE)
        self._ytr = torch.tensor(self.y_train, device=DEVICE).view(-1, 1)
        self._Xva = torch.tensor(self.X_val,   device=DEVICE)
        self._yva = torch.tensor(self.y_val,   device=DEVICE).view(-1, 1)
        self._Xte = torch.tensor(self.X_test,  device=DEVICE)
        self._Xgv = torch.tensor(self.X_gval,  device=DEVICE)

    # ── optimization ──────────────────────────────────────────────────────
    def reset_optimizer(self):
        """Fresh Adam. Called at init and after every accepted fusion so that
        stale momentum computed for the pre-fusion weights is discarded.
        If `self.ring_lr` is set (collaborative rounds), that smaller LR is
        used to limit drift away from the fused multi-region model."""
        hp = load_hpo_params(self.model_name)
        base_lr = hp.get("opt_lr", config.LR[self.model_name])
        lr = getattr(self, "ring_lr", None) or base_lr
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=lr,
            weight_decay=config.WEIGHT_DECAY)

    def fisher_diag(self) -> dict:
        """Diagonal empirical Fisher of the MSE loss on this node's training
        split (mean of squared mini-batch gradients), used by the CWT+EWC
        baseline. Does not count toward the training budget."""
        bs = config.BATCH_SIZE.get(self.node_id, 32)
        criterion = nn.MSELoss()
        F = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
        self.model.eval(); nb = 0
        for i in range(0, len(self._Xtr), bs):
            self.model.zero_grad()
            criterion(self.model(self._Xtr[i:i + bs]), self._ytr[i:i + bs]).backward()
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    F[n] += p.grad.detach() ** 2
            nb += 1
        self.model.zero_grad()
        return {n: f / max(nb, 1) for n, f in F.items()}

    def train_local(self, epochs: int, prox_ref: dict | None = None,
                    prox_mu: float = 0.0, ewc: tuple | None = None) -> list:
        """Local training with mini-batches, grad clipping and early stopping
        (best-epoch weights restored). Optional FedProx proximal term.
        Returns per-epoch (train_loss, val_loss) for loss-curve plots."""
        bs        = config.BATCH_SIZE.get(self.node_id, 32)
        criterion = nn.MSELoss()
        best_val, best_state, patience = float("inf"), None, 0
        history = []
        self.train_calls = getattr(self, "train_calls", 0) + 1
        pre = self.region_r2() if config.TRACK_FORGETTING else None

        for _ in range(epochs):
            self.epochs_run = getattr(self, "epochs_run", 0) + 1
            self.grad_steps = (getattr(self, "grad_steps", 0)
                               + int(np.ceil(len(self._Xtr) / bs)))
            self.model.train()
            idx = np.random.permutation(len(self._Xtr))
            tot, nb = 0.0, 0
            for i in range(0, len(idx), bs):
                b = idx[i:i + bs]
                self.optimizer.zero_grad()
                loss = criterion(self.model(self._Xtr[b]), self._ytr[b])
                if prox_ref is not None and prox_mu > 0:
                    prox = sum(((p - prox_ref[n]) ** 2).sum()
                               for n, p in self.model.named_parameters())
                    loss = loss + 0.5 * prox_mu * prox
                if ewc is not None:                     # (fisher, anchor, lambda)
                    fis, anc, lam = ewc
                    pen = sum((fis[n] * (p - anc[n]) ** 2).sum()
                              for n, p in self.model.named_parameters())
                    loss = loss + 0.5 * lam * pen
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                               config.GRAD_CLIP_NORM)
                self.optimizer.step()
                tot += loss.item(); nb += 1

            self.model.eval()
            with torch.no_grad():
                vl = criterion(self.model(self._Xva), self._yva).item()
            history.append({"train_loss": tot / max(nb, 1), "val_loss": vl})

            if vl < best_val - 1e-9:
                best_val, patience = vl, 0
                best_state = copy.deepcopy(self.model.state_dict())
            else:
                patience += 1
                # Equal-cycle protocol: with FIXED_EPOCH_BUDGET every call runs
                # exactly `epochs` epochs (best epoch is still restored below);
                # early stopping may only truncate when the budget is not fixed.
                if (patience >= config.EARLY_STOP_PATIENCE
                        and not config.FIXED_EPOCH_BUDGET):
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
        if pre is not None:
            post = self.region_r2()
            for r in pre:
                self.forget_log.append({"Node": self.node_id,
                                        "Call": self.train_calls, "Region": r,
                                        "Pre_R2": pre[r], "Post_R2": post[r]})

        # snapshot for final model selection (validation-based, no test peeking)
        vr2 = self.val_r2()
        if vr2 > self.best_val_r2:
            self.best_val_r2 = vr2
            self.best_state  = copy.deepcopy(self.model.state_dict())
        self.update_best_cal()
        return history

    # ── evaluation ────────────────────────────────────────────────────────
    @torch.no_grad()
    def _predict(self, X):
        self.model.eval()
        preds = self.model(X).cpu().numpy().flatten()
        # corrupted/exploded weights can yield non-finite outputs; clamp so
        # metrics register catastrophic failure instead of crashing
        return np.nan_to_num(preds, nan=0.0, posinf=1e6, neginf=-1e6)

    @torch.no_grad()
    def region_r2(self) -> dict:
        """R² of the current model on every node's local validation split
        (instrumentation only)."""
        self.model.eval()
        return {nid: float(r2_score(y, np.nan_to_num(
                    self.model(X).cpu().numpy().ravel(), nan=0.0,
                    posinf=1e6, neginf=-1e6)))
                for nid, (X, y, _) in _regions().items()}

    def val_r2(self) -> float:
        return float(r2_score(self.y_val, self._predict(self._Xva)))

    def peer_val_r2(self, state_dict) -> float:
        """R² of a peer's weights on THIS node's local validation set."""
        peer = build_model(self.model_name).to(DEVICE)
        peer.load_state_dict(state_dict)
        peer.eval()
        with torch.no_grad():
            preds = peer(self._Xva).cpu().numpy().flatten()
        if not np.isfinite(preds).all():         # corrupted / diverged peer
            return -1e6
        return float(r2_score(self.y_val, preds))

    # ── fusion-decision evaluation (config.FUSION_VAL selects the set) ────
    def _fusion_set(self):
        if config.FUSION_VAL == "global":
            return self._Xgv, self.y_gval
        return self._Xva, self.y_val

    def fusion_r2(self) -> float:
        """R² of the node's current model on the fusion-validation set
        (non-finite outputs score -1e6, as in fusion_state_r2)."""
        X, y = self._fusion_set()
        self.model.eval()
        with torch.no_grad():
            preds = self.model(X).cpu().numpy().flatten()
        if not np.isfinite(preds).all():
            return -1e6
        return float(r2_score(y, preds))

    def _score_preds(self, preds, y) -> float:
        if not np.isfinite(preds).all():
            return -1e6
        if config.FUSION_SCORE == "worst_band" and config.FUSION_VAL == "global":
            var = float(np.var(y))
            worst = max(float(np.mean((preds[self.gval_band == b]
                                       - y[self.gval_band == b]) ** 2))
                        for b in np.unique(self.gval_band))
            return 1.0 - worst / var
        return float(r2_score(y, preds))

    def fusion_score(self, state_dict=None) -> float:
        """Decision score (config.FUSION_SCORE) of the current model, or of
        arbitrary weights, on the fusion-validation set."""
        X, y = self._fusion_set()
        if state_dict is None:
            m = self.model
        else:
            m = self._scratch_model()
            m.load_state_dict(state_dict)
        m.eval()
        with torch.no_grad():
            preds = m(X).cpu().numpy().flatten()
        return self._score_preds(preds, y)

    def _scratch_model(self):
        if getattr(self, "_scratch", None) is None:
            self._scratch = build_model(self.model_name).to(DEVICE)
        return self._scratch

    @torch.no_grad()
    def _cal_r2(self) -> float:
        self.model.eval()
        preds = self.model(self._Xgv).cpu().numpy().flatten()
        if not np.isfinite(preds).all():         # diverged / corrupted model
            return -1e6
        return float(r2_score(self.y_gval, preds))

    def update_best_cal(self):
        """Snapshot the current model if it is the node's best so far on the
        shared calibration set. Called after every model-changing step."""
        r2 = self._cal_r2()
        if r2 > self.best_cal_r2:
            self.best_cal_r2 = r2
            self.best_cal_state = copy.deepcopy(self.model.state_dict())

    def fusion_state_r2(self, state_dict) -> float:
        """R² of arbitrary weights on the fusion-validation set.
        Non-finite predictions (corrupted peers) score -1e6 so the
        acceptance filter and α-weighting treat them as worthless."""
        X, y = self._fusion_set()
        tmp = self._scratch_model()
        tmp.load_state_dict(state_dict)
        tmp.eval()
        with torch.no_grad():
            preds = tmp(X).cpu().numpy().flatten()
        if not np.isfinite(preds).all():
            return -1e6
        return float(r2_score(y, preds))

    def test_metrics(self, use_best: bool = False) -> dict:
        state = None
        if use_best and self.best_cal_state is not None:
            state = copy.deepcopy(self.model.state_dict())
            self.model.load_state_dict(self.best_cal_state)
        yp  = self._predict(self._Xte)
        out = {
            "MAE":  float(mean_absolute_error(self.y_test, yp)),
            "MSE":  float(mean_squared_error(self.y_test, yp)),
            "RMSE": float(np.sqrt(mean_squared_error(self.y_test, yp))),
            "R2":   float(r2_score(self.y_test, yp)),
        }
        if state is not None:
            self.model.load_state_dict(state)
        return out

    def test_predictions(self, use_best: bool = True):
        state = None
        if use_best and self.best_cal_state is not None:
            state = copy.deepcopy(self.model.state_dict())
            self.model.load_state_dict(self.best_cal_state)
        yp = self._predict(self._Xte)
        if state is not None:
            self.model.load_state_dict(state)
        return self.y_test, yp

    def extra_test_metrics(self) -> dict:
        """R2/RMSE of the selected (best-calibration) model on every extra
        test set in config.EXTRA_TESTS (forecasting: test day with a planned
        schedule that carries a forecast error). Evaluation only."""
        out = {}
        if not config.EXTRA_TESTS:
            return out
        scaler = joblib.load(config.GLOBAL_SCALER_PATH)
        state = None
        if self.best_cal_state is not None:
            state = copy.deepcopy(self.model.state_dict())
            self.model.load_state_dict(self.best_cal_state)
        for name, path in config.EXTRA_TESTS.items():
            df = pd.read_csv(path)
            X = torch.tensor(scaler.transform(df[config.FEATURES]).astype(np.float32),
                             device=DEVICE)
            y = df[config.TARGET].values.astype(np.float32)
            yp = self._predict(X)
            out[f"R2_{name}"] = float(r2_score(y, yp))
            out[f"RMSE_{name}"] = float(np.sqrt(mean_squared_error(y, yp)))
        if state is not None:
            self.model.load_state_dict(state)
        return out

    # ── weights ───────────────────────────────────────────────────────────
    def get_state(self):
        return copy.deepcopy(self.model.state_dict())

    def set_state(self, state):
        self.model.load_state_dict(state)
