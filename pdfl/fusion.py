# pdfl/fusion.py — performance-aware fusion.
#
# Evaluation set for decisions: config.FUSION_VAL ("global" calibration set
# or the receiver's "local" validation split).
#
# Fusion weight (weighting="r2", the PDFL rule) — inverse-error weighting:
#     e = 1 - R²            (= MSE / Var(y) on the calibration set, always > 0)
#     alpha = e_local / (e_local + e_peer),   beta = 1 - alpha
# alpha is STRICTLY inside (0, 1) for any finite R², including negative R²,
# so a merge can never silently collapse into copying one side's weights.
# alpha > 0.5 exactly when the peer is the better model. (The earlier form
# alpha = max(R²_p,0)/(max(R²_p,0)+max(R²_l,0)) snapped to 0 or 1 whenever
# either score was non-positive, i.e. it degenerated into wholesale copying.)
#
# Initialization vs fusion: a node that has NEVER trained (newly joined,
# random weights) holds no knowledge, so it initializes from the incoming
# model if that model scores better than its random state. This is logged as
# Event="init" and is not counted as a fusion. A node that HAS trained is
# never replaced wholesale, whatever the sign of its R².
#
# Acceptance modes (trained nodes only):
#   mode="verify" — accept iff R²(fused) >= R²(local) - eps (PDFL default)
#   mode="peer"   — paper Algorithm 3: accept iff R²(peer) >= R²(local) - eps
# always_accept=True disables the filter (ablation).
#
# v3 (config.ALPHA_SEARCH, default on): for weighting="r2" the peer weight is
# chosen by a line search α* = argmax_α S(α·peer + (1−α)·local) over
# config.ALPHA_GRID, where S is config.FUSION_SCORE on the calibration set.
# α = 0 (keep local) is in the grid, so the chosen model is never worse than
# local on S and the acceptance test always passes; Event="keep_local" marks
# α* = 0. The closed-form inverse-error α was ≈0.50 in every run, i.e. it was
# indistinguishable from uniform averaging.
from . import config


def _mix(peer_state, local_state, alpha):
    return {k: alpha * peer_state[k] + (1.0 - alpha) * local_state[k]
            for k in local_state}


def line_search(node, a_state, b_state, grid):
    """Return (w*, score*) maximizing node.fusion_score(w·a + (1−w)·b).
    Ties are broken toward the earlier grid entry."""
    best_w, best_s = None, -float("inf")
    for w in grid:
        sc = node.fusion_score(_mix(a_state, b_state, w))
        if sc > best_s + 1e-12:
            best_w, best_s = w, sc
    return best_w, best_s


def fusion_alpha(local_r2: float, peer_r2: float) -> float:
    """Inverse-error weight of the peer; strictly in (0, 1) for finite R²."""
    e_local = max(1.0 - local_r2, config.FUSION_DELTA)
    e_peer = max(1.0 - peer_r2, config.FUSION_DELTA)
    return e_local / (e_local + e_peer)


def fuse(node, peer_state, epsilon: float = None, weighting: str = "r2",
         mode: str = "verify", always_accept: bool = False,
         alpha_override: float = None, adopt_all: bool = False,
         fallback: str = "blend", verify_blend: bool = True):
    """Apply the fusion rule at a receiving node. Returns a log dict.

    weighting: "r2"    -> inverse-error alpha (see module docstring)
               "equal" -> alpha = 0.5 (PDFL-Uniform ablation)
               "size"  -> alpha passed via alpha_override
    Component ablations (defaults = PDFL):
      adopt_all=True      -> no verification, every received model gets alpha = 1
      fallback="none"     -> a model that fails the check gets alpha = 0 at once
                             (no weighted blend is tried)
      verify_blend=False  -> the fallback blend is kept without checking it
    """
    eps = config.FUSION_EPSILON if epsilon is None else epsilon
    local_r2 = node.fusion_r2()
    peer_r2 = node.fusion_state_r2(peer_state)
    local_s = node.fusion_score()

    entry = {"Receiver": node.node_id, "Local_Val_R2": round(local_r2, 6),
             "Peer_Val_R2": round(peer_r2, 6), "Fused_Val_R2": None,
             "Alpha": None, "Beta": None, "Accepted": False, "Mode": mode,
             "Event": "reject"}

    # ── ablation: no verification, every received model is taken whole ────
    if adopt_all:
        node.set_state({k: v.clone() for k, v in peer_state.items()})
        node.reset_optimizer()
        entry.update(Alpha=1.0, Beta=0.0, Fused_Val_R2=round(peer_r2, 6),
                     Accepted=True, Event="adopt_unchecked")
        return entry

    # ── initialization of a never-trained node ─────────────────────────────
    if getattr(node, "train_calls", 0) == 0:
        if peer_r2 > local_r2:                   # incoming model beats random
            node.set_state(peer_state)
            node.reset_optimizer()
            entry.update(Alpha=1.0, Beta=0.0, Accepted=True, Event="init")
        else:                                    # e.g. a garbage/faulty peer
            entry.update(Event="init_skip")
        return entry

    # ── fusion of a trained node (never a wholesale replacement) ──────────
    local_state = node.get_state()
    peer_s = node.fusion_score(peer_state)
    if (config.ADOPT_FIRST and weighting in ("r2", "equal")
            and alpha_override is None
            and not always_accept and mode == "verify"):
        entry.update(Peer_Score=round(peer_s, 6), Local_Score=round(local_s, 6))
        if peer_s >= local_s - eps:              # verified adoption
            node.set_state({k: v.clone() for k, v in peer_state.items()})
            node.reset_optimizer()
            entry.update(Alpha=1.0, Beta=0.0, Fused_Val_R2=round(peer_r2, 6),
                         Fused_Score=round(peer_s, 6), Accepted=True,
                         Event="adopt")
            return entry
        # fallback: performance-weighted fusion, verified as usual
        if fallback == "none":                   # ablation: reject at once
            entry.update(Alpha=0.0, Beta=1.0, Event="reject")
            return entry
    if alpha_override is not None:
        alpha = float(alpha_override)
    elif weighting == "equal":
        alpha = 0.5
    elif config.ALPHA_SEARCH:
        alpha, _ = line_search(node, peer_state, local_state,
                               config.ALPHA_GRID)
    else:
        alpha = fusion_alpha(local_r2, peer_r2)
    beta = 1.0 - alpha
    fused = _mix(peer_state, local_state, alpha)

    fused_r2 = node.fusion_state_r2(fused)
    fused_s = node.fusion_score(fused)
    entry["Fused_Val_R2"] = round(fused_r2, 6)
    entry.update(Local_Score=round(local_s, 6), Fused_Score=round(fused_s, 6))
    if always_accept or not verify_blend:
        accept = True
    elif mode == "peer":
        accept = peer_r2 >= local_r2 - eps
    else:
        accept = fused_s >= local_s - eps

    entry.update(Alpha=round(alpha, 6), Beta=round(beta, 6))
    if accept:
        node.set_state(fused)
        node.reset_optimizer()               # clear stale Adam momentum
        entry.update(Accepted=True,
                     Event="fusion" if alpha > 0 else "keep_local")
    return entry
