# pdfl/strategies.py — PDFL and every comparison baseline, one function each.
# Every strategy returns a dict of records that run_experiments.py writes out.
import copy
import numpy as np
import pandas as pd
import torch

from . import config
from .node import ElectrolyzerNode, DEVICE
from .fusion import fuse, line_search
from .models import build_model


def _seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


# ──────────────────────────────────────────────────────────────────────────────
# 1. PDFL — progressive ring with performance-aware fusion  (proposed method)
# ──────────────────────────────────────────────────────────────────────────────
def _corrupt(state, rng, kind="noise", scale=1.0, frozen=None):
    """Faulty-peer model shared by the faulty node.

    kind="noise"    : add Gaussian noise at `scale` x each tensor's std
                      (scale=1 is the default fault of the paper)
    kind="signflip" : share the negated weights (-w)
    kind="stale"    : share a frozen copy of the model the node held when it
                      first shared (`frozen`), i.e. it stops learning/updating
    """
    if kind == "stale":
        return {k: v.clone() for k, v in frozen.items()}
    if kind == "signflip":
        return {k: -v.float() for k, v in state.items()}
    out = {}
    for k, v in state.items():
        vf = v.float()
        sd = (vf.std().item() if vf.numel() > 1 else 1.0) or 1.0
        noise = torch.tensor(rng.normal(0, scale * sd, size=tuple(vf.shape)),
                             dtype=vf.dtype)
        out[k] = vf + noise
    return out


def run_pdfl(model_name, seed=0, phase_configs=None, epsilon=None,
             weighting="r2", fusion_enabled=True, mode=None, abstain=None,
             always_accept=False, prox_mu=0.0, corrupt_node=None,
             handoff="fuse", ewc_lambda=0.0, ewc_decay=None, tag="pdfl",
             blend=None, fault="noise", fault_scale=1.0, bypass_after=None,
             cycle_avg=None, adopt_all=False, fallback="blend",
             verify_blend=True, join_init="ring"):
    """Sequential ring E1→E2→…→En→E1 with progressive node joining.

    Round-robin routing: within a round each node fuses the CURRENT round
    output of its ring predecessor; the first node fuses the LAST node's
    output of the previous round (or the previous phase's final model at a
    phase boundary). New nodes warm up locally before joining.
    Set fusion_enabled=False + weighting="equal" for the blind-ring ablation.
    """
    _seed(seed)
    phases = phase_configs or config.PHASE_CONFIGS
    nodes, joined = {}, set()
    metric_rows, fusion_rows, loss_rows = [], [], []
    latest_state = {}          # node_id -> most recent shared weights
    latest_fisher = {}         # node_id -> running Fisher sent with the model
    frozen = {}                # faulty node's first shared model ("stale")
    useless = {}               # (receiver, sender) -> consecutive useless models
    if bypass_after is None:
        bypass_after = config.BYPASS_AFTER
    if cycle_avg is None:
        cycle_avg = config.CYCLE_AVG
    if ewc_decay is None:
        ewc_decay = config.EWC_DECAY
    if blend is None:                    # verified local update (v3): only
        blend = (config.POST_TRAIN_BLEND # for the fusion-based PDFL variants
                 and handoff == "fuse" and fusion_enabled)
    abl = dict(adopt_all=adopt_all, fallback=fallback, verify_blend=verify_blend)
    if prox_mu == 0.0 and handoff == "fuse" and fusion_enabled:
        pm = config.RING_PROX_MU
        prox_mu = float(pm.get(model_name, 0.0) if isinstance(pm, dict) else pm)

    for phase, cfg in phases.items():
        ring, rounds = cfg["nodes"], cfg["rounds"]

        for nid in ring:
            if nid not in nodes:
                nodes[nid] = ElectrolyzerNode(nid, model_name, seed)

        # warm-up for freshly joining nodes (except phase 1 bootstrap)
        for nid in ring:
            if nid in joined:
                continue
            n = nodes[nid]
            eps_train = config.BOOTSTRAP_EPOCHS if phase == 1 else config.WARMUP_EPOCHS
            if join_init == "scratch" and phase > 1:
                # ablation: the newcomer trains from random weights on its own
                # data (same budget as the Phase-1 bootstrap) and joins as a
                # trained node, so it does not inherit the ring model
                eps_train = config.BOOTSTRAP_EPOCHS
            if eps_train > 0:                    # no empty training calls
                n.train_local(eps_train)
            latest_state[nid] = n.get_state()
            if handoff == "copy" and ewc_lambda > 0 and getattr(n, "train_calls", 0) > 0:
                latest_fisher[nid] = n.fisher_diag()
            m = n.test_metrics()
            metric_rows.append({"Phase": phase, "Round": -1, "Node": nid, **m})
            joined.add(nid)

        prev_phase_last = ring[-2] if len(ring) >= 2 else ring[-1]
        trail = []                                   # models shared this phase

        for rnd in range(rounds):
            if phase == 1:
                break                                   # phase 1 = bootstrap only
            for idx, nid in enumerate(ring):
                n = nodes[nid]
                n.ring_lr = config.RING_LR[model_name]  # drift control
                # fresh Adam at the ring LR every round. Previously the
                # optimizer was rebuilt only after an accepted fusion, so E1 in
                # Phase-2 round 0 (no peer) and every rejecting node trained
                # with the bootstrap LR (~10x RING_LR) and stale momentum.
                n.reset_optimizer()
                # pick the peer whose weights arrive on the ring
                if idx == 0:
                    peer_id = ring[-1] if rnd > 0 else prev_phase_last
                else:
                    peer_id = ring[idx - 1]
                peer_state = latest_state.get(peer_id)

                skip_training = False
                entry = None
                if peer_id == nid:                      # ring predecessor is the
                    peer_state = None                   # node itself (E1 at the
                                                        # start of Phase 2): no
                                                        # self-fusion
                ewc = None
                if handoff == "copy_check":
                    # Robust Sequential baseline: cyclic weight transfer with
                    # a standard local screen. The incoming model is adopted
                    # as is iff it is not worse than the node's own model on
                    # the node's PRIVATE validation split (same tolerance ε
                    # as PDFL); otherwise the node keeps its own model. No
                    # shared calibration set, no blending.
                    if peer_state is not None:
                        eps = (config.FUSION_EPSILON if epsilon is None
                               else epsilon)
                        p_r2 = n.peer_val_r2(peer_state)
                        l_r2 = n.val_r2()
                        p_r2 = p_r2 if np.isfinite(p_r2) else -1e6
                        untrained = getattr(n, "train_calls", 0) == 0
                        ok = (p_r2 > l_r2) if untrained else (p_r2 >= l_r2 - eps)
                        if ok:
                            n.set_state({k: v.clone() for k, v in peer_state.items()})
                            n.reset_optimizer()
                            n.update_best_cal()
                        fusion_rows.append({"Phase": phase, "Round": rnd,
                                            "Sender": peer_id, "Receiver": nid,
                                            "Event": "adopt" if ok else "reject",
                                            "Accepted": bool(ok),
                                            "Peer_Val_R2": round(p_r2, 6),
                                            "Local_Val_R2": round(l_r2, 6)})
                elif handoff == "copy":
                    # Cyclic weight transfer: adopt the incoming model as is,
                    # no screening and no blending (sequential baseline)
                    if peer_state is not None:
                        n.set_state({k: v.clone() for k, v in peer_state.items()})
                        n.reset_optimizer()
                        n.update_best_cal()
                        fusion_rows.append({"Phase": phase, "Round": rnd,
                                            "Sender": peer_id, "Receiver": nid,
                                            "Event": "copy", "Accepted": True})
                        if ewc_lambda > 0 and peer_id in latest_fisher:
                            ewc = (latest_fisher[peer_id],
                                   {k: v.clone().detach() for k, v in
                                    n.model.named_parameters()}, ewc_lambda)
                elif fusion_enabled and peer_state is not None:
                    alpha_ov = None
                    if weighting == "size":             # FedAvg-style pairwise
                        n_peer  = len(nodes[peer_id].y_train)
                        n_local = len(n.y_train)
                        alpha_ov = n_peer / (n_peer + n_local)
                    entry = fuse(n, peer_state, epsilon=epsilon,
                                 weighting=weighting,
                                 mode=mode or config.FUSION_MODE,
                                 always_accept=always_accept,
                                 alpha_override=alpha_ov, **abl)
                    entry.update({"Phase": phase, "Round": rnd, "Sender": peer_id})
                    fusion_rows.append(entry)
                    # ── bypass of a persistently useless predecessor ──────
                    # A received model whose calibration R² is below 0 is
                    # worse than predicting the mean. After `bypass_after`
                    # consecutive such models from the same predecessor, the
                    # node ALSO requests the model of the node two hops back
                    # and applies the same verified transfer to it. In the
                    # fault-free runs it never triggers on four-node rings
                    # (negative scores occur only in Phase 2, where no node
                    # two hops back exists); on the eight-node ring it fires
                    # once per MiniTab run and its model is rejected.
                    key = (nid, peer_id)
                    useless[key] = (useless.get(key, 0) + 1
                                    if entry["Peer_Val_R2"] < 0 else 0)
                    hop2 = ring[(ring.index(peer_id) - 1) % len(ring)]
                    if (bypass_after > 0 and useless[key] >= bypass_after
                            and hop2 not in (nid, peer_id)
                            and latest_state.get(hop2) is not None):
                        e2 = fuse(n, latest_state[hop2], epsilon=epsilon,
                                  weighting=weighting,
                                  mode=mode or config.FUSION_MODE,
                                  always_accept=always_accept, **abl)
                        e2.update({"Phase": phase, "Round": rnd,
                                   "Sender": hop2, "Bypass": True})
                        fusion_rows.append(e2)
                        if e2["Accepted"]:
                            n.update_best_cal()
                            entry = e2
                    do_abstain = (config.ABSTAIN_ON_REJECT if abstain is None
                                  else abstain)
                    if entry["Accepted"]:
                        n.update_best_cal()             # snapshot fused model
                    if not entry["Accepted"] and do_abstain:
                        # abstain only in the near-consensus (drift-spiral)
                        # regime; an untrained node, or one facing a
                        # catastrophically bad candidate (faulty peer), must
                        # keep training locally or it starves
                        loc = entry["Local_Val_R2"]
                        fus = entry.get("Fused_Val_R2")
                        margin = (loc - fus) if fus is not None else float("inf")
                        if loc >= 0 and margin <= config.ABSTAIN_MARGIN:
                            skip_training = True        # drift-control abstain
                elif peer_state is not None:            # blind averaging ablation
                    local = n.get_state()
                    n.set_state({k: 0.5 * peer_state[k] + 0.5 * local[k] for k in local})
                    n.reset_optimizer()

                prox_ref = None
                if prox_mu > 0:                         # Ring-Prox: pull toward
                    prox_ref = {k: v.clone().detach()   # the post-fusion model
                                for k, v in n.get_state().items()}
                anchor = n.get_state() if blend else None
                hist = ([] if skip_training else
                        n.train_local(config.EPOCHS_PER_ROUND,
                                      prox_ref=prox_ref, prox_mu=prox_mu,
                                      ewc=ewc))
                if blend and hist:
                    # verified local update: keep only as much of the local
                    # step as the calibration score supports (λ=1 = plain
                    # training, λ=0 = discard the step) — limits forgetting
                    # of other regions between fusions
                    trained = n.get_state()
                    if config.BLEND_FIXED is not None:
                        lam = float(config.BLEND_FIXED)
                    else:
                        lam, _ = line_search(n, trained, anchor,
                                             config.BLEND_GRID)
                    if lam < 1.0:
                        n.set_state({k: lam * trained[k] + (1 - lam) * anchor[k]
                                     for k in trained})
                    n.update_best_cal()
                    if config.TRACK_FORGETTING and n.forget_log:
                        post = n.region_r2()
                        for rec in n.forget_log[-len(post):]:
                            rec["Post_R2_raw"] = rec["Post_R2"]
                            rec["Post_R2"] = post[rec["Region"]]
                    if entry is not None:
                        entry["Blend_Lambda"] = lam
                for e, h in enumerate(hist):
                    loss_rows.append({"Phase": phase, "Round": rnd, "Node": nid,
                                      "Epoch": e, **h})
                shared = n.get_state()
                if corrupt_node == nid:          # faulty node shares garbage
                    frozen.setdefault(nid, {k: v.clone() for k, v in shared.items()})
                    shared = _corrupt(shared, np.random.default_rng(
                        seed * 10000 + rnd), fault, fault_scale, frozen[nid])
                latest_state[nid] = shared
                trail.append(shared)                 # ring trajectory (this phase)
                if handoff == "copy" and ewc_lambda > 0:
                    # online EWC: decayed Fisher of earlier hops + own data
                    own = n.fisher_diag()
                    prev = ewc[0] if ewc is not None else None
                    latest_fisher[nid] = {k: own[k] + (ewc_decay * prev[k]
                                                       if prev is not None else 0)
                                          for k in own}
                m = n.test_metrics()
                m["Cal_R2"] = round(n.fusion_r2(), 6)
                metric_rows.append({"Phase": phase, "Round": rnd, "Node": nid, **m})

        # ── cycle averaging at the end of a phase ─────────────────────────
        # The last models of the active nodes are consecutive states of ONE
        # lineage (the model travelling the ring), each holding the newest
        # work on a different band. Their average is passed once around the
        # ring (2N transfers) and every node checks it on the calibration set:
        #   "select": the average is only a candidate for the reported model
        #   "adopt" : it is also adopted for further training if it passes
        #             the adoption test (score >= own score - eps)
        if (cycle_avg != "off" and handoff == "fuse" and fusion_enabled
                and phase > 1 and len(ring) >= 2):
            sts = trail[-config.CYCLE_AVG_WINDOW * len(ring):]
            avg = {k: sum(s[k].float() for s in sts) / len(sts) for k in sts[0]}
            eps = config.FUSION_EPSILON if epsilon is None else epsilon
            for nid in ring:
                n = nodes[nid]
                own = n.get_state()
                s_avg, s_own = n.fusion_score(avg), n.fusion_score()
                n.set_state({k: v.clone() for k, v in avg.items()})
                n.update_best_cal()                       # candidate snapshot
                adopt = cycle_avg == "adopt" and s_avg >= s_own - eps
                if adopt:
                    n.reset_optimizer()
                    latest_state[nid] = n.get_state()
                else:
                    n.set_state(own)
                fusion_rows.append({"Phase": phase, "Round": rounds, "Sender": "cycle_avg",
                                    "Receiver": nid, "Event": "cycle_avg",
                                    "Accepted": bool(adopt), "Peer_Score": round(s_avg, 6),
                                    "Local_Score": round(s_own, 6)})
                m = n.test_metrics(use_best=False) if adopt else None
                if m is not None:
                    m["Cal_R2"] = round(n.fusion_r2(), 6)
                    metric_rows.append({"Phase": phase, "Round": rounds, "Node": nid, **m})

    final_rows, preds, forget = _finalize(nodes, tag, model_name, seed)
    return {"metrics": metric_rows, "fusion": fusion_rows, "loss": loss_rows,
            "final": final_rows, "predictions": preds, "forgetting": forget}


# ──────────────────────────────────────────────────────────────────────────────
# 2. Local-only — every node trains alone (lower bound / no collaboration)
# ──────────────────────────────────────────────────────────────────────────────
def run_local_only(model_name, seed=0, tag="local"):
    _seed(seed)
    nodes = {}
    for nid in config.DATA_PATHS:
        n = ElectrolyzerNode(nid, model_name, seed)
        n.train_local(config.LOCAL_ONLY_EPOCHS)
        nodes[nid] = n
    final_rows, preds, _ = _finalize(nodes, tag, model_name, seed)
    return {"metrics": [], "fusion": [], "loss": [], "final": final_rows,
            "predictions": preds}


# ──────────────────────────────────────────────────────────────────────────────
# 3. Centralized — pool all training data (privacy-violating upper bound)
# ──────────────────────────────────────────────────────────────────────────────
def run_centralized(model_name, seed=0, tag="central"):
    _seed(seed)
    nodes = {nid: ElectrolyzerNode(nid, model_name, seed) for nid in config.DATA_PATHS}
    pooled = ElectrolyzerNode("Electrolyzer_1", model_name, seed)  # reuse machinery
    pooled.node_id = "Centralized"
    Xtr = np.concatenate([n.X_train for n in nodes.values()])
    ytr = np.concatenate([n.y_train for n in nodes.values()])
    Xva = np.concatenate([n.X_val for n in nodes.values()])
    yva = np.concatenate([n.y_val for n in nodes.values()])
    pooled.X_train, pooled.y_train = Xtr, ytr
    pooled.X_val,   pooled.y_val   = Xva, yva
    pooled._Xtr = torch.tensor(Xtr, device=DEVICE)
    pooled._ytr = torch.tensor(ytr, device=DEVICE).view(-1, 1)
    pooled._Xva = torch.tensor(Xva, device=DEVICE)
    pooled._yva = torch.tensor(yva, device=DEVICE).view(-1, 1)
    pooled.best_val_r2, pooled.best_state = -float("inf"), None
    pooled.train_local(config.CENTRALIZED_EPOCHS)
    final_rows, preds, _ = _finalize({"Centralized": pooled}, tag, model_name, seed)
    return {"metrics": [], "fusion": [], "loss": [], "final": final_rows,
            "predictions": preds}


# ──────────────────────────────────────────────────────────────────────────────
# 4/5. FedAvg & FedProx — server-based baselines, size-weighted averaging
# ──────────────────────────────────────────────────────────────────────────────
def run_fedavg(model_name, seed=0, prox_mu=0.0, tag="fedavg",
               local_lr=None):
    if local_lr is None:                     # Protocol-1 selected defaults
        key = ("fedprox" if prox_mu > 0 else "fedavg", model_name)
        local_lr = config.SERVER_LOCAL_LR.get(key)
    """PROGRESSIVE FedAvg/FedProx — the server-based counterpart of PDFL.

    Nodes join by deployment phase exactly as in PDFL (same PHASE_CONFIGS,
    same rounds per phase, same local epochs per round), so per-phase metrics
    are directly comparable across methods. Aggregation is size-weighted over
    the nodes active in the current phase. Phase 1 is E1's bootstrap."""
    _seed(seed)
    nodes = {nid: ElectrolyzerNode(nid, model_name, seed)
             for nid in config.DATA_PATHS}
    sizes = {nid: len(n.y_train) for nid, n in nodes.items()}
    global_state = None
    metric_rows = []

    for phase, cfg in config.PHASE_CONFIGS.items():
        active = cfg["nodes"]
        total = sum(sizes[nid] for nid in active)

        if phase == 1:                        # bootstrap on E1, like PDFL
            n = nodes[active[0]]
            n.train_local(config.BOOTSTRAP_EPOCHS)   # bootstrap at base LR
            if local_lr is not None:                 # collaborative-round LR
                for _n in nodes.values():            # override (Protocol 1/2)
                    _n.ring_lr = local_lr
            global_state = n.get_state()
            m = n.test_metrics()
            metric_rows.append({"Phase": 1, "Round": 0, "Node": "Global", **m})
            continue

        for rnd in range(cfg["rounds"]):
            states = {}
            for nid in active:
                n = nodes[nid]
                n.set_state(copy.deepcopy(global_state))
                n.reset_optimizer()
                ref = ({k: v.clone().detach() for k, v in global_state.items()}
                       if prox_mu > 0 else None)
                n.train_local(config.EPOCHS_PER_ROUND,
                              prox_ref=ref, prox_mu=prox_mu)
                states[nid] = n.get_state()
            global_state = {
                k: sum(states[nid][k].float() * (sizes[nid] / total)
                       for nid in active)
                for k in global_state}
            nodes[active[0]].set_state(copy.deepcopy(global_state))
            nodes[active[0]].update_best_cal()          # snapshot global model
            m = nodes[active[0]].test_metrics()
            metric_rows.append({"Phase": phase, "Round": rnd,
                                "Node": "Global", **m})

    for n in nodes.values():                  # final = last global model
        n.set_state(copy.deepcopy(global_state))
    final_rows, preds, _ = _finalize(nodes, tag, model_name, seed)
    return {"metrics": metric_rows, "fusion": [], "loss": [], "final": final_rows,
            "predictions": preds}


def run_fedprox(model_name, seed=0, tag="fedprox", local_lr=None):
    return run_fedavg(model_name, seed, prox_mu=config.FEDPROX_MU, tag=tag,
                      local_lr=local_lr)


# ──────────────────────────────────────────────────────────────────────────────
# D-FedAvg / D-FedProx (ring) — literature-standard decentralized baselines
# (Lian et al. D-PSGD; Sun et al. DFedAvg): every active node trains locally,
# then SYNCHRONOUSLY mixes with its ring neighbors using Metropolis weights
# (1/3 self + 1/3 left + 1/3 right; 1/2 + 1/2 when only two nodes are active).
# Unconditional and symmetric — no acceptance filter, no performance
# weighting — which is exactly what the PDFL comparison isolates.
# ──────────────────────────────────────────────────────────────────────────────
def run_dfedavg(model_name, seed=0, prox_mu=0.0, corrupt_node=None,
                tag="dfedavg", fault="noise", fault_scale=1.0):
    _seed(seed)
    nodes, joined = {}, set()
    frozen = {}
    metric_rows, loss_rows = [], []

    for phase, cfg in config.PHASE_CONFIGS.items():
        ring = cfg["nodes"]
        for nid in ring:
            if nid not in nodes:
                nodes[nid] = ElectrolyzerNode(nid, model_name, seed)

        # Phase-1 bootstrap on E1, identical to PDFL / server baselines
        if phase == 1:
            n = nodes[ring[0]]
            n.train_local(config.BOOTSTRAP_EPOCHS)
            joined.add(ring[0])
            m = n.test_metrics()
            metric_rows.append({"Phase": 1, "Round": -1, "Node": ring[0], **m})
            continue

        # joining nodes initialize from the average of already-trained nodes
        trained_states = [nodes[nid].get_state() for nid in ring if nid in joined]
        if trained_states:
            init = {k: sum(st[k].float() for st in trained_states)
                       / len(trained_states)
                    for k in trained_states[0]}
            for nid in ring:
                if nid not in joined:
                    nodes[nid].set_state(copy.deepcopy(init))
                    nodes[nid].reset_optimizer()
                    joined.add(nid)

        num = len(ring)
        for rnd in range(cfg["rounds"]):
            # 1) parallel local training (D-FedProx: prox toward the node's
            #    current post-mix reference model)
            for nid in ring:
                n = nodes[nid]
                n.ring_lr = config.RING_LR[model_name]
                ref = ({k: v.clone().detach()
                        for k, v in n.get_state().items()}
                       if prox_mu > 0 else None)
                n.reset_optimizer()
                hist = n.train_local(config.EPOCHS_PER_ROUND,
                                     prox_ref=ref, prox_mu=prox_mu)
                for e, h in enumerate(hist):
                    loss_rows.append({"Phase": phase, "Round": rnd, "Node": nid,
                                      "Epoch": e, **h})
            # 2) synchronous Metropolis mixing over the ring
            states = {nid: nodes[nid].get_state() for nid in ring}
            if corrupt_node in states:           # faulty node shares garbage
                frozen.setdefault(corrupt_node, {k: v.clone() for k, v in
                                                 states[corrupt_node].items()})
                states[corrupt_node] = _corrupt(
                    states[corrupt_node], np.random.default_rng(
                        seed * 10000 + rnd), fault, fault_scale,
                    frozen[corrupt_node])
            for idx, nid in enumerate(ring):
                left, right = ring[(idx - 1) % num], ring[(idx + 1) % num]
                if num == 2:
                    w = {nid: 0.5, left: 0.5}
                else:
                    w = {nid: 1/3, left: 1/3, right: 1/3}
                mixed = {k: sum(states[j][k].float() * wj
                                for j, wj in w.items())
                         for k in states[nid]}
                nodes[nid].set_state(mixed)
                nodes[nid].update_best_cal()            # snapshot mixed model
            for nid in ring:
                m = nodes[nid].test_metrics()
                m["Cal_R2"] = round(nodes[nid].fusion_r2(), 6)
                metric_rows.append({"Phase": phase, "Round": rnd,
                                    "Node": nid, **m})

    final_rows, preds, forget = _finalize(nodes, tag, model_name, seed)
    return {"metrics": metric_rows, "fusion": [], "loss": loss_rows,
            "final": final_rows, "predictions": preds, "forgetting": forget}


def run_dfedprox(model_name, seed=0, tag="dfedprox"):
    return run_dfedavg(model_name, seed, prox_mu=config.FEDPROX_MU, tag=tag)


# ──────────────────────────────────────────────────────────────────────────────
STRATEGIES = {
    "pdfl":         run_pdfl,                       # proposed (verified fusion)
    "pdfl_uniform": lambda m, s=0, **kw: run_pdfl(m, s, weighting="equal",
                                                  tag="pdfl_uniform"),
    "pdfl_peercheck": lambda m, s=0, **kw: run_pdfl(m, s, mode="peer",
                                                    epsilon=0.02, abstain=False,
                                                  tag="pdfl_peercheck"),
    "pdfl_nofilter": lambda m, s=0, **kw: run_pdfl(m, s, always_accept=True,
                                                   tag="pdfl_nofilter"),
    "cwt":          lambda m, s=0, **kw: run_pdfl(m, s, handoff="copy",
                                                  tag="cwt"),  # sequential
    "cwt_robust":   lambda m, s=0, **kw: run_pdfl(m, s, handoff="copy_check",
                                                  tag="cwt_robust"),  # robust seq.
    "cwt_ewc":      lambda m, s=0, **kw: run_pdfl(m, s, handoff="copy",
                                                  ewc_lambda=config.EWC_LAMBDA[m],
                                                  tag="cwt_ewc"),
    "dfedavg":      run_dfedavg,                    # decentralized baselines
    "dfedprox":     run_dfedprox,                   # (same ring, unconditional)
    "local":        run_local_only,
    "central":      run_centralized,
    "fedavg":       run_fedavg,                     # server-based references
    "fedprox":      run_fedprox,
}


def _finalize(nodes, tag, model_name, seed):
    """Final metrics per node: the snapshot with the BEST calibration-set R²
    seen during the run (validation-based model selection on the shared
    public calibration set, applied identically to every strategy; the test
    set is never used for selection)."""
    rows, preds, forget = [], {}, []
    for nid, n in nodes.items():
        end = n.test_metrics(use_best=False)     # end-of-training state
        m = n.test_metrics(use_best=True)
        rows.append({"Strategy": tag, "Model": model_name, "Seed": seed,
                     "Node": nid, **m,
                     "Cal_R2": round(n.best_cal_r2, 6),
                     "Local_Val_R2": round(n.val_r2(), 6),
                     # compute accounting (equal-cycle audit)
                     "Epochs_Run": int(getattr(n, "epochs_run", 0)),
                     "Grad_Steps": int(getattr(n, "grad_steps", 0)),
                     "Train_Calls": int(getattr(n, "train_calls", 0)),
                     "End_R2": end["R2"], **n.extra_test_metrics()})
        for rec in getattr(n, "forget_log", []):
            forget.append({"Strategy": tag, "Model": model_name,
                           "Seed": seed, **rec})
        y, yp = n.test_predictions(use_best=True)
        preds[nid] = pd.DataFrame({"actual": y, "predicted": yp})
    return rows, preds, forget
