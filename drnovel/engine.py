"""Training / evaluation engine for the DR experiments (single file, Kaggle-friendly)."""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import torch
from sklearn.metrics import cohen_kappa_score, roc_auc_score
from torch.utils.data import DataLoader

from .data import DRDataset, DRLesionDataset
from .prism import PRISM, SUP, gauss1d, lesion_metrics, lesion_supervision_loss, pc_tta, prism_loss, sep_conv
from .qrulenet import L, QRuleNet, qrule_loss

# name -> (input mode, model kwargs, loss kwargs[, model family])
VARIANTS = {
    "E0_raw_coral":      ("raw",   dict(use_code=False, use_rule=False), {}),
    "E1_ben_coral":      ("ben",   dict(use_code=False, use_rule=False), {}),
    "E2_clahe_coral":    ("clahe", dict(use_code=False, use_rule=False), {}),
    "E3_code_coral":     ("code",  dict(use_code=True,  use_rule=False), {}),
    "E4_raw_qrule":      ("raw",   dict(use_code=False, use_rule=True),  {}),
    "E5_code_qrule":     ("code",  dict(use_code=True,  use_rule=True),  {}),            # full method
    "E6_code_qrule_noDIC": ("code", dict(use_code=True, use_rule=True),  dict(lam_dic=0.0)),
    "E7_code_qrule_rot1":  ("code", dict(use_code=True, use_rule=True, n_rot=1), {}),
    "E8_code_qrule_nores": ("code", dict(use_code=True, use_rule=True, residual=False), {}),
    # ---- PRISM-DR (physics-rendered inverse structured model) -------------------
    "P1_prism_full":      ("lin", dict(), {}, "prism"),
    "P2_prism_cbm":       ("lin", dict(head="linear"), {}, "prism"),       # learned concept head
    "P3_prism_norender":  ("lin", dict(render=False), {}, "prism"),        # no physics decoder
    "P4_prism_noswap":    ("lin", dict(swap=False), {}, "prism"),          # no camera-swap consistency
    "P5_prism_rotframe":  ("lin", dict(frame="rotation"), {}, "prism"),    # no anatomical frame
    "P6_prism_noDIC":     ("lin", dict(), dict(lam_dic=0.0), "prism"),
    "P7_prism_nofallback": ("lin", dict(frame="anatomical_hard"), {}, "prism"),  # no confidence fallback
    "P8_prism_nonuisance": ("lin", dict(nuisance=False), {}, "prism"),          # no sheen/choroid/robust loss
    "P9_prism_fixedsize":  ("lin", dict(marks=False), {}, "prism"),             # one size per lesion type
    "P10_prism_nomask":    ("lin", dict(), dict(use_masks=False), "prism"),     # no IDRiD/DDR lesion masks
    "P11_prism_coarse":    ("lin", dict(fine=False), {}, "prism"),            # lesion maps at stride 4 (no fine branch)
    "P12_prism_relaxedrule": ("lin", dict(rule_quadrants=False), {}, "prism"),  # single-image rule, no quadrants
    # ---- controls for the P3 > E1 result (session 3) --------------------------------
    "P2b_prism_cbm_norender": ("lin", dict(head="linear", render=False), {}, "prism"),  # P3 with a learned head
    "E1L_ben_coral_lesaux":  ("ben", dict(use_code=False, use_rule=False, les_aux=True), {}),  # E1 + same masks
    "E1Lraw_raw_coral_lesaux": ("raw", dict(use_code=False, use_rule=False, les_aux=True), {}),  # E1L without Ben Graham
}


def _spec(variant):
    v = VARIANTS[variant]
    return (v[0], v[1], v[2], v[3] if len(v) > 3 else "qrule")


def qwk(y, p):
    return cohen_kappa_score(y, p, weights="quadratic")


def apply_thr(s, thr):
    return np.digitize(s, np.sort(thr))


def fit_thresholds(score, y, init=(0.5, 1.5, 2.5, 3.5)):
    """Coordinate search on the 4 cut-points of the expected-grade score (max QWK)."""
    thr = np.array(init, float)
    best = qwk(y, apply_thr(score, thr))
    for _ in range(3):
        for j in range(4):
            for c in np.linspace(thr[j] - 0.6, thr[j] + 0.6, 49):
                t = thr.copy(); t[j] = c
                k = qwk(y, apply_thr(score, t))
                if k > best:
                    best, thr = k, t
    return np.sort(thr), best


def ece(probs, y, pred=None, n_bins=15):
    """Expected calibration error of the predictions actually scored.
    pred: the thresholded predictions (default argmax); confidence = model probability of
    the predicted class, so calibration is measured for the same predictions as QWK."""
    if pred is None:
        pred = probs.argmax(1)
    conf = probs[np.arange(len(pred)), pred]
    acc = (pred == y).astype(float)
    # bin index in [0, n_bins-1]; conf == 0 goes to the first bin (a strict "conf > 0" test would
    # silently drop zero-confidence predictions and report ECE = 0 for a degenerate model)
    idx = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)
    e = 0.0
    for b_ in range(n_bins):
        sel = idx == b_
        if sel.any():
            e += sel.mean() * abs(acc[sel].mean() - conf[sel].mean())
    return e


def predict(model, loader, device, tta=True, pc_tta_steps=0, return_scores=False, pc_tta_lr=0.05):
    """tta: horizontal-flip averaging.  pc_tta_steps>0: PRISM physics-constrained TTA.
    return_scores: also return the per-image PRISM re-rendering residual (NaN for others)."""
    model.eval()
    S, R, C, Y, U = [], [], [], [], []
    for x, m, y in loader:
        x, m = x.to(device, non_blocking=True), m.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            views = [(x, m), (torch.flip(x, [-1]), torch.flip(m, [-1]))] if tta else [(x, m)]
            cs, rs, us = [], [], []
            for xv, mv in views:
                if pc_tta_steps > 0:
                    o = pc_tta(model, xv, mv, steps=pc_tta_steps, lr=pc_tta_lr)  # fp32 inside
                else:
                    with torch.no_grad():
                        o = model(xv, mv)
                        if not torch.isfinite(o["cum"]).all():
                            # fp16 overflow on a few external images (seen for E1/P3 on Messidor-2/DDR):
                            # recompute this batch in fp32 instead of propagating NaN into the metrics
                            with torch.autocast(device_type=device.type, enabled=False):
                                o = model(xv.float(), mv.float())
                cs.append(o["cum"].float().detach()); rs.append(o.get("rule_cum", o["cum"]).float().detach())
                us.append(o["ood_score"].float().detach() if "ood_score" in o
                          else torch.full((xv.shape[0],), float("nan"), device=xv.device))
            cum, rc, uu = sum(cs) / len(cs), sum(rs) / len(rs), sum(us) / len(us)
        C.append(cum.cpu()); R.append(rc.cpu()); Y.append(y); U.append(uu.cpu())
    C, R, Y, U = torch.cat(C).numpy(), torch.cat(R).numpy(), torch.cat(Y).numpy(), torch.cat(U).numpy()
    return (C, R, Y, U) if return_scores else (C, R, Y)


def cum_to_probs(cum):
    c = np.concatenate([np.ones((len(cum), 1)), cum, np.zeros((len(cum), 1))], 1)
    return np.clip(c[:, :-1] - c[:, 1:], 0, 1)


def metrics(cum, y, thr=None):
    bad = ~np.isfinite(cum).all(1)
    if bad.any():   # last-resort guard so a finished run is never lost at the final evaluation
        print(f"WARNING: {int(bad.sum())} non-finite prediction rows set to 0.5")
        cum = np.where(np.isfinite(cum), cum, 0.5)
    s = cum.sum(1)
    if thr is None:
        thr, _ = fit_thresholds(s, y)
    pred = apply_thr(s, thr)
    probs = cum_to_probs(cum)
    out = dict(qwk=float(qwk(y, pred)), acc=float((pred == y).mean()), ece=float(ece(probs, y, pred)))
    out["n_nonfinite"] = int(bad.sum())
    ref = (y >= 2).astype(int)  # referable DR
    if 0 < ref.sum() < len(ref):
        out["auc_referable"] = float(roc_auc_score(ref, cum[:, 1]))
    if 0 < (y >= 1).sum() < len(y):
        out["auc_any"] = float(roc_auc_score((y >= 1).astype(int), cum[:, 0]))
    return out, thr


def selective(cum, y, thr, score, covs=(0.9, 0.8)):
    """Selective prediction: keep the images with the LOWEST score (most trusted).
    Returns AURC (area under the risk-coverage curve, 0/1 error; lower is better)
    and QWK / accuracy at fixed coverages."""
    pred = apply_thr(cum.sum(1), thr)
    err = (pred != y).astype(float)
    order = np.argsort(score, kind="stable")
    n = len(y)
    out = {"aurc": float((np.cumsum(err[order]) / np.arange(1, n + 1)).mean())}
    for c in covs:
        keep = order[:max(2, int(round(c * n)))]
        out[f"acc@{int(c * 100)}"] = float((pred[keep] == y[keep]).mean())
        out[f"qwk@{int(c * 100)}"] = float(qwk(y[keep], pred[keep])) if len(np.unique(y[keep])) > 1 else float("nan")
    return out


def _rank(a):
    r = np.empty(len(a)); r[np.argsort(a, kind="stable")] = np.arange(len(a)); return r


def selective_all(cum, y, thr, resid):
    """Confidence-based abstention for every model; physics-residual and combined for PRISM."""
    conf_score = 1.0 - cum_to_probs(cum).max(1)
    out = {f"sel_conf_{k}": v for k, v in selective(cum, y, thr, conf_score).items()}
    if np.isfinite(resid).all():
        out.update({f"sel_resid_{k}": v for k, v in selective(cum, y, thr, resid).items()})
        comb = _rank(conf_score) + _rank(resid)
        out.update({f"sel_comb_{k}": v for k, v in selective(cum, y, thr, comb).items()})
    return out


def aux_lesion_loss(out, pts, counts, lam_map=1.0, lam_tot=0.5, lam_bound=0.5):
    """Lesion-mask supervision for the control baseline (E1L): the map, image-count and
    grade-bound terms of prism.lesion_supervision_loss, applied to an auxiliary density head."""
    lam = out["les_density"].float()
    B, K, h, w = lam.shape
    dev = lam.device
    sup_idx = torch.tensor([L[t] for t in SUP], device=dev)
    valid = pts[..., 0] >= 0
    t = pts[..., 0].clamp_min(0).long()
    ix = ((pts[..., 1] + 1) / 2 * (w - 1)).round().clamp(0, w - 1).long()
    iy = ((pts[..., 2] + 1) / 2 * (h - 1)).round().clamp(0, h - 1).long()
    T = torch.zeros(B, K * h * w, device=dev).scatter_add_(1, t * h * w + iy * w + ix, valid.float()).view(B, K, h, w)
    mass = T[:, sup_idx].sum((-2, -1))
    scale = torch.where(mass > 0, counts / mass.clamp_min(1), torch.ones_like(mass))
    T[:, sup_idx] = T[:, sup_idx] * scale.view(B, -1, 1, 1)
    tol = max(1.0, h / 128.0)
    k1 = gauss1d(torch.full((K,), tol, device=dev), int(math.ceil(2 * tol)), peak_norm=False)
    lb, tb = sep_conv(lam, k1)[:, sup_idx], sep_conv(T, k1)[:, sup_idx]
    n_img = counts.sum(1) + 1.0
    l_map = ((lb - tb * torch.log(lb + 1e-6)) - (tb - tb * torch.log(tb + 1e-6))).sum((-3, -2, -1)) / n_img
    n = lam[:, sup_idx].sum((-2, -1))
    dev_ = 2 * (n - counts + counts * (torch.log(counts + 1e-6) - torch.log(n + 1e-6)))
    l_tot = (dev_ / (counts + 1.0)).mean(1)
    cum = out["cum"].float().clamp(1e-5, 1 - 1e-5)
    b1 = (counts.sum(1) > 0).float()
    b2 = (counts[:, 1:].sum(1) > 0).float()
    l_b = (-(torch.log(cum[:, 0]) * b1) - (torch.log(cum[:, 1]) * b2)).mean()
    loss = lam_map * l_map.mean() + lam_tot * l_tot.mean() + lam_bound * l_b
    return loss, {"les_map": l_map.mean().item(), "les_tot": l_tot.mean().item(), "les_bound": l_b.item()}


@torch.no_grad()
def aux_lesion_metrics(model, loader, device):
    """Held-out count faithfulness of the auxiliary head (same metrics as prism.lesion_metrics, no disc)."""
    from scipy.stats import spearmanr
    model.eval()
    P, T = [], []
    for x, m, _, pts, counts, disc in loader:
        o = model(x.to(device), m.to(device))
        P.append(o["les_density"].float().sum((-2, -1))[:, [L[t] for t in SUP]].cpu()); T.append(counts)
    P, T = torch.cat(P).numpy(), torch.cat(T).numpy()
    res = {}
    for j, t in enumerate(SUP):
        res[f"les_{t}_mae"] = float(np.abs(P[:, j] - T[:, j]).mean())
        if np.std(T[:, j]) > 0:
            res[f"les_{t}_spearman"] = float(spearmanr(P[:, j], T[:, j]).correlation)
        y = (T[:, j] > 0).astype(int)
        if 0 < y.sum() < len(y):
            res[f"les_{t}_presence_auc"] = float(roc_auc_score(y, P[:, j]))
    return res


def make_model(variant, backbone, pretrained=True):
    mode, mk, lk, fam = _spec(variant)
    if fam == "prism":
        return mode, PRISM(backbone=backbone, pretrained=pretrained, **mk), lk
    return mode, QRuleNet(backbone=backbone, pretrained=pretrained, **mk), lk


def train_variant(variant, train_df, val_df, ext_sets: dict, cfg: dict, out_dir: str, log=print,
                  mask_sets: dict | None = None):
    """Train one variant; select by val QWK; evaluate on external sets with *frozen* val thresholds.

    mask_sets: optional {'train': df, 'test': df} from data.build_lesion_cache (IDRiD/DDR lesion
    masks).  PRISM variants interleave one mask batch every cfg['mask_every'] grading steps
    (lesion-point, count, size, disc and grade-bound supervision) unless use_masks=False."""
    os.makedirs(out_dir, exist_ok=True)
    seed = cfg.get("seed", 0)
    torch.manual_seed(seed); np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mode, model, lk = make_model(variant, cfg["backbone"], cfg.get("pretrained", True))
    lk = dict(lk)
    use_masks = lk.pop("use_masks", True)
    model = model.to(device)
    is_prism = isinstance(model, PRISM)
    les_aux = bool(getattr(model, "les_aux", False))
    use_masks = bool(use_masks and (is_prism or les_aux) and mask_sets and len(mask_sets.get("train", [])) > 0)
    loss_fn = prism_loss if is_prism else qrule_loss
    bs = cfg.get("bs_prism", cfg["bs"]) if is_prism else cfg["bs"]
    nw = cfg.get("workers", 4)
    dl = lambda df, tr: DataLoader(DRDataset(df, mode, train=tr, photometric=cfg.get("photometric", True)),
                                   batch_size=bs, shuffle=tr, num_workers=nw, pin_memory=True,
                                   drop_last=tr, persistent_workers=nw > 0)
    tl, vl = dl(train_df, True), dl(val_df, False)
    if use_masks:
        mdl = lambda df, tr: DataLoader(DRLesionDataset(df, "lin" if is_prism else mode, train=tr, photometric=cfg.get("photometric", True)),
                                        batch_size=bs, shuffle=tr, num_workers=nw, pin_memory=True, drop_last=tr,
                                        persistent_workers=nw > 0)
        mtl = mdl(mask_sets["train"], True)
        m_iter = iter(mtl)
        mask_every = cfg.get("mask_every", 2)
    code_params = [p for n, p in model.named_parameters() if n.startswith("code.")]
    is_bb = lambda n: n.startswith("backbone.") or n.startswith("cam.net.")
    head_params = [p for n, p in model.named_parameters() if not is_bb(n) and not n.startswith("code.")]
    bb_params = [p for n, p in model.named_parameters() if is_bb(n)]
    opt = torch.optim.AdamW([
        dict(params=bb_params, lr=cfg["lr"]),
        dict(params=head_params, lr=cfg["lr"] * 5),
        dict(params=code_params, lr=cfg["lr"] * 2, weight_decay=0.0),
    ], weight_decay=1e-4)
    accum = max(1, int(cfg.get("accum", 1)))       # gradient accumulation (OOM fallback keeps the effective batch)
    max_steps = cfg.get("max_steps")                 # smoke test: stop each epoch after this many batches
    n_batches = min(len(tl), max_steps) if max_steps else len(tl)
    steps = max(1, cfg["epochs"] * n_batches // accum)
    warm = max(1, int(0.05 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best, best_state, hist = -1, None, []
    step_i = 0
    t_train, n_train = 0.0, 0
    for ep in range(cfg["epochs"]):
        model.train(); t0 = time.time(); agg = {}
        if is_prism:  # anneal the disc-localisation warm-up prior over the first 30 % of training
            model.anat_warm = max(0.05, 1.0 - ep / max(1.0, 0.3 * cfg["epochs"]))
        opt.zero_grad(set_to_none=True)
        for b_i, (x, m, y) in enumerate(tl):
            if max_steps and b_i >= max_steps:
                break
            t_b = time.time()
            x, m, y = x.to(device, non_blocking=True), m.to(device, non_blocking=True), y.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                out = model(x, m)
            loss, logs = loss_fn(out, y, model=model, **lk)
            if use_masks and step_i % mask_every == 0:
                try:
                    mb = next(m_iter)
                except StopIteration:
                    m_iter = iter(mtl); mb = next(m_iter)
                xm, mm, _, pts, cnt, dsc = (t_.to(device, non_blocking=True) if torch.is_tensor(t_) else t_ for t_ in mb)
                if is_prism:
                    swap0, model.swap = model.swap, False   # no camera-swap pass on mask batches (compute)
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        om = model(xm, mm)
                    model.swap = swap0
                    lm, lml = lesion_supervision_loss(model, om, pts.float(), cnt.float(), dsc.float())
                    loss = loss + cfg.get("lam_mask", 1.0) * (lm + om["aux_loss"])
                else:   # control baseline: same masks, same map / count / grade-bound terms
                    with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                        om = model(xm, mm)
                    lm, lml = aux_lesion_loss(om, pts.float(), cnt.float())
                    loss = loss + cfg.get("lam_mask", 1.0) * lm
                logs.update(lml)
            step_i += 1
            scaler.scale(loss / accum).backward()
            if step_i % accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(opt); scaler.update(); sched.step()
                opt.zero_grad(set_to_none=True)
            for k, v in logs.items():
                agg[k] = agg.get(k, 0) + v / n_batches
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_train += time.time() - t_b; n_train += 1
        C, R, Y = predict(model, vl, device, tta=False)
        mv, _ = metrics(C, Y)
        rec = dict(epoch=ep, **{f"train_{k}": round(v, 4) for k, v in agg.items()},
                   val_qwk=round(mv["qwk"], 4), sec=round(time.time() - t0, 1))
        if getattr(model, "use_rule", False) and hasattr(model, "res_alpha"):
            rec["res_alpha"] = round(model.res_alpha.item(), 4)
        hist.append(rec); log(json.dumps(rec))
        if mv["qwk"] > best:
            best = mv["qwk"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(out_dir, f"{variant}_s{seed}.pt"))
    # final evaluation: thresholds fitted on val ONLY, then frozen for external sets
    t_eval = time.time()
    C, R, Y, U = predict(model, vl, device, tta=True, return_scores=True)
    res = {"variant": variant, "seed": seed, "train_sec_per_batch": t_train / max(1, n_train),
           "batch_size": bs, "accum": accum,
           "peak_mem_gb": (torch.cuda.max_memory_allocated() / 1e9) if device.type == "cuda" else float("nan")}
    preds = {"val_stem": np.asarray(val_df.stem.values), "val_y": Y, "val_cum": C, "val_rule": R, "val_ood": U}
    mv, thr = metrics(C, Y)
    res.update({f"val_{k}": v for k, v in mv.items()})
    res.update({f"val_{k}": v for k, v in selective_all(C, Y, thr, U).items()})
    preds["thr"] = thr
    if getattr(model, "use_rule", False):
        mr, thr_r = metrics(R, Y)
        res["val_rule_only_qwk"] = mr["qwk"]
    for name, edf in ext_sets.items():
        el = dl(edf, False)
        C, R, Y, U = predict(model, el, device, tta=True, return_scores=True)
        preds.update({f"{name}_stem": np.asarray(edf.stem.values), f"{name}_y": Y, f"{name}_cum": C,
                      f"{name}_rule": R, f"{name}_ood": U})
        me, _ = metrics(C, Y, thr)
        res.update({f"{name}_{k}": v for k, v in me.items()})
        res.update({f"{name}_{k}": v for k, v in selective_all(C, Y, thr, U).items()})
        mo, _ = metrics(C, Y)  # oracle-threshold QWK (upper bound, reported separately)
        res[f"{name}_qwk_oracle_thr"] = mo["qwk"]
        if getattr(model, "use_rule", False):
            mr, _ = metrics(R, Y, thr_r)
            res[f"{name}_rule_only_qwk"] = mr["qwk"]
        if (is_prism and cfg.get("pc_tta_steps", 0) > 0 and model.render_on
                and name in cfg.get("pc_tta_sets", [name])):   # PC-TTA is costly: restrict to listed sets
            C2, _, Y2, U2 = predict(model, el, device, tta=True, pc_tta_steps=cfg["pc_tta_steps"],
                                   pc_tta_lr=cfg.get("pc_tta_lr", 0.05), return_scores=True)
            mt, _ = metrics(C2, Y2, thr)
            res.update({f"{name}_pctta_{k}": v for k, v in mt.items()})
            preds.update({f"{name}_pctta_cum": C2, f"{name}_pctta_ood": U2})
            # does adaptation actually change the explanation?  re-render residual before/after
            res[f"{name}_pctta_resid_before"] = float(np.nanmean(U))
            res[f"{name}_pctta_resid_after"] = float(np.nanmean(U2))
    if is_prism and mask_sets and len(mask_sets.get("test", [])) > 0:
        tst = DataLoader(DRLesionDataset(mask_sets["test"], "lin", train=False), batch_size=bs, shuffle=False,
                         num_workers=nw)
        res.update(lesion_metrics(model, tst, device))
    elif les_aux and mask_sets and len(mask_sets.get("test", [])) > 0:
        tst = DataLoader(DRLesionDataset(mask_sets["test"], mode, train=False), batch_size=bs, shuffle=False,
                         num_workers=nw)
        res.update(aux_lesion_metrics(model, tst, device))
    if getattr(model, "use_rule", False) and hasattr(model, "res_alpha"):
        res["final_res_alpha"] = float(model.res_alpha.item())
    res["eval_sec"] = time.time() - t_eval
    # per-image predictions (paired bootstrap across variants needs them); written BEFORE the json,
    # because the json is the "job finished" marker used for resuming
    np.savez_compressed(os.path.join(out_dir, f"{variant}_s{seed}_preds.npz"), **preds)
    with open(os.path.join(out_dir, f"{variant}_s{seed}.json"), "w") as f:
        json.dump(dict(result=res, history=hist, cfg={k: v for k, v in cfg.items() if isinstance(v, (int, float, str, bool, list, type(None)))}), f, indent=1)
    log(json.dumps(res))
    return res, model
