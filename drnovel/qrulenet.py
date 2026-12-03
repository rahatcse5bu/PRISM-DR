"""
Q-RuleNet — Quadrant-evidence Differentiable Rule Network for DR grading.

The International Clinical DR (ICDR) scale is *defined* by rules over lesion
evidence:
    0 No DR        : no abnormalities
    1 Mild NPDR    : microaneurysms (MA) only
    2 Moderate     : more than MA only, less than severe
    3 Severe NPDR  : 4-2-1 rule — any of
                       >~20 intraretinal haemorrhages in each of 4 quadrants
                       venous beading (VB) in >= 2 quadrants
                       IRMA in >= 1 quadrant
                     and no PDR
    4 PDR          : neovascularisation (NV) and/or vitreous/preretinal haem.

Q-RuleNet makes this definition the *output layer*:

  backbone ──► lesion density maps d_k(x) >= 0  (k = MA,HE,EX,SE,VB,IRMA,NV)
           ──► rotation-marginalised soft quadrant counts  n_{r,q,k}
           ──► differentiable ICDR / 4-2-1 logic (Poisson presence, exact
               Poisson-binomial "at least m of 4 quadrants", noisy-OR)
           ──► cumulative ordinal probabilities  c_j = P(grade >= j),
               monotone by construction
           ──► small, bounded, L1-penalised neural residual on the cumulative
               logits (keeps the rule path dominant and measurable)

Training adds Definition-Implied Count constraints (DIC): the grade label
alone implies that certain lesion counts are zero (Poisson NLL of a zero
observation = the expected count), e.g. grade 0 ⇒ all n_k = 0,
grade 1 ⇒ only MA, grade <= 3 ⇒ n_NV = 0.  This is free weak supervision for
the density maps from image-level labels only.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:  # pragma: no cover
    timm = None

from .code_enhance import CODELayer

LESIONS = ["MA", "HE", "EX", "SE", "VB", "IRMA", "NV"]
L = {n: i for i, n in enumerate(LESIONS)}


def soft_or(*ps):
    out = torch.ones_like(ps[0])
    for p in ps:
        out = out * (1 - p)
    return 1 - out


def quadrant_masks(h: int, w: int, n_rot: int = 4) -> torch.Tensor:
    """(n_rot, 4, h, w) hard sector masks around the image centre.

    The 4-2-1 rule only needs the *number* of quadrants that satisfy a
    criterion, which is invariant to quadrant labelling; it is not invariant
    to the partition's orientation, so we marginalise over n_rot rotations of
    the partition in [0, 90) degrees.  (Images are FOV-centred crops; for
    macula-centred photographs the centre approximates the posterior pole.)
    """
    ys = torch.linspace(-1, 1, h).view(h, 1).expand(h, w)
    xs = torch.linspace(-1, 1, w).view(1, w).expand(h, w)
    ang = torch.atan2(ys, xs)  # (-pi, pi]
    out = []
    for r in range(n_rot):
        th = (ang - r * (math.pi / 2) / n_rot) % (2 * math.pi)
        q = (th // (math.pi / 2)).long().clamp(0, 3)
        out.append(F.one_hot(q, 4).permute(2, 0, 1).float())
    return torch.stack(out)


class EvidenceHead(nn.Module):
    def __init__(self, cin: int, k: int = len(LESIONS), mid: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, mid, 3, padding=1, bias=False), nn.GroupNorm(16, mid), nn.GELU(),
            nn.Conv2d(mid, mid, 3, padding=1, bias=False), nn.GroupNorm(16, mid), nn.GELU(),
            nn.Conv2d(mid, k, 1),
        )
        # start with a low expected count per cell (rare lesions prior)
        nn.init.constant_(self.net[-1].bias, -10.0)  # ~0.05 lesions/type/image at init

    def forward(self, f):
        return F.softplus(self.net(f))  # densities >= 0 (expected count per cell)


def poisson_binomial_at_least(e: torch.Tensor, m: int) -> torch.Tensor:
    """Exact P(sum of independent Bernoulli(e_q) >= m).  e: (..., Q)."""
    Q = e.shape[-1]
    dist = torch.zeros(*e.shape[:-1], Q + 1, device=e.device, dtype=e.dtype)
    dist[..., 0] = 1.0
    for q in range(Q):
        p = e[..., q:q + 1]
        shifted = torch.cat([torch.zeros_like(dist[..., :1]), dist[..., :-1]], -1)
        dist = dist * (1 - p) + shifted * p
    return dist[..., m:].sum(-1)


class RuleLayer(nn.Module):
    """Differentiable ICDR + 4-2-1 logic on (rotation, quadrant, lesion) counts.

    No free temperatures for the quadrant logic: "criterion holds in >= m of 4
    quadrants" is the exact Poisson-binomial tail of per-quadrant exceedance
    probabilities.  Only the haemorrhage threshold (~20 per quadrant) and its
    softness are learnable, because weakly-supervised counts are uncalibrated.
    """

    def __init__(self, quadrants: bool = True):
        super().__init__()
        # quadrants=False: "relaxed" single-image rule.  The ETDRS 4-2-1 rule refers to
        # quadrants of the whole fundus; a single 45-degree photograph under-represents
        # some quadrants and graders do not count per quadrant (DR|GRADUATE, arXiv
        # 1910.11777, removes the quadrant concept for this reason).  The relaxed rule
        # uses image-level evidence: many haemorrhages OR any venous beading OR any IRMA.
        self.quadrants = quadrants
        self.log_tau_he = nn.Parameter(torch.tensor(math.log1p(20.0)))
        self.log_T = nn.Parameter(torch.tensor(math.log(0.4)))

    def forward(self, n_tot, n_q):
        """n_tot: (B,K) total expected counts; n_q: (B,R,4,K)."""
        p = 1 - torch.exp(-n_tot)  # Poisson P(>= 1 lesion of type k)
        P_any = soft_or(*[p[:, i] for i in range(p.shape[1])])
        M = soft_or(*[p[:, L[k]] for k in ["HE", "EX", "SE", "VB", "IRMA"]])
        if self.quadrants:
            e_he = torch.sigmoid((torch.log1p(n_q[..., L["HE"]]) - self.log_tau_he) / self.log_T.exp())
            e_vb = 1 - torch.exp(-n_q[..., L["VB"]])
            e_ir = 1 - torch.exp(-n_q[..., L["IRMA"]])
            A_he = poisson_binomial_at_least(e_he, 4)   # (B,R)
            A_vb = poisson_binomial_at_least(e_vb, 2)
            A_ir = poisson_binomial_at_least(e_ir, 1)
            S = soft_or(A_he, A_vb, A_ir).mean(1)  # marginalise partition rotation
            A_he, A_vb, A_ir = A_he.mean(1), A_vb.mean(1), A_ir.mean(1)
        else:
            A_he = torch.sigmoid((torch.log1p(n_tot[:, L["HE"]]) - self.log_tau_he) / self.log_T.exp())
            A_vb, A_ir = p[:, L["VB"]], p[:, L["IRMA"]]
            S = soft_or(A_he, A_vb, A_ir)
        # NOTE: PDR is also defined by vitreous/pre-retinal haemorrhage, which is not modelled;
        # c4 therefore relies on NV evidence only (stated limitation).
        c4 = p[:, L["NV"]]
        c3 = soft_or(S, c4)
        c2 = soft_or(M, c3)
        c1 = soft_or(P_any, c2)
        cum = torch.stack([c1, c2, c3, c4], 1)  # monotone by construction
        aux = dict(p=p, A_he=A_he, A_vb=A_vb, A_irma=A_ir, S=S, M=M)
        return cum, aux


ALPHA_MAX = 1.0


class QRuleNet(nn.Module):
    @property
    def res_alpha(self):
        return ALPHA_MAX * torch.sigmoid(self.res_alpha_raw)

    def __init__(self, backbone: str = "efficientnet_b3", pretrained: bool = True,
                 use_code: bool = True, use_rule: bool = True, n_rot: int = 4,
                 residual: bool = True, in_chans_raw: int = 3, les_aux: bool = False):
        super().__init__()
        self.use_code, self.use_rule, self.residual = use_code, use_rule, residual
        # les_aux: auxiliary typed-lesion density head trained on the SAME lesion masks as PRISM
        # (control baseline: lesion supervision without the rule head / scene model)
        self.les_aux = les_aux
        if les_aux:
            self.les_aux_head = EvidenceHead(256)
        self.code = CODELayer() if use_code else None
        in_ch = CODELayer.N_OUT if use_code else in_chans_raw
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                          out_indices=(-2, -1), in_chans=in_ch)
        chs = self.backbone.feature_info.channels()
        self.fuse = nn.Conv2d(chs[0] + chs[1], 256, 1)
        self.n_rot = n_rot
        self._qcache = {}
        if use_rule:
            self.evidence = EvidenceHead(256)
            self.rule = RuleLayer()
        if residual or not use_rule:
            self.res_mlp = nn.Sequential(nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.3), nn.Linear(256, 4))
            # bounded residual: delta = alpha * tanh(mlp)
            # bounded residual weight alpha = ALPHA_MAX * sigmoid(raw) <= 1 (init 0.5): the residual
            # can shift each cumulative logit by at most 1, so it cannot override the rule path
            self.res_alpha_raw = nn.Parameter(torch.tensor(0.0))

    def _q(self, h, w, device):
        key = (h, w, str(device))
        if key not in self._qcache:
            self._qcache[key] = quadrant_masks(h, w, self.n_rot).to(device)
        return self._qcache[key]

    def forward(self, x, mask):
        if self.use_code:
            with torch.autocast(device_type=x.device.type, enabled=False):
                x = self.code(x.float(), mask.float())
        f1, f2 = self.backbone(x)
        f2 = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        f = F.gelu(self.fuse(torch.cat([f1, f2], 1)))
        m = F.interpolate(mask, size=f.shape[-2:], mode="area")
        out = {}
        if self.les_aux:
            with torch.autocast(device_type=f.device.type, enabled=False):
                out["les_density"] = self.les_aux_head(f.float()) * m.float()
        if self.use_rule:
            d = self.evidence(f) * m                                  # B,K,h,w
            Q = self._q(f.shape[-2], f.shape[-1], f.device)            # R,4,h,w
            with torch.autocast(device_type=f.device.type, enabled=False):
                d = d.float()
                n_q = torch.einsum("bkhw,rqhw->brqk", d, Q)
                n_tot = d.sum((-2, -1))
                cum, aux = self.rule(n_tot, n_q)
                logit = torch.logit(cum.clamp(1e-5, 1 - 1e-5))
            out.update(density=d, n_tot=n_tot, aux=aux, rule_cum=cum)
        else:
            logit = torch.zeros(x.shape[0], 4, device=x.device)
        if self.residual or not self.use_rule:
            g = (f * m).sum((-2, -1)) / m.sum((-2, -1)).clamp_min(1.0)
            if self.use_rule:
                delta = self.res_alpha * torch.tanh(self.res_mlp(g))  # bounded residual
            else:
                delta = self.res_mlp(g)  # baseline: plain cumulative-logit ordinal head
            logit = logit + delta.float()
            out["delta"] = delta
        cum = torch.sigmoid(logit.float())
        cum = torch.cummin(cum, dim=1).values  # enforce monotone after residual
        out["cum"] = cum
        out["expected_grade"] = cum.sum(1)
        return out


def ordinal_targets(y: torch.Tensor) -> torch.Tensor:
    return (y.view(-1, 1) > torch.arange(4, device=y.device).view(1, 4)).float()


def dic_loss(n_tot: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Definition-Implied Count constraints (Poisson NLL of zero observations)."""
    zero = torch.zeros_like(n_tot)
    g0 = (y == 0).float().unsqueeze(1)
    g1 = (y == 1).float().unsqueeze(1)
    le3 = (y <= 3).float()
    not_ma = torch.ones(n_tot.shape[1], device=n_tot.device)
    not_ma[L["MA"]] = 0
    nll = (g0 * n_tot).sum(1) + (g1 * n_tot * not_ma).sum(1) + le3 * n_tot[:, L["NV"]]
    # grade 1 also *implies* MA present: -log(1 - exp(-n_MA))
    pos_ma = -(torch.log1p(-torch.exp(-n_tot[:, L["MA"]].clamp_min(1e-4)) + 1e-6)) * (y == 1).float()
    return (torch.log1p(nll) + 0.2 * pos_ma).mean() + 0 * zero.sum()


def qrule_loss(out: dict, y: torch.Tensor, lam_dic: float = 0.1, lam_res: float = 1e-3,
               lam_rule: float = 0.5, model: QRuleNet | None = None):
    t = ordinal_targets(y)
    cum = out["cum"].clamp(1e-5, 1 - 1e-5)
    loss = F.binary_cross_entropy(cum, t)
    logs = {"ord": loss.item()}
    if "rule_cum" in out:
        # keep the pure-rule path predictive on its own (so it cannot be bypassed)
        lr = F.binary_cross_entropy(out["rule_cum"].clamp(1e-5, 1 - 1e-5), t)
        ld = dic_loss(out["n_tot"], y)
        loss = loss + lam_rule * lr + lam_dic * ld
        logs.update(rule=lr.item(), dic=ld.item())
    if model is not None and model.use_rule and hasattr(model, "res_alpha"):
        loss = loss + lam_res * model.res_alpha.abs()
    return loss, logs
