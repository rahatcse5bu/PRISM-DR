"""
PRISM-DR — Physics-Rendered Inverse Structured Model for diabetic retinopathy.

Thesis: a DR grader should *explain the photograph* through a differentiable
model of fundus image formation, and grade only from the part of that
explanation that belongs to the retina's pathology.  Acquisition nuisances
(camera response, illumination, haze, blur) are then factored out by
construction instead of by data augmentation or adversarial alignment.

    x ──► CameraNet ──► θ_cam = {illumination polynomial ℓ, gain g, gamma γ,
    │                           haze (t, A), PSF σ_b}            (25 numbers)
    │          │
    │          ▼  analytic inversion  x̃ = (x^γ − (1−t)A) / (t · g · e^ℓ)
    │      canonical relative OD   u = −log(x̃ · e^{B_REF})
    │          │
    │          ▼
    │     RetinaEncoder (timm backbone + FPN) ──► scene z = {
    │          c_bg   : 2 background chromophores (Hb_choroid, melanin), 1/32 res
    │          v      : vessel density (tubular prior), 1/4 res
    │          disc,f : one parametric optic disc + one fovea (soft-argmax)
    │          λ_k    : 7 typed lesion intensities (MA,HE,EX,SE,VB,IRMA,NV), 1/4 res
    │     }
    │          │
    │          ├──► Differentiable renderer:
    │          │     OD = S_bg c_bg + a_v v s_hb + disc + fovea
    │          │          + Σ_k a_k (λ_k ⊛ ψ_{σ_k}) s_k          (Beer–Lambert)
    │          │     x̂ = blur_σb( t · g e^ℓ e^{−B_REF−OD} + (1−t)A )^{1/γ}
    │          │     L_rec(x̂, x)  ← self-supervised, every image, every domain
    │          │
    │          └──► counts in the *predicted anatomical frame*
    │                (fovea-centred, disc–fovea axis = horizontal raphe)
    │                ──► differentiable ICDR / 4-2-1 rule layer ──► P(grade ≥ j)
    │
    └── training: camera-swap consistency (re-render x̃ under random θ′, demand
        identical lesion counts);  test: physics-constrained TTA (refit CameraNet
        only by L_rec on unlabeled target images).

Identifiability UNDER STATED PRIORS (not "by construction": per-channel gamma trades off
against signatures/amplitudes, and CameraNet and the encoder can compensate for each other;
the RGB signature angles show spatial priors do most of the work -- see FINAL_PROPOSAL §5):
  * achromatic illumination ℓ(x)·1 vs chromatic background S_bg c_bg: with
    [1, s_hb, s_mel] linearly independent the 3 OD channels determine the 3
    low-frequency unknowns per pixel uniquely;
  * vessels vs dark lesions: tubular (Hessian) prior on v, blob footprints for λ;
  * MA vs HE: footprint size ranges (clinical micrometres → pixels);
  * EX vs SE (CWS): spectral signatures (yellow vs white hyper-reflectance);
  * optic disc vs exudates: exactly one parametric disc per image.
  VB / IRMA / NV share a vascular signature and footprint; they are separated
  only by the grading logic (stated as a limitation).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
except ImportError:  # pragma: no cover
    timm = None

from .code_enhance import B_REF
from .qrulenet import ALPHA_MAX, LESIONS, L, RuleLayer, dic_loss, quadrant_masks

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _u(v):
    v = torch.as_tensor(v, dtype=torch.float32)
    return v / v.norm()


# Spectral signatures in relative OD (positive = absorbs more than background).
S_HB = _u([0.15, 0.75, 0.64])        # haemoglobin (retinal vessels / red lesions)
S_HB_CH = _u([0.30, 0.70, 0.65])     # choroidal haemoglobin (background)
S_MEL = _u([0.40, 0.57, 0.72])       # melanin (monotone decreasing with wavelength)
S_MP = _u([0.02, 0.25, 0.97])        # macular pigment (blue absorber)
S_DISC = _u([-0.45, -0.65, -0.60])   # optic disc: pale, hyper-reflective
S_EX = _u([-0.62, -0.64, -0.45])     # hard exudate: yellow hyper-reflective
S_SE = _u([-0.58, -0.58, -0.58])     # cotton-wool spot: white hyper-reflective
SIG_PRIOR = {"MA": S_HB, "HE": S_HB, "EX": S_EX, "SE": S_SE, "VB": S_HB, "IRMA": S_HB, "NV": S_HB}
# footprint Gaussian sigma ranges in px at a 256-px render of a ~12 mm field
# (~47 µm/px): MA < 125 µm; HE 125 µm–1.5 mm; EX 30–500 µm; CWS 0.3–1 mm; vascular thin
SIGMA_RANGE = {"MA": (0.5, 1.2), "HE": (1.2, 8.0), "EX": (0.6, 5.0), "SE": (3.0, 10.0),
               "VB": (0.5, 2.0), "IRMA": (0.5, 2.0), "NV": (0.5, 2.0)}
AMP_INIT = {"MA": 0.6, "HE": 0.6, "EX": 0.4, "SE": 0.3, "VB": 0.4, "IRMA": 0.4, "NV": 0.4}

N_ILL = 14  # monomials x^i y^j, 1 <= i+j <= 4 (constant term absorbed by gain)
N_CAM = N_ILL + 3 + 3 + 1 + 3 + 1  # β, log g, log γ, t, A, σ_b


# ----------------------------------------------------------------------------
# small differentiable image ops
# ----------------------------------------------------------------------------
def _coords(h, w, device):
    ys = torch.linspace(-1, 1, h, device=device).view(h, 1).expand(h, w)
    xs = torch.linspace(-1, 1, w, device=device).view(1, w).expand(h, w)
    return xs, ys


def illum_basis(h, w, device):
    xs, ys = _coords(h, w, device)
    out = [xs ** i * ys ** (d - i) for d in range(1, 5) for i in range(d + 1)]
    return torch.stack(out)  # (14,h,w)


def gauss1d(sigma, radius, peak_norm=True):
    """sigma: (C,) -> (C, 2r+1) kernels."""
    t = torch.arange(-radius, radius + 1, device=sigma.device, dtype=sigma.dtype)
    k = torch.exp(-0.5 * (t.view(1, -1) / sigma.view(-1, 1).clamp_min(1e-3)) ** 2)
    return k if peak_norm else k / k.sum(1, keepdim=True)


def sep_conv(x, k):
    """Depthwise separable conv. x: (N,C,H,W); k: (C,ks)."""
    C, ks = k.shape
    p = ks // 2
    x = F.conv2d(F.pad(x, (p, p, 0, 0)), k.view(C, 1, 1, ks), groups=C)
    return F.conv2d(F.pad(x, (0, 0, p, p)), k.view(C, 1, ks, 1), groups=C)


def per_image_blur(x, sigma, radius=4):
    """x: (B,C,H,W), sigma: (B,) -> blur each image with its own Gaussian PSF."""
    B, C, H, W = x.shape
    k = gauss1d(sigma.repeat_interleave(C), radius, peak_norm=False)  # (B*C, ks)
    return sep_conv(x.reshape(1, B * C, H, W), k).view(B, C, H, W)


def soft_argmax(logits, mask, temp=1.0):
    """logits (B,P,h,w), mask (B,1,h,w) -> (B,P,2) in [-1,1] (x,y), plus probs."""
    B, P, h, w = logits.shape
    lg = (logits / temp).masked_fill(mask < 0.5, -1e4)
    p = F.softmax(lg.flatten(2), -1).view(B, P, h, w)
    xs, ys = _coords(h, w, logits.device)
    return torch.stack([(p * xs).sum((-2, -1)), (p * ys).sum((-2, -1))], -1), p


_KXX = torch.tensor([[0, 0, 0], [1, -2, 1], [0, 0, 0]], dtype=torch.float32)
_KXY = torch.tensor([[1, 0, -1], [0, 0, 0], [-1, 0, 1]], dtype=torch.float32) / 4


def blobness_penalty(v, m):
    """Mean of v * (|λ_small|/|λ_large|) of the Hessian: ~0 on tubes, ~1 on blobs."""
    vs = F.avg_pool2d(v, 3, 1, 1)
    k = torch.stack([_KXX, _KXX.t(), _KXY]).unsqueeze(1).to(v)
    H = F.conv2d(vs, k, padding=1)
    dxx, dyy, dxy = H[:, 0:1], H[:, 1:2], H[:, 2:3]
    tr, disc = dxx + dyy, torch.sqrt((dxx - dyy) ** 2 + 4 * dxy ** 2 + 1e-8)
    l1, l2 = (tr + disc) / 2, (tr - disc) / 2
    r = torch.minimum(l1.abs(), l2.abs()) / (torch.maximum(l1.abs(), l2.abs()) + 1e-6)
    return (v * r * m).sum() / m.sum().clamp_min(1)


def charbonnier(a, b, m, eps=1e-3):
    return (torch.sqrt((a - b) ** 2 + eps ** 2) * m).sum() / (m.sum() * a.shape[1]).clamp_min(1)


def cauchy(a, b, m, c):
    """Heavy-tailed (Cauchy / Lorentzian) robust loss, normalised over the mask.

    Scaled by c so that small residuals give ~r^2/c (comparable in magnitude to the
    Charbonnier loss used without nuisance modelling) while large residuals grow only
    logarithmically; without the scaling the loss is ~10x larger and swamps grading."""
    return c * (torch.log1p(((a - b) / c) ** 2) * m).sum() / (m.sum() * a.shape[1]).clamp_min(1)


def grad_xy(x):
    return x[..., :, 1:] - x[..., :, :-1], x[..., 1:, :] - x[..., :-1, :]


# ----------------------------------------------------------------------------
class CameraNet(nn.Module):
    """Global acquisition parameters from a low-res view (cheap: 224 px)."""

    def __init__(self, backbone="resnet18", pretrained=True):
        super().__init__()
        self.net = timm.create_model(backbone, pretrained=pretrained, num_classes=0)
        self.fc = nn.Linear(self.net.num_features, N_CAM)
        nn.init.zeros_(self.fc.weight)
        b = torch.zeros(N_CAM)
        b[N_ILL + 6] = 3.0          # t = sigmoid(3) ≈ 0.95 (little haze)
        b[N_ILL + 7:N_ILL + 10] = -1.0
        b[N_ILL + 10] = -1.0        # σ_b ≈ 0.54 px
        with torch.no_grad():
            self.fc.bias.copy_(b)

    def raw(self, x):
        """Undecoded acquisition parameters (B, N_CAM)."""
        z = F.interpolate(x, size=(224, 224), mode="area")
        z = (z - IMNET_MEAN.to(x)) / IMNET_STD.to(x)
        return self.fc(self.net(z)).float()

    def forward(self, x):
        return decode_cam(self.raw(x))


def decode_cam(p):
    i = N_ILL
    return dict(
        beta=p[:, :i] * 0.5,
        log_g=p[:, i:i + 3],
        gamma=torch.exp(p[:, i + 3:i + 6].clamp(-0.7, 0.9)),
        t=torch.sigmoid(p[:, i + 6]).clamp(0.3, 1.0),
        A=torch.sigmoid(p[:, i + 7:i + 10]),
        sigma_b=2.0 * torch.sigmoid(p[:, i + 10]),
        raw=p,
    )


def cam_forward(R, cam, Z, blur=True):
    """Acquisition model: canonical reflectance R (B,3,H,W) -> observed image."""
    ell = torch.einsum("bi,ihw->bhw", cam["beta"], Z).unsqueeze(1)
    I = R * torch.exp(cam["log_g"]).view(-1, 3, 1, 1) * torch.exp(ell)
    t = cam["t"].view(-1, 1, 1, 1)
    I = t * I + (1 - t) * cam["A"].view(-1, 3, 1, 1)
    if blur:
        I = per_image_blur(I, cam["sigma_b"])
    return I.clamp(1e-4, 1.0) ** (1.0 / cam["gamma"].view(-1, 3, 1, 1))


def cam_inverse(x, cam, Z):
    """Analytic inverse (except blur): observed x -> canonical reflectance R."""
    xl = x.clamp(1e-4, 1.0) ** cam["gamma"].view(-1, 3, 1, 1)
    t = cam["t"].view(-1, 1, 1, 1)
    I = (xl - (1 - t) * cam["A"].view(-1, 3, 1, 1)) / t
    ell = torch.einsum("bi,ihw->bhw", cam["beta"], Z).unsqueeze(1)
    return (I / (torch.exp(cam["log_g"]).view(-1, 3, 1, 1) * torch.exp(ell))).clamp(1e-4, 2.0)


class FPN(nn.Module):
    def __init__(self, chs, d=128):
        super().__init__()
        self.lat = nn.ModuleList([nn.Conv2d(c, d, 1) for c in chs])
        self.smooth = nn.ModuleList([nn.Sequential(nn.Conv2d(d, d, 3, padding=1, bias=False),
                                                   nn.GroupNorm(16, d), nn.GELU()) for _ in chs])

    def forward(self, feats):
        out = [None] * len(feats)
        y = self.lat[-1](feats[-1])
        out[-1] = self.smooth[-1](y)
        for i in range(len(feats) - 2, -1, -1):
            y = self.lat[i](feats[i]) + F.interpolate(y, size=feats[i].shape[-2:], mode="nearest")
            out[i] = self.smooth[i](y)
        return out  # strides 4, 8, 16, 32


def _head(cin, cout, mid=128, bias=0.0):
    h = nn.Sequential(nn.Conv2d(cin, mid, 3, padding=1, bias=False), nn.GroupNorm(16, mid), nn.GELU(),
                      nn.Conv2d(mid, cout, 1))
    nn.init.constant_(h[-1].bias, bias)
    return h


# ----------------------------------------------------------------------------
class PRISM(nn.Module):
    """See module docstring.  Robustness options (all on by default, each ablatable):

    marks    : marked point process: every lesion point carries its own size mark
               sigma(x) within the clinical range of its type, rendered through a
               4-scale Gaussian bank -> one large haemorrhage = one point, not many.
    nuisance : explicit non-DR layers that are rendered but never counted
               (white ILM sheen in linear intensity, low-res; signed choroidal
               pattern along the melanin signature, tubular-penalised) and a
               heavy-tailed Cauchy reconstruction loss so unmodelled content
               (laser scars, dust, drusen) is not forced into lesion channels.
    frame    : 'anatomical' = fovea-disc frame blended with the rotation-marginalised
               frame by a (detached) anatomical confidence; 'anatomical_hard' = no
               fallback; 'rotation' = rotation-marginalised only.
    Always   : out['ood_score'] = per-image robust re-rendering residual, used for
               selective prediction (abstain on images the physics cannot explain).
    """

    N_SCALES = 4

    def __init__(self, backbone="efficientnet_b3", cam_backbone="resnet18", pretrained=True,
                 head="rule", frame="anatomical", render=True, swap=True, residual=True,
                 marks=True, nuisance=True, fine=True, rule_quadrants=True,
                 lam_rec=1.0, lam_tube=0.05, lam_sig=0.1, lam_cons=0.5, lam_bg=0.1,
                 lam_sp=0.01, lam_nuis=0.05):
        super().__init__()
        self.head_type, self.frame, self.render_on, self.swap = head, frame, render, swap
        self.marks, self.nuisance, self.fine = marks, nuisance, fine
        self.lam = dict(rec=lam_rec, tube=lam_tube, sig=lam_sig, cons=lam_cons, bg=lam_bg,
                        sp=lam_sp, nuis=lam_nuis)
        self.anat_warm = 1.0  # weight of the disc-localisation warm-up prior (engine anneals it)
        self.use_rule = head == "rule"
        self.residual = residual
        self.cam = CameraNet(cam_backbone, pretrained)
        self.backbone = timm.create_model(backbone, pretrained=pretrained, features_only=True,
                                          out_indices=(0, 1, 2, 3, 4))
        chs = self.backbone.feature_info.channels()
        self.fpn = FPN(chs[1:], 128)
        K = len(LESIONS)
        if fine:
            # fine lesion branch at stride 2 (= render resolution): microaneurysms are 1-5 px at
            # 512 px input, i.e. sub-cell at stride 4.  Fuses backbone stride-2 features, the
            # upsampled stride-4 FPN level and a detail stem on the canonical OD input.
            self.detail = nn.Sequential(nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False), nn.GroupNorm(8, 32), nn.GELU(),
                                        nn.Conv2d(32, 32, 3, padding=1, bias=False), nn.GroupNorm(8, 32), nn.GELU())
            self.lat2 = nn.Conv2d(chs[0], 32, 1)
            self.up4 = nn.Conv2d(128, 64, 1)
            self.fuse2 = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1, bias=False), nn.GroupNorm(16, 64), nn.GELU())
            self.les_head = _head(64, 3 * K if marks else K, mid=64)
        else:
            self.les_head = _head(128, 3 * K if marks else K)
        with torch.no_grad():
            # ~0.05 expected lesions / type / image at init (cells: (H/2)^2 fine, (H/4)^2 coarse)
            self.les_head[-1].bias[:K].fill_(-13.9 if fine else -12.5)
            if marks:
                self.les_head[-1].bias[K:2 * K].fill_(-1.0)  # size marks start in the lower part of the range
                self.les_head[-1].bias[2 * K:].fill_(0.0)    # contrast marks start at 1x the type amplitude
        self.ves_head = _head(128, 1, bias=-2.0)
        self.anat_head = _head(128, 2)              # disc / fovea heat-maps (stride 8)
        self.bg_head = _head(128, 2)                # background chromophores (stride 32)
        if nuisance:
            self.sheen_head = _head(128, 1, bias=-4.0)   # white sheen (stride 32, linear intensity)
            self.chor_head = _head(128, 1, bias=0.0)     # choroidal pattern (stride 8, signed)
        self.glob = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 4))  # r_d,a_d,r_f,a_f
        # physics parameters (learnable, physics-initialised)
        self.sig = nn.Parameter(torch.stack([SIG_PRIOR[k] for k in LESIONS]))           # K,3
        self.register_buffer("sig_prior", torch.stack([SIG_PRIOR[k] for k in LESIONS]))
        self.log_amp = nn.Parameter(torch.log(torch.tensor([AMP_INIT[k] for k in LESIONS])))
        self.sig_logit = nn.Parameter(torch.zeros(K))   # used only when marks=False
        self.register_buffer("sig_lo", torch.tensor([SIGMA_RANGE[k][0] for k in LESIONS]))
        self.register_buffer("sig_hi", torch.tensor([SIGMA_RANGE[k][1] for k in LESIONS]))
        self.log_amp_v = nn.Parameter(torch.log(torch.tensor(0.6)))
        self.register_buffer("b_ref", torch.tensor(B_REF).view(1, 3, 1, 1))
        self.register_buffer("S_bg", torch.stack([S_HB_CH, S_MEL], 1))  # 3,2
        for n, s in [("s_hb", S_HB), ("s_mp", S_MP), ("s_disc", S_DISC), ("s_mel", S_MEL)]:
            self.register_buffer(n, s.view(1, 3, 1, 1))
        if self.use_rule:
            self.rule = RuleLayer(quadrants=rule_quadrants)
        else:  # concept-bottleneck baseline: learned linear map from counts to grade
            self.cbm = nn.Linear(K * 5, 4)
        if residual:
            self.res_mlp = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.3), nn.Linear(128, 4))
            self.res_alpha_raw = nn.Parameter(torch.tensor(0.0))   # alpha = ALPHA_MAX*sigmoid(raw) <= 1
        self._cache = {}

    # -- cached coordinate tensors ------------------------------------------
    def _Z(self, h, device):
        k = ("Z", h, str(device))
        if k not in self._cache:
            self._cache[k] = illum_basis(h, h, device)
        return self._cache[k]

    def _Q(self, h, device):
        k = ("Q", h, str(device))
        if k not in self._cache:
            self._cache[k] = quadrant_masks(h, h, 4).to(device)
        return self._cache[k]

    # -- main pieces -----------------------------------------------------------
    def scene(self, f4, f8, f32, mask, f2=None, enc_in=None):
        K = len(LESIONS)
        m4 = F.interpolate(mask, size=f4.shape[-2:], mode="area")
        m8 = F.interpolate(mask, size=f8.shape[-2:], mode="area")
        m32 = F.interpolate(mask, size=f32.shape[-2:], mode="area")
        if self.fine:
            d = self.detail(enc_in)
            hl = d.shape[-2:]
            fl = torch.cat([d, self.lat2(F.interpolate(f2, size=hl, mode="bilinear", align_corners=False)),
                            self.up4(F.interpolate(f4, size=hl, mode="bilinear", align_corners=False))], 1)
            les = self.les_head(self.fuse2(fl)).float()
            ml = F.interpolate(mask, size=hl, mode="area")
        else:
            les = self.les_head(f4).float()
            ml = m4
        lam = F.softplus(les[:, :K]) * ml                                # B,K,h,w expected counts
        size_u = torch.sigmoid(les[:, K:2 * K]) if self.marks else None   # B,K,h,w in [0,1]
        # contrast mark: per-lesion OD amplitude multiplier in [1/4, 4] (log-symmetric, init 1).
        # Without it a bright/dark lesion is rendered by stacking several unit-contrast points,
        # so counts measure contrast instead of number (observed: ~7.6 units per exudate).
        contrast = torch.exp(math.log(4.0) * torch.tanh(les[:, 2 * K:])) if self.marks else None
        v = F.softplus(self.ves_head(f4).float()) * m4                   # B,1,h4,w4
        cbg = 1.0 * torch.tanh(self.bg_head(f32).float())                # B,2,h32,w32
        centers, anat_p = soft_argmax(self.anat_head(f8).float(), m8)    # B,2,2 (disc, fovea)
        g = (f32 * m32).sum((-2, -1)) / m32.sum((-2, -1)).clamp_min(1)
        gp = self.glob(g.float())
        # disc radius in FOV-radius units: ~0.13 (50° camera) to ~0.21 (30° camera) for a
        # 1.8 mm disc; range [0.05, 0.25] covers both plus small/large discs (init 0.15)
        geo = dict(r_d=0.05 + 0.20 * torch.sigmoid(gp[:, 0]), a_d=F.softplus(gp[:, 1] + 0.5),
                   r_f=0.06 + 0.15 * torch.sigmoid(gp[:, 2]), a_f=F.softplus(gp[:, 3] - 0.5))
        # anatomical exclusion gate: the (single, parametric) optic disc must be
        # explained by the disc term, not by bright-lesion evidence.  NV is exempt
        # (neovascularisation of the disc, NVD, is a PDR sign).
        h4 = lam.shape[-1]
        xs, ys = _coords(h4, h4, lam.device)
        dc = centers[:, 0]
        d2 = (xs - dc[:, 0].view(-1, 1, 1)) ** 2 + (ys - dc[:, 1].view(-1, 1, 1)) ** 2
        in_disc = torch.exp(-(d2 / (1.3 * geo["r_d"].view(-1, 1, 1)) ** 2) ** 2).unsqueeze(1)
        exempt = torch.zeros(1, K, 1, 1, device=lam.device)
        exempt[:, L["NV"]] = 1.0
        lam = lam * (1 - in_disc * (1 - exempt))
        sc = dict(lam=lam, size_u=size_u, contrast=contrast, v=v, cbg=cbg, disc=centers[:, 0], fovea=centers[:, 1],
                  anat_p=anat_p, gfeat=g.float(), m4=m4, ml=ml, **geo)
        if self.nuisance:
            sc["sheen"] = 0.2 * F.softplus(self.sheen_head(f32).float()) * m32   # B,1,h32,w32
            sc["chor"] = 0.3 * torch.tanh(self.chor_head(f8).float()) * m8       # B,1,h8,w8
        sc["anat_conf"] = self.anatomical_confidence(sc)
        return sc

    def anatomical_confidence(self, sc):
        """Detached confidence in the predicted fovea-disc frame, in [0,1].

        Product of (i) concentration of the disc and fovea soft-argmax distributions
        (spatial std in FOV-radius units; 0.1 -> conf e^-1) and (ii) anatomical
        plausibility of the disc-fovea distance (1.8-3.5 disc diameters).
        Detached so the network cannot 'choose' the fallback frame to game the loss.
        """
        with torch.no_grad():
            p = sc["anat_p"]                                     # B,2,h,w
            h = p.shape[-1]
            xs, ys = _coords(h, h, p.device)
            mx, my = (p * xs).sum((-2, -1)), (p * ys).sum((-2, -1))
            var = (p * ((xs - mx[..., None, None]) ** 2 + (ys - my[..., None, None]) ** 2)).sum((-2, -1))
            conc = torch.exp(-var.clamp_min(0).sqrt() / 0.1).prod(1)   # B
            dd = (sc["disc"] - sc["fovea"]).norm(dim=-1) / (2 * sc["r_d"])
            plaus = torch.exp(-(F.relu(1.8 - dd) + F.relu(dd - 3.5)) / 0.5)
            return (conc * plaus).clamp(0, 1)

    def sigmas(self, Hr):
        """Per-type footprint sigma (marks=False) or geometric range centre (marks=True)."""
        if self.marks:
            return torch.sqrt(self.sig_lo * self.sig_hi) * (Hr / 256.0)
        return (self.sig_lo + (self.sig_hi - self.sig_lo) * torch.sigmoid(self.sig_logit)) * (Hr / 256.0)

    def lesion_sizes(self, sc, Hr=256):
        """Count-weighted mean footprint sigma per type (px at a 256-px render): (B,K)."""
        lam = sc["lam"]
        if not self.marks:
            return self.sigmas(Hr).expand(lam.shape[0], -1)
        lo, hi = self.sig_lo.view(1, -1, 1, 1), self.sig_hi.view(1, -1, 1, 1)
        sig = torch.exp(torch.log(lo) + (torch.log(hi) - torch.log(lo)) * sc["size_u"]) * (Hr / 256.0)
        return (lam * sig).sum((-2, -1)) / lam.sum((-2, -1)).clamp_min(1e-6)

    def _footprints(self, lam, size_u, Hr):
        """Render point intensities (B,K,h,w) to peak-normalised footprints (B,K,Hr,Hr)."""
        B, K, h, _ = lam.shape
        s = Hr / h
        if not self.marks:
            lam_r = F.interpolate(lam, size=(Hr, Hr), mode="nearest") / (s * s)   # mass-preserving
            sig = self.sigmas(Hr)
            rad = int(math.ceil(3 * float(sig.max())))
            return sep_conv(lam_r, gauss1d(sig, rad, peak_norm=True))
        J = self.N_SCALES
        lo, hi = torch.log(self.sig_lo), torch.log(self.sig_hi)
        bank = torch.exp(lo.view(-1, 1) + (hi - lo).view(-1, 1) * torch.linspace(0, 1, J, device=lam.device))
        bank = bank * (Hr / 256.0)                                          # K,J sigmas
        t = size_u * (J - 1)                                                # B,K,h,w in [0,J-1]
        w = torch.stack([F.relu(1 - (t - j).abs()) for j in range(J)], 2)  # B,K,J,h,w (linear interp)
        lj = (lam.unsqueeze(2) * w).reshape(B, K * J, h, h)
        lj = F.interpolate(lj, size=(Hr, Hr), mode="nearest") / (s * s)
        rad = int(math.ceil(3 * float(bank.max())))
        foot = sep_conv(lj, gauss1d(bank.reshape(-1), rad, peak_norm=True))
        return foot.view(B, K, J, Hr, Hr).sum(2)

    def render_od(self, sc, Hr, drop=None):
        """Retinal OD (B,3,Hr,Hr).  drop: list of lesion names to remove (counterfactual)."""
        lam = sc["lam"]
        if drop:
            keep = torch.ones(len(LESIONS), device=lam.device)
            for n in drop:
                keep[L[n]] = 0
            lam = lam * keep.view(1, -1, 1, 1)
        # Render per-cell OCCUPANCY 1-exp(-λ) (P[>=1 lesion in the cell]), not raw mass: co-located
        # lesions do not add optical density linearly, so stacking points buys no extra contrast and
        # contrast must come from the per-lesion contrast mark.  Counts remain sum(λ).  For small λ,
        # occupancy ≈ λ (unchanged behaviour for isolated lesions).
        occ = -torch.expm1(-lam)
        mass = occ * sc["contrast"] if sc.get("contrast") is not None else occ
        foot = self._footprints(mass, sc["size_u"], Hr)                        # B,K,Hr,Hr
        S = F.normalize(self.sig, dim=1)                                         # K,3
        od = torch.einsum("bkhw,kc->bchw", foot * self.log_amp.exp().view(1, -1, 1, 1), S)
        v = F.interpolate(sc["v"], size=(Hr, Hr), mode="bilinear", align_corners=False)
        od = od + self.log_amp_v.exp() * v * self.s_hb
        cbg = F.interpolate(sc["cbg"], size=(Hr, Hr), mode="bicubic", align_corners=False)
        od = od + torch.einsum("bjhw,cj->bchw", cbg, self.S_bg)
        if self.nuisance:
            od = od + F.interpolate(sc["chor"], size=(Hr, Hr), mode="bilinear", align_corners=False) * self.s_mel
        xs, ys = _coords(Hr, Hr, od.device)
        d2 = lambda c: (xs - c[:, 0].view(-1, 1, 1)) ** 2 + (ys - c[:, 1].view(-1, 1, 1)) ** 2
        disc = sc["a_d"].view(-1, 1, 1) * torch.exp(-(d2(sc["disc"]) / sc["r_d"].view(-1, 1, 1) ** 2) ** 2)
        fov = sc["a_f"].view(-1, 1, 1) * torch.exp(-d2(sc["fovea"]) / (2 * sc["r_f"].view(-1, 1, 1) ** 2))
        od = od + disc.unsqueeze(1) * self.s_disc + fov.unsqueeze(1) * self.s_mp
        return od

    def render(self, sc, cam, Hr, drop=None):
        od = self.render_od(sc, Hr, drop)
        R = torch.exp(-(self.b_ref + od))
        if self.nuisance:  # ILM sheen: white specular reflection, additive in linear intensity
            R = R + F.interpolate(sc["sheen"], size=(Hr, Hr), mode="bicubic", align_corners=False).clamp_min(0)
        return cam_forward(R, cam, self._Z(Hr, od.device))

    def _anat_frame_counts(self, sc):
        lam = sc["lam"]
        h = lam.shape[-1]
        xs, ys = _coords(h, h, lam.device)
        f, d = sc["fovea"], sc["disc"]
        u = F.normalize(d - f + 1e-6, dim=-1)                 # fovea -> disc (horizontal raphe)
        w = torch.stack([-u[:, 1], u[:, 0]], -1)
        dx, dy = xs - f[:, 0].view(-1, 1, 1), ys - f[:, 1].view(-1, 1, 1)
        a = dx * u[:, 0].view(-1, 1, 1) + dy * u[:, 1].view(-1, 1, 1)
        b = dx * w[:, 0].view(-1, 1, 1) + dy * w[:, 1].view(-1, 1, 1)
        kap = 20.0
        sa, sb = torch.sigmoid(kap * a), torch.sigmoid(kap * b)
        Qm = torch.stack([sa * sb, sa * (1 - sb), (1 - sa) * sb, (1 - sa) * (1 - sb)], 1)  # B,4,h,w
        return torch.einsum("bkhw,bqhw->bqk", lam, Qm).unsqueeze(1)                       # B,1,4,K

    def _rot_frame_counts(self, sc):
        lam = sc["lam"]
        return torch.einsum("bkhw,rqhw->brqk", lam, self._Q(lam.shape[-1], lam.device))  # B,4,4,K

    def _grade_head(self, n_tot, n_q):
        if self.use_rule:
            cum, aux = self.rule(n_tot, n_q)
            return cum, aux
        feats = torch.log1p(torch.cat([n_tot, n_q.mean(1).flatten(1)], 1))
        return torch.sigmoid(self.cbm(feats)), {}

    # -- forward -----------------------------------------------------------------
    @property
    def res_alpha(self):
        """Bounded residual weight in (0, ALPHA_MAX]: the neural residual can move each
        cumulative logit by at most ALPHA_MAX, so it cannot override the rule path."""
        return ALPHA_MAX * torch.sigmoid(self.res_alpha_raw)

    def forward(self, x, mask, _inner=False, cam_raw=None):
        """x: raw RGB in [0,1] (B,3,H,W) cropped to FOV; mask (B,1,H,W).
        cam_raw: optional (B, N_CAM) undecoded acquisition parameters overriding CameraNet
        (used by PC-TTA, which optimises them per image)."""
        B, _, H, _ = x.shape
        Hr = H // 2
        x, mask = x.float(), mask.float()
        cam = decode_cam(cam_raw.float()) if cam_raw is not None else self.cam(x)   # fp32
        with torch.autocast(device_type=x.device.type, enabled=False):
            R = cam_inverse(x, cam, self._Z(H, x.device))   # canonical reflectance
            u = -(torch.log(R) + self.b_ref)                # canonical relative OD
            enc_in = (u * 2.0).clamp(-4, 4) * mask
        feats = self.backbone(enc_in)                       # outer autocast applies here
        f4, f8, f16, f32 = self.fpn(feats[1:])
        sc = self.scene(f4, f8, f32, mask, f2=feats[0], enc_in=enc_in)
        out = dict(cam=cam, scene=sc, canonical=R)
        with torch.autocast(device_type=x.device.type, enabled=False):
            n_tot = sc["lam"].sum((-2, -1))
            conf = sc["anat_conf"]
            if self.frame == "rotation":
                n_q = self._rot_frame_counts(sc)
                cum0, aux = self._grade_head(n_tot, n_q)
            elif self.frame == "anatomical_hard":
                n_q = self._anat_frame_counts(sc)
                cum0, aux = self._grade_head(n_tot, n_q)
            else:  # confidence-weighted fallback (convex mix keeps monotonicity)
                n_qa, n_qr = self._anat_frame_counts(sc), self._rot_frame_counts(sc)
                ca, aux = self._grade_head(n_tot, n_qa)
                cr, _ = self._grade_head(n_tot, n_qr)
                cum0 = conf.view(-1, 1) * ca + (1 - conf.view(-1, 1)) * cr
                n_q = n_qa
            logit = torch.logit(cum0.clamp(1e-5, 1 - 1e-5))
            if self.use_rule:
                out.update(rule_cum=cum0, aux=aux)
            if self.residual:
                logit = logit + self.res_alpha * torch.tanh(self.res_mlp(sc["gfeat"]))
            cum = torch.cummin(torch.sigmoid(logit), dim=1).values
            out.update(cum=cum, expected_grade=cum.sum(1), n_tot=n_tot, n_q=n_q, density=sc["lam"],
                       anat_conf=conf, lesion_size=self.lesion_sizes(sc).detach())
            # ---- physics losses -------------------------------------------------
            aux_loss, logs = torch.zeros((), device=x.device), {}
            if self.render_on:
                xr = F.interpolate(x, size=(Hr, Hr), mode="area")
                mr = (F.interpolate(mask, size=(Hr, Hr), mode="area") > 0.99).float()
                xhat = self.render(sc, cam, Hr)
                gx, gy = grad_xy(xhat)
                tx, ty = grad_xy(xr)
                if self.nuisance:  # heavy-tailed: unmodelled content cannot dominate
                    rec = cauchy(xhat, xr, mr, 0.05) + 2.0 * (cauchy(gx, tx, mr[..., :, 1:], 0.03) +
                                                             cauchy(gy, ty, mr[..., 1:, :], 0.03))
                else:
                    rec = charbonnier(xhat, xr, mr) + 2.0 * (charbonnier(gx, tx, mr[..., :, 1:]) +
                                                            charbonnier(gy, ty, mr[..., 1:, :]))
                with torch.no_grad():  # per-image explanation residual -> abstention score
                    r = torch.log1p(((xhat - xr) / 0.05) ** 2).mean(1, keepdim=True) * mr
                    out["ood_score"] = r.sum((-2, -1)).squeeze(1) / mr.sum((-2, -1)).squeeze(1).clamp_min(1)
                    out["resid_map"] = r
                out["rec_loss"], out["render"] = rec, xhat
                tube = blobness_penalty(sc["v"], sc["m4"])
                sigdev = (1 - (F.normalize(self.sig, dim=1) * self.sig_prior).sum(1)).mean()
                mbg = F.interpolate(mask, size=sc["cbg"].shape[-2:], mode="area")
                bg0 = (((sc["cbg"] * mbg).sum((-2, -1)) / mbg.sum((-2, -1)).clamp_min(1)) ** 2).mean()
                # parsimony: prefer few points with larger size marks over many small ones
                sp = torch.log1p(n_tot).sum(1).mean() / n_tot.shape[1]
                aux_loss = (self.lam["rec"] * rec + self.lam["tube"] * tube + self.lam["sig"] * sigdev +
                            self.lam["bg"] * bg0 + self.lam["sp"] * sp)
                logs.update(rec=rec.item(), tube=tube.item(), sigdev=sigdev.item(), sp=sp.item())
                if sc.get("contrast") is not None:
                    # keep contrast marks near the type amplitude where lesions are (identifiability
                    # of the global a_k vs the marks); weighted by lesion mass, so empty cells are free
                    lc = (sc["lam"] * torch.log(sc["contrast"]).abs()).sum() / sc["lam"].sum().clamp_min(1e-3)
                    aux_loss = aux_loss + 0.02 * lc
                    logs["contrast_dev"] = lc.item()
                if self.nuisance:
                    m8 = F.interpolate(mask, size=sc["chor"].shape[-2:], mode="area")
                    nuis = sc["sheen"].mean() + sc["chor"].abs().mean() + \
                        blobness_penalty(F.relu(sc["chor"]), m8) + blobness_penalty(F.relu(-sc["chor"]), m8)
                    aux_loss = aux_loss + self.lam["nuis"] * nuis
                    logs["nuis"] = nuis.item()
                if self.anat_warm > 0:
                    # warm-up prior: the disc is the brightest large blob (top-hat) ->
                    # pseudo-target for the disc heat-map.  Breaks the analysis-by-synthesis
                    # symmetry at initialisation only (annealed by the engine).
                    p = sc["anat_p"][:, 0]                                   # B,h8,w8
                    h8 = p.shape[-1]
                    tgt = disc_pseudo_target(x.detach(), mask, h8)          # B,h8*h8
                    anat = -(tgt * torch.log(p.flatten(1) + 1e-8)).sum(1).mean() / math.log(h8 * h8)
                    aux_loss = aux_loss + self.anat_warm * anat
                    logs["anat"] = anat.item()
                # anatomy prior (always on): the fovea lies ~2.5 disc diameters (DD) from
                # the disc centre (normal range ~2-3 DD).  Measured in *predicted disc
                # diameters*, so it is independent of camera field angle (30°/45°/50°),
                # unlike a bound in FOV radii.  Tolerance band [1.8, 3.5] DD.  r_d is
                # detached so the prior cannot be met by distorting the disc size (that is
                # the renderer's job).  Also prevents fovea→disc collapse, which would
                # leave the quadrant axis undefined.
                dist = (sc["disc"] - sc["fovea"]).norm(dim=-1)
                dist_dd = dist / (2.0 * sc["r_d"].detach())
                sep = (F.relu(1.8 - dist_dd) ** 2 + F.relu(dist_dd - 3.5) ** 2).mean()
                aux_loss = aux_loss + 1.0 * sep
                logs["sep"] = sep.item()
                logs["disc_fovea_dd"] = dist_dd.mean().item()
                logs["anat_conf"] = conf.mean().item()
        # ---- camera-swap consistency (training only) ---------------------------
        if self.swap and self.training and not _inner:
            with torch.no_grad():
                cam2 = perturb_cam(cam)
                # R is the canonical image of a photo already blurred by sigma_b; it cannot be
                # deblurred, so to simulate a camera with PSF sigma' apply only the *additional*
                # Gaussian blur sqrt(max(sigma'^2 - sigma^2, 0)) (avoids blurring twice).
                cam2["sigma_b"] = torch.sqrt((cam2["sigma_b"] ** 2 - cam["sigma_b"].detach() ** 2).clamp_min(0))
                x2 = cam_forward(R.detach(), cam2, self._Z(H, x.device)) * mask
            o2 = self.forward(x2, mask, _inner=True)
            cons = (torch.log1p(n_tot) - torch.log1p(o2["n_tot"])).abs().mean() + \
                   (cum - o2["cum"]).abs().mean()
            aux_loss = aux_loss + self.lam["cons"] * cons + 0.5 * o2["aux_loss"]
            out["swap_cum"] = o2["cum"]
            logs["cons"] = cons.item()
        out["aux_loss"], out["aux_logs"] = aux_loss, logs
        return out


def disc_pseudo_target(x, mask, h_out, grid=64, temp=30.0):
    """Top-hat of log-brightness on a fixed 64x64 grid (resolution independent):
    the optic disc is the brightest blob at ~1/20 of the field diameter.
    On synthetic data: 100 % of argmaxes within 0.15 FOV radii of the true disc."""
    lum = torch.log(x.clamp_min(1 / 255)).mean(1, keepdim=True)
    lum = F.interpolate(lum, size=(grid, grid), mode="area")
    m = F.interpolate(mask, size=(grid, grid), mode="area") > 0.99
    fill = (lum * m).sum((-2, -1), keepdim=True) / m.sum((-2, -1), keepdim=True).clamp_min(1)
    lum = torch.where(m, lum, fill)
    hp = F.avg_pool2d(lum, 3, 1, 1, count_include_pad=False) - F.avg_pool2d(lum, 11, 1, 5, count_include_pad=False)
    t = F.softmax((hp * temp).masked_fill(~m, -1e4).flatten(1), -1).view(-1, 1, grid, grid)
    t = F.interpolate(t, size=(h_out, h_out), mode="area").flatten(1)
    return t / t.sum(1, keepdim=True).clamp_min(1e-8)


def perturb_cam(cam):
    """Random but physically plausible acquisition change (for swap consistency)."""
    B = cam["t"].shape[0]
    dev = cam["t"].device
    p = cam["raw"].clone()
    i = N_ILL
    p[:, :i] += 0.4 * torch.randn(B, i, device=dev)
    p[:, i:i + 3] += 0.2 * torch.randn(B, 3, device=dev)
    p[:, i + 3:i + 6] += 0.2 * torch.randn(B, 3, device=dev)
    p[:, i + 6] -= 2.0 * torch.rand(B, device=dev)                 # more haze
    p[:, i + 7:i + 10] += 0.5 * torch.randn(B, 3, device=dev)
    p[:, i + 10] += 1.5 * torch.randn(B, device=dev)
    return decode_cam(p)


def prism_loss(out, y, model, lam_dic=0.1, lam_rule=0.5, lam_res=1e-3):
    from .qrulenet import ordinal_targets
    t = ordinal_targets(y)
    loss = F.binary_cross_entropy(out["cum"].clamp(1e-5, 1 - 1e-5), t)
    logs = {"ord": loss.item()}
    if "swap_cum" in out:
        loss = loss + 0.5 * F.binary_cross_entropy(out["swap_cum"].clamp(1e-5, 1 - 1e-5), t)
    if "rule_cum" in out:
        lr = F.binary_cross_entropy(out["rule_cum"].clamp(1e-5, 1 - 1e-5), t)
        loss = loss + lam_rule * lr
        logs["rule"] = lr.item()
    if lam_dic > 0:
        ld = dic_loss(out["n_tot"], y)
        loss = loss + lam_dic * ld
        logs["dic"] = ld.item()
    if getattr(model, "residual", False):
        loss = loss + lam_res * model.res_alpha.abs()
    loss = loss + out["aux_loss"]
    logs.update(out.get("aux_logs", {}))
    return loss, logs


def pc_tta(model, x, mask, steps=10, lr=0.05, prior=0.01):
    """Physics-constrained test-time adaptation.

    Optimises a per-image offset to the 25 undecoded acquisition parameters
    (illumination polynomial, gain, gamma, haze, PSF) by re-rendering the image,
    starting from CameraNet's estimate.  The retina encoder, renderer physics and
    grading logic are frozen, so adaptation can only change how the acquisition is
    explained/inverted, never what counts as a lesion.  Runs in fp32 regardless of
    any outer autocast.  A small L2 prior keeps the offset near CameraNet's estimate.

    Returns the model output for the adapted parameters, with
    out['tta_rec_before'] / out['tta_rec_after'] (per-image robust re-render residual).
    The earlier version stepped CameraNet's weights for 2-3 Adam steps at lr 5e-5,
    which barely moved the parameters; this one moves the parameters themselves.
    """
    was_training = model.training
    model.eval()
    with torch.autocast(device_type=x.device.type, enabled=False):
        x, mask = x.float(), mask.float()
        with torch.no_grad():
            base = model.cam.raw(x)
            before = model(x, mask, cam_raw=base)["ood_score"]
        delta = torch.zeros_like(base, requires_grad=True)
        opt = torch.optim.Adam([delta], lr=lr)
        with torch.enable_grad():
            for _ in range(steps):
                o = model(x, mask, cam_raw=base + delta)
                loss = o["rec_loss"] + prior * (delta ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        model.zero_grad(set_to_none=True)
        with torch.no_grad():
            out = model(x, mask, cam_raw=base + delta.detach())
    out["tta_rec_before"], out["tta_rec_after"] = before, out["ood_score"]
    model.train(was_training)
    return out


# ----------------------------------------------------------------------------
# Lesion-mask supervision (IDRiD / DDR): identifies counts, types, sizes, disc
# ----------------------------------------------------------------------------
SUP = ["MA", "HE", "EX", "SE"]


def lesion_supervision_loss(model, out, pts, counts, disc, lam_map=1.0, lam_tot=0.5, lam_size=0.5,
                            lam_disc=1.0, lam_bound=0.5):
    """Point-level supervision from connected components of lesion masks.

    pts   : (B,P,4) rows (type index in LESIONS or -1, x, y, r256), x,y in [-1,1]
    counts: (B,4) exact number of components per SUP type (not truncated)
    disc  : (B,3) (x, y, r in FOV-radius units) or NaN when no optic-disc mask
    Terms
      map   : Poisson NLL between λ and the point-count map, both blurred by 1 cell
              (localisation tolerance) -> one unit of mass per real lesion, right type
      total : Poisson deviance of the image-level count per type
      size  : |log σ̂ - log σ_target| where σ_target = r_eq / 1.177 (half-max radius)
      disc  : cross-entropy of the disc heat-map vs a 1-cell Gaussian at the true centre + |r_d - r|
      bound : grade lower bounds implied by the masks (images have no grade label):
              any lesion => P(grade>=1) = 1; any HE/EX/SE => P(grade>=2) = 1
    """
    sc = out["scene"]
    lam = sc["lam"].float()
    B, K, h, _ = lam.shape
    dev = lam.device
    sup_idx = torch.tensor([L[t] for t in SUP], device=dev)
    valid = pts[..., 0] >= 0
    t = pts[..., 0].clamp_min(0).long()
    ix = ((pts[..., 1] + 1) / 2 * (h - 1)).round().clamp(0, h - 1).long()
    iy = ((pts[..., 2] + 1) / 2 * (h - 1)).round().clamp(0, h - 1).long()
    flat = t * h * h + iy * h + ix
    T = torch.zeros(B, K * h * h, device=dev).scatter_add_(1, flat, valid.float()).view(B, K, h, h)
    # truncated point lists (P_MAX): rescale the map so its mass equals the exact count
    mass = T[:, sup_idx].sum((-2, -1))
    scale = torch.where(mass > 0, counts / mass.clamp_min(1), torch.ones_like(mass))
    T[:, sup_idx] = T[:, sup_idx] * scale.view(B, -1, 1, 1)
    tol = max(1.0, h / 128.0)   # ~1 cell at stride 4 / 512 px; same physical tolerance at stride 2
    k1 = gauss1d(torch.full((K,), tol, device=dev), int(math.ceil(2 * tol)), peak_norm=False)
    lb, tb = sep_conv(lam, k1), sep_conv(T, k1)
    lb, tb = lb[:, sup_idx], tb[:, sup_idx]
    n_img = counts.sum(1, keepdim=True) + 1.0
    l_map = ((lb - tb * torch.log(lb + 1e-6)) - (tb - tb * torch.log(tb + 1e-6))).sum((-3, -2, -1)) / n_img.squeeze(1)
    n = lam[:, sup_idx].sum((-2, -1))
    dev_ = 2 * (n - counts + counts * (torch.log(counts + 1e-6) - torch.log(n + 1e-6)))   # Poisson deviance
    l_tot = (dev_ / (counts + 1.0)).mean(1)
    loss = lam_map * l_map.mean() + lam_tot * l_tot.mean()
    logs = {"les_map": l_map.mean().item(), "les_tot": l_tot.mean().item()}
    # size marks
    if model.marks and sc.get("size_u") is not None:
        lo, hi = model.sig_lo.view(1, -1, 1, 1), model.sig_hi.view(1, -1, 1, 1)
        log_sig = torch.log(lo) + (torch.log(hi) - torch.log(lo)) * sc["size_u"]          # B,K,h,h (px@256)
        tgt = torch.log((pts[..., 3] / 1.177).clamp_min(1e-3))
        St = torch.zeros(B, K * h * h, device=dev).scatter_add_(1, flat, tgt * valid.float()).view(B, K, h, h)
        Tc = torch.zeros(B, K * h * h, device=dev).scatter_add_(1, flat, valid.float()).view(B, K, h, h)
        has = Tc > 0
        tgt_map = torch.clamp(St / Tc.clamp_min(1), torch.log(lo).expand_as(St), torch.log(hi).expand_as(St))
        if has.any():
            l_size = (log_sig - tgt_map).abs()[has].mean()
            loss = loss + lam_size * l_size
            logs["les_size"] = l_size.item()
    # optic disc
    okd = torch.isfinite(disc).all(1)
    if okd.any():
        p = sc["anat_p"][:, 0][okd]                                       # b,h8,w8
        h8 = p.shape[-1]
        xs, ys = _coords(h8, h8, dev)
        dd = disc[okd]
        g = torch.exp(-((xs - dd[:, 0].view(-1, 1, 1)) ** 2 + (ys - dd[:, 1].view(-1, 1, 1)) ** 2) / (2 * (2.0 / h8) ** 2))
        g = g.flatten(1) / g.flatten(1).sum(1, keepdim=True).clamp_min(1e-8)
        l_disc = -(g * torch.log(p.flatten(1) + 1e-8)).sum(1).mean() / math.log(h8 * h8) + \
            (sc["r_d"][okd] - dd[:, 2]).abs().mean()
        loss = loss + lam_disc * l_disc
        logs["les_disc"] = l_disc.item()
    # grade lower bounds implied by the masks
    cum = out["cum"].float().clamp(1e-5, 1 - 1e-5)
    b1 = (counts.sum(1) > 0).float()
    b2 = (counts[:, 1:].sum(1) > 0).float()
    l_b = (-(torch.log(cum[:, 0]) * b1) - (torch.log(cum[:, 1]) * b2)).mean()
    loss = loss + lam_bound * l_b
    logs["les_bound"] = l_b.item()
    return loss, logs


@torch.no_grad()
def lesion_metrics(model, loader, device):
    """Held-out lesion faithfulness: count MAE / Spearman / presence AUC per type, disc error."""
    import numpy as np
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    model.eval()
    P, T, D, Dt = [], [], [], []
    for x, m, _, pts, counts, disc in loader:
        o = model(x.to(device), m.to(device))
        P.append(o["n_tot"][:, [L[t] for t in SUP]].float().cpu()); T.append(counts)
        D.append(torch.cat([o["scene"]["disc"].cpu(), o["scene"]["r_d"].cpu()[:, None]], 1)); Dt.append(disc)
    P, T, D, Dt = (torch.cat(a).numpy() for a in (P, T, D, Dt))
    res = {}
    for j, t in enumerate(SUP):
        res[f"les_{t}_mae"] = float(np.abs(P[:, j] - T[:, j]).mean())
        if np.std(T[:, j]) > 0:
            res[f"les_{t}_spearman"] = float(spearmanr(P[:, j], T[:, j]).correlation)
        y = (T[:, j] > 0).astype(int)
        if 0 < y.sum() < len(y):
            res[f"les_{t}_presence_auc"] = float(roc_auc_score(y, P[:, j]))
    ok = np.isfinite(Dt).all(1)
    if ok.any():
        res["disc_center_err"] = float(np.linalg.norm(D[ok, :2] - Dt[ok, :2], axis=1).mean())  # FOV-radius units
        res["disc_radius_err"] = float(np.abs(D[ok, 2] - Dt[ok, 2]).mean())
    return res