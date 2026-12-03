"""
CODE — Chromophore Optical-Density Enhancement for colour fundus photographs.

Image-formation model (reflectance imaging of the fundus, Beer–Lambert):

    I_c(x) = L_c(x) * exp( - sum_k  a_k(x) * s_{k,c} )          c in {R,G,B}

    L(x)   : smooth illumination / vignetting / camera gain field (nuisance)
    s_k    : RGB "extinction signature" of chromophore k
    a_k(x) : spatial density of chromophore k (what we want)

Taking OD = -log I gives an additive model  OD(x) = B(x) + S a(x),  where the
background B = -log L + (smooth fundus pigmentation) is low-frequency.

Stage 1 (offline, non-learned, cv2/numpy):  robust log-domain flat-fielding
    R(x) = OD(x) - B_hat(x)              (relative OD, signed)
    and re-encoding into a camera-neutral "flat-field RGB"
    I_ff(x) = exp(-(b_ref + R(x)))       (stored as uint8 PNG; invertible)

Stage 2 (in-network, differentiable, torch):  chromophore unmixing
    a(x) = S^{-1} R(x)   with S = [s_hb | s_lip | s_res]
      s_hb  : haemoglobin  -> microaneurysms, haemorrhages, vessels, IRMA, NV
      s_lip : signed lipid/scatter (negative relative OD = hyper-reflective)
              -> hard exudates, cotton-wool spots
      s_res : orthogonal residual (pigment / colour cast)
    S is initialised from physics, adapted per image (Macenko-style extreme
    direction estimate) and fine-tuned end-to-end.  The layer returns
      * lesion-selective enhanced RGB:  exp(-(b_ref + S diag(g) a))
      * absorption / hyper-reflectance / yellow-chroma maps (extra channels)
"""
from __future__ import annotations

import numpy as np

try:
    import cv2
except ImportError:  # torch layer below still importable without cv2
    cv2 = None

EPS = 1.0 / 255.0

# Physics priors (unit-normalised later).  Rough integrals of extinction
# spectra against typical fundus-camera RGB sensitivities:
#   HbO2/Hb: strong in blue (Soret) & green (Q-bands), weak in red.
#   lipid/scatter: hyper-reflective, slightly yellow  -> negative OD, weaker in B.
S_HB_PRIOR = np.array([0.15, 0.75, 0.64], dtype=np.float32)
S_LIP_PRIOR = np.array([-0.62, -0.64, -0.45], dtype=np.float32)
# reference background OD (≈ typical well-exposed fundus: R bright, B dark)
# (chosen so that R in about [-0.7, +3] fits uint8 without clipping exudates)
B_REF = np.array([0.70, 1.10, 1.80], dtype=np.float32)


# --------------------------------------------------------------------------
# Stage 1: FOV detection, cropping, log-domain flat-field
# --------------------------------------------------------------------------
def fov_mask(img: np.ndarray, thr: int = 12) -> np.ndarray:
    """Binary field-of-view mask (uint8 0/1) of an RGB uint8 fundus image."""
    g = img.max(axis=2)
    m = (g > thr).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == k).astype(np.uint8)
    return m


def square_geometry(mask: np.ndarray):
    """FOV bounding box + square padding: (y0, y1, x0, x1, py, px, s)."""
    ys, xs = np.where(mask > 0)
    if len(ys) < 100:  # degenerate image: fall back to centre crop
        h, w = mask.shape
        ys, xs = np.array([0, h - 1]), np.array([0, w - 1])
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    h, w = y1 - y0, x1 - x0
    s = max(h, w)
    return y0, y1, x0, x1, (s - h) // 2, (s - w) // 2, s


def to_square(arr: np.ndarray, geo):
    """Apply crop + square padding (no resize) — identical for image and lesion masks."""
    y0, y1, x0, x1, py, px, s = geo
    a = arr[y0:y1, x0:x1]
    h, w = a.shape[:2]
    return cv2.copyMakeBorder(a, py, s - h - py, px, s - w - px, cv2.BORDER_CONSTANT, value=0)


def crop_square(img: np.ndarray, mask: np.ndarray, size: int):
    """Crop to FOV bounding box, pad to square, resize to `size`."""
    geo = square_geometry(mask)
    img, mask = to_square(img, geo), to_square(mask, geo)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
    # erode slightly: the FOV rim is a strong artefact in OD space
    k = max(5, size // 48)  # ~2% of diameter
    mask = cv2.erode(mask, np.ones((k, k), np.uint8))
    return img, mask


def _masked_fill(x: np.ndarray, m: np.ndarray, sigma: float) -> np.ndarray:
    """Normalised convolution: extrapolate x from inside mask to everywhere."""
    mf = m.astype(np.float32)
    num = cv2.GaussianBlur(x * mf[..., None], (0, 0), sigma)
    den = cv2.GaussianBlur(mf, (0, 0), sigma)[..., None]
    return num / np.maximum(den, 1e-4)


def estimate_background_od(od: np.ndarray, m: np.ndarray, rel_scale: float = 0.06) -> np.ndarray:
    """Robust low-frequency background of the OD image.

    Median filtering at low resolution rejects lesions/vessels (which occupy a
    small fraction of any neighbourhood) before smoothing; normalised
    convolution prevents the black FOV border from leaking in.
    """
    H = od.shape[0]
    lo = 128
    od_s = cv2.resize(od, (lo, lo), interpolation=cv2.INTER_AREA)
    m_s = cv2.resize(m, (lo, lo), interpolation=cv2.INTER_NEAREST)
    filled = _masked_fill(od_s, m_s, sigma=6.0)
    filled = np.where(m_s[..., None] > 0, od_s, filled).astype(np.float32)
    # median per channel on a quantised copy (cv2.medianBlur needs uint8 for k>5)
    lo_v, hi_v = 0.0, 5.0
    q = np.clip((filled - lo_v) / (hi_v - lo_v) * 255.0, 0, 255).astype(np.uint8)
    k = int(2 * round(rel_scale * lo) + 1)
    med = np.stack([cv2.medianBlur(q[..., c], k) for c in range(3)], -1).astype(np.float32)
    med = med / 255.0 * (hi_v - lo_v) + lo_v
    med = cv2.GaussianBlur(med, (0, 0), rel_scale * lo / 2)
    return cv2.resize(med, (H, H), interpolation=cv2.INTER_CUBIC)


def flat_field(img: np.ndarray, size: int = 512):
    """Stage-1 CODE preprocessing.

    Returns
      ff   : uint8 RGB flat-field image  exp(-(B_REF + R))   (storable PNG)
      mask : uint8 0/1 FOV mask
      R    : float32 relative OD  (H,W,3), 0 outside FOV
    """
    m0 = fov_mask(img)
    img, m = crop_square(img, m0, size)
    I = img.astype(np.float32) / 255.0
    od = -np.log(I + EPS)
    B = estimate_background_od(od, m)
    R = (od - B) * m[..., None]
    ff = np.exp(-(B_REF[None, None] + R))
    ff = np.clip(ff * 255.0 + 0.5, 0, 255).astype(np.uint8) * m[..., None]
    return ff, m, R.astype(np.float32)


# --------------------------------------------------------------------------
# Classical baselines (for ablations)
# --------------------------------------------------------------------------
def ben_graham(img_sq: np.ndarray, mask: np.ndarray, sigma_rel: float = 10 / 512) -> np.ndarray:
    s = sigma_rel * img_sq.shape[0]
    out = cv2.addWeighted(img_sq, 4, cv2.GaussianBlur(img_sq, (0, 0), s), -4, 128)
    return out * mask[..., None]


def clahe_rgb(img_sq: np.ndarray, mask: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(img_sq, cv2.COLOR_RGB2LAB)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[..., 0] = cl.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB) * mask[..., None]


# --------------------------------------------------------------------------
# Stage 2: differentiable chromophore unmixing layer (torch)
# --------------------------------------------------------------------------
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def _unit(v):
        return v / (v.norm(dim=-1, keepdim=True) + 1e-6)

    class CODELayer(nn.Module):
        """Physics-initialised, per-image-adaptive, learnable chromophore decomposition.

        In relative-OD space the dominant axis of variation is haemoglobin
        density (vessels, MA, haemorrhages absorb; exudates / cotton-wool spots
        are hyper-reflective, i.e. *negative* along the same axis).  A 3x3
        inverse with a separate "lipid" signature is ill-conditioned (the two
        signatures are nearly antiparallel), so CODE uses an orthonormal basis:
            hb : adaptive haemoglobin axis (Macenko-style, from the most
                 absorbing pixels = vessels of *this* image/camera)
            y  : yellow-chroma axis = lipid prior Gram-Schmidt'ed against hb
                 (separates yellow hard exudates from white CWS / reflexes)
            z  : hb x y residual (pigment / colour cast) -> not amplified
        Input : flat-field RGB in [0,1] (B,3,H,W), FOV mask (B,1,H,W)
        Output: (B,6,H,W) = [enhanced RGB(3), absorption, hyper-reflectance, yellow]
        """

        N_OUT = 6

        def __init__(self, adapt: bool = True, top_frac: float = 0.02):
            super().__init__()
            self.s_hb = nn.Parameter(torch.tensor(S_HB_PRIOR))
            self.s_lip = nn.Parameter(torch.tensor(S_LIP_PRIOR))
            self.register_buffer("b_ref", torch.tensor(B_REF))
            self.adapt_logit = nn.Parameter(torch.tensor(0.0)) if adapt else None
            self.top_frac = top_frac
            # lesion-selective contrast gains on (hb, y, z); init 2.5x, 2x, 1x
            self.log_gain = nn.Parameter(torch.log(torch.tensor([2.5, 2.0, 1.0])))
            self.map_scale = nn.Parameter(torch.tensor([3.0, 3.0, 4.0]))

        def _adapt(self, R, mask, prior):
            B, C, H, W = R.shape
            flat = R.flatten(2).transpose(1, 2)  # B,N,3
            mflat = mask.flatten(1) > 0.5
            proj = (flat * prior.view(1, 1, 3)).sum(-1).masked_fill(~mflat, -1e4)
            k = max(16, int(self.top_frac * H * W))
            idx = proj.topk(k, dim=1).indices
            sel = torch.gather(flat, 1, idx.unsqueeze(-1).expand(-1, -1, 3))
            est = _unit(sel.mean(1))
            est = torch.where((est * prior).sum(-1, keepdim=True) > 0, est, prior.expand_as(est))
            w = torch.sigmoid(self.adapt_logit)
            return _unit((1 - w) * prior.unsqueeze(0) + w * est)

        def basis(self, R=None, mask=None):
            hb = _unit(self.s_hb)
            B = 1 if R is None else R.shape[0]
            if R is not None and self.adapt_logit is not None:
                hb = self._adapt(R, mask, hb)
            else:
                hb = hb.expand(B, 3)
            lip = _unit(self.s_lip).expand(B, 3)
            y = _unit(lip - (lip * hb).sum(-1, keepdim=True) * hb)  # Gram-Schmidt
            # orient y so that positive = yellow (more reflective in R than B)
            y = torch.where((y[:, :1] - y[:, 2:3]) < 0, y, -y)
            z = _unit(torch.cross(hb, y, dim=-1))
            return torch.stack([hb, y, z], dim=-1)  # B,3(rgb),3(axes) orthonormal

        def forward(self, ff, mask):
            od = -torch.log(ff.float().clamp_min(1.0 / 255.0))
            R = (od - self.b_ref.view(1, 3, 1, 1)) * mask
            S = self.basis(R.detach(), mask)                       # B,3,3
            a = torch.einsum("bck,bchw->bkhw", S, R)               # projections (S orthonormal)
            g = self.log_gain.exp().view(1, 3, 1, 1)
            R_enh = torch.einsum("bck,bkhw->bchw", S, a * g)
            enh = torch.exp(-(self.b_ref.view(1, 3, 1, 1) + R_enh)) * mask
            sc = self.map_scale
            maps = torch.stack([
                torch.tanh(F.relu(a[:, 0]) * sc[0]),     # absorption: MA, HE, vessels, IRMA, NV
                torch.tanh(F.relu(-a[:, 0]) * sc[1]),    # hyper-reflectance: EX, CWS
                torch.tanh(a[:, 1] * sc[2]),             # yellow chroma: hard exudate vs CWS
            ], 1) * mask
            enh = (enh - 0.35) / 0.25 * mask
            return torch.cat([enh, maps], 1).to(ff.dtype)

except ImportError:  # pragma: no cover
    pass