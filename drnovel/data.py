"""Dataset discovery (Kaggle layouts vary), preprocessing cache, torch Dataset."""
from __future__ import annotations

import os
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

cv2.setNumThreads(1)  # several DataLoader workers x 2 concurrent GPU jobs on 4 Kaggle CPUs: avoid oversubscription

from .code_enhance import ben_graham, clahe_rgb, crop_square, flat_field, fov_mask, square_geometry, to_square

ID_COLS = ["id_code", "image_id", "image", "Image name", "image_name", "filename", "file", "id"]
GRADE_COLS = ["diagnosis", "adjudicated_dr_grade", "Retinopathy grade", "level", "dr_grade",
              "DR_grade", "label", "class", "grade"]
IMG_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".JPG", ".PNG", ".TIF"}


def find_input_roots(keywords, base: str = "/kaggle/input", max_depth: int = 4, exclude=()) -> list:
    """Shallowest directories under `base` whose *name* contains any keyword (case-insensitive),
    never descending into a directory already selected.

    Works for Kaggle's classic mount layout (/kaggle/input/<slug>) and the newer one
    (/kaggle/input/competitions/<slug>, /kaggle/input/datasets/<owner>/<slug>,
    /kaggle/input/notebooks/<owner>/<slug>), so a dataset is found wherever it is mounted,
    and inner folders of a selected dataset (e.g. IDRiD's "A. Segmentation") are never
    picked up as separate datasets."""
    roots, frontier = [], [base]
    keywords = [k.lower() for k in keywords]
    exclude = [x.lower() for x in exclude]
    for _ in range(max_depth):
        nxt = []
        for d in frontier:
            try:
                entries = sorted(os.scandir(d), key=lambda e: e.name)
            except OSError:
                continue
            for e in entries:
                if not e.is_dir() or e.name.startswith("."):
                    continue
                low = e.name.lower()
                if any(k in low for k in keywords) and not any(x in low for x in exclude):
                    roots.append(e.path)          # selected: do not descend
                else:
                    nxt.append(e.path)
        frontier = nxt
    return roots


def input_tree(base: str = "/kaggle/input", depth: int = 3) -> str:
    """Folder skeleton of the attached inputs (for diagnosing mount layouts)."""
    lines = []

    def walk(d, level):
        if level > depth:
            return
        try:
            entries = sorted((e for e in os.scandir(d) if e.is_dir() and not e.name.startswith(".")), key=lambda e: e.name)
        except OSError:
            return
        for e in entries[:12]:
            lines.append("  " * level + e.name + "/")
            walk(e.path, level + 1)
        if len(entries) > 12:
            lines.append("  " * level + f"... ({len(entries) - 12} more)")
    walk(base, 0)
    return "\n".join(lines)


def _find_col(cols, cands):
    low = {c.lower().strip(): c for c in cols}
    for c in cands:
        if c.lower() in low:
            return low[c.lower()]
    return None


def discover(root: str, csv_hint: str | None = None, max_files: int = 500_000) -> pd.DataFrame:
    """Return DataFrame[path, grade] for a DR dataset directory of unknown layout.

    Looks for a CSV with an image-id column and an ICDR-grade column, then
    matches ids to image files anywhere under `root` (by stem or full name).
    Drops rows flagged ungradable when a gradability column exists.
    """
    root = Path(root)
    csvs = [Path(csv_hint)] if csv_hint else sorted(c for c in root.rglob("*.csv") if not c.name.startswith("."))
    files = {}
    for i, p in enumerate(root.rglob("*")):
        if i > max_files:
            break
        if p.suffix in IMG_EXT and not p.name.startswith("."):   # skip macOS AppleDouble "._x.jpg"
            files.setdefault(p.name, p)
            files.setdefault(p.stem, p)
    best = None
    for c in csvs:
        try:
            df = pd.read_csv(c)
        except Exception:
            continue
        ic, gc = _find_col(df.columns, ID_COLS), _find_col(df.columns, GRADE_COLS)
        if ic is None or gc is None:
            continue
        gcol = _find_col(df.columns, ["adjudicated_gradable", "gradable"])
        if gcol is not None:
            df = df[df[gcol].astype(float) == 1]
        df = df[[ic, gc]].dropna()
        paths = [files.get(str(v).strip()) or files.get(Path(str(v).strip()).stem) for v in df[ic]]
        out = pd.DataFrame({"path": paths, "grade": df[gc].astype(int).values})
        out = out[out.path.notna() & out.grade.between(0, 4)]
        if best is None or len(out) > len(best):
            best = out
    if best is None or len(best) == 0:
        raise RuntimeError(f"No (image, grade) table found under {root}")
    best["path"] = best.path.astype(str)
    return best.reset_index(drop=True)


# ----------------------------------------------------------------------------
def _prep_one(args):
    src, dst_stem, size = args
    if os.path.exists(dst_stem + "_ff.png"):
        return True
    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is None:
        return False
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    m0 = fov_mask(img)
    raw, m = crop_square(img, m0, size)
    ff, m2, _ = flat_field(img, size)
    cv2.imwrite(dst_stem + "_raw.jpg", cv2.cvtColor(raw, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(dst_stem + "_m.png", m2 * 255)
    cv2.imwrite(dst_stem + "_ff.png", cv2.cvtColor(ff, cv2.COLOR_RGB2BGR))
    return True


def build_cache(df: pd.DataFrame, cache_dir: str, size: int = 512, workers: int = 4) -> pd.DataFrame:
    os.makedirs(cache_dir, exist_ok=True)
    stems = [os.path.join(cache_dir, f"{i:06d}_{Path(p).stem}") for i, p in enumerate(df.path)]
    jobs = [(p, s, size) for p, s in zip(df.path, stems)]
    if workers <= 1:
        ok = [_prep_one(j) for j in jobs]
    else:
        with Pool(workers) as pool:
            ok = pool.map(_prep_one, jobs, chunksize=8)
    df = df.copy()
    df["stem"] = stems
    return df[np.array(ok)].reset_index(drop=True)


# ----------------------------------------------------------------------------
IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def _augment(img, m, rng, return_tf=False):
    h = img.shape[0]
    ang = rng.uniform(0, 360)
    sc = rng.uniform(0.95, 1.1)
    M = cv2.getRotationMatrix2D((h / 2, h / 2), ang, sc)
    img = cv2.warpAffine(img, M, (h, h), flags=cv2.INTER_LINEAR, borderValue=0)
    m = cv2.warpAffine(m, M, (h, h), flags=cv2.INTER_NEAREST, borderValue=0)
    flip = rng.random() < 0.5
    if flip:
        img, m = img[:, ::-1], m[:, ::-1]
    out = (np.ascontiguousarray(img), np.ascontiguousarray(m))
    return out + ((M, sc, flip),) if return_tf else out


# ----------------------------------------------------------------------------
# Lesion-mask datasets (IDRiD A. Segmentation, DDR lesion_segmentation, ...)
# ----------------------------------------------------------------------------
LESION_KEYS = {  # matched against the lower-cased path (dir names and file suffixes)
    "MA": ["microaneurysm", "/ma/", "_ma."],
    "HE": ["haemorrhage", "hemorrhage", "/he/", "_he."],
    "EX": ["hard exudate", "/ex/", "_ex."],
    "SE": ["soft exudate", "/se/", "_se.", "cotton"],
    "OD": ["optic disc", "/od/", "_od."],
}
SUP_TYPES = ["MA", "HE", "EX", "SE"]  # lesion types with masks (indices into qrulenet.LESIONS)
P_MAX = 1024                          # max lesion points per image kept for spatial supervision


def _mask_type(path_low):
    for t, keys in LESION_KEYS.items():
        if any(k in path_low for k in keys):
            return t
    return None


def discover_lesion_masks(root: str, max_files: int = 300_000) -> pd.DataFrame:
    """DataFrame[path, grade(-1), split, MA, HE, EX, SE, OD] of images with lesion masks.

    Mask files are recognised by type keywords in their path; their image is found by
    the mask stem with the type suffix removed (IDRiD_01_MA.tif -> IDRiD_01; DDR keeps
    the same stem under label/EX/).  Images with >= 1 mask file are kept.  The split is
    'test' when the image path mentions test/valid, else 'train'.
    """
    root = Path(root)
    images, masks = {}, {}
    for i, p in enumerate(root.rglob("*")):
        if i > max_files:
            break
        if p.suffix not in IMG_EXT or p.name.startswith("."):   # skip macOS AppleDouble "._x.tif"
            continue
        # match keywords on the path INSIDE the dataset only (the dataset's own name or
        # parent folders must not decide types or splits)
        low = "/" + str(p.relative_to(root)).lower().replace("\\", "/")
        in_label_dir = any(k in low for k in ["groundtruth", "ground truth", "/label", "/mask", "segmentation groundtruth"])
        t = _mask_type(low) if in_label_dir or any(f"_{k.lower()}." in low for k in LESION_KEYS) else None
        if t is not None:
            stem = p.stem
            for suf in ["_MA", "_HE", "_EX", "_SE", "_OD", "_ma", "_he", "_ex", "_se", "_od"]:
                if stem.endswith(suf):
                    stem = stem[: -len(suf)]
            masks.setdefault(stem, {})[t] = str(p)
        elif not in_label_dir:
            images.setdefault(p.stem, str(p))
    rows = []
    for stem, mk in masks.items():
        if stem not in images:
            continue
        ip = images[stem]
        rel = str(Path(ip).relative_to(root)).lower()
        split = "test" if any(k in rel for k in ["test", "valid"]) else "train"
        rows.append(dict(path=ip, grade=-1, split=split, **{t: mk.get(t) for t in LESION_KEYS}))
    if not rows:
        raise RuntimeError(f"No lesion masks found under {root}")
    return pd.DataFrame(rows)


def _lesion_points(mask_sq, s):
    """Connected components of a square-padded binary mask -> (x, y, r256) rows.
    x, y in [-1, 1] over the square crop; r256 = equivalent radius in px at a 256-px render."""
    n, lab, stats, cent = cv2.connectedComponentsWithStats((mask_sq > 0).astype(np.uint8), connectivity=8)
    if n <= 1:
        return np.zeros((0, 3), np.float32)
    area = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
    c = cent[1:].astype(np.float32)
    x = c[:, 0] / max(s - 1, 1) * 2 - 1
    y = c[:, 1] / max(s - 1, 1) * 2 - 1
    r = np.sqrt(area / np.pi) * 256.0 / s
    return np.stack([x, y, r], 1)


def _prep_lesion(args):
    row, dst_stem, size = args
    if os.path.exists(dst_stem + "_les.npz") and os.path.exists(dst_stem + "_ff.png"):
        return True
    img = cv2.imread(row["path"], cv2.IMREAD_COLOR)
    if img is None:
        return False
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    m0 = fov_mask(img)
    geo = square_geometry(m0)
    s = geo[-1]
    raw, m = crop_square(img, m0, size)
    ff, m2, _ = flat_field(img, size)
    from .qrulenet import L as LIDX
    pts, counts = [], np.zeros(len(SUP_TYPES), np.float32)
    disc = np.full(3, np.nan, np.float32)
    for t in SUP_TYPES + ["OD"]:
        mp = row.get(t)
        if not isinstance(mp, str):
            continue
        mk = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if mk is None or mk.shape[:2] != img.shape[:2]:
            mk = None if mk is None else cv2.resize(mk, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        if mk is None:
            continue
        sq = to_square(mk, geo)
        p = _lesion_points(sq, s)
        if t == "OD":
            if len(p):
                k = int(np.argmax(p[:, 2]))           # largest component = the disc
                disc = np.array([p[k, 0], p[k, 1], p[k, 2] / 128.0], np.float32)  # r in FOV-radius units
            continue
        counts[SUP_TYPES.index(t)] = len(p)
        if len(p):
            pts.append(np.concatenate([np.full((len(p), 1), LIDX[t], np.float32), p], 1))
    pts = np.concatenate(pts, 0) if pts else np.zeros((0, 4), np.float32)
    cv2.imwrite(dst_stem + "_raw.jpg", cv2.cvtColor(raw, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95])
    cv2.imwrite(dst_stem + "_m.png", m2 * 255)
    cv2.imwrite(dst_stem + "_ff.png", cv2.cvtColor(ff, cv2.COLOR_RGB2BGR))
    np.savez(dst_stem + "_les.npz", pts=pts, counts=counts, disc=disc)
    return True


def build_lesion_cache(df: pd.DataFrame, cache_dir: str, size: int = 512, workers: int = 4) -> pd.DataFrame:
    os.makedirs(cache_dir, exist_ok=True)
    stems = [os.path.join(cache_dir, f"L{i:05d}_{Path(p).stem}") for i, p in enumerate(df.path)]
    jobs = [(r._asdict() if hasattr(r, "_asdict") else dict(r), s, size) for r, s in zip(df.to_dict("records"), stems)]
    if workers <= 1:
        ok = [_prep_lesion(j) for j in jobs]
    else:
        with Pool(workers) as pool:
            ok = pool.map(_prep_lesion, jobs, chunksize=4)
    df = df.copy()
    df["stem"] = stems
    return df[np.array(ok)].reset_index(drop=True)


class DRDataset(Dataset):
    """mode: 'raw' | 'ben' | 'clahe' | 'code' (flat-field for CODELayer) | 'lin' (raw [0,1] for PRISM)."""

    def __init__(self, df, mode="code", train=False, seed=0, photometric=True):
        self.df, self.mode, self.train = df.reset_index(drop=True), mode, train
        self.rng = np.random.default_rng(seed)
        self.photometric = photometric

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        m = (cv2.imread(r.stem + "_m.png", cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        src = r.stem + ("_ff.png" if self.mode == "code" else "_raw.jpg")
        img = cv2.cvtColor(cv2.imread(src, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if self.train:
            # torch's RNG is seeded uniquely per DataLoader worker; numpy's is not
            self.rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            img, m = _augment(img, m, self.rng)
            if self.photometric:
                # camera/illumination shift: per-channel gain + gamma (applied to the
                # *raw* image for baselines; for CODE it perturbs the flat-field
                # input, which the per-image adaptive basis must absorb)
                f = img.astype(np.float32) / 255.0
                f = np.clip(f * self.rng.uniform(0.8, 1.2, 3) , 0, 1) ** self.rng.uniform(0.8, 1.25)
                img = (f * 255).astype(np.uint8)
        if self.mode == "ben":
            img = ben_graham(img, m)
        elif self.mode == "clahe":
            img = clahe_rgb(img, m)
        x = img.astype(np.float32) / 255.0
        if self.mode not in ("code", "lin"):   # 'lin': raw RGB in [0,1] (PRISM renders it)
            x = (x - IMNET_MEAN) / IMNET_STD * m[..., None]
        elif self.mode == "lin":
            x = x * m[..., None]
        x = torch.from_numpy(x.transpose(2, 0, 1).copy())
        mk = torch.from_numpy(m[None].astype(np.float32))
        return x, mk, int(r.grade)


class DRLesionDataset(DRDataset):
    """Images with lesion points: returns (x, m, grade(-1), pts[P_MAX,4], counts[4], disc[3]).
    pts rows = (type index in LESIONS or -1 for padding, x, y, r256); geometric augmentation is
    applied to the points (rotation/scale about the centre, horizontal flip)."""

    def __getitem__(self, i):
        r = self.df.iloc[i]
        z = np.load(r.stem + "_les.npz")
        pts, counts, disc = z["pts"].copy(), z["counts"].copy(), z["disc"].copy()
        m = (cv2.imread(r.stem + "_m.png", cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)
        img = cv2.cvtColor(cv2.imread(r.stem + "_raw.jpg", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        h = img.shape[0]
        if self.train:
            self.rng = np.random.default_rng(int(torch.randint(0, 2**31 - 1, (1,)).item()))
            img, m, (M, sc, flip) = _augment(img, m, self.rng, return_tf=True)
            def tf(xy):
                px = (xy[:, 0] + 1) / 2 * (h - 1); py = (xy[:, 1] + 1) / 2 * (h - 1)
                q = np.stack([px, py, np.ones_like(px)], 1) @ M.T
                if flip:
                    q[:, 0] = (h - 1) - q[:, 0]
                return np.stack([q[:, 0] / (h - 1) * 2 - 1, q[:, 1] / (h - 1) * 2 - 1], 1)
            if len(pts):
                pts[:, 1:3] = tf(pts[:, 1:3]); pts[:, 3] *= sc
            if np.isfinite(disc).all():
                disc[:2] = tf(disc[None, :2])[0]; disc[2] *= sc
            if self.photometric:
                f = img.astype(np.float32) / 255.0
                f = np.clip(f * self.rng.uniform(0.8, 1.2, 3), 0, 1) ** self.rng.uniform(0.8, 1.25)
                img = (f * 255).astype(np.uint8)
        if len(pts) > P_MAX:  # keep a random subset for the spatial term; totals stay exact
            pts = pts[np.random.default_rng(i).choice(len(pts), P_MAX, replace=False)]
        pad = np.full((P_MAX, 4), -1, np.float32)
        pad[:len(pts)] = pts
        if self.mode == "ben":          # control baselines see mask images exactly like their grading images
            img = ben_graham(img, m)
        elif self.mode == "clahe":
            img = clahe_rgb(img, m)
        x = img.astype(np.float32) / 255.0
        if self.mode not in ("code", "lin"):
            x = (x - IMNET_MEAN) / IMNET_STD * m[..., None]
        else:
            x = x * m[..., None]
        return (torch.from_numpy(x.transpose(2, 0, 1).copy()), torch.from_numpy(m[None].astype(np.float32)), -1,
                torch.from_numpy(pad), torch.from_numpy(counts), torch.from_numpy(disc))


# ----------------------------------------------------------------------------
# Near-duplicate-aware splitting (APTOS 2019 contains near-duplicate images)
# ----------------------------------------------------------------------------
def detail_hash(path: str, size: int = 16) -> np.ndarray:
    """256-bit difference hash of the *high-pass* green channel of a cached FOV crop.

    A plain thumbnail hash of a fundus photo is dominated by vignetting and the bright
    disc, which all eyes share, so distinct eyes collide.  Subtracting a heavy blur keeps
    the vessel pattern, which is specific to each eye, and is robust to brightness,
    JPEG re-compression and resizing (the usual near-duplicate transformations)."""
    g = cv2.imread(path, cv2.IMREAD_COLOR)[..., 1].astype(np.float32)
    g = cv2.resize(g, (256, 256), interpolation=cv2.INTER_AREA)
    hp = g - cv2.GaussianBlur(g, (0, 0), 8)
    t = cv2.resize(hp, (size + 1, size), interpolation=cv2.INTER_AREA)
    return np.packbits((t[:, 1:] > t[:, :-1]).flatten())   # 32 bytes


def near_duplicate_groups(df: pd.DataFrame, max_hamming: int = 30, max_group_frac: float = 0.01) -> np.ndarray:
    """Default 30 bits: on synthetic eyes with vessel trees, near-duplicate pairs (JPEG q70 +
    brightness shift, or down/up-resize) were <= 28 bits apart and distinct eyes >= 35.
    Check the two distributions on real data (printed group stats) before trusting it.

    Group ids such that images whose detail hashes differ by <= max_hamming of 256 bits
    share a group (union-find over all pairs).  Guard: if any group exceeds max_group_frac
    of the data (implausible for real near-duplicates; it means unrelated images are being
    chained together), the threshold is tightened until it does not."""
    H = np.stack([detail_hash(st + "_raw.jpg") for st in df.stem])          # n x 32 uint8
    n = len(H)
    D = np.zeros((n, n), np.int32)
    for i in range(n):
        D[i] = np.unpackbits(np.bitwise_xor(H, H[i]), axis=1).sum(1)
    limit = max(5, int(max_group_frac * n))
    thr = max_hamming
    while True:
        g = _union_groups(D, thr)
        if np.bincount(g).max() <= limit or thr <= 0:
            if thr < max_hamming:
                print(f"near_duplicate_groups: tightened threshold {max_hamming} -> {thr} bits (largest group <= {limit})")
            return g
        thr -= 4


def _union_groups(D, thr):
    n = len(D)
    parent = np.arange(n)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n - 1):
        for j in np.nonzero(D[i, i + 1:] <= thr)[0] + i + 1:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri
    return np.array([find(i) for i in range(n)])


def grouped_stratified_split(df: pd.DataFrame, groups: np.ndarray, test_size: float = 0.2, seed: int = 42):
    """Stratified (by grade) split that never puts members of one near-duplicate group on
    both sides.  Returns (train_df, val_df)."""
    from sklearn.model_selection import StratifiedGroupKFold
    k = max(2, int(round(1 / test_size)))
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    tr_idx, va_idx = next(sgkf.split(df, df.grade.values, groups))
    if len(va_idx) == 0 or len(tr_idx) == 0:
        raise RuntimeError("grouped split produced an empty side: near-duplicate grouping merged too much")
    return df.iloc[tr_idx].reset_index(drop=True), df.iloc[va_idx].reset_index(drop=True)
