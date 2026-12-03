"""Multi-session, multi-GPU experiment runner for Kaggle.

Each (variant, seed) job runs in its own Python process pinned to one GPU
(CUDA_VISIBLE_DEVICES), so a "GPU T4 x2" session trains two jobs at once.  A job is
finished when runs/<variant>_s<seed>.json exists; finished jobs are never re-run, so
a later session (with the previous session's output attached as a dataset) resumes
where the last one stopped.  On CUDA out-of-memory a job retries with half the batch
size and twice the gradient accumulation (same effective batch).

    python -m drnovel.runner --manifest M --variant P1_prism_full --seed 0 --out runs/
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import shutil
import subprocess
import sys
import time


# ----------------------------------------------------------------------------- one job
def run_job(manifest: str, variant: str, seed: int, out: str, smoke: bool = False) -> int:
    import torch  # imported here so CUDA_VISIBLE_DEVICES set by the parent is respected

    from .engine import train_variant
    with open(manifest, "rb") as f:
        M = pickle.load(f)
    cfg = dict(M["cfg"], seed=seed)
    tr, va, ext, masks = M["train"], M["val"], M["external"], M.get("masks")
    if smoke:
        # a few batches per variant: measures sec/batch, eval speed and peak memory for the ETA
        cfg.update(epochs=1, max_steps=cfg.get("smoke_steps", 12))   # keep the real PC-TTA steps: they are timed too
        va = va.groupby("grade", group_keys=False).head(8)
        ext = {k: v.head(32) for k, v in ext.items()}
        if masks:
            masks = {"train": masks["train"], "test": masks["test"].head(8)}
    os.makedirs(out, exist_ok=True)
    log_path = os.path.join(out, f"{variant}_s{seed}.log")
    for attempt in range(3):
        try:
            with open(log_path, "a") as lf:
                lf.write(f"--- attempt {attempt} bs={cfg['bs']} bs_prism={cfg.get('bs_prism')} accum={cfg.get('accum', 1)}\n")
                train_variant(variant, tr, va, ext, cfg, out, log=lambda s: (lf.write(s + "\n"), lf.flush()),
                              mask_sets=masks)
            return 0
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            cfg["bs"] = max(1, cfg["bs"] // 2)
            cfg["bs_prism"] = max(1, cfg.get("bs_prism", cfg["bs"]) // 2)
            cfg["accum"] = cfg.get("accum", 1) * 2
            with open(log_path, "a") as lf:
                lf.write(f"CUDA OOM -> retry with half batch, accum {cfg['accum']}\n")
    return 1


# ----------------------------------------------------------------------------- scheduling
def job_done(out: str, variant: str, seed: int) -> bool:
    return os.path.exists(os.path.join(out, f"{variant}_s{seed}.json"))


def import_previous_runs(out: str, patterns=("/kaggle/input/*/runs", "/kaggle/input/*/*/runs",
                                            "/kaggle/input/*/*/*/runs", "/kaggle/input/*/*/*/*/runs")) -> int:
    """Copy finished jobs (json + preds + checkpoint + log) from earlier sessions' outputs
    attached as input datasets.  Returns the number of jobs imported."""
    os.makedirs(out, exist_ok=True)
    n = 0
    for pat in patterns:
        for d in glob.glob(pat):
            for js in glob.glob(os.path.join(d, "*.json")):
                base = os.path.basename(js)[:-5]
                if os.path.exists(os.path.join(out, base + ".json")):
                    continue
                for ext_ in ("_preds.npz", ".pt", ".log"):
                    src = os.path.join(d, base + ext_)
                    if os.path.exists(src):
                        shutil.copy(src, out)
                shutil.copy(js, out)   # json last: it is the "finished" marker
                n += 1
    return n


def estimate_hours(smoke_dir: str, cfg: dict, n_train: int, n_val: int, n_ext: int) -> dict:
    """Per-variant wall-clock estimate (hours) from smoke-test timings."""
    est = {}
    for js in glob.glob(os.path.join(smoke_dir, "*_s0.json")):
        r = json.load(open(js))["result"]
        v = r["variant"]
        bs = r["batch_size"] * r.get("accum", 1)
        per_batch = r["train_sec_per_batch"]
        train_h = cfg["epochs"] * (n_train / max(1, r["batch_size"])) * per_batch / 3600
        # smoke eval covered ~40 val + 32/ext images incl. TTA (+PC-TTA): scale per image
        n_smoke_eval = 40 + 32 * max(1, len([k for k in r if k.endswith("_qwk_oracle_thr")]))
        eval_h = r["eval_sec"] / max(1, n_smoke_eval) * (n_val + n_ext) / 3600
        # per-epoch validation pass without TTA ~ 1/2 of a TTA image cost
        epoch_val_h = cfg["epochs"] * 0.5 * r["eval_sec"] / max(1, n_smoke_eval) * n_val / 3600
        est[v] = dict(hours=round(1.15 * (train_h + eval_h + epoch_val_h), 2), sec_per_batch=round(per_batch, 3),
                      batch=bs, peak_mem_gb=round(r.get("peak_mem_gb", float("nan")), 2))
    return est


def schedule(jobs, manifest: str, out: str, n_gpus: int, budget_h: float, est_hours: dict | None = None,
             smoke: bool = False, poll: float = 20.0, log=print):
    """Run jobs [(variant, seed), ...] in priority order on n_gpus GPUs (one job per GPU).
    A job is not started if its estimated duration would overrun the remaining budget."""
    t0 = time.time()
    todo = [j for j in jobs if smoke or not job_done(out, *j)]
    skipped_done = len(jobs) - len(todo)
    if skipped_done:
        log(f"{skipped_done} job(s) already finished (imported or earlier in this session) -> skipped")
    running = {}           # gpu -> (job, Popen, start)
    durations = {}
    failed, not_started = [], []
    while todo or running:
        for gpu in range(max(1, n_gpus)):
            if gpu in running or not todo:
                continue
            job = todo[0]
            remaining = budget_h - (time.time() - t0) / 3600
            need = (est_hours or {}).get(job[0], {}).get("hours", 0.0)
            need = durations.get(job[0], need)
            if not smoke and need > remaining:
                log(f"budget: {job[0]} seed {job[1]} needs ~{need:.1f} h, {remaining:.1f} h left -> deferred to next session")
                not_started.append(todo.pop(0))
                continue
            todo.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu) if n_gpus > 0 else "")
            cmd = [sys.executable, "-m", "drnovel.runner", "--manifest", manifest, "--variant", job[0],
                   "--seed", str(job[1]), "--out", out] + (["--smoke"] if smoke else [])
            os.makedirs(out, exist_ok=True)
            lf = open(os.path.join(out, f"{job[0]}_s{job[1]}.log"), "a")   # tracebacks land in the job log
            running[gpu] = (job, subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT,
                                                  cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            time.time())
            log(f"[{time.strftime('%H:%M')}] start {job[0]} seed {job[1]} on GPU {gpu}")
        time.sleep(poll if running else 0)
        for gpu, (job, p, st) in list(running.items()):
            if p.poll() is not None:
                h = (time.time() - st) / 3600
                durations[job[0]] = max(durations.get(job[0], 0.0), h)
                ok = p.returncode == 0 and (smoke or job_done(out, *job))
                log(f"[{time.strftime('%H:%M')}] {'done' if ok else 'FAILED'} {job[0]} seed {job[1]} "
                    f"in {h:.2f} h (log: {out}/{job[0]}_s{job[1]}.log)")
                if not ok:
                    failed.append(job)
                    try:
                        tail = open(os.path.join(out, f"{job[0]}_s{job[1]}.log")).read().splitlines()[-15:]
                        log("    " + "\n    ".join(tail))
                    except OSError:
                        pass
                del running[gpu]
    return dict(failed=failed, deferred=not_started, hours=(time.time() - t0) / 3600)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    sys.exit(run_job(a.manifest, a.variant, a.seed, a.out, smoke=a.smoke))


if __name__ == "__main__":
    main()