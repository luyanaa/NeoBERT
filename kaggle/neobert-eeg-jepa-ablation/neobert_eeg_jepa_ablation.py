#!/usr/bin/env python3
"""Kaggle script kernel: run the NeoBERT-EEG Tiny JEPA-loss ablation.

Clones luyanaa/NeoBERT at a pinned commit, installs the few missing deps,
runs scripts/run_eegmmidb_ablation.py with 30 subjects / 2000 steps across
A0_random_init, A1_vicreg, A2_tc_sigreg, A3_tc_sigreg_denoising, then prunes
bulk artifacts so /kaggle/working keeps results, logs, the reusable shard
corpus, and small checkpoints only.
"""

import json
import os
import shutil
import subprocess
import sys
import time

REPO_URL = "https://github.com/luyanaa/NeoBERT"
PINNED_COMMIT = "94e34370bcf0941fafc14a8046d9c781023a5635"  # exp/kaggle-hardmask-scan
REPO_DIR = "/tmp/NeoBERT"  # outside /kaggle/working: keeps the kernel output snapshot small
WORK_DIR = "/kaggle/working/eegmmidb_hardmask_scan"
LOG_FILE = "/kaggle/working/ablation_stdout.log"

NUM_SUBJECTS = 105
ARMS = ("A0_random_init_hybrid_stem A7_tc_sigreg_hybrid_hard_mask "
        "A9_tc_sigreg_hybrid_hard_mask_long A10_tc_sigreg_hybrid_hard_mask_dense "
        "A11_tc_sigreg_hybrid_hard_mask_mixed")
MAX_STEPS = 5000
# Training seeds; probe folds stay fixed at --probe-seed 42.
SEED_ARGS = ["--seed", "42"]


def run(cmd, **kwargs):
    print(f"+ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True, **kwargs)


def pip_install():
    # Everything else needed (torch, numpy, scipy, sklearn, yaml) ships in the
    # Kaggle python image. accelerate is pinned to the repo's 1.1.x series.
    run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-input",
            "mne>=1.6",
            "pyarrow",
            "accelerate==1.1.*",
        ]
    )


def clone_repo():
    if os.path.isdir(REPO_DIR):
        shutil.rmtree(REPO_DIR)
    run(["git", "clone", "-q", REPO_URL, REPO_DIR])
    if PINNED_COMMIT:
        run(["git", "checkout", "-q", PINNED_COMMIT], cwd=REPO_DIR)
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True
    ).strip()
    if PINNED_COMMIT and head != PINNED_COMMIT:
        raise RuntimeError(f"clone HEAD {head} != pinned {PINNED_COMMIT}")
    print(f"[setup] repo at {head}", flush=True)


def print_env():
    import torch

    print(f"[env] python={sys.version.split()[0]} torch={torch.__version__}", flush=True)
    print(f"[env] cuda_available={torch.cuda.is_available()}", flush=True)
    if torch.cuda.is_available():
        for idx in range(torch.cuda.device_count()):
            print(f"[env] cuda:{idx} {torch.cuda.get_device_name(idx)}", flush=True)


def prune_outputs():
    """Keep results/logs/corpus/small checkpoints; drop re-downloadable bulk."""
    for name in ("mne_raw", "corpus_15s"):
        bulk = os.path.join(WORK_DIR, name)
        if os.path.isdir(bulk):
            shutil.rmtree(bulk)
            print(f"[cleanup] removed {name}", flush=True)
    runs_dir = os.path.join(WORK_DIR, "runs")
    total = 0
    if os.path.isdir(runs_dir):
        for root, _dirs, files in os.walk(runs_dir):
            for name in files:
                path = os.path.join(root, name)
                total += os.path.getsize(path)
    print(f"[cleanup] retained runs/ checkpoints: {total / 1e6:.1f} MB", flush=True)


def main():
    t0 = time.time()
    os.makedirs("/kaggle/working", exist_ok=True)
    pip_install()
    clone_repo()
    print_env()

    cmd = [
        sys.executable,
        "scripts/run_eegmmidb_ablation.py",
        "--config",
        "conf/eeg_tiny_ablation.yaml",
        "--num-subjects",
        str(NUM_SUBJECTS),
        "--max-steps",
        str(MAX_STEPS),
        "--arms",
        *ARMS.split(),
        *SEED_ARGS,
        "--work-dir",
        WORK_DIR,
    ]
    print(f"[run] {' '.join(cmd)}", flush=True)
    with open(LOG_FILE, "w", buffering=1) as log:
        proc = subprocess.Popen(
            cmd,
            cwd=REPO_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
        rc = proc.wait()
    print(f"[run] exit code {rc} after {(time.time() - t0) / 60.0:.1f} min", flush=True)

    if rc != 0:
        raise RuntimeError(f"ablation failed with exit code {rc}; see ablation_stdout.log")

    summary_json = os.path.join(WORK_DIR, "ablation_summary.json")
    with open(summary_json) as fh:
        summary = json.load(fh)
    shutil.copy(summary_json, "/kaggle/working/ablation_summary.json")
    shutil.copy(
        os.path.join(WORK_DIR, "ablation_summary.md"),
        "/kaggle/working/ablation_summary.md",
    )
    prune_outputs()

    print("\n=== FINAL RESULTS ===", flush=True)
    for row in summary["results"]:
        probe = row["probe"]
        spatial = row.get("spatial_probe") or {}
        line = (
            f"{row['arm']}: mean BA={probe['balanced_accuracy_mean'] * 100:.2f}% "
            f"+/- {probe['balanced_accuracy_std'] * 100:.2f} | "
            f"mean norm BA={probe['normalized_ba_mean'] * 100:.2f}%"
        )
        if spatial:
            line += (
                f" | spatial BA={spatial['balanced_accuracy_mean'] * 100:.2f}% "
                f"+/- {spatial['balanced_accuracy_std'] * 100:.2f} | "
                f"spatial norm BA={spatial['normalized_ba_mean'] * 100:.2f}%"
            )
        readouts = row.get("readouts", {})
        for name in ("mid", "last2"):
            if name in readouts:
                line += (
                    f" | MI {name} spatial BA="
                    f"{readouts[name]['spatial']['balanced_accuracy_mean'] * 100:.2f}%"
                )
        rest = row.get("rest_readouts", {})
        if "last" in rest:
            line += (
                f" | EC/EO spatial BA="
                f"{rest['last']['spatial']['balanced_accuracy_mean'] * 100:.2f}%"
            )
        line += f" | stem params={row['budget'].get('input_proj_params', 0):,}"
        print(line, flush=True)
    print(f"[done] total wall time {(time.time() - t0) / 60.0:.1f} min", flush=True)


if __name__ == "__main__":
    main()
