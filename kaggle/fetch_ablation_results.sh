#!/usr/bin/env bash
# Download and verify the finished Kaggle ablation outputs.
# Uses the Python API so we can select files by name instead of pulling the
# whole kernel output snapshot (which contains every file under /kaggle/working).
set -euo pipefail
KERNEL="${KERNEL:-robinlu2001/neobert-eeg-jepa-ablation}"
DEST="${1:-logs/eegmmidb_kaggle_formal}"
KAGGLE_PY="/Users/yanlu/Library/Application Support/pipx/venvs/kaggle/bin/python"
[ -x "$KAGGLE_PY" ] || KAGGLE_PY=python3
mkdir -p "$DEST"

echo "[fetch] selective download of $KERNEL -> $DEST"
KERNEL="$KERNEL" DEST="$DEST" "$KAGGLE_PY" - <<'PY'
import os
import requests
from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest

kernel = os.environ['KERNEL']
dest = os.environ['DEST']
owner, slug = kernel.split('/')
wanted_suffixes = ('/ablation_summary.json', '/ablation_summary.md',
                   'ablation_summary.json', 'ablation_summary.md')

api = KaggleApi()
api.authenticate()
found, token, pages = {}, None, 0
with api.build_kaggle_client() as client:
    while pages < 100:
        req = ApiListKernelSessionOutputRequest()
        req.user_name, req.kernel_slug, req.page_size = owner, slug, 500
        if token:
            req.page_token = token
        resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
        pages += 1
        for item in resp.files or []:
            if item.file_name.endswith(wanted_suffixes):
                found.setdefault(item.file_name.split('/')[-1], item.url)
        token = resp.next_page_token
        if not token:
            break
print(f'[fetch] scanned {pages} page(s); found {sorted(found)}')
if not found:
    raise SystemExit('[error] no summary files found in kernel output')
for base, url in found.items():
    out = os.path.join(dest, base)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    with open(out, 'wb') as fh:
        fh.write(r.content)
    print(f'[fetch] {out} ({len(r.content)} bytes)')

# kernel stdout/stderr log comes free with the listing response
with api.build_kaggle_client() as client:
    req = ApiListKernelSessionOutputRequest()
    req.user_name, req.kernel_slug, req.page_size = owner, slug, 5
    resp = client.kernels.kernels_api_client.list_kernel_session_output(req)
    if resp.log:
        logpath = os.path.join(dest, slug + '.log')
        with open(logpath, 'w') as fh:
            fh.write(resp.log)
        print(f'[fetch] {logpath} ({len(resp.log)} chars)')
PY

test -f "$DEST/ablation_summary.json" || { echo "[error] ablation_summary.json missing" >&2; exit 1; }

python3 - "$DEST/ablation_summary.json" <<'PY'
import json, sys
with open(sys.argv[1]) as fh:
    s = json.load(fh)
print(f"[verify] num_subjects={s['num_subjects']} seed={s['seed']} "
      f"train={len(s['train_subjects'])} val={len(s['val_subjects'])} probe={len(s['probe_subjects'])}")
print(f"[verify] arms completed: {[r['arm'] for r in s['results']]}")
for row in s["results"]:
    p = row["probe"]
    assert p["num_folds"] == 5, row["arm"]
    assert 0.0 <= p["balanced_accuracy_mean"] <= 1.0, row["arm"]
    print(f"  {row['arm']}: BA={p['balanced_accuracy_mean']*100:.2f}±{p['balanced_accuracy_std']*100:.2f}% "
          f"normBA={p['normalized_ba_mean']*100:.2f}% trials={p['num_trials']} subj={p['num_subjects']}")
print("[verify] summary structurally valid")
PY
echo "[done]"
