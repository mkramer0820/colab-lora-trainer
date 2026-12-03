"""Upload a run's checkpoints (+ optimizer.pt) to a PRIVATE Hugging Face repo, so any VM can download them fast.

    python scripts/push_ckpts_to_hub.py --run mylora_flux3_klein_r32                      dry run (lists what would go up)
    python scripts/push_ckpts_to_hub.py --run mylora_flux3_klein_r32 --go                 upload
    python scripts/push_ckpts_to_hub.py --run <run> --steps 3000,3500,final --go                  only some checkpoints

Repo: --repo, else HF_RUNS_REPO in .env, else hub_repo in cli/storage.json. Created PRIVATE if missing.
Files land at <run>/<file>. Files already on the Hub with the same size are SKIPPED. Needs a WRITE token (HF_TOKEN).
Only *.safetensors and optimizer.pt are uploaded; never .env, datasets or samples.
"""
import argparse, json, os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cli"))
from cc import common as C

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
ap.add_argument("--out", help="folder with the checkpoints (default out/<run>)")
ap.add_argument("--repo")
ap.add_argument("--steps", help="e.g. 3000,3500,final (default: all checkpoints)")
ap.add_argument("--no-optimizer", action="store_true")
ap.add_argument("--go", action="store_true")
a = ap.parse_args()
repo = a.repo or C.storage()["hub_repo"]
if not repo:
    sys.exit("MISSING repo: pass --repo user/name, or set HF_RUNS_REPO in .env, or hub_repo in cli/storage.json")
d = Path(a.out) if a.out else ROOT / "out" / a.run
files = sorted(d.glob(f"{a.run}*.safetensors"))
if a.steps:
    want = set()
    for t in a.steps.split(","):
        t = t.strip().lower()
        want.add(f"{a.run}.safetensors" if t == "final" else f"{a.run}_{int(t):09d}.safetensors")
    missing = sorted(want - {f.name for f in files})
    for m in missing:
        print(f"MISSING {d / m}")
    files = [f for f in files if f.name in want]
if not a.no_optimizer and (d / "optimizer.pt").exists():
    files.append(d / "optimizer.pt")
if not files:
    sys.exit(f"MISSING: no checkpoints in {d}")
from huggingface_hub import HfApi
api = HfApi(token=C.hf_token() or None)
have = {}
try:
    for e in api.list_repo_tree(repo, path_in_repo=a.run, recursive=True):
        if getattr(e, "size", None) is not None:
            have[e.path] = e.size
except Exception:
    pass   # repo or folder does not exist yet
total = 0
for f in files:
    p = f"{a.run}/{f.name}"
    if have.get(p) == f.stat().st_size:
        print(f"SKIPPED {p} (already on the Hub, same size)"); continue
    total += f.stat().st_size
    print(f"{'UPLOAD ' if a.go else 'would upload '}{p}  {f.stat().st_size/1e6:.0f} MB")
if not a.go:
    print(f"\nDRY RUN: {total/1e6:.0f} MB to {repo} (private). Add --go to upload."); sys.exit(0)
api.create_repo(repo, private=True, exist_ok=True)
for f in files:
    p = f"{a.run}/{f.name}"
    if have.get(p) == f.stat().st_size:
        continue
    api.upload_file(path_or_fileobj=str(f), path_in_repo=p, repo_id=repo, commit_message=f"{a.run}: {f.name}")
    print(f"ok {p}")
print(f"done: https://huggingface.co/{repo}/tree/main/{a.run}")
