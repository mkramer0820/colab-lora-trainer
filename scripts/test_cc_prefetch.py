"""Local fakes test for model prefetch (C3): vm_job.prefetch_start / _PREFETCH loop / hf_cache_list and cc.train.save_cache_listing.
No network, no colab. Run: python scripts/test_cc_prefetch.py   (a real VM download is UNVERIFIED; no model has a recorded file list yet)"""
import json, os, sys, tempfile, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
import vm_job as v
from cc import common as C, colab as co, train as tr

FAILS = []


def ok(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAILS.append(m)


tmp = Path(tempfile.mkdtemp(prefix="lt_prefetch_test_")); v.C = str(tmp); v.TOKEN_FILE = str(tmp / ".hf_token")
out = {}
v._out = lambda **kw: out.update(kw)
v._pg = lambda pat: []

v.model_cfg = lambda m: {}
v.prefetch_start("m")
ok(out.get("ok") and "SKIPPED" in out.get("note", ""), "no prefetch_files recorded -> SKIPPED, nothing started")

v.model_cfg = lambda m: {"prefetch_files": [{"repo": "o/n", "file": "a.safetensors"}]}
out.clear(); v.prefetch_start("m")
ok(out.get("ok") is False and "MISSING" in out["error"], "no token -> MISSING")
(tmp / ".hf_token").write_text("t")
popen = []
v.subprocess.Popen = lambda a, **k: popen.append(a)
out.clear(); v.prefetch_start("m")
ok(out.get("files") == 1 and popen and popen[0][1].endswith("prefetch_loop.py") and json.loads(popen[0][2])[0]["file"] == "a.safetensors",
   "prefetch_start launches the loop with the file list")
v._pg = lambda pat: ["x"]; popen.clear(); out.clear(); v.prefetch_start("m")
ok(not popen and "already" in out["note"], "idempotent: second call does not start another")

# the loop with a fake hf_hub_download: retries a failure, records done/failed
calls = []
def fake_dl(repo, fn, token=None, cache_dir=None):
    calls.append((repo, fn, token, cache_dir))
    if fn == "b.bin" and calls.count((repo, fn, token, cache_dir)) < 2:
        raise RuntimeError("429")
hh = types.ModuleType("huggingface_hub"); hh.hf_hub_download = fake_dl
sys.modules["huggingface_hub"] = hh
import time as _t
real_sleep = _t.sleep; _t.sleep = lambda s: None
cache = str(tmp / "hf_cache" / "hub"); os.makedirs(cache)
sys.argv = ["p", json.dumps([{"repo": "o/n", "file": "a.safetensors"}, {"repo": "o/n", "file": "b.bin"}]), str(tmp / ".hf_token"), cache]
exec(v._PREFETCH, {"__name__": "pf"})
_t.sleep = real_sleep
st = json.load(open(cache + ".prefetch.json"))
ok(st["state"] == "done" and st["done"] == ["o/n/a.safetensors", "o/n/b.bin"] and not st["failed"], "loop downloads all files, retries a failed one")
ok(all(c[3] == cache and c[2] == "t" for c in calls), "files go to hf_cache/hub with the VM's token")

# hf_cache_list: >1 MB regular files only
for rel, n in (("models--o--n/snapshots/r/big.safetensors", 2 << 20), ("models--o--n/snapshots/r/small.json", 100)):
    f = Path(cache) / rel; f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(b"x" * n)
out.clear(); v.hf_cache_list()
ok(out["files"] == [[2 << 20, "models--o--n/snapshots/r/big.safetensors"]], "hf_cache_list lists only files > 1 MB")

# save_cache_listing writes docs/runs/<model>_hf_cache_files.txt once
C.ROOT = tmp / "repo"; C.MODEL = "m"; C.LOG = tmp / "log.txt"
co.vm = lambda call, timeout=60, tries=3: {"ok": True, "files": [[2 << 20, "models--o--n/snapshots/r/big.safetensors"]]}
d = tr.save_cache_listing()
ok(d and d.read_text().splitlines()[1] == f"{2 << 20} models--o--n/snapshots/r/big.safetensors", "listing file written")
co.vm = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not call the VM again"))
ok(tr.save_cache_listing() is None, "existing listing is never overwritten")

print("\nALL PASSED (local fakes; real VM prefetch UNVERIFIED)" if not FAILS else "\nFAILED: " + "; ".join(FAILS))
sys.exit(1 if FAILS else 0)
