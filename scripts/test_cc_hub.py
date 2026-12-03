"""Local fakes test for the automatic Hub upload (C4): the VM-side loop (vm_job._HUB_LOOP) with a fake huggingface_hub and a fake clock,
and cc.train.wait_hub_upload. No network, no colab. Run: python scripts/test_cc_hub.py   (real VM + real Hub: UNVERIFIED)"""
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


class Stop(Exception):
    pass


def run_loop(run_dir, name, tokfile, state, hub_files, cycles, fail_first=False):
    """Execute the loop script with a fake clock (starts at real now, +60 s per sleep) and a fake HfApi."""
    uploads = []
    clock = {"t": __import__("time").time(), "n": 0}
    ft = types.ModuleType("time")
    ft.time = lambda: clock["t"]
    def sleep(s):
        clock["t"] += s; clock["n"] += 1
        if clock["n"] >= cycles:
            raise Stop()
    ft.sleep = sleep
    class Entry:
        def __init__(self, p, s): self.path, self.size = p, s
    class Api:
        def __init__(self, token=None): self.token = token
        def create_repo(self, repo, private, exist_ok): uploads.append(("create", repo, private))
        def list_repo_tree(self, repo, path_in_repo, recursive): return [Entry(p, s) for p, s in hub_files.items()]
        def upload_file(self, path_or_fileobj, path_in_repo, repo_id, commit_message):
            if fail_first and not any(u[0] == "up" for u in uploads) and not any(u[0] == "failed" for u in uploads):
                uploads.append(("failed",)); raise RuntimeError("boom")
            uploads.append(("up", path_in_repo, repo_id))
    hh = types.ModuleType("huggingface_hub"); hh.HfApi = Api
    old = {k: sys.modules.get(k) for k in ("time", "huggingface_hub")}
    sys.modules["time"], sys.modules["huggingface_hub"] = ft, hh
    sys.argv = ["hub_loop.py", run_dir, name, "u/r", state, tokfile]
    try:
        exec(v._HUB_LOOP, {"__name__": "hubloop"})
    except Stop:
        pass
    finally:
        for k, o in old.items():
            if o is None: sys.modules.pop(k, None)
            else: sys.modules[k] = o
    return uploads, clock["t"]


tmp = Path(tempfile.mkdtemp(prefix="lt_hub_test_")); rd = tmp / "output" / "run"; rd.mkdir(parents=True)
tok = tmp / "tok"; tok.write_text("t")
import time as _t
now = _t.time()
def mk(n, size, age):
    f = rd / n; f.write_bytes(b"x" * size); os.utime(f, (now - age, now - age)); return f
mk("run_000000250.safetensors", 10, 600)       # on the Hub already with the same size -> skipped
mk("run_000000500.safetensors", 11, 600)       # new -> uploaded
mk("run_000000750.safetensors", 12, 5)         # still being written -> waits
mk("optimizer.pt", 20, 3000)                   # older than the loop start: the resumed one -> not re-uploaded
st = str(tmp / "hub.json")
up, _ = run_loop(str(rd), "run", str(tok), st, {"run/run_000000250.safetensors": 10}, cycles=1)
names = [u[1] for u in up if u[0] == "up"]
ok(("create", "u/r", True) in up, "repo created private")
ok("run/run_000000500.safetensors" in names, "new checkpoint uploaded to <name>/<file>")
ok("run/run_000000250.safetensors" not in names, "checkpoint already on the Hub (same size) skipped")
ok("run/optimizer.pt" not in names, "resumed optimizer.pt (older than this loop) not re-uploaded")
ok("run/run_000000750.safetensors" not in names, "file younger than 60 s waits")
s1 = json.load(open(st))
ok(s1["pending"] == 1 and s1["uploaded"] == 1, "pending counts the young file")
# next cycles: young file becomes old; a new optimizer.pt written during this run; final checkpoint
up2, _ = run_loop(str(rd), "run", str(tok), st, {"run/run_000000250.safetensors": 10}, cycles=3)
names2 = [u[1] for u in up2 if u[0] == "up"]
ok("run/run_000000750.safetensors" in names2 and "run/run_000000500.safetensors" not in names2, "second start: young file uploaded, done file not repeated (state kept)")
f = rd / "optimizer.pt"; f.write_bytes(b"y" * 20); os.utime(f, (now + 10, now + 10))   # newer than any loop start
fin = mk("run.safetensors", 13, 600)
up3, _ = run_loop(str(rd), "run", str(tok), st, {}, cycles=3)
n3 = [u[1] for u in up3 if u[0] == "up"]
ok("run/run.safetensors" in n3, "final unnumbered checkpoint uploaded")
# error handling: failed upload is retried next cycle, error recorded then cleared
rd2 = tmp / "output" / "r2"; rd2.mkdir()
(rd2 / "r2_000000100.safetensors").write_bytes(b"z"); os.utime(rd2 / "r2_000000100.safetensors", (now - 600, now - 600))
up4, _ = run_loop(str(rd2), "r2", str(tok), str(tmp / "h2.json"), {}, cycles=3, fail_first=True)
ok(("failed",) in up4 and any(u[0] == "up" and u[1] == "r2/r2_000000100.safetensors" for u in up4), "failed upload is retried and succeeds")
ok(json.load(open(tmp / "h2.json"))["error"] == "", "error cleared after the retry")

# hub_sync_start without token = clear error, no process
v.C = str(tmp); v.TOKEN_FILE = str(tmp / "nope"); out = {}
v._out = lambda **kw: out.update(kw)
v.hub_sync_start("run", "u/r")
ok(out.get("ok") is False and "MISSING" in out.get("error", ""), "hub_sync_start without token: MISSING, nothing started")

# wait_hub_upload
C.LOG = tmp / "log.txt"; tr.time.sleep = lambda s: None
seq = iter([{"ok": True, "loop": True, "pending": 2}, {"ok": True, "loop": True, "pending": 1}, {"ok": True, "loop": True, "pending": 0, "uploaded": 3, "last": "run.safetensors"}])
co.vm = lambda call, timeout=60, tries=3: next(seq)
ok(tr.wait_hub_upload("run") is True, "wait_hub_upload returns when nothing is pending")
co.vm = lambda call, timeout=60, tries=3: {"ok": True, "loop": True, "pending": 1}
tr.time.time = (lambda c=iter(range(0, 10**6, 400)): next(c))
ok(tr.wait_hub_upload("run", max_min=15) is False, "wait_hub_upload gives up with a clear line")

print("\nALL PASSED (local fakes; the real Hub upload from a VM is UNVERIFIED)" if not FAILS else "\nFAILED: " + "; ".join(FAILS))
sys.exit(1 if FAILS else 0)
