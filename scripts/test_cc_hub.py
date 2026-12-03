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


def run_loop(run_dir, name, tokfile, state, hub_files, cycles, fail_first=False, steps=0, prefix="", private=True):
    """Execute the loop script with a fake clock (starts at real now, +60 s per sleep) and a fake HfApi.
    Returns (uploads, clock, commits): uploads = ("up", path_in_repo, repo) per file, commits = [[paths of one commit], ...]."""
    uploads, commits = [], []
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
    class Info:
        pass
    class Op:
        def __init__(self, path_in_repo, path_or_fileobj): self.path_in_repo, self.path_or_fileobj = path_in_repo, path_or_fileobj
    class Api:
        def __init__(self, token=None): self.token = token
        def create_repo(self, repo, private, exist_ok): uploads.append(("create", repo, private))
        def repo_info(self, repo):
            i = Info(); i.private = private; return i
        def list_repo_tree(self, repo, path_in_repo, recursive): return [Entry(p, s) for p, s in hub_files.items()]
        def create_commit(self, repo_id, operations, commit_message):
            if fail_first and not any(u[0] == "up" for u in uploads) and not any(u[0] == "failed" for u in uploads):
                uploads.append(("failed",)); raise RuntimeError("boom")
            commits.append([o.path_in_repo for o in operations])
            for o in operations:
                uploads.append(("up", o.path_in_repo, repo_id))
    hh = types.ModuleType("huggingface_hub"); hh.HfApi = Api; hh.CommitOperationAdd = Op
    old = {k: sys.modules.get(k) for k in ("time", "huggingface_hub")}
    sys.modules["time"], sys.modules["huggingface_hub"] = ft, hh
    sys.argv = ["hub_loop.py", run_dir, name, "u/r", state, tokfile, str(steps), prefix]
    try:
        exec(v._HUB_LOOP, {"__name__": "hubloop"})
    except Stop:
        pass
    finally:
        for k, o in old.items():
            if o is None: sys.modules.pop(k, None)
            else: sys.modules[k] = o
    return uploads, clock["t"], commits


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
up, _, _c = run_loop(str(rd), "run", str(tok), st, {"run/run_000000250.safetensors": 10}, cycles=1)
names = [u[1] for u in up if u[0] == "up"]
ok(("create", "u/r", True) in up, "repo created private")
ok("run/run_000000500.safetensors" in names, "new checkpoint uploaded to <name>/<file>")
ok("run/run_000000250.safetensors" not in names, "checkpoint already on the Hub (same size) skipped")
ok("run/optimizer.pt" not in names, "resumed optimizer.pt (older than this loop) not re-uploaded")
ok("run/run_000000750.safetensors" not in names, "file younger than 60 s waits")
s1 = json.load(open(st))
ok(s1["pending"] == 1 and s1["uploaded"] == 1, "pending counts the young file")
# next cycles: young file becomes old; a new optimizer.pt written during this run; final checkpoint
up2, _, _c = run_loop(str(rd), "run", str(tok), st, {"run/run_000000250.safetensors": 10}, cycles=3)
names2 = [u[1] for u in up2 if u[0] == "up"]
ok("run/run_000000750.safetensors" in names2 and "run/run_000000500.safetensors" not in names2, "second start: young file uploaded, done file not repeated (state kept)")
f = rd / "optimizer.pt"; f.write_bytes(b"y" * 20); os.utime(f, (now + 10, now + 10))   # newer than any loop start
fin = mk("run.safetensors", 13, 600)
up3, _, _c = run_loop(str(rd), "run", str(tok), st, {}, cycles=3)
n3 = [u[1] for u in up3 if u[0] == "up"]
ok("run/run.safetensors" in n3, "final unnumbered checkpoint uploaded")
# error handling: failed upload is retried next cycle, error recorded then cleared
rd2 = tmp / "output" / "r2"; rd2.mkdir()
(rd2 / "r2_000000100.safetensors").write_bytes(b"z"); os.utime(rd2 / "r2_000000100.safetensors", (now - 600, now - 600))
up4, _, _c = run_loop(str(rd2), "r2", str(tok), str(tmp / "h2.json"), {}, cycles=3, fail_first=True)
ok(("failed",) in up4 and any(u[0] == "up" and u[1] == "r2/r2_000000100.safetensors" for u in up4), "failed upload is retried and succeeds")
ok(json.load(open(tmp / "h2.json"))["error"] == "", "error cleared after the retry")

# C8: samples, status.json + train.log, final alias, prefix, public repo refused, one commit per cycle
rd3 = tmp / "output" / "r3"; (rd3 / "samples").mkdir(parents=True)
def mk3(rel, size, age):
    f = rd3 / rel; f.write_bytes(b"x" * size); os.utime(f, (now - age, now - age)); return f
mk3("samples/s_000000250_0.jpg", 5, 600); mk3("samples/s_000000250_1.jpg", 6, 5)   # one old enough, one still being written
mk3("r3_000000250.safetensors", 30, 600)
(tmp / "train_r3.log").write_text("step 1/1000" + chr(10) + "step 2/1000" + chr(10))
up5, _, cm5 = run_loop(str(rd3), "r3", str(tok), str(tmp / "h3.json"), {}, cycles=1, steps=1000, prefix="sub/dir")
n5 = [u[1] for u in up5 if u[0] == "up"]
ok("sub/dir/r3/samples/s_000000250_0.jpg" in n5 and "sub/dir/r3/r3_000000250.safetensors" in n5, "samples and checkpoints go to <prefix>/<run>/...")
ok("sub/dir/r3/samples/s_000000250_1.jpg" not in n5, "a sample still being written waits")
ok("sub/dir/r3/status.json" in n5 and "sub/dir/r3/train.log" in n5, "status.json and train.log are uploaded")
ok(len(cm5) == 1, f"everything of one cycle goes in ONE commit (rate limits): {cm5}")
fin3 = mk3("r3.safetensors", 31, 600)
up6, _, cm6 = run_loop(str(rd3), "r3", str(tok), str(tmp / "h3.json"), {}, cycles=3, steps=1000, prefix="sub/dir")
n6 = [u[1] for u in up6 if u[0] == "up"]
ok("sub/dir/r3/r3.safetensors" in n6 and "sub/dir/r3/r3_000001000.safetensors" in n6, "the unnumbered final is also stored under its step number")
ok("sub/dir/r3/r3_000000250.safetensors" not in n6, "files already uploaded are not repeated")
s3 = json.load(open(tmp / "h3.json"))
ok(s3["pending"] == 0, f"after the final + its status/log, pending is 0 (the VM may be released): {s3['pending']}")
up7, _, _c = run_loop(str(rd3), "r3", str(tok), str(tmp / "h4.json"), {}, cycles=1, steps=1000, private=False)
ok(not [u for u in up7 if u[0] == "up"] and "PUBLIC" in json.load(open(tmp / "h4.json"))["error"], "a PUBLIC repo is refused, nothing uploaded")
ok(json.load(open(tmp / "h4.json"))["error"].startswith("STORE FAIL"), "failure line starts with STORE FAIL")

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
