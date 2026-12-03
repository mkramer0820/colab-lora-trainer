"""Local fakes test for the storage locations (C8, Hugging Face part): location parsing, the write/read plan, the HF adapter (fake
huggingface_hub), resume from the HF repo when the PC has no copy, an unreadable repo never looks empty, --pc-copy modes, eval from
the HF repo, the rescue copy when the upload is not confirmed. No network, no colab. Run: python scripts/test_cc_stores.py
(the VM side with a real Hub is UNVERIFIED)"""
import sys, tempfile, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cc_testkit import cc
import cc.stores as st
from cc.stores import StoreError

FAILS = []


def ok(c, m, info=""):
    print(("PASS " if c else "FAIL ") + m + (f"  {info}" if info and not c else ""))
    if not c:
        FAILS.append(m)


def raises(fn, *needles):
    try:
        fn()
    except StoreError as e:
        return all(n in str(e) for n in needles)
    return False


# ---- parsing
L = st.parse("hf://alice/runs")
ok(L.kind == "hf_repo" and L.repo == "alice/runs" and L.prefix == "", "hf://user/repo")
L = st.parse("hf://alice/runs/sub/dir")
ok(L.repo == "alice/runs" and L.prefix == "sub/dir", "hf://user/repo/sub/path keeps the folder")
ok(st.parse("drive").kind == "drive_mount" and st.parse("local").kind == "local", "drive and local")
ok(raises(lambda: st.parse("hf://buckets/alice/b"), "hf://buckets/alice/b", "not built"), "hf buckets: error naming the location")
ok(raises(lambda: st.parse("gdrive:lora/training"), "gdrive:lora/training", "rclone"), "rclone remote: error naming the location")
ok(raises(lambda: st.parse("s3://b/k"), "s3://b/k"), "s3 not built")
ok(raises(lambda: st.parse("hf://alice"), "hf://alice", "expected"), "hf:// without repo")
ok(raises(lambda: st.parse("somewhere"), "somewhere", "unknown"), "unknown location")
ok(raises(lambda: st.parse(""), "empty"), "empty location")

# ---- plans
p = st.make_plan(hub_repo="alice/runs")
ok([l.raw for l in p.write] == ["hf://alice/runs"] and [l.raw for l in p.read] == ["hf://alice/runs", "local"] and not p.drive,
   "HF_RUNS_REPO only: write to HF, read HF then this PC, Drive off")
p = st.make_plan(hub_repo="alice/runs", drive=True)
ok([l.raw for l in p.write] == ["hf://alice/runs", "drive"] and [l.raw for l in p.read] == ["hf://alice/runs", "drive", "local"] and p.drive,
   "--drive adds the Drive fallback to both lists, before local")
p = st.make_plan()
ok(p.write == [] and [l.raw for l in p.read] == ["local"], "nothing configured: no write location, read from this PC")
p = st.make_plan(write=["hf://a/b"], read=["local", "hf://a/b"], hub_repo="x/y")
ok([l.raw for l in p.write] == ["hf://a/b"] and [l.raw for l in p.read] == ["local", "hf://a/b"], "explicit lists replace what HF_RUNS_REPO would give")
p = st.make_plan(hub_repo="a/b", order=["hub", "upload"], drive=False)
ok([l.raw for l in p.read] == ["hf://a/b", "local"], "legacy order hub/upload maps to hf, local")
ok(raises(lambda: st.make_plan(write=["hf://a/b", "hf://c/d"]), "only one hf://"), "two HF write locations: clear error")
ok(raises(lambda: st.make_plan(pc_copy="some"), "pc_copy"), "bad pc_copy")
ok(raises(lambda: st.make_plan(write=["nope"]), "nope"), "a bad entry names itself")

# ---- HF adapter with a fake huggingface_hub
HUB = {"private": True, "files": {}, "fail": None}


class Entry:
    def __init__(self, p, s): self.path, self.size = p, s


class NotFound(Exception):
    pass


class Info:
    pass


class Api:
    def __init__(self, token=None): self.token = token
    def repo_info(self, repo, repo_type="model"):
        if HUB["fail"] == "missing": raise NotFound("404 repo")
        i = Info(); i.private = HUB["private"]; return i
    def list_repo_tree(self, repo, path_in_repo, recursive):
        if HUB["fail"] == "missing": raise NotFound("404 repo")
        if HUB["fail"] == "net": raise ConnectionError("network down")
        return [Entry(k, v) for k, v in HUB["files"].items() if k.startswith(path_in_repo + "/")]


fake = types.ModuleType("huggingface_hub"); fake.HfApi = Api
sys.modules["huggingface_hub"] = fake
cc.hf_token = lambda: "tok"
cc.NAME, cc.STEPS = "run", 3000
tmp = Path(tempfile.mkdtemp(prefix="lt_stores_test_"))
cc.LOG = tmp / "log.txt"; cc.LOCAL_OUT = tmp / "out" / "run"; cc.LOCAL_OUT.mkdir(parents=True)
cc.time.sleep = lambda s: None
cc.PLAN = st.make_plan(hub_repo="alice/runs")
ad = cc.PLAN.adapter(cc.PLAN.write[0])
good, txt = ad.check()
ok(good and "private" in txt, "check: private repo is fine", txt)
HUB["private"] = False
good, txt = ad.check()
ok(not good and "PUBLIC" in txt, "check: a public repo is refused", txt)
HUB["private"] = True; HUB["fail"] = "missing"
good, txt = ad.check()
ok(good and "does not exist yet" in txt, "check: missing repo is fine (the VM creates it private)", txt)
ok(ad.list("run") == {}, "list: missing repo = empty (a new run)")
HUB["fail"] = "net"
ok(raises(lambda: ad.list("run"), "could not list"), "list: a network error is an ERROR, never 'empty'")
HUB["fail"] = None
HUB["files"] = {"run/run_000001000.safetensors": 10, "run/run_000002000.safetensors": 20, "run/run.safetensors": 30, "run/optimizer.pt": 5,
                "run/samples/s1.jpg": 1, "other/other_000009000.safetensors": 99}
ok(ad.list("run") == {"run_000001000.safetensors": 10, "run_000002000.safetensors": 20, "run.safetensors": 30, "optimizer.pt": 5, "samples/s1.jpg": 1},
   "list: files of this run only, relative names")
pre = st.parse("hf://alice/runs/sub")
HUB["files"] = {"sub/run/run_000004000.safetensors": 40}
ok(cc.PLAN.adapter(pre).list("run") == {"run_000004000.safetensors": 40}, "list honours the sub folder")
HUB["files"] = {"run/run_000001000.safetensors": 10, "run/run_000002000.safetensors": 20, "run/run.safetensors": 30, "run/optimizer.pt": 5}
call = ad.vm_fetch_call("run", "run_000002000.safetensors", 20, True)
ok(call == "fetch_from_hub('alice/runs', 'run', 'run_000002000.safetensors', 20, opt=True, prefix='')", "fetch call", call)
ok(ad.vm_sync_call("run", 3000) == "hub_sync_start('run', 'alice/runs', steps=3000, prefix='')", "sync call")

# ---- remote newest + resume
n = cc.remote_newest()
ok(n and n[:3] == ("run_000002000.safetensors", 2000, 20), "remote_newest: highest numbered, the unnumbered final is not a candidate", str(n))
ok(cc.resume_step() == 2000, "resume_step with no local file = the HF step")
(cc.LOCAL_OUT / "run_000003000.safetensors").write_bytes(b"x" * 7)
ok(cc.resume_step() == 3000, "resume_step: the PC copy is newer")
(cc.LOCAL_OUT / "run_000003000.safetensors").unlink()

PUT, VM = [], []
cc.put_ckpt = None
import cc.evalrun as ev
ev.put_ckpt = lambda name, f, opt=False, size=None: (PUT.append((name, f, opt, size)), True)[1]
cc.vm = lambda call, timeout=120, tries=3: (VM.append(call.split("(")[0]), {"ok": True, "moved": []})[1]
step = cc.push_resume()
ok(step == 2000 and PUT == [("run_000002000.safetensors", None, True, 20)], "push_resume: nothing on the PC, takes the HF checkpoint with its size", str(PUT))
PUT.clear()
(cc.LOCAL_OUT / "run_000001000.safetensors").write_bytes(b"x" * 10)
step = cc.push_resume()
ok(step == 2000 and PUT[0][1] is None, "push_resume: HF newer than the PC copy -> HF")
PUT.clear()
(cc.LOCAL_OUT / "run_000002500.safetensors").write_bytes(b"x" * 25)
step = cc.push_resume()
ok(step == 2500 and PUT[0][0] == "run_000002500.safetensors" and PUT[0][1] is not None, "push_resume: the PC copy is newer -> read order (put_ckpt with the file)")
for f in cc.LOCAL_OUT.glob("*.safetensors"):
    f.unlink()
PUT.clear(); HUB["fail"] = "net"
step = cc.push_resume()
ok(step is None and not PUT, "push_resume: unreadable HF repo -> None (go refuses to start, no silent restart at step 0)")
HUB["fail"] = None; HUB["files"] = {}
ok(cc.push_resume() == 0, "no checkpoint anywhere = a new run (0)")

# ---- --pc-copy
files = {"run_000001000.safetensors": 10, "samples/s1.jpg": 1, "optimizer.pt": 5, "run.safetensors": 30}
DL = []
cc.download = lambda remote, local: (DL.append(remote.split("/output/run/")[1]), Path(local).parent.mkdir(parents=True, exist_ok=True), Path(local).write_bytes(b"x"), True)[3]
cc.USE_SCP = False
for mode, want in (("full", {"run_000001000.safetensors", "run.safetensors", "samples/s1.jpg"}), ("light", {"samples/s1.jpg"}), ("none", set())):
    DL.clear(); cc.PC_COPY = mode
    for f in cc.LOCAL_OUT.rglob("*"):
        if f.is_file(): f.unlink()
    cc.sync(files, {k: v for k, v in files.items()}, opt_mtime=0)
    ok(set(DL) == want, f"--pc-copy {mode}: downloads {sorted(want) or 'nothing'}", str(DL))
DL.clear(); cc.PC_COPY = "none"
cc.sync(files, {}, final=True, full=True)
ok("run_000001000.safetensors" in DL and "run.safetensors" in DL, "rescue copy (full=True) ignores --pc-copy")
cc.PC_COPY = "full"

# ---- eval takes checkpoints from the HF repo when the PC has none
HUB["files"] = {"run/run_000001500.safetensors": 15, "run/run_000002000.safetensors": 20}
LOGS = []
cc.log = lambda m: LOGS.append(m)


class Stop(Exception):
    pass


def boom():
    raise Stop()


import cc.checks as chk
chk.check = boom
try:
    ev.eval_only("1500,2000", keep=False, drive=False)
except Stop:
    pass
ok(any("taken from the HF repo" in l for l in LOGS), "eval --ckpts: checkpoints missing on the PC are taken from the HF repo", str(LOGS))
LOGS.clear()
try:
    ev.eval_only("1500,2500", keep=False, drive=False)
    ok(False, "eval: a checkpoint nowhere is an error")
except SystemExit as e:
    ok("2500" in str(e) and "MISSING" in str(e), "eval: a checkpoint in no location is an error naming it", str(e))
except Stop:
    ok(False, "eval: a checkpoint nowhere is an error")
HUB["fail"] = "net"
try:
    ev.eval_only("1500", keep=False, drive=False)
except SystemExit as e:
    ok("MISSING" in str(e) and any("HF listing failed" in l for l in LOGS), "eval: unreadable HF repo says so and stops")
except Stop:
    ok(False, "eval with an unreadable repo must stop")
HUB["fail"] = None

# ---- go end: the upload is not confirmed and --pc-copy is not full -> rescue copy before the VM is released
import cc_train
cc.PLAN = st.make_plan(hub_repo="alice/runs"); cc.PC_COPY = "light"
cc.LOCAL_OUT = tmp / "out2" / "run"; cc.LOCAL_OUT.mkdir(parents=True)
cc.STEPS, cc.TURBO_EVAL, cc.POLL_SEC = 1000, False, 0
cc.check = lambda: True
cc.acquire = lambda: {"ok": True, "name": "A100", "vram_gb": 40}
cc.bootstrap = lambda g, drive=False, data=True: (cc.STATE.pop("resume", None), True)[1]
cc.push_resume = lambda: 0
cc.start = lambda level: True
cc.colab = lambda *a, **k: (0, "", "")
cc.mount_drive = lambda *a, **k: True
FILES = {"run_000001000.safetensors": 10, "run.safetensors": 10, "samples/a.jpg": 1, "optimizer.pt": 5}
STAT = {"running": False, "final": True, "step": 1000, "loss": "0.1", "vram_used_gb": 20, "vram_total_gb": 40, "util": 90, "level": 0, "ckpts": 2,
        "files": FILES, "oom": False, "opt_mtime": 100, "tail": [], "steps": 1000, "vram_peak_gb": 20}
PENDING = {"n": 1}
VMC = []


def go_vm(call, timeout=120, tries=3):
    VMC.append(call.split("(")[0])
    name = call.split("(")[0]
    if name == "status":
        return dict(STAT)
    if name == "hub_status":
        return {"ok": True, "loop": True, "pending": PENDING["n"], "uploaded": 1, "last": "x", "error": "STORE FAIL alice/runs: boom"}
    if name == "hub_sync_start":
        return {"ok": True}
    if name == "gpu":
        return {"ok": True, "name": "A100", "vram_gb": 40}
    return {"ok": True}


cc.vm = go_vm
DL.clear()
cc.tr.time.time = (lambda c=iter(range(0, 10**7, 400)): next(c))   # the 15-minute wait runs out at once
cc.save_cache_listing = lambda: None
cc.append_run_note = lambda *a, **k: Path("x")
cc.make_grid = lambda *a, **k: None
cc.go(keep=False, drive=False)
ok("hub_sync_start" in VMC and "drive_sync_start" not in VMC and "drive_status" not in VMC, "go: HF uploader started, Drive copier NOT (off by default)")
ok(any("STORE FAIL alice/runs" in l for l in LOGS), "go logs the uploader's STORE FAIL line")
ok(any("rescue copy" in l for l in LOGS), "go: upload not confirmed + pc-copy light -> rescue copy", str(LOGS[-6:]))
ok({"run_000001000.safetensors", "run.safetensors"} <= set(DL), "rescue copy downloaded the checkpoints", str(DL))
PENDING["n"] = 0
DL.clear(); VMC.clear(); LOGS.clear()
cc.tr.time.time = __import__("time").time
cc.go(keep=False, drive=False)
ok(not any(d.endswith(".safetensors") for d in DL), "upload confirmed + pc-copy light: no checkpoint comes to the PC", str(DL))
ok(not any("rescue copy" in l for l in LOGS), "no rescue copy when the upload is confirmed")

print("\nALL PASSED (local fakes; real HF repo + VM UNVERIFIED)" if not FAILS else f"\nFAILED: {len(FAILS)}\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
