"""Local tests (fakes only, no Colab, no network) for the run flow in cli/cc_train.py: resume upload during the env build (A1),
numbered final checkpoint (A2), parallel part uploads (A4), status.json + watch (A4b), OOM fallback order, session-gone rule,
check resume report, run-note stats (A5).

    python scripts/test_cc_flow.py

Writes only into a temp dir. The fake refuses anything that names the session lora01. Nothing here ran on a real session.
"""
import json, os, sys, tempfile, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cli"))
from cc_testkit import cc
REAL_CHECK = cc.check

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info and not cond else ""))
    if not cond:
        FAILS.append(name)


tmp = Path(tempfile.mkdtemp(prefix="lt_flow_test_"))
cc.LOG = tmp / "cc_train.log"
cc.ROOT = tmp
cc.time.sleep = lambda s: None
cc.SESSION = "faketest"
cc.NAME, cc.STEPS = "run", 4000
cc.LOCAL_OUT = tmp / "out" / "run"; cc.LOCAL_OUT.mkdir(parents=True)
cc.USE_SCP = False
cc.hf_token = lambda: "tok"
real_colab = cc.colab


def no_lora01(*a, **k):
    raise AssertionError("fake colab called: " + str(a))


cc.colab = no_lora01

# ------------------------------------------------------------------ A1: resume upload during the env build
ORDER = []
STATUS = {"running": False, "final": True, "step": 4000, "loss": "0.1", "vram_used_gb": 20, "vram_total_gb": 40, "util": 90,
          "level": 1, "ckpts": 2, "files": {}, "oom": False, "opt_mtime": 0, "tail": [], "steps": 4000}


def fake_vm(call, timeout=120, tries=3):
    name = call.split("(")[0]
    ORDER.append(name)
    if name == "setup":
        return {"state": "started"}
    if name == "setup_status":
        return {"state": "done"}
    if name == "prepare_data":
        return {"ok": True, "positive": 112, "notrigger": 42}
    if name == "status":
        return dict(STATUS)
    if name == "gpu":
        return {"ok": True, "name": "A100", "vram_gb": 40}
    return {"ok": True}


cc.vm = fake_vm
cc.upload = lambda *a, **k: True
(cc.LOCAL_OUT / "run_000003000.safetensors").write_bytes(b"x" * 10)
PUSHES = []
cc.push_resume = lambda: (PUSHES.append(1), 3000)[1]

g = {"ok": True, "name": "A100", "vram_gb": 40}
ORDER.clear(); PUSHES.clear(); cc.STATE.clear()
r = cc.bootstrap(g, drive=False)
check("A1 bootstrap ok", r is True)
check("A1 resume pushed after the dataset and before waiting for the env", len(PUSHES) == 1 and cc.STATE.get("resume") == 3000
      and ORDER.index("prepare_data") < ORDER.index("status") < ORDER.index("setup_status"), str(ORDER))

cc.STEPS = 3000; ORDER.clear(); PUSHES.clear(); cc.STATE.clear()
cc.bootstrap(g)
check("A1 no push when --steps is not above the newest checkpoint", not PUSHES and "resume" not in cc.STATE)

cc.STEPS = 4000; STATUS["running"] = True; PUSHES.clear(); cc.STATE.clear()
cc.bootstrap(g)
check("A1 no push when training already runs on the VM", not PUSHES)
STATUS["running"] = False

# go(): bootstrap pushed -> go must not push again; replacement session (no resume key) pushes in go
cc.check = lambda: True
cc.acquire = lambda: g
cc.TURBO_EVAL = False
cc.colab = lambda *a, **k: (0, "", "")      # `colab stop` at the end of go (fake; never lora01)
cc.make_grid = None
STARTS = []
cc.start = lambda level: (STARTS.append(level), True)[1]
cc.mount_drive = lambda *a, **k: True
for case, pre in (("bootstrap already pushed", True), ("replacement session pushes in go", False)):
    PUSHES.clear(); STARTS.clear()
    def boot(g_, drive=False, pre=pre):
        cc.STATE.pop("resume", None)
        if pre:
            cc.STATE["resume"] = 3000
        return True
    cc.bootstrap = boot
    STATUS["running"] = False
    calls = {"n": 0}
    def st_vm(call, timeout=120, tries=3, calls=calls):
        if call.startswith("status"):
            calls["n"] += 1
            s = dict(STATUS); s["running"] = calls["n"] > 1 and False
            return s
        return fake_vm(call, timeout, tries)
    cc.vm = st_vm
    cc.go(keep=True, drive=False)
    check(f"A1 go: {case}", len(PUSHES) == (0 if pre else 1) and STARTS, f"pushes={len(PUSHES)} starts={STARTS}")
cc.vm = fake_vm

# go refuses to start when the early push failed
cc.STATE.clear(); STARTS.clear()
cc.bootstrap = lambda g_, drive=False: (cc.STATE.__setitem__("resume", None), True)[1]
try:
    cc.go(keep=True)
    check("A1 go refuses to start when the resume upload failed", False)
except SystemExit:
    check("A1 go refuses to start when the resume upload failed", not STARTS)

# ------------------------------------------------------------------ A2: numbered copy of the final checkpoint
cc.STEPS = 4000
old = cc.LOCAL_OUT / "run.safetensors"; old.write_bytes(b"OLD__")      # final of the earlier run, same size
DL = []
def fake_dl(remote, local):
    DL.append(remote); Path(local).write_bytes(b"NEW__"); return True
cc.download = fake_dl
seen = {}
n = cc.sync({"run.safetensors": 5}, seen, final=True)
num = cc.LOCAL_OUT / "run_000004000.safetensors"
check("A2 stale same-size final is re-fetched", DL == ["/content/output/run/run.safetensors"] and old.read_bytes() == b"NEW__")
check("A2 numbered copy <name>_<STEPS:09d>.safetensors written", num.exists() and num.read_bytes() == b"NEW__")
DL.clear(); n = cc.sync({"run.safetensors": 5}, seen, final=True)
check("A2 second final sync does not download again", not DL)
num.write_bytes(b"KEEP_"); seen2 = {}
cc.sync({"run.safetensors": 5}, seen2, final=True)
check("A2 existing numbered file is never overwritten", num.read_bytes() == b"KEEP_")

# ------------------------------------------------------------------ A4: parallel part uploads (colab upload path only)
import threading as _th
LIVE, PEAK, SENT = [0], [0], []
_lk = _th.Lock()

def slow_up(p, r, tries=3):
    with _lk:
        LIVE[0] += 1; PEAK[0] = max(PEAK[0], LIVE[0])
    _th.Event().wait(0.05)
    with _lk:
        LIVE[0] -= 1; SENT.append(r)
    return not r.endswith("bad")
cc._upload_colab = slow_up
items = [(i, Path(f"p{i}"), f"/content/p{i}") for i in range(1, 7)]
r = cc.upload_parts(items, 6, workers=1)
check("A4 workers=1 is sequential", r is None and PEAK[0] == 1 and SENT == [x[2] for x in items], f"peak={PEAK[0]}")
LIVE[0] = PEAK[0] = 0; SENT.clear()
r = cc.upload_parts(items, 6, workers=3)
check("A4 workers=3 uploads concurrently, every part once", r is None and 1 < PEAK[0] <= 3 and sorted(SENT) == sorted(x[2] for x in items), f"peak={PEAK[0]} sent={SENT}")
SENT.clear()
r = cc.upload_parts(items[:2] + [(3, Path("p3"), "/content/p3bad")] + items[3:], 6, workers=2)
check("A4 a failing part is reported (lowest failed index)", r == 3, str(r))
check("A4 default is 1 worker", cc.UPLOAD_WORKERS == 1)
cc.UPLOAD_WORKERS = 2; SENT.clear(); LIVE[0] = PEAK[0] = 0
cc.USE_SCP = False
big = tmp / "big.bin"; big.write_bytes(b"\0" * ((cc.PART_MB << 20) * 3 + 5))
cc.vm = lambda call, timeout=120, tries=3: {"ok": True, "sizes": {}}
ok = cc.upload_big(big, "/content/output/run/big.bin")
check("A4 upload_big parts fallback: 4 parts, concurrent", ok and len(SENT) == 4 and PEAK[0] == 2, f"{ok} {len(SENT)} peak={PEAK[0]}")
cc.UPLOAD_WORKERS = 1
cc.vm = fake_vm

# ------------------------------------------------------------------ A4b: status.json + watch (no colab call)
sf = cc.status_file()
d = json.loads(sf.read_text(encoding="utf-8")) if sf.exists() else {}
check("A4b go wrote <out>/status.json with line, phase, pid, updated", d.get("line", "").startswith("DONE") and d.get("pid") == os.getpid() and d.get("updated"), str(d)[:200])
cc.colab = no_lora01   # any colab/ssh call from here on fails the test
LINES = []
d["line"] = "step 1200/4000 | loss 0.3 | VRAM 20/40 GB"; d["phase"] = "training"; d["updated"] = time.time() - 40
sf.write_text(json.dumps(d), encoding="utf-8")
cc.watch(once=True, out=LINES.append)
check("A4b watch shows the line and its age, no colab call", len(LINES) == 1 and "step 1200/4000" in LINES[0] and "updated 4" in LINES[0] and "NOT running" not in LINES[0] and "STALE" not in LINES[0], str(LINES))
LINES.clear(); d["updated"] = time.time() - 2000; sf.write_text(json.dumps(d), encoding="utf-8")
cc.watch(once=True, out=LINES.append)
check("A4b watch flags a stale file", "STALE" in LINES[0], str(LINES))
LINES.clear(); d["pid"] = 2_000_000_000; sf.write_text(json.dumps(d), encoding="utf-8")
cc.watch(once=True, out=LINES.append)
check("A4b watch flags a dead go process", "go NOT running" in LINES[0], str(LINES))
LINES.clear(); sf.unlink()
cc.watch(once=True, out=LINES.append)
check("A4b watch without a status file says so", "no status yet" in LINES[0], str(LINES))
cc.LOCK = tmp / "cc_train.lock"; cc.LOCK.write_text(str(os.getpid()))
check("A4b go_pid reads the lock file", cc.go_pid() == os.getpid())
cc.LOCK.write_text("2000000000")
check("A4b go_pid is 0 for a dead PID", cc.go_pid() == 0)

# ------------------------------------------------------------------ A5: OOM fallback order
walk, st_ = [], (0, 2, False)
while True:
    n = cc.next_oom_step(*st_)
    if not n:
        break
    walk.append(n[:3]); st_ = n[:3]
check("A5 next_oom_step walks gc on -> batch 1 -> level up to 3, then stops",
      walk == [(0, 2, True), (0, 1, True), (1, 1, True), (2, 1, True), (3, 1, True)], str(walk))
check("A5 gc already on, batch 1 -> straight to the next level", cc.next_oom_step(1, 1, True)[:3] == (2, 1, True))
check("A5 gc on, batch 2 -> batch 1 at the same level", cc.next_oom_step(1, 2, True)[:3] == (1, 1, True))

STARTS2, STOPS = [], []
cc.start = lambda level: (STARTS2.append((level, cc.BATCH, cc.GC)), True)[1]
cc.vm = lambda call, timeout=120, tries=3: (STOPS.append(call), {"ok": True})[1]
cc.BATCH, cc.GC = 2, False        # as if started with --batch 2 --no-gc at level 0
oomst = {"level": 0, "step": 1500, "ckpts": 6, "vram_peak_gb": 39.8, "vram_total_gb": 40}
for expect in ((0, 2, True), (0, 1, True), (1, 1, True)):
    ok = cc.handle_oom(dict(oomst, level=STARTS2[-1][0] if STARTS2 else 0))
    check(f"A5 handle_oom restarts with level/batch/gc = {expect}", ok and STARTS2[-1] == expect, str(STARTS2))
logtxt = cc.LOG.read_text(encoding="utf-8")
check("A5 each fallback is logged with its reason and the resume note",
      "gradient checkpointing was off -> turned on" in logtxt and "batch 2 -> 1" in logtxt and "level 0 -> 1" in logtxt
      and logtxt.count("resuming from the last checkpoint") >= 3 and "VRAM peak 39.8 of 40 GB" in logtxt)
check("A5 the old run is stopped before every restart", len(STOPS) == 3 and all(c.startswith("stop(") for c in STOPS))
cc.BATCH, cc.GC = 1, True
STARTS2.clear()
for lv in (0, 1, 2):
    cc.handle_oom(dict(oomst, level=lv))
check("A5 with batch 1 + gc on it steps the level exactly as before", [x[0] for x in STARTS2] == [1, 2, 3])
check("A5 level 3, batch 1, gc on: nothing left -> False", cc.handle_oom(dict(oomst, level=3)) is False)

# go(): an OOM poll triggers the fallback, then training finishes
cc.BATCH, cc.GC = 2, False
seq = [dict(STATUS, running=False, final=False, oom=True, level=0, step=800, ckpts=3, vram_peak_gb=39.9),
       dict(STATUS, running=False, final=True, oom=False, level=0, step=4000, ckpts=9, vram_peak_gb=39.9)]
def oom_vm(call, timeout=120, tries=3):
    if call.startswith("status"):
        if call_n[0] == 0:
            call_n[0] += 1; return dict(STATUS, running=False, level=-1, final=False)   # before start
        return dict(seq.pop(0)) if seq else dict(STATUS)
    return fake_vm(call, timeout, tries)
call_n = [0]; STARTS2.clear()
cc.vm = oom_vm
cc.bootstrap = lambda g_, drive=False: (cc.STATE.pop("resume", None), True)[1]
cc.push_resume = lambda: 0
cc.start = lambda level: (STARTS2.append((level, cc.BATCH, cc.GC)), True)[1]
cc.colab = lambda *a, **k: (0, "", "")
cc.go(keep=True)
check("A5 go: OOM poll -> restart with gc on at the same level and batch, then DONE", STARTS2 == [(1, 2, False), (0, 2, True)] or STARTS2[-1] == (0, 2, True), str(STARTS2))
note = cc.run_note_path()
check("A5 go appended run-note stats at the end", note.exists() and "## Auto stats" in note.read_text(encoding="utf-8") and "peak VRAM: 39.9 GB" in note.read_text(encoding="utf-8"), str(note))

# ------------------------------------------------------------------ A5: abandon a session only when colab sessions no longer lists it
def run_unreachable(listing):
    cc.STATE.clear(); acq = [0]
    def acquire_():
        acq[0] += 1; return g
    cc.acquire = acquire_
    q = [dict(STATUS, running=False, level=-1, final=False)] + [None] * 4 + [dict(STATUS, running=False, final=True, step=4000)]
    cc.vm = lambda call, timeout=120, tries=3: (q.pop(0) if q else dict(STATUS)) if call.startswith("status") else fake_vm(call, timeout, tries)
    cc.colab = lambda *a, **k: (0, listing, "") if a[0] == "sessions" else (0, "", "")
    cc.BATCH, cc.GC = 1, True
    cc.go(keep=True)
    return acq[0]
check("A5 unreachable x4 but session still listed -> never abandoned (1 acquire)", run_unreachable("[faketest] m-s-x | CPU") == 1)
check("A5 unreachable and no longer listed -> new session (2 acquires)", run_unreachable("[other] m-s-y | CPU") == 2)
cc.acquire = lambda: g

# ------------------------------------------------------------------ A5: check reports the resume file and optimizer.pt
sys.modules["huggingface_hub"] = None          # skip the network access check
kd = tmp / "keys"; kd.mkdir(); (kd / "k").write_text("p"); (kd / "k.pub").write_text("p"); cc.SSH_KEY_FLAG = str(kd / "k.pub")
cc.colab = lambda *a, **k: (0, "[faketest] x", "")
cc.NAME, cc.STEPS = "run", 4000
for f in cc.LOCAL_OUT.glob("*"):
    if f.is_file():
        f.unlink()
(cc.LOCAL_OUT / "run_000003000.safetensors").write_bytes(b"x")
REAL_CHECK()
t1 = cc.LOG.read_text(encoding="utf-8")
check("A5 check: resume file + optimizer.pt MISSING reported", "resume: run_000003000.safetensors (step 3000)" in t1 and "optimizer.pt MISSING" in t1)
(cc.LOCAL_OUT / "optimizer.pt").write_bytes(b"o" * 2_000_000)
REAL_CHECK()
check("A5 check: optimizer.pt present reported", "optimizer.pt present (2 MB)" in cc.LOG.read_text(encoding="utf-8"))
cc.STEPS = 3000
REAL_CHECK()
check("A5 check: steps not above the checkpoint is called out", "nothing to train" in cc.LOG.read_text(encoding="utf-8"))
cc.STEPS = 4000

# ------------------------------------------------------------------ A5: run note stats
cc.NAME = "notetest"; cc.LOCAL_OUT = tmp / "out" / "notetest"; cc.LOCAL_OUT.mkdir(parents=True)
(cc.LOCAL_OUT / "notetest_000000500.safetensors").write_bytes(b"x")
f = cc.append_run_note([(0, 0), (600, 300), (1200, 600), (1300, None)], 21.5)
txt = f.read_text(encoding="utf-8")
check("A5 run note: stub header, 30.0 steps/min, peak, checkpoint list", txt.startswith("# notetest") and "30.0 steps/min" in txt and "peak VRAM: 21.5 GB" in txt and "notetest_000000500.safetensors" in txt, txt)
cc.append_run_note([], 0)
t2 = f.read_text(encoding="utf-8")
check("A5 run note: second call appends and keeps the first section", t2.startswith(txt) and t2.count("## Auto stats") == 2 and "n/a steps/min" in t2)

# ------------------------------------------------------------------ A5: VM memory probe (vm_job._PROBE) with a fake pgrep/nvidia-smi
import importlib.util, subprocess as _sp
os.environ["VM_JOB_ROOT"] = str(tmp / "vmroot")
(tmp / "vmroot").mkdir()
spec = importlib.util.spec_from_file_location("vm_job_t", ROOT / "cli" / "vm_job.py"); vj = importlib.util.module_from_spec(spec); spec.loader.exec_module(vj)
vj.__dict__["subprocess"]
seqs = {"pids": [0, 111, 111, 111, 222, 222, 0], "used": [0, 8000, 21000, 15000, 5000, 7000, 0], "i": [0]}
real_run, real_sl = _sp.run, time.sleep
class R:
    def __init__(self, out): self.stdout = out
def fake_run(argv, **kw):
    i = seqs["i"][0]
    if argv[0] == "pgrep":
        pid = seqs["pids"][i]
        return R(f"{pid} /content/venv/bin/python -u run.py /content/x.yaml\n" if pid else "")
    return R(f"{seqs['used'][i]}, 40960\n")
class Stop(Exception):
    pass
def fake_sleep(sec):
    seqs["i"][0] += 1
    if seqs["i"][0] >= len(seqs["pids"]):
        raise Stop()
_sp.run, time.sleep = fake_run, fake_sleep
out = tmp / "vmroot" / "x.vram.json"
hist = []
try:
    src = vj._PROBE
    ns = {"__name__": "probe"}
    sys.argv = ["vram_probe.py", "/content/x.yaml", str(out)]
    # record the file after every sample
    orig_replace = os.replace
    def rec(a, b):
        orig_replace(a, b); hist.append(json.load(open(b)))
    os.replace = rec
    try:
        exec(src, ns)
    except Stop:
        pass
finally:
    _sp.run, time.sleep = real_run, real_sl
    os.replace = orig_replace
peaks = [h["peak_mb"] for h in hist]
check("A5 probe keeps the peak of a training process (8000 -> 21000, not the later 15000)", 21000 in peaks and peaks[peaks.index(21000):peaks.index(21000) + 2] == [21000, 21000], str(peaks))
check("A5 probe resets the peak for a new training process (pid 222: 5000 -> 7000)", 7000 in peaks and 21000 not in peaks[peaks.index(7000):], str(peaks))
check("A5 probe keeps the last peak after training ends", hist[-1]["peak_mb"] == 7000 and hist[-1]["total_mb"] == 40960, str(hist[-1]))

print(f"\n{len(FAILS)} failed" if FAILS else "\nALL PASSED (local fakes; nothing here ran on a real session)")
sys.exit(1 if FAILS else 0)
