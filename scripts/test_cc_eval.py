"""Local fakes test for `cc_train.py eval` (no colab calls). Run: python scripts/test_cc_eval.py"""
import io, contextlib, json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
from cc import common as C, evalrun as ev
import vm_job as v


def ok(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        sys.exit(1)


ok(ev.parse_ckpts("3000, 3500,final") == ([3000, 3500], True), "parse_ckpts")
d = Path(tempfile.mkdtemp()); C.NAME = "r"; C.LOCAL_OUT = d
(d / "r_000003000.safetensors").write_bytes(b"a"); (d / "r.safetensors").write_bytes(b"b")
have, miss = ev.local_ckpts([3000, 3500], True)
ok([n for n, _ in have] == ["r_000003000.safetensors", "r.safetensors"] and miss == ["3500"], "local_ckpts finds files, lists missing")

# eval_start candidate filter on the VM side (no process started: stop before Popen)
vm = tempfile.mkdtemp(); v.C = vm; v.OUT = vm + "/output"; v.EVAL_DIR = vm + "/eval"
os.makedirs(v.OUT + "/r")
for s in (1500, 2000, 3000, 3500):
    open(f"{v.OUT}/r/r_{s:09d}.safetensors", "w").write("x")
open(f"{v.OUT}/r/r.safetensors", "w").write("x")
open(vm + "/eval_prompts.json", "w").write("{}")
v._pg = lambda pat: []
class Stop(Exception): pass
def boom(*a, **k): raise Stop()
v.subprocess.Popen = boom
v.TOKEN_FILE = vm + "/.hf_token"; open(v.TOKEN_FILE, "w").write("t")
v.model_cfg = lambda m: {"arch": "a", "eval_repo": "e", "eval_label": "l", "eval_steps": 1, "eval_guidance": 1}
try:
    v.eval_start("r", model="flux3_klein", steps=[3000, 3500], final=False)
except Stop:
    pass
cfg = json.load(open(v.EVAL_DIR + "/config.json"))
ok([c["label"] for c in cfg["candidates"]] == ["step 3000", "step 3500"], "eval_start renders only the requested steps")
try:
    v.eval_start("r", model="flux3_klein")
except Stop:
    pass
cfg = json.load(open(v.EVAL_DIR + "/config.json"))
ok([c["label"] for c in cfg["candidates"]] == ["step 1500", "step 2000", "step 3000", "step 3500", "final"], "default selection unchanged")
# put_ckpt source order: hub -> drive -> upload
from cc import colab as co
calls = []
def fake_vm(call, timeout=120, tries=3):
    calls.append(call.split("(")[0])
    return {"ok": RESULTS.get(call.split("(")[0], False), "error": "x"}
co.vm = fake_vm; co.upload_big = lambda f, r: calls.append("upload") or True
import cc.stores as _st
f = d / "r_000003000.safetensors"
C.PLAN = _st.make_plan(drive=True, hub_repo="u/r")   # read order: hf, drive (only because --drive), local
RESULTS = {"fetch_from_hub": True}; calls.clear(); ok(ev.put_ckpt(f.name, f) and calls == ["fetch_from_hub"], "hub first when it works")
RESULTS = {"resume_from_drive": True}; calls.clear(); ok(ev.put_ckpt(f.name, f) and calls == ["fetch_from_hub", "resume_from_drive"], "drive when hub fails (--drive)")
RESULTS = {}; calls.clear(); ok(ev.put_ckpt(f.name, f) and calls == ["fetch_from_hub", "resume_from_drive", "upload"], "upload last")
C.PLAN = _st.make_plan(hub_repo="u/r")               # Drive is OFF unless asked for: hf, then this PC
RESULTS = {}; calls.clear(); ok(ev.put_ckpt(f.name, f) and calls == ["fetch_from_hub", "upload"], "no --drive: Drive is never tried")
RESULTS = {"fetch_from_hub": True}; calls.clear()
got_calls = []; _vm = co.vm
co.vm = lambda call, timeout=120, tries=3: (got_calls.append(call), {"ok": True})[1]
ok(ev.put_ckpt("r_000009000.safetensors", None, size=12345) and "12345" in got_calls[0] and "'u/r'" in got_calls[0], "no PC copy: the HF fetch is checked against the size from the listing")
co.vm = _vm
RESULTS = {}; calls.clear(); ok(not ev.put_ckpt("r_000009000.safetensors", None, size=5) and calls == ["fetch_from_hub"], "no PC copy + not on the Hub: fails, no upload")
C.PLAN = _st.make_plan(drive=True, hub_repo="")      # no hub repo, --drive
RESULTS = {"resume_from_drive": True}; calls.clear(); ok(ev.put_ckpt(f.name, f) and calls == ["resume_from_drive"], "no hub_repo = hub skipped")
RESULTS = {"resume_from_drive": True}; calls.clear(); ok(ev.put_ckpt("r_000009000.safetensors", None) and calls == ["resume_from_drive"], "no PC copy: Drive only")
RESULTS = {}; calls.clear(); ok(not ev.put_ckpt("r_000009000.safetensors", None) and calls == ["resume_from_drive"], "no PC copy + not on Drive: fails, no upload")
C.PLAN = _st.make_plan(hub_repo="")
# vm_job.resume_from_drive with size None: by exact name
_dr = tempfile.mkdtemp(); os.makedirs(_dr + "/drive/MyDrive"); os.makedirs(_dr + "/runs/rr")
open(_dr + "/runs/rr/rr_000001500.safetensors", "wb").write(b"x" * 10)
_old = (v.C, v.DRIVE_ROOT, v.OUT); v.C, v.DRIVE_ROOT, v.OUT = _dr, _dr + "/runs", _dr + "/out"
import io as _io2, contextlib as _cl2
with _cl2.redirect_stdout(_io2.StringIO()) as _o: v.resume_from_drive("rr", "rr_000001500.safetensors", None, opt=False)
ok('"ok": true' in _o.getvalue().lower() and os.path.getsize(_dr + "/out/rr/rr_000001500.safetensors") == 10, "Drive copy by name (size None)")
with _cl2.redirect_stdout(_io2.StringIO()) as _o: v.resume_from_drive("rr", "rr_000002000.safetensors", None, opt=False)
ok("missing" in _o.getvalue().lower(), "Drive copy by name: MISSING reported")
v.C, v.DRIVE_ROOT, v.OUT = _old
# fetch_packed: one tar + one scp, extracted into dest (keeps <checkpoint>/NN.jpg layout)
import shutil as _sh, io as _io, contextlib as _cl
vmdir = tempfile.mkdtemp(); os.makedirs(vmdir + "/eval_turbo/s03000")
open(vmdir + "/eval_turbo/turbo_00_x.jpg", "wb").write(b"sheet"); open(vmdir + "/eval_turbo/s03000/00.jpg", "wb").write(b"img")
def fake_vm2(call, timeout=120, tries=3):
    buf = _io.StringIO()
    with _cl.redirect_stdout(buf):
        eval("v." + call.replace("/content", vmdir.replace(chr(92), "/")))
    return json.loads([l for l in buf.getvalue().splitlines() if l.startswith("@@JSON ")][-1][7:])
co.vm = fake_vm2
scps = []
co.scp_get = lambda remote, local, tries=3: scps.append(remote) or _sh.copyfile(remote.replace("/content", vmdir.replace(chr(92), "/")), local) or True
dest = Path(tempfile.mkdtemp()) / "eval_turbo"
ok(ev.fetch_packed("/content/eval_turbo", dest) and len(scps) == 1, "fetch_packed uses ONE scp connection")
ok((dest / "turbo_00_x.jpg").read_bytes() == b"sheet" and (dest / "s03000" / "00.jpg").read_bytes() == b"img", "layout kept")

# busy backoff: retries on 429 text, paced, gives up after the waits
import cc.colab as cco
cco.time = type("T", (), {"time": staticmethod(lambda: 0.0), "sleep": staticmethod(lambda s: None)})
n = [0]
def busy_then_ok():
    n[0] += 1
    return (255, "", C.BUSY) if n[0] < 3 else (0, "ok", "")
ok(cco._retry_busy(busy_then_ok)[0] == 0 and n[0] == 3, "busy: backs off and succeeds")
n[0] = -100
ok(cco._retry_busy(busy_then_ok, waits=(1, 1))[0] != 0, "busy: gives up after its waits")
print("\nALL PASSED (local fakes; nothing here ran on a real session)")
