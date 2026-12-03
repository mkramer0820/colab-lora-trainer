"""Local fakes test: early exit (Ctrl-C, error, failed setup) of `probe` and `eval` stops only their own job on the VM and does NOT
release the VM; the notice says the VM is still assigned and how to release it. Waiting for a GPU (no VM yet) still releases the pending
request, and a normal finish still releases the VM. No colab, no GPU. Run: python scripts/test_cc_keepvm.py   (real VM: UNVERIFIED)"""
import sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
from cc import common as C, colab as co, probe as P, session as se, evalrun as ev
import vm_job as v

FAILS = []


def ok(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAILS.append(m)


tmp = Path(tempfile.mkdtemp(prefix="lt_keepvm_test_")); C.LOG = tmp / "log.txt"
C.SESSION, C.MODEL, C.NAME = "lorat", "flux3_klein", "run"; C.COLAB_CONFIG = None
for m in (P, ev):
    m.time.sleep = lambda s: None
logs, vmcalls, colabcalls = [], [], []
C.log = lambda msg: logs.append(msg)
co.colab = lambda *a, **k: colabcalls.append(a) or (0, "", "")


def fresh():
    logs.clear(); vmcalls.clear(); colabcalls.clear(); P.CURRENT["name"] = None


def noticed():
    t = "\n".join(logs)
    return "STILL ASSIGNED" in t and "cc_train.py stop --model flux3_klein" in t and "colab stop -s lorat" in t


GPU = {"vram_gb": 40, "name": "A100"}
se.acquire = lambda: GPU
se.bootstrap = lambda g, drive=False, data=True: True


def make_vm(boom=None, boom_on="probe_result"):
    def vm(call, timeout=120, tries=3):
        vmcalls.append(call)
        if boom and call.startswith(boom_on):
            raise boom
        if call.startswith("probe_result"):
            return {"running": False, "step": 10, "oom": False, "done": True, "peak_train_gb": 18.0, "peak_gb": 20.0, "sec_per_step": 2.0, "total_gb": 40.0}
        if call.startswith("eval_start"):
            return {"ok": True, "candidates": ["step 3000"], "scenes": 8}
        return {"ok": True}
    return vm


# ---- probe: Ctrl-C while a candidate runs
fresh(); co.vm = make_vm(KeyboardInterrupt())
r = P.probe([(1, True), (2, True)], go=True)
ok(r is False, "probe Ctrl-C returns False (no traceback)")
ok(not colabcalls, "probe Ctrl-C does NOT release the VM (no `colab stop`)")
ok(any(c.startswith("stop('run_probe_b1_gc1')") for c in vmcalls) and any(c.startswith("probe_cleanup('run_probe_b1_gc1')") for c in vmcalls),
   "probe Ctrl-C stops and cleans only its own running probe job")
ok(not any("b2" in c for c in vmcalls), "no other candidate was touched")
ok(noticed(), "probe prints: VM still assigned + cc_train.py stop / colab stop -s <session>")

# ---- probe: any other error mid-run: same, then the error propagates
fresh(); co.vm = make_vm(RuntimeError("boom"))
try:
    P.probe([(1, True)], go=True); raised = False
except RuntimeError:
    raised = True
ok(raised and not colabcalls and noticed() and any(c.startswith("stop('run_probe_b1_gc1')") for c in vmcalls),
   "probe error: own job stopped, VM kept, notice printed, error re-raised")

# ---- probe: failed setup keeps the VM
fresh(); co.vm = make_vm(); se.bootstrap = lambda g, drive=False, data=True: False
ok(P.probe([(1, True)], go=True) is False and not colabcalls and noticed(), "probe failed setup: VM kept, notice printed")
se.bootstrap = lambda g, drive=False, data=True: True

# ---- probe: Ctrl-C while waiting for a GPU releases the pending request (no VM yet)
fresh(); co.vm = make_vm()
def acq(): raise KeyboardInterrupt()
se.acquire = acq
ok(P.probe([(1, True)], go=True) is False and len(colabcalls) == 1 and colabcalls[0][0] == "stop", "probe Ctrl-C while acquiring releases the pending request")
se.acquire = lambda: GPU

# ---- probe: normal finish still releases (unless --keep)
import json
mj = tmp / "models.json"; mj.write_text(json.dumps({"flux3_klein": {"level_80": 0, "level_40": 0, "eval_label": "test model"}}))
C.MODELS_JSON = mj
fresh(); co.vm = make_vm()
ok(P.probe([(1, True)], go=True) is True and len(colabcalls) == 1 and colabcalls[0][0] == "stop", "probe normal finish releases the VM")
fresh(); co.vm = make_vm()
P.probe([(1, True)], go=True, keep=True)
ok(not colabcalls, "probe --keep does not release")

# ---- eval: Ctrl-C while sheets render
C.EVAL_PROMPTS = tmp / "p.json"; C.EVAL_PROMPTS.write_text("{}"); C.EVAL_FAST = tmp / "f.py"; C.EVAL_DRIVER, C.EVAL_TIER, C.EVAL_BATCH = "toolkit", "full", 2
co.upload = lambda *a, **k: True
fresh(); co.vm = make_vm(KeyboardInterrupt(), "eval_status")
try:
    ev.turbo_eval(steps=[3000], final=False); raised = False
except KeyboardInterrupt:
    raised = True
ok(raised, "eval Ctrl-C still propagates (the command ends)")
ok(not colabcalls and "eval_stop()" in vmcalls, "eval Ctrl-C stops only its own render job (eval_stop) and does NOT release the VM")
ok(noticed(), "eval prints: VM still assigned + how to release it")
fresh(); co.vm = make_vm(RuntimeError("x"), "eval_status")
try:
    ev.turbo_eval(steps=[3000], final=False)
except RuntimeError:
    pass
ok(not colabcalls and "eval_stop()" in vmcalls and noticed(), "eval error: same")

# ---- eval_only: failed checkpoint put keeps the VM
(tmp / "out").mkdir(); C.LOCAL_OUT = tmp / "out"; (C.LOCAL_OUT / "run_000003000.safetensors").write_bytes(b"x")
ev.put_ckpt = lambda *a, **k: False
import cc.checks as chk
chk.check = lambda: True
fresh(); co.vm = make_vm()
try:
    ev.eval_only("3000")
except SystemExit:
    pass
ok(not colabcalls and noticed(), "eval_only: failed checkpoint upload keeps the VM, notice printed")

# ---- VM side: eval_stop kills only the eval's own processes
import subprocess
killed = []
v.subprocess.run = lambda cmd, **k: killed.append(cmd)
v.time.sleep = lambda s: None; v._pg = lambda p: []; out = {}; v._out = lambda **kw: out.update(kw)
v.eval_stop()
pats = [c[2] for c in killed if c[:2] == ["pkill", "-f"]]
ok(pats == ["eval_driver.py", "eval_fast.py", f"run.py {v.OUT}/ev_"] and out.get("ok") and out.get("running") is False,
   "vm_job.eval_stop kills eval_driver.py, eval_fast.py and the ev_* run.py only (not training, not the VM)")

print("\nALL PASSED (local fakes; behaviour on a real VM is UNVERIFIED)" if not FAILS else "\nFAILED: " + "; ".join(FAILS))
sys.exit(1 if FAILS else 0)
