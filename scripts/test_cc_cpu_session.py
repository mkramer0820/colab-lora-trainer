"""Local fakes: a CPU runtime under the training session name is released, never re-attached (2026-12-03).
Run: python scripts/test_cc_cpu_session.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
from cc import common as C, colab as co, session as se, train as tr


def ok(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        sys.exit(1)


C.SESSION = "lora01"; C.log = lambda m: None; tr.write_status = lambda d: None
se.time.sleep = lambda s: None
state = {"hw": "CPU", "stops": 0, "news": 0}
def fake_colab(*args, **kw):
    if args[0] == "sessions":
        line = f"[lora01] m-s-use1 | Hardware: {state['hw']} | Shape: Standard | Variant: x" if state["hw"] else ""
        return 0, line, ""
    if args[0] == "stop":
        state["stops"] += 1; state["hw"] = ""; return 0, "", ""
    return 0, "", ""
def fake_wait(args, timeout, label):
    state["news"] += 1; state["hw"] = "CPU" if state["news"] == 1 else "A100"; return 0, "", ""
co.colab = fake_colab; co.colab_wait = fake_wait; co.upload = lambda *a, **k: True
co.vm = lambda call, timeout=120, tries=3: ({"ok": True, "name": "NVIDIA A100-SXM4-40GB", "vram_gb": 40}
                                           if state["hw"] == "A100" else {"ok": False, "error": "no GPU"})
ok(se.session_hardware() == "CPU" and not se._is_gpu("CPU") and se._is_gpu("A100"), "parse colab sessions hardware")
C.ANY_A100 = False; C.A100_40 = True; C.RETRY_SEC = (1, 1); C.ALLOWED = ["A100"]
g = se.acquire()
ok(g["name"].startswith("NVIDIA A100"), "ends with a real A100")
ok(state["stops"] >= 2, "released the pre-existing CPU lora01 and the CPU fallback from attempt 1")
ok(state["news"] == 2, "requested again after the CPU fallback")
state.update(hw="A100", stops=0, news=0)
g = se.acquire()
ok(g["vram_gb"] == 40 and state["stops"] == 0 and state["news"] == 0, "a live A100 lora01 is re-attached, nothing stopped")
# 3. no session listed: never touched over ssh/scp before `colab new` (the ssh proxy would create a CPU runtime)
touched = []
co.upload = lambda *a, **k: (touched.append(("upload", state["news"])), True)[1]
_vm = co.vm
co.vm = lambda call, timeout=120, tries=3: (touched.append(("vm", state["news"])), _vm(call, timeout, tries))[1]
state.update(hw="", stops=0, news=0)
g = se.acquire()
ok(g["name"].startswith("NVIDIA A100") and touched and all(n >= 1 for _, n in touched),
   "unlisted session: no upload/vm before colab new (no ssh proxy auto-creating a CPU runtime)")
print("\nALL PASSED (local fakes; nothing here ran on a real session)")
