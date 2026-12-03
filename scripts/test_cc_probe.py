"""Local fakes test for the settings probe (C1): pick_best, candidates, models.json write, `go` default, VM-side parsing, flow with a
fake VM. No colab, no GPU. Run: python scripts/test_cc_probe.py   (GPU flow itself is UNVERIFIED until one real `probe --go`)."""
import json, os, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
from cc import common as C, colab as co, probe as P
import vm_job as v

FAILS = []


def ok(c, m, info=""):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAILS.append(m)


tmp = Path(tempfile.mkdtemp(prefix="lt_probe_test_"))
C.LOG = tmp / "log.txt"
P.time.sleep = lambda s: None

ok(P.parse_candidates("") == [(1, True), (1, False), (2, True), (3, True), (4, True)], "default candidates start with the baseline b1 gc-on")
ok(P.parse_candidates("1:off, 2:on") == [(1, False), (2, True)], "parse candidates")
ok(P.key_for(39.6) == "best_40gb" and P.key_for(80) == "best_80gb", "key_for rounds the card size")

R = [dict(batch=1, gc=False, ok=True, sec_per_step=2.0, peak_gb=30.0),
     dict(batch=2, gc=True, ok=True, sec_per_step=3.2, peak_gb=25.0),
     dict(batch=3, gc=True, ok=False, oom=True),
     dict(batch=4, gc=True, ok=True, sec_per_step=5.0, peak_gb=39.0)]
b = P.pick_best(R, 40)
ok(b and (b["batch"], b["gc"]) == (2, True), "fastest img/s under 90% of 40 GB (b4 at 39 GB excluded, OOM excluded)", str(b) if False else "")
ok(P.pick_best(R, 80)["batch"] in (2, 4), "80 GB card picks by img/s")
ok(P.pick_best([dict(batch=1, gc=True, ok=False, oom=True)], 40) is None, "nothing qualifies -> None")
ok(P.pick_best([dict(batch=1, gc=False, ok=True, sec_per_step=1, peak_gb=38)], 40) is None, "peak >= 90% rejected")
ok("OOM" in P.table(R, 40), "table shows OOM")

# models.json write + backup
mj = tmp / "models.json"; mj.write_text(json.dumps({"m": {"x": 1}}), encoding="utf-8")
k = P.write_best(mj, "m", 39.6, 2, True)
reg = json.loads(mj.read_text(encoding="utf-8"))
ok(k == "best_40gb" and reg["m"]["best_40gb"] == {"batch": 2, "gc": True} and reg["m"]["x"] == 1, "write_best records the pick, keeps the rest")
ok(len(list(tmp.glob("models.json.bak*"))) == 1, "write_best leaves a timestamped backup")

# go default
C.BATCH, C.GC, C.BATCH_SET, C.GC_SET = 1, True, False, False
ok(P.apply_best(reg["m"], 40) and (C.BATCH, C.GC) == (2, True), "apply_best sets batch/gc")
C.BATCH, C.GC, C.BATCH_SET = 1, True, True
ok(not P.apply_best(reg["m"], 40) and C.BATCH == 1, "--batch given: recorded best not applied")
C.BATCH_SET = False
ok(not P.apply_best(reg["m"], 80), "no entry for 80 GB: nothing applied")

# VM side: write_config largest_only + probe_result parsing
vm = tempfile.mkdtemp(); v.C = vm; v.OUT = vm + "/output"; v.POS = vm + "/p"; v.NEG = vm + "/n"
v.model_cfg = lambda m: {"train_repo": "r", "arch": "a", "sample_guidance": 1, "sample_steps": 1}
v._out = lambda **kw: None
v.write_config("pr", 10, 0, model="x", batch=2, gc=True, largest_only=True)
import yaml
y = yaml.safe_load(open(f"{vm}/pr.yaml"))
ok(all(d["resolution"] == [1024] for d in y["config"]["process"][0]["datasets"]), "largest_only: only the biggest bucket")
v.write_config("pr2", 10, 0, model="x")
y2 = yaml.safe_load(open(f"{vm}/pr2.yaml"))
ok(y2["config"]["process"][0]["datasets"][0]["resolution"] == [512, 1024], "default config unchanged (all buckets)")
os.makedirs(f"{vm}/output/pr")
open(f"{vm}/train_pr.log", "w").write("x\r 8/10 [00:20<00:05,  2.50s/it]\r10/10 [00:25<00:00,  2.40s/it]\n")
open(f"{vm}/pr.vram.json", "w").write(json.dumps({"peak_mb": 25600}))
open(f"{vm}/output/pr/pr.safetensors", "w").write("x")
v._pg = lambda pat: []
v._sh = lambda c: type("R", (), {"stdout": "40960\n"})()
cap = {}
v._out = lambda **kw: cap.update(kw)
v.probe_result("pr", 10)
ok(cap["step"] == 10 and cap["done"] and not cap["oom"] and cap["sec_per_step"] == 2.4 and cap["peak_gb"] == 25.0 and cap["total_gb"] == 40.0,
   "probe_result parses step, rate, peak, total", str(cap) if False else "")
open(f"{vm}/train_pr.log", "w").write("1.50it/s 3/10 [x]\nOutOfMemoryError\n")
v.probe_result("pr", 10)
ok(cap["oom"] and abs(cap["sec_per_step"] - 0.67) < 0.01, "OOM detected, it/s converted to s/step")


# ---- C1 fix: peak VRAM per phase; selection on the TRAIN peak; baseline column
R2 = [dict(batch=1, gc=True, ok=True, sec_per_step=2.0, peak_gb=25.1, peak_pre_gb=25.1, peak_train_gb=18.0, peak_post_gb=21.0),
      dict(batch=2, gc=True, ok=True, sec_per_step=3.0, peak_gb=25.1, peak_pre_gb=25.1, peak_train_gb=25.0, peak_post_gb=25.1),
      dict(batch=3, gc=True, ok=True, sec_per_step=4.0, peak_gb=25.1, peak_pre_gb=25.1, peak_train_gb=37.0, peak_post_gb=37.5),
      dict(batch=1, gc=False, ok=True, sec_per_step=1.8, peak_gb=40.0, peak_pre_gb=20.0, peak_train_gb=39.0, peak_post_gb=39.5)]
ok(P.train_peak(R2[0]) == 18.0 and P.train_peak(dict(peak_gb=7.0)) == 7.0, "train_peak uses the train phase, falls back to the overall peak")
b2 = P.pick_best(R2, 40)
ok((b2["batch"], b2["gc"]) == (2, True), "pick_best judges the train peak (b1 gc-off 39 GB excluded; the 25.1 GB caching peak does not decide)")
tb = P.table(R2, 40)
ok("vs b1 gc-on" in tb and "baseline" in tb and "+" in tb, "table has the baseline column with the gain")
ok("~pre" in tb.splitlines()[2] and "~pre" not in tb.splitlines()[1], "train peak ~ caching peak is flagged (only that row)")
ok(P.table([dict(batch=2, gc=True, ok=True, sec_per_step=3.0, peak_train_gb=20.0)], 40).count("baseline") == 0, "no baseline run -> no gain shown")

# ---- VM sampler: phases from the log's step counter
import subprocess as _sp, time as _t
d = Path(tempfile.mkdtemp()); cfg = d / "pr.yaml"; cfg.write_text("x"); log = d / "train_pr.log"; outj = d / "pr.vram.json"
steps = iter([("", 22000), ("Caching latents", 25100), ("0/10 [00:00", 25100), ("3/10 [00:09", 18000), ("9/10 [00:27", 18500),
              ("10/10 [00:30", 21000), ("10/10 [00:31", 21500)])   # (log content, nvidia-smi MB) per sampler cycle
def fake_run(cmd, **k):
    class R: pass
    r = R()
    if cmd[0] == "pgrep":
        r.stdout = "111 /content/venv/bin/python -u run.py " + str(cfg)
    else:
        txt, mb = next(steps); log.write_text(txt); r.stdout = f"{mb}, 40960"
    return r
class Stop(Exception): pass
n = {"i": 0}
def fake_sleep(sec):
    n["i"] += 1
    if n["i"] >= 7: raise Stop()
real = (_sp.run, _t.sleep); _sp.run, _t.sleep = fake_run, fake_sleep
log.write_text("")
try:
    sys.argv = ["vram_probe.py", str(cfg), str(outj)]
    exec(v._PROBE, {"__name__": "probe"})
except Stop:
    pass
finally:
    _sp.run, _t.sleep = real
st = json.load(open(outj))
ok(st["peak_pre_mb"] == 25100 and st["peak_train_mb"] == 18500 and st["peak_post_mb"] == 21500 and st["peak_mb"] == 25100,
   "sampler splits the peak: pre (caching) 25100, train 18500, post (sample render) 21500", str(st))

# flow with a fake VM: one candidate fine, one OOM
calls = []
def fake_vm(call, timeout=120, tries=3):
    calls.append(call)
    if call.startswith("write_config") or call.startswith("start(") or call.startswith("stop(") or call.startswith("probe_cleanup"):
        return {"ok": True}
    if call.startswith("probe_result"):
        if "_b2_" in call:
            return {"running": False, "step": 3, "oom": True, "done": False}
        return {"running": False, "step": 10, "oom": False, "done": True, "peak_gb": 20.0, "sec_per_step": 2.0, "total_gb": 40.0}
    return {"ok": True}
co.vm = fake_vm
C.NAME, C.MODEL, C.LEVEL = "run", "flux3_klein", None
r1 = P.run_one(0, 1, False); r2 = P.run_one(0, 2, True)
ok(r1["ok"] and r1["peak_gb"] == 20.0, "run_one ok candidate")
ok(not r2["ok"] and r2["oom"], "run_one OOM candidate is a failed candidate, not an exception")
wc = [c for c in calls if c.startswith("write_config")][0]
ok("largest_only=True" in wc and "run_probe_b1_gc0" in wc and "save_every=100000" in wc, "probe config: largest bucket, own run name, no checkpoints")
ok(any(c.startswith("probe_cleanup") for c in calls), "probe run folder removed")
ok(P.probe([(1, False)], go=False) is True and not any("acquire" in c for c in calls), "dry run does not touch a session")

print("\nALL PASSED (local fakes; the GPU flow of `probe --go` is UNVERIFIED)" if not FAILS else "\nFAILED: " + "; ".join(FAILS))
sys.exit(1 if FAILS else 0)
