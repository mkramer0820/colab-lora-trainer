"""Local tests (fakes only, no Colab, no GPU, no AI Toolkit) for track C2: cli/eval_fast.py scheduling logic, the two-tier
scene selection and the eval command-line plumbing.

Covers: batching by size, quick-tier selection from the real prompts file, LoRA rank from a safetensors header, outputs
(<slug>/NN.jpg, sheets, progress.json, timing.json), OOM -> batch 1, peak VRAM > 90% -> batch 1, batched-path failure ->
batch 1, per-image failure, swap check (same image under two checkpoints = stop; a copied final does not count), resume,
the old driver's scene subset (run with a fake run.py), vm_job.eval_start/eval_status for driver/tier, cc_train flags.
Not covered (needs a GPU + the AI Toolkit venv): everything in ToolkitRenderer / _tk_* (marked UNVERIFIED).

    python scripts/test_cc_fast_eval.py
"""
import contextlib, io, json, os, struct, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cli"))
import eval_fast as ef
import vm_job as v
from PIL import Image


def ok(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        sys.exit(1)


def tmpdir():
    return tempfile.mkdtemp().replace("\\", "/")


E = json.load(open(ROOT / "cli" / "prompts" / "eval_prompts.json", encoding="utf-8"))

# ------------------------------------------------------------------ tier selection (vm_job.eval_scenes)
full, st, suf = v.eval_scenes(E, "full", 40)
ok(len(full) == len(E["prompts"]) and st == 40 and suf == "" and full[0] == {"i": 0, "w": int(E["prompts"][0]["w"]), "h": int(E["prompts"][0]["h"])}, "full tier: every scene, own size, model steps")
q, st, suf = v.eval_scenes(E, "quick", 40)
labels = [E["prompts"][s["i"]]["label"] for s in q]
ok(len(q) == 8 and st == 40 and "quick" in suf, "quick tier: 8 scenes, the model's full 40 steps (only the size drops)")
ok(v.eval_scenes({**E, "quick": {**E["quick"], "steps_override": 20}}, "quick", 40)[1] == 20, "quick steps_override honoured")
ok(sum("BLEED" in l for l in labels) >= 2 and any("NO TRIGGER" in l for l in labels), f"quick tier has BLEED + NO-TRIGGER: {labels}")
ok({(s["w"], s["h"]) for s in q} == {(768, 1152), (1152, 768)}, "quick tier: short side 768, aspect kept")
ok([s["i"] for s in q] == sorted(s["i"] for s in q), "quick tier keeps prompt-file order")
ok(v.eval_scenes(E, "quick", 8)[1] == 8, "quick never uses more steps than the model's eval_steps (Krea 2 Turbo 8)")
ok(len(v.eval_scenes({"prompts": E["prompts"]}, "quick", 40)[0]) == 8, "no 'quick' key -> first 8 scenes")
try:
    v.eval_scenes({**E, "quick": {"labels": ["nope"]}}, "quick", 40); ok(False, "unknown quick label raises")
except KeyError:
    ok(True, "unknown quick label raises")
try:
    v.eval_scenes(E, "medium", 40); ok(False, "unknown tier raises")
except ValueError:
    ok(True, "unknown tier raises")
ok(ef.tier_size(1024, 1536, 768) == (768, 1152) and ef.tier_size(1536, 1024, None) == (1536, 1024), "tier_size")

# ------------------------------------------------------------------ batching
sc = ef.scene_list({"scenes": q}, E)
b2 = ef.plan_batches(sc, 2)
ok(sum(len(b) for b in b2) == 8 and all(len(b) <= 2 for b in b2), "8 quick scenes -> batches of at most 2")
ok(all(len({(s["w"], s["h"]) for s in b}) == 1 for b in b2), "every batch has one image size")
ok(b2[0][0]["i"] == sc[0]["i"], "first batch holds the first scene (swap check early)")
b3 = ef.plan_batches(ef.scene_list({}, E), 3)
ok(sum(len(b) for b in b3) == len(E["prompts"]) and max(len(b) for b in b3) == 3, "full tier, batch 3: 18 images, <= 3 per batch")
ok(all(len(b) == 1 for b in ef.plan_batches(sc, 1)), "batch 1 -> one image per call")

# ------------------------------------------------------------------ lora_rank from a safetensors header
d0 = tmpdir()
def fake_safetensors(path, rank, payload=b""):
    hdr = json.dumps({"__metadata__": {"format": "pt"},
                      "transformer.blocks.0.attn.to_q.lora_down.weight": {"dtype": "F16", "shape": [rank, 3072], "data_offsets": [0, 0]}}).encode()
    open(path, "wb").write(struct.pack("<Q", len(hdr)) + hdr + payload)
fake_safetensors(d0 + "/a.safetensors", 16)
ok(ef.lora_rank(d0 + "/a.safetensors") == 16, "lora_rank reads the header")


# ------------------------------------------------------------------ Runner with a fake renderer
class FakeR:
    """Image colour = checkpoint x scene, so different checkpoints give different images (unless same_image)."""

    def __init__(self, oom_above=None, peak=0.5, fail_batched=False, fail_scenes=(), same_image=False):
        self.calls, self.loaded, self.oom_above, self.pk = [], [], oom_above, peak
        self.fail_batched, self.fail_scenes, self.same_image = fail_batched, set(fail_scenes), same_image

    def load_lora(self, p):
        self.loaded.append(p); self.cur = p

    def peak_frac(self):
        return self.pk

    def free(self):
        pass

    def render_batches(self, batches, opts, on_batch):
        for b in batches:
            self.calls.append([s["i"] for s in b])
            if self.oom_above and len(b) > self.oom_above:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            if self.fail_batched and len(b) > 1:
                raise ef.BatchUnsupported("pipeline returned 1 images for a batch of 2")
            for s in b:
                if s["i"] in self.fail_scenes:
                    raise ValueError(f"boom {s['i']}")
            k = 0 if self.same_image else sum(map(ord, os.path.basename(self.cur)))
            on_batch(b, [Image.new("RGB", (s["w"] // 16, s["h"] // 16), ((k * 37) % 256, s["i"] * 13 % 256, 90)) for s in b])


def setup(n_ckpt=2, tier="quick", batch=2, same_file=False):
    d = tmpdir(); out = d + "/eval_turbo/quick"; os.makedirs(out)
    pf = d + "/eval_prompts.json"; json.dump(E, open(pf, "w"))
    cands = []
    for k in range(n_ckpt):
        p = f"{d}/r_{(k + 3) * 1000:09d}.safetensors"
        fake_safetensors(p, 32, b"same" if same_file else str(k).encode())
        cands.append({"label": f"step {(k + 3) * 1000}", "slug": f"s{(k + 3) * 1000:05d}", "path": p})
    scenes = v.eval_scenes(E, tier, 40)[0]
    CFG = {"prompts": pf, "out_dir": out, "candidates": cands, "eval_steps": 20, "eval_guidance": 3.5, "eval_label": "X",
           "scenes": scenes, "tier": tier, "batch": batch, "toolkit": d, "arch": "a", "eval_repo": "e", "quantize": False}
    json.dump(CFG, open(out + "/config.json", "w"))
    return CFG, ef.scene_list(CFG, E), out


quiet = lambda m: None
CFG, sc, out = setup()
R = FakeR()
with contextlib.redirect_stdout(io.StringIO()):
    run = ef.Runner(CFG, E, sc, R, quiet).run()
idx = [s["i"] for s in sc]
ok(all(os.path.exists(f"{out}/{c['slug']}/{i:02d}.jpg") for c in CFG["candidates"] for i in idx), "NN.jpg per checkpoint, NN = scene number")
ok(not os.path.exists(f"{out}/s03000/09.jpg"), "scenes outside the quick list are not rendered")
NB = len(ef.plan_batches(sc, 2))
ok(all(len(c) <= 2 for c in R.calls) and len(R.calls) == 2 * NB, "batch 2: planned render batches per checkpoint")
ok(R.loaded == [c["path"] for c in CFG["candidates"]], "one LoRA load per checkpoint (model loaded once)")
ok(run.verified is True, "swap check passed for two different checkpoints")
pr = json.load(open(out + "/progress.json"))
ok(pr["done"] == pr["total"] == 16 and pr["batch"] == 2 and pr["driver"] == "fast", f"progress.json: {pr}")

# resume: second run renders nothing
R2 = FakeR()
with contextlib.redirect_stdout(io.StringIO()):
    ef.Runner(CFG, E, sc, R2, quiet).run()
ok(R2.calls == [] and R2.loaded == [], "rerun skips existing images and does not even load the LoRA")

# OOM at batch 2 -> batch 1, everything rendered
CFG, sc, out = setup()
R = FakeR(oom_above=1)
with contextlib.redirect_stdout(io.StringIO()):
    run = ef.Runner(CFG, E, sc, R, quiet).run()
ok(run.batch == 1 and any("out of memory" in n for n in run.notes), "OOM at batch 2 -> batch 1 (noted)")
ok(all(os.path.exists(f"{out}/{c['slug']}/{s['i']:02d}.jpg") for c in CFG["candidates"] for s in sc) and not run.errors,
   "after the OOM fallback every image exists, no errors")
ok(all(len(c) == 1 for c in R.calls[1:]), "only batch-1 calls after the OOM")

# peak VRAM over 90% -> batch 1 after the first batch
CFG, sc, out = setup()
R = FakeR(peak=0.95)
with contextlib.redirect_stdout(io.StringIO()):
    run = ef.Runner(CFG, E, sc, R, quiet).run()
ok(run.batch == 1 and len(R.calls[0]) == 2 and all(len(c) == 1 for c in R.calls[1:]), "peak > 90% -> batch 1 from the next call")
ok(json.load(open(out + "/progress.json"))["peak_vram_pct"] == 95.0, "peak VRAM in progress.json")

# batched path unsupported -> batch 1
CFG, sc, out = setup()
R = FakeR(fail_batched=True)
with contextlib.redirect_stdout(io.StringIO()):
    run = ef.Runner(CFG, E, sc, R, quiet).run()
ok(run.batch == 1 and not run.errors and len(os.listdir(f"{out}/s04000")) == 8, "batched render failure -> batch 1, all images")

# one scene fails at batch 1 -> error, the rest continues
CFG, sc, out = setup(batch=1)
R = FakeR(fail_scenes={4})
with contextlib.redirect_stdout(io.StringIO()):
    run = ef.Runner(CFG, E, sc, R, quiet).run()
ok(len(run.errors) == 2 and "scene 04" in run.errors[0] and len(os.listdir(f"{out}/s03000")) == 7, "failed scene -> errors.txt, others rendered")
ok(open(out + "/errors.txt").read().count("scene 04") == 2, "errors.txt lists it per checkpoint")

# three failures in a row at batch 1 -> Fatal
CFG, sc, out = setup(batch=1)
R = FakeR(fail_scenes={s["i"] for s in sc})
try:
    with contextlib.redirect_stdout(io.StringIO()):
        ef.Runner(CFG, E, sc, R, quiet).run()
    ok(False, "3 failures in a row -> Fatal")
except ef.Fatal:
    ok(True, "3 failures in a row -> Fatal")

# swap had no effect -> SwapError right after the first batch of the 2nd checkpoint
CFG, sc, out = setup()
R = FakeR(same_image=True)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        ef.Runner(CFG, E, sc, R, quiet).run()
    ok(False, "identical images under two checkpoints -> SwapError")
except ef.SwapError as e:
    ok("no effect" in str(e) and len(R.calls) == NB + 1, "identical images under two checkpoints -> SwapError after 1 batch of ckpt 2")

# same checkpoint FILE twice (final copied to _NNNN): no false alarm
CFG, sc, out = setup(same_file=True)
R = FakeR(same_image=True)
with contextlib.redirect_stdout(io.StringIO()):
    run = ef.Runner(CFG, E, sc, R, quiet).run()
ok(str(run.verified).startswith("skipped"), "identical checkpoint files are not compared (no false swap error)")

# ------------------------------------------------------------------ main() end to end with a fake ToolkitRenderer
class FakeTK(FakeR):
    def __init__(self, CFG, log=print, **kw):
        super().__init__(**kw); self.steps = []

    def load(self): self.steps.append("load")
    def encode(self, scenes): self.steps.append(f"encode {len(scenes)}")
    def make_network(self, rank): self.steps.append(f"net {rank}")
    def drop_text_encoder(self): self.steps.append("drop_te")


made = []
ef.ToolkitRenderer = lambda CFG, log=print: made.append(FakeTK(CFG, log)) or made[-1]
CFG, sc, out = setup()
with contextlib.redirect_stdout(io.StringIO()):
    rc = ef.main([out + "/config.json"])
ok(rc == 0 and made[0].steps == ["load", "encode 8", "net 32", "drop_te"], f"main: load once, encode once, one network: {made[0].steps}")
sheets = sorted(Path(out).glob("turbo_*.jpg"))
ok(len(sheets) == 8 and sheets[0].name.startswith("turbo_00_") and Image.open(sheets[0]).size[0] == 760 * 2, "8 sheets, 2 columns")
tm = json.load(open(out + "/timing.json"))
ok(tm["swap_check"] is True and "load_s" in tm and len(tm["candidates"]) == 2, "timing.json: load time, per-checkpoint s/image, swap check")
ok(json.load(open(out + "/progress.json"))["phase"] == "done", "progress phase done")
made.clear()
with contextlib.redirect_stdout(io.StringIO()):
    rc = ef.main([out + "/config.json"])
ok(rc == 0 and made == [], "main on a finished eval: no model load, only sheets")

ef.ToolkitRenderer = lambda CFG, log=print: FakeTK(CFG, log, same_image=True)
CFG, sc, out = setup()
with contextlib.redirect_stdout(io.StringIO()):
    rc = ef.main([out + "/config.json"])
ok(rc == 2 and json.load(open(out + "/progress.json"))["phase"] == "failed" and "FATAL LoRA swap" in open(out + "/errors.txt").read(),
   "main: swap failure -> exit 2, phase failed, errors.txt")

# ------------------------------------------------------------------ old driver with a scene subset (fake run.py)
import subprocess as _sp, time as _t
CFG, sc, out = setup(tier="quick")
CFG.update(venv_py=sys.executable, out_dir=out)
json.dump(CFG, open(out + "/config.json", "w"))
real_popen, real_run, real_sleep = _sp.Popen, _sp.run, _t.sleep


class FakeProc:
    def __init__(self, args, **k):
        cfg = __import__("yaml").safe_load(open(args[-1]))
        pr = cfg["config"]["process"][0]
        sd = f"{pr['training_folder']}/{cfg['config']['name']}/samples"; os.makedirs(sd, exist_ok=True)
        FakeProc.sizes.append([(s["width"], s["height"]) for s in pr["sample"]["samples"]] + [pr["sample"]["sample_steps"]])
        for n, s in enumerate(pr["sample"]["samples"]):
            Image.new("RGB", (s["width"] // 16, s["height"] // 16), (n * 20, 0, 0)).save(f"{sd}/x_{n}.jpg")

    def poll(self):
        return None


FakeProc.sizes = []
_sp.Popen = FakeProc; _sp.run = lambda *a, **k: None; _t.sleep = lambda s: None
try:
    sys.argv = ["eval_driver.py", out + "/config.json"]
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(v._EVAL_DRIVER, "eval_driver.py", "exec"), {"__name__": "__main__"})
finally:
    _sp.Popen, _sp.run, _t.sleep = real_popen, real_run, real_sleep
ok(sorted(os.listdir(out + "/s03000")) == [f"{i:02d}.jpg" for i in idx], "old driver, quick tier: NN.jpg keeps the scene numbers")
ok(FakeProc.sizes[0][0] == ef.tier_size(int(E["prompts"][idx[0]]["w"]), int(E["prompts"][idx[0]]["h"]), 768) and FakeProc.sizes[0][-1] == CFG["eval_steps"] and len(FakeProc.sizes[0]) == 9, "old driver gets quick sizes + steps")
ok(len(list(Path(out).glob("turbo_*.jpg"))) == 8, "old driver: one sheet per quick scene")

# ------------------------------------------------------------------ vm_job.eval_start / eval_status (no process)
vm = tmpdir(); v.C = vm; v.OUT = vm + "/output"; v.EVAL_DIR = vm + "/eval_turbo"; v.VENV_PY = "py"
os.makedirs(v.OUT + "/r")
for s in (3000, 3500):
    open(f"{v.OUT}/r/r_{s:09d}.safetensors", "w").write("x")
json.dump(E, open(vm + "/eval_prompts.json", "w"))
v._pg = lambda pat: []
v.TOKEN_FILE = vm + "/.hf_token"; open(v.TOKEN_FILE, "w").write("t")
v.model_cfg = lambda m: {"arch": "flux3", "eval_repo": "e", "eval_label": "L", "eval_steps": 40, "eval_guidance": 3.5}
popen = []


class P:
    pid = 1
    def __init__(self, args, **k): popen.append(args)
    def poll(self): return None


v.subprocess.Popen = P; v.time.sleep = lambda s: None
def call(fn, *a, **k):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        fn(*a, **k)
    return json.loads([l for l in buf.getvalue().splitlines() if l.startswith("@@JSON ")][-1][7:])


r = call(v.eval_start, "r", model="flux3_klein", steps=[3000, 3500], final=False, driver="fast", tier="quick")
ok(not r["ok"] and "MISSING" in r["error"] and "eval_fast.py" in r["error"], "fast driver without eval_fast.py on the VM -> MISSING")
open(vm + "/eval_fast.py", "w").write("# uploaded")
r = call(v.eval_start, "r", model="flux3_klein", steps=[3000, 3500], final=False, driver="fast", tier="quick", batch=3)
cfg = json.load(open(v.EVAL_DIR + "/quick/config.json"))
ok(r["ok"] and r["scenes"] == 8 and popen[-1][2].endswith("/eval_fast.py") and popen[-1][3].endswith("/quick/config.json"),
   "fast + quick: starts eval_fast.py with eval_turbo/quick/config.json")
ok(cfg["eval_steps"] == json.load(open(Path(v.__file__).parent / "models.json"))["flux3_klein"]["eval_steps"] and cfg["batch"] == 3 and cfg["driver"] == "fast" and len(cfg["scenes"]) == 8 and "quick" in cfg["eval_label"],
   "quick config: the model's full eval_steps, batch, 8 scenes, label says quick")
r = call(v.eval_start, "r", model="flux3_klein", steps=[3000], final=False)
cfg = json.load(open(v.EVAL_DIR + "/config.json"))
ok(r["ok"] and popen[-1][2].endswith("/eval_driver.py") and cfg["scenes"] is None and cfg["eval_steps"] == 40 and cfg["eval_label"] == "L",
   "defaults: old driver, full tier, config unchanged in meaning (no scene list)")
ok(not call(v.eval_start, "r", driver="turbo")["ok"], "unknown driver refused")
os.makedirs(v.EVAL_DIR + "/quick/s03000", exist_ok=True)
json.dump({"phase": "q", "done": 3, "total": 16}, open(v.EVAL_DIR + "/quick/progress.json", "w"))
json.dump({"out_dir": v.EVAL_DIR + "/quick"}, open(v.EVAL_DIR + "/active.json", "w"))
open(v.EVAL_DIR + "/quick/turbo_00_x.jpg", "w").write("x"); open(v.EVAL_DIR + "/quick/s03000/00.jpg", "w").write("x")
st = call(v.eval_status); st["files"] = [f.replace(chr(92), "/") for f in st["files"]]   # Windows glob uses backslashes
ok(st["progress"]["phase"] == "q" and any(f.endswith("quick/turbo_00_x.jpg") for f in st["files"])
   and any(f.endswith("quick/s03000/00.jpg") for f in st["files"]), "eval_status follows the active tier and lists quick files")
seen = []
v._pg = lambda pat: seen.append(pat) or (["1 python eval_fast.py"] if "eval_fast" in pat else [])
ok(call(v.eval_status)["running"] and call(v.eval_start, "r")["note"].startswith("SKIPPED"), "a running fast eval counts as running")

# ------------------------------------------------------------------ cc_train flags -> settings -> eval_start call
from cc import common as C, evalrun as ev
import cc_train
got = {}
ev.eval_only = lambda ck, keep=False, drive=False, profile=None: got.update(ck=ck, call=ev.eval_call([3000], False), d=C.EVAL_DRIVER, t=C.EVAL_TIER, b=C.EVAL_BATCH)
C.single_instance = lambda: None
def cli(*args):
    sys.argv = ["cc_train.py", *args]
    try:
        cc_train.main()
    except SystemExit:
        pass
    return dict(got)
g = cli("eval", "--ckpts", "3000")
ok(g["d"] == "toolkit" and g["t"] == "full" and g["b"] == 2, "defaults: --eval-driver toolkit, --eval-tier full, --eval-batch 2")
ok(g["call"] == f"eval_start({C.NAME!r}, model='krea2', steps=[3000], final=False)", "default eval_start call is the old one, unchanged")
g = cli("eval", "--ckpts", "3000", "--eval-driver", "fast", "--eval-tier", "quick", "--eval-batch", "4", "--model", "flux3_klein")
ok(g["d"] == "fast" and g["t"] == "quick" and g["b"] == 4 and g["call"].endswith(", driver='fast', tier='quick', batch=4)"), f"flags reach eval_start: {g['call']}")
import cc.colab as co
ok(co.parse_call(g["call"])[2] == {"model": "flux3_klein", "steps": [3000], "final": False, "driver": "fast", "tier": "quick", "batch": 4},
   "eval_start call is literal-only (ssh transport)")

# turbo_eval uploads eval_fast.py only for the fast driver
ups, vms = [], []
co.upload = lambda local, remote, tries=3: ups.append(remote) or True
co.vm = lambda c, timeout=120, tries=3: vms.append(c) or ({"ok": True, "candidates": ["step 3000"], "scenes": 8} if c.startswith("eval_start")
                                                         else {"ok": True, "running": False, "progress": {}, "files": []})
co._use_scp = lambda: False
import cc.evalrun as cer
cer.time = type("T", (), {"time": staticmethod(_t.time), "sleep": staticmethod(lambda s: None)})
C.LOCAL_OUT = Path(tmpdir()); C.LOG = C.LOCAL_OUT / "log.txt"
with contextlib.redirect_stdout(io.StringIO()):
    ev.turbo_eval(steps=[3000], final=False)
ok("/content/eval_fast.py" in ups and "driver='fast'" in vms[0], "fast driver: eval_fast.py uploaded, driver passed")
C.EVAL_DRIVER, C.EVAL_TIER, C.EVAL_BATCH = "toolkit", "full", 2; ups.clear(); vms.clear()
with contextlib.redirect_stdout(io.StringIO()):
    ev.turbo_eval(steps=[3000], final=False)
ok("/content/eval_fast.py" not in ups and "driver=" not in vms[0], "toolkit driver: nothing extra uploaded, old call")

print("\nALL PASSED (local fakes; ToolkitRenderer / AI Toolkit calls are UNVERIFIED until a GPU run)")
