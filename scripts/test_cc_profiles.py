"""Local fakes test for eval profiles (Z-Image: A = Base sheets, B = Turbo + DistillPatch): the exact LoRA merge (numpy, no GPU), the
eval_start profile config on the VM side, the PC side (after_training order, B failing keeps A and still releases the VM,
`eval --profile turbo`, per-profile download folders). No network, no colab. Run: python scripts/test_cc_profiles.py
The real Turbo + patch rendering and the real key names of the DistillPatch file are UNVERIFIED (never run on a GPU)."""
import json, os, sys, tempfile, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cc_testkit import cc
import numpy as np
import vm_job as v
from cc import common as C, evalrun as ev
import cc_train

FAILS = []


def ok(c, m, info=""):
    print(("PASS " if c else "FAIL ") + m + (f"  {info}" if info and not c else ""))
    if not c:
        FAILS.append(m)


rng = np.random.default_rng(0)


def lora(mods, r, prefix, a="lora_A", b="lora_B", d="", alpha=None, dtype=np.float16):
    sd = {}
    for m, (n_in, n_out) in mods.items():
        sd[f"{prefix}{m}.{a}{d}.weight"] = rng.standard_normal((r, n_in)).astype(dtype)
        sd[f"{prefix}{m}.{b}{d}.weight"] = rng.standard_normal((n_out, r)).astype(dtype)
        if alpha is not None:
            sd[f"{prefix}{m}.alpha"] = np.array(float(alpha), dtype=np.float32)
    return sd


def delta(sd, m, prefix, a="lora_A", b="lora_B", d="", alpha=None):
    A = sd[f"{prefix}{m}.{a}{d}.weight"].astype(np.float64); B = sd[f"{prefix}{m}.{b}{d}.weight"].astype(np.float64)
    al = float(sd[f"{prefix}{m}.alpha"]) if alpha is not None and f"{prefix}{m}.alpha" in sd else None
    return (B @ A) * ((al / A.shape[0]) if al else 1.0)


MODS_MAIN = {"layers.0.attention.to_q": (16, 24), "layers.0.feed_forward.w1": (16, 40), "layers.1.attention.to_q": (16, 24)}
MODS_PATCH = {"layers.0.attention.to_q": (16, 24), "layers.1.attention.to_q": (16, 24), "noise_refiner.0.attention.to_q": (16, 24)}
main = lora(MODS_MAIN, 4, "diffusion_model.")                       # our toolkit LoRA: comfy prefix, lora_A/B, no alpha, rank 4
patch = lora(MODS_PATCH, 3, "", d=".default", dtype=np.float32)    # DistillPatch style: no prefix, .default, rank 3
out, R = v.merge_lora_dicts(main, patch)
ok(R == 7, f"merged rank = r1 + r2 ({R})")
ok(all(k.startswith("diffusion_model.") and ".default" not in k for k in out), "output keys follow the main file's naming")
ok(set(m for m in (k[len("diffusion_model."):].rsplit(".lora_", 1)[0] for k in out)) == set(MODS_MAIN) | set(MODS_PATCH), "union of modules")
ok(all(a.dtype == np.float16 for a in out.values()), "dtype of the main file kept (float16)")
for m in sorted(set(MODS_MAIN) | set(MODS_PATCH)):
    want = (delta(main, m, "diffusion_model.") if m in MODS_MAIN else 0) + (delta(patch, m, "", d=".default") if m in MODS_PATCH else 0)
    got = delta(out, m, "diffusion_model.")
    ok(np.allclose(got, want, rtol=2e-2, atol=2e-2 * max(1.0, np.abs(want).max())), f"merged delta == sum of both deltas: {m}")
out2, R2 = v.merge_lora_dicts(main, patch, patch_scale=0.5)
m = "layers.0.attention.to_q"
ok(np.allclose(delta(out2, m, "diffusion_model."), delta(main, m, "diffusion_model.") + 0.5 * delta(patch, m, "", d=".default"), rtol=2e-2, atol=0.3),
   "patch scale applies to the patch only")
# lora_down/up + alpha style (alpha != rank): scale alpha/rank is folded in, output alpha = rank
mainA = lora(MODS_MAIN, 4, "transformer.", a="lora_down", b="lora_up", alpha=2)
outA, RA = v.merge_lora_dicts(mainA, patch)
ok("transformer.layers.0.attention.to_q.alpha" in outA and float(outA["transformer.layers.0.attention.to_q.alpha"]) == RA, "alpha style: alpha tensor = merged rank")
want = delta(mainA, m, "transformer.", a="lora_down", b="lora_up", alpha=2) + delta(patch, m, "", d=".default")
ok(np.allclose(delta(outA, m, "transformer.", a="lora_down", b="lora_up", alpha=RA), want, rtol=2e-2, atol=0.3), "alpha/rank of the main file is respected")
for bad, why in ((dict(main, **{"diffusion_model.x.lokr_w1": np.zeros((2, 2), np.float16)}), "unsupported key"),):
    try:
        v.merge_lora_dicts(bad, patch); ok(False, "unsupported key raises")
    except ValueError as e:
        ok("unsupported" in str(e), "unsupported key raises with the key named")
wrong = lora({"layers.0.attention.to_q": (99, 24)}, 3, "", d=".default", dtype=np.float32)
try:
    v.merge_lora_dicts(main, wrong); ok(False, "shape mismatch raises")
except ValueError as e:
    ok("shapes differ" in str(e), "shape mismatch between the two files raises")

# file round trip with safetensors
from safetensors.numpy import save_file, load_file
tmp = Path(tempfile.mkdtemp(prefix="lt_prof_test_"))
save_file(main, str(tmp / "main.safetensors")); save_file(patch, str(tmp / "patch.safetensors"))
R = v.merge_loras(str(tmp / "main.safetensors"), str(tmp / "patch.safetensors"), str(tmp / "o" / "m.safetensors"))
ld = load_file(str(tmp / "o" / "m.safetensors"))
ok(R == 7 and not (tmp / "o" / "m.safetensors.part").exists() and any("lora_A" in k for k in ld), "merge_loras writes the file atomically")

# prepare_profile_loras: downloads the patch, merges every candidate, keeps rank + source
fake_hub = types.ModuleType("huggingface_hub")
fake_hub.hf_hub_download = lambda repo, fn, **kw: (str(tmp / "patch.safetensors") if repo == "DiffSynth-Studio/Z-Image-Turbo-DistillPatch" else (_ for _ in ()).throw(RuntimeError("wrong repo " + repo)))
sys.modules["huggingface_hub"] = fake_hub
cfg = {"extra_lora": {"repo": "DiffSynth-Studio/Z-Image-Turbo-DistillPatch", "file": "model.safetensors", "scale": 1.0}, "out_dir": str(tmp / "ev"),
       "candidates": [{"label": "step 1500", "slug": "s01500", "path": str(tmp / "main.safetensors")},
                      {"label": "final", "slug": "final", "path": str(tmp / "main.safetensors")}]}
LOG = []
cands = v.prepare_profile_loras(cfg, LOG.append)
ok([c["slug"] for c in cands] == ["s01500", "final"] and all(c["rank"] == 7 and c["path"].replace(chr(92), "/").endswith("_merged/" + c["slug"] + ".safetensors") for c in cands)
   and cands[0]["source"] == str(tmp / "main.safetensors"), "prepare_profile_loras: merged path + rank + source per candidate")
cands2 = v.prepare_profile_loras(cfg, LOG.append)
ok(all(c["rank"] == 7 for c in cands2), "second call reuses the merged files")

# ------------------------------------------------------------------ eval_start with a profile (VM side, no process)
vm = tempfile.mkdtemp(); v.C = vm; v.OUT = vm + "/output"; v.EVAL_DIR = vm + "/eval"
os.makedirs(v.OUT + "/r")
for s in (1500, 3000):
    open(f"{v.OUT}/r/r_{s:09d}.safetensors", "w").write("x")
open(vm + "/eval_prompts.json", "w").write(json.dumps({"prompts": [{"label": "a", "prompt": "p", "w": 1024, "h": 1024}], "seed": 7, "multiplier": 1.0}))
v._pg = lambda pat: []
open(vm + "/eval_fast.py", "w").write("# fake")
v.TOKEN_FILE = vm + "/.hf_token"; open(v.TOKEN_FILE, "w").write("t")
REG = json.load(open(Path(v.__file__).parent / "models.json"))
v.model_cfg = lambda m: REG[m]


class Stop(Exception):
    pass


def boom(*a, **k):
    raise Stop()


v.subprocess.Popen = boom
for prof, tier, sub in (("turbo", "full", "turbo"), ("turbo", "quick", "turbo/quick")):
    try:
        v.eval_start("r", model="zimage", steps=[1500, 3000], final=False, driver="fast", tier=tier, profile=prof)
    except Stop:
        pass
    c = json.load(open(f"{v.EVAL_DIR}/{sub}/config.json"))
    ok(c["eval_repo"] == "Tongyi-MAI/Z-Image-Turbo" and c["eval_steps"] == 8 and c["eval_guidance"] == 1.0 and c["arch"] == "zimage",
       f"profile turbo ({tier}): Turbo repo, 8 steps, CFG 1")
    ok(c["extra_lora"]["repo"] == "DiffSynth-Studio/Z-Image-Turbo-DistillPatch" and c["vm_dir"] == vm and c["profile"] == "turbo", f"profile turbo ({tier}): extra LoRA + vm_dir in the config")
try:
    v.eval_start("r", model="zimage", steps=[1500], final=False, driver="fast")
except Stop:
    pass
c = json.load(open(f"{v.EVAL_DIR}/config.json"))
ok(c["eval_repo"] == "Tongyi-MAI/Z-Image" and c["eval_steps"] == 30 and c["eval_guidance"] == 4.0 and not c["extra_lora"] and c["profile"] is None,
   "default profile (A): Base, 30 steps, CFG 4, no extra LoRA")
out_ = {}
v._out = lambda **kw: out_.update(kw)
v.eval_start("r", model="zimage", profile="nope")
ok(out_.get("ok") is False and "unknown eval profile" in out_["error"], "unknown profile is a clear error on the VM")
for d in ("turbo/s01500", "s01500"):
    os.makedirs(f"{v.EVAL_DIR}/{d}", exist_ok=True); open(f"{v.EVAL_DIR}/{d}/00.jpg", "w").write("x")
open(f"{v.EVAL_DIR}/turbo/turbo_1.jpg", "w").write("x"); open(f"{v.EVAL_DIR}/turbo_0.jpg", "w").write("x")
v.eval_status()
fl = [f.replace(chr(92), "/") for f in out_["files"]]
ok(any(f.endswith("eval/turbo/turbo_1.jpg") for f in fl) and any(f.endswith("eval/turbo_0.jpg") for f in fl) and any("turbo/s01500" in f for f in fl),
   "eval_status lists the default sheets and the profile folder")
for drv in (v._EVAL_DRIVER,):
    compile(drv, "driver", "exec")
ok('c.get("rank", 32)' in v._EVAL_DRIVER and "prepare_profile_loras" in v._EVAL_DRIVER, "toolkit driver: merged rank + profile merge step")
ok("prepare_profile_loras" in open(Path(v.__file__).parent / "eval_fast.py").read(), "fast driver: profile merge step")

# ------------------------------------------------------------------ PC side
cc.LOG = tmp / "log.txt"; cc.NAME = "run"; cc.MODEL = "zimage"; cc.LOCAL_OUT = tmp / "out" / "run"; cc.LOCAL_OUT.mkdir(parents=True)
cc.MODELS_JSON = Path(v.__file__).parent / "models.json"
ok(ev.eval_call([3000], False, "turbo") == "eval_start('run', model='zimage', steps=[3000], final=False, profile='turbo')", "eval_call carries the profile")
ok(ev.eval_call([3000], False) == "eval_start('run', model='zimage', steps=[3000], final=False)", "no profile: the old call")
CALLS, LOGS = [], []
cc.log = LOGS.append
ev.turbo_eval = lambda steps=None, final=True, profile=None: CALLS.append(profile)
ev.after_training()
ok(CALLS == [None, "turbo"], f"after go: default sheets first, then turbo ({CALLS})")
CALLS.clear()
cc.PROFILE = "turbo"; ev.after_training()
ok(CALLS == ["turbo"], "go --profile turbo: only that one")
cc.PROFILE = None; CALLS.clear()


def failing(steps=None, final=True, profile=None):
    CALLS.append(profile)
    if profile == "turbo":
        raise RuntimeError("merge exploded")


ev.turbo_eval = failing
ev.after_training()
ok(CALLS == [None, "turbo"] and any("profile 'turbo' FAILED" in l and "merge exploded" in l for l in LOGS), "B failing: logged with its error, A kept, no exception")


def failing_a(steps=None, final=True, profile=None):
    CALLS.append(profile); raise RuntimeError("A exploded")


CALLS.clear(); ev.turbo_eval = failing_a
try:
    ev.after_training(); ok(False, "A failing propagates")
except RuntimeError:
    ok(CALLS == [None], "A failing propagates (the VM is kept, as before)")
cc.registry = None
reg_default = {"krea2": {"eval_label": "x"}}
C.registry = lambda: reg_default
CALLS.clear(); cc.MODEL = "krea2"; ev.turbo_eval = lambda steps=None, final=True, profile=None: CALLS.append(profile)
ev.after_training()
ok(CALLS == [None], "a model without eval_after_go: just the default sheets, as before")
cc.MODEL = "zimage"; C.registry = lambda: json.load(open(cc.MODELS_JSON))

# go: B fails -> the VM is still released
import cc.stores as st
cc.PLAN = st.make_plan(); cc.PC_COPY = "full"
cc.STEPS, cc.TURBO_EVAL, cc.POLL_SEC = 1000, True, 0
cc.time.sleep = lambda s: None
cc.check = lambda: True
cc.acquire = lambda: {"ok": True, "name": "A100", "vram_gb": 40}
cc.bootstrap = lambda g, drive=False, data=True: (cc.STATE.pop("resume", None), True)[1]
cc.push_resume = lambda: 0
cc.start = lambda level: True
STOPS = []
cc.colab = lambda *a, **k: (STOPS.append(a), (0, "", ""))[1]
cc.save_cache_listing = lambda: None
cc.append_run_note = lambda *a, **k: Path("x")
cc.make_grid = lambda *a, **k: None
STAT = {"running": False, "final": True, "step": 1000, "loss": "0.1", "vram_used_gb": 20, "vram_total_gb": 40, "util": 90, "level": 0, "ckpts": 1,
        "files": {}, "oom": False, "opt_mtime": 0, "tail": [], "steps": 1000, "vram_peak_gb": 20}
cc.vm = lambda call, timeout=120, tries=3: dict(STAT) if call.startswith("status") else {"ok": True}
CALLS.clear(); LOGS.clear(); ev.turbo_eval = failing
cc.go(keep=False, drive=False)
ok(CALLS == [None, "turbo"] and any(a[:1] == ("stop",) for a in STOPS) and any("VM released" in l for l in LOGS), "go: B fails -> A kept, error logged, VM released anyway")

# download folders per profile
cc.USE_SCP = True
import cc.colab as _co; _co.ssh_key = lambda *a, **k: {"exists": True, "path": "fake"}
FETCH = []
ev.fetch_packed = lambda remote, dest: (FETCH.append((remote, Path(dest))), True)[1]
CARDS = []
ev._cards = lambda folder: CARDS.append(Path(folder))
cc.EVAL_DRIVER, cc.EVAL_TIER = "fast", "full"
files = ["/content/eval_turbo/turbo_0.jpg", "/content/eval_turbo/s01500/00.jpg", "/content/eval_turbo/turbo/turbo_1.jpg", "/content/eval_turbo/turbo/s01500/00.jpg"]
ev._fetch_eval({"files": files, "tail": [], "progress": {}}, "turbo")
ok(FETCH == [("/content/eval_turbo/turbo", cc.LOCAL_OUT / "eval_turbo" / "turbo")] and CARDS == [cc.LOCAL_OUT / "eval_turbo" / "turbo"],
   "profile download: only /content/eval_turbo/turbo -> <out>/eval_turbo/turbo, cards there")
FETCH.clear(); CARDS.clear()
ev._fetch_eval({"files": files, "tail": [], "progress": {}}, None)
ok(FETCH == [("/content/eval_turbo", cc.LOCAL_OUT / "eval_turbo")], "default download: the whole eval_turbo (unchanged)")
cc.USE_SCP = False
GOT = []
cc.download = lambda remote, local: (GOT.append(remote), True)[1]
ev.fetch_packed = lambda remote, dest: False
ev._fetch_eval({"files": files, "tail": [], "progress": {}}, "turbo")
ok(GOT == ["/content/eval_turbo/turbo/turbo_1.jpg", "/content/eval_turbo/turbo/s01500/00.jpg"], "no scp: a profile download takes only its own files", str(GOT))
GOT.clear()
ev._fetch_eval({"files": files, "tail": [], "progress": {}}, None)
ok(GOT == ["/content/eval_turbo/turbo_0.jpg", "/content/eval_turbo/s01500/00.jpg"], "no scp: the default download leaves the profile folder alone", str(GOT))
LOGS.clear()
ev._fetch_eval({"files": [], "tail": ["boom"], "progress": {"error": "profile LoRA merge failed: KeyError"}}, "turbo")
ok(any("profile LoRA merge failed" in l for l in LOGS) and any("--eval-driver toolkit" in l for l in LOGS), "driver error is shown, with the toolkit-driver hint for fast")

# flags
cc.single_instance = lambda: None
GOTK = {}
ev.eval_only = lambda ck, keep=False, drive=False, profile=None: GOTK.update(ck=ck, profile=profile, driver=C.EVAL_DRIVER)
for args in (["eval", "--model", "zimage", "--ckpts", "3000", "--profile", "turbo"], ["eval", "--model", "zimage", "--ckpts", "3000"]):
    GOTK.clear(); sys.argv = ["cc_train.py", *args]
    try:
        cc_train.main()
    except SystemExit:
        pass
    ok(GOTK.get("profile") == (args[-1] if "--profile" in args else None) and GOTK.get("driver") == "fast", f"eval {' '.join(args[4:])}: profile {GOTK.get('profile')}, driver {GOTK.get('driver')} (zimage default)")
GOTK.clear(); sys.argv = ["cc_train.py", "eval", "--model", "zimage", "--ckpts", "3000", "--eval-driver", "toolkit"]
try:
    cc_train.main()
except SystemExit:
    pass
ok(GOTK.get("driver") == "toolkit", "--eval-driver toolkit beats the model's default (flag wins)")
try:
    sys.argv = ["cc_train.py", "eval", "--model", "zimage", "--ckpts", "3000", "--profile", "nope"]
    cc_train.main(); ok(False, "unknown --profile is an error")
except SystemExit as e:
    ok("unknown eval profile" in str(e), "unknown --profile is an error naming the choices")

print("\nALL PASSED (local fakes; Turbo + DistillPatch rendering UNVERIFIED on a GPU)" if not FAILS else f"\nFAILED: {len(FAILS)}\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
