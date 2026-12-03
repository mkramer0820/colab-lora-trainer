"""Local fakes test for the saved environment (C10): fingerprint, restore on a new VM, save after a build, pruning to 2 archives,
the generated build script, and the PC side (setup call, flags, `env-build` incl. never touching lora01). No network, no colab, no GPU.
Run: python scripts/test_cc_envcache.py
The real pack/unpack/upload on a VM (tar + zstd + HF) is UNVERIFIED: here the shell commands are fakes and only checked for shape."""
import json, os, shutil, subprocess, sys, tempfile, types
from datetime import datetime, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cc_testkit import cc
import vm_job as v
from cc import common as C, envcache as ec
import cc_train

FAILS = []


def ok(c, m, info=""):
    print(("PASS " if c else "FAIL ") + m + (f"  {info}" if info and not c else ""))
    if not c:
        FAILS.append(m)


tmp = Path(tempfile.mkdtemp(prefix="lt_env_test_"))
root = str(tmp / "content").replace("\\", "/")
os.makedirs(root + "/env"); os.makedirs(root + "/venv/bin"); os.makedirs(root + "/ai-toolkit")
v.C = root; v.VENV_PY = root + "/venv/bin/python"; v.TOOLKIT = root + "/ai-toolkit"; v.ENV_CACHE = root + "/env_cache"; v.TOKEN_FILE = root + "/.hf_token"
open(v.VENV_PY, "w").write("x"); open(v.TOKEN_FILE, "w").write("tok")
LOCK = "torch==2.15.0\nnvidia-cudnn-cu13==9.26.0\nnvidia-nccl-cu13==2.30.7\nnvidia-cusparselt-cu13==0.8.1\nnvidia-cublas-cu12==12.1\n"
open(root + "/env/requirements.lock.txt", "w").write(LOCK); open(root + "/env/ai-toolkit.commit", "w").write("73c84b091dd0f5647fc6a4b59122a2efc1c8147b\n")
OUT = []
v._out = lambda **kw: OUT.append(kw)

# ------------------------------------------------------------------ fingerprint
f1 = v._env_fp()
ok(f1["cuda"] == "13" and f1["name"] == f"env_{f1['fp']}.tar.zst" and len(f1["fp"]) == 16, "fingerprint: cuda major from the lock's nvidia-*-cuNN (13), name env_<fp>.tar.zst", str(f1))
ok(v._env_fp() == f1, "fingerprint is stable")
open(root + "/env/ai-toolkit.commit", "w").write("deadbeef\n"); f2 = v._env_fp()
open(root + "/env/ai-toolkit.commit", "w").write("73c84b091dd0f5647fc6a4b59122a2efc1c8147b\n")
open(root + "/env/requirements.lock.txt", "w").write(LOCK + "extra==1\n"); f3 = v._env_fp()
open(root + "/env/requirements.lock.txt", "w").write(LOCK.replace("-cu13", "-cu12")); f4 = v._env_fp()
open(root + "/env/requirements.lock.txt", "w").write(LOCK)
ok(len({f1["fp"], f2["fp"], f3["fp"], f4["fp"]}) == 4, "fingerprint changes with the toolkit commit, the lock, and the CUDA major")

# ------------------------------------------------------------------ fakes for HF + shell
REPO_FILES = set(); UPLOADED = []; DELETED = []; PRIVATE = [True]; TREE = []


class FakeApi:
    def list_repo_files(self, repo):
        return list(REPO_FILES)

    def model_info(self, repo):
        return types.SimpleNamespace(private=PRIVATE[0])

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type, commit_message):
        UPLOADED.append(path_in_repo); REPO_FILES.add(path_in_repo)
        TREE[:] = [t for t in TREE if t.path != path_in_repo] + [types.SimpleNamespace(path=path_in_repo, last_commit=types.SimpleNamespace(date=datetime(2026, 12, 3)))]

    def list_repo_tree(self, repo, path_in_repo, expand):
        return TREE

    def delete_file(self, p, repo_id, repo_type, commit_message):
        DELETED.append(p); REPO_FILES.discard(p)


v._env_hf = lambda: (FakeApi(), "tok")
DL = {"fail": False}


def fake_dl(repo, path, token=None, local_dir=None):
    if DL["fail"]:
        raise RuntimeError("503 from hub")
    os.makedirs(local_dir, exist_ok=True)
    p = os.path.join(local_dir, os.path.basename(path)); open(p, "wb").write(b"z" * 10); return p


hub = types.ModuleType("huggingface_hub"); hub.hf_hub_download = fake_dl; sys.modules["huggingface_hub"] = hub
CMDS = []; RC = {"unpack": 0, "smoke": 0, "pack": 0}
real_sub = subprocess


def fake_run(cmd, *a, **k):
    CMDS.append(cmd)
    s = " ".join(cmd) if isinstance(cmd, list) else cmd
    if isinstance(cmd, list) and cmd[:1] == ["tar"] and "-xf" in cmd:
        rc = RC["unpack"]
        if rc == 0:
            os.makedirs(root + "/venv/bin", exist_ok=True); os.makedirs(root + "/ai-toolkit", exist_ok=True); open(v.VENV_PY, "w").write("x")
    elif isinstance(cmd, list) and "-cf" in cmd:
        rc = RC["pack"]
        if rc == 0:
            open(cmd[cmd.index("-cf") + 1], "wb").write(b"p" * 2048)
    elif isinstance(cmd, list) and cmd[0] == v.VENV_PY:
        rc = RC["smoke"]
    else:
        rc = 0
    return types.SimpleNamespace(returncode=rc, stdout="smoke ok torch 2.15.0 cuda" if rc == 0 else "", stderr="ImportError: no torch" if rc else "")


v.subprocess = types.SimpleNamespace(run=fake_run, Popen=real_sub.Popen, DEVNULL=real_sub.DEVNULL, STDOUT=real_sub.STDOUT, PIPE=real_sub.PIPE)
v.shutil = types.SimpleNamespace(which=lambda n: "/usr/bin/" + n, rmtree=shutil.rmtree, copy=shutil.copy)
REPO = "someone/private-runs"
fp = v._env_fp()

# ------------------------------------------------------------------ restore
OUT.clear(); CMDS.clear()
r = v.env_restore(REPO)
ok(r is False and OUT[-1]["restored"] is False and "no archive" in OUT[-1]["reason"] and not any(c[:1] == ["tar"] for c in CMDS if isinstance(c, list)),
   "restore: no archive in the repo -> False, nothing downloaded or unpacked")
ok(os.path.exists(v.VENV_PY), "restore: a missing archive does not wipe anything")
REPO_FILES.add("env/" + fp["name"])
OUT.clear(); CMDS.clear()
r = v.env_restore(REPO)
ok(r is True and OUT[-1]["restored"] is True, "restore: archive present, unpack + smoke ok -> True")
un = [c for c in CMDS if isinstance(c, list) and "-xf" in c][0]
ok(un[:3] == ["tar", "-C", "/"] and "zstd -d" in " ".join(un), "restore: unpack command = tar -C / with zstd -d", str(un))
sm = [c for c in CMDS if isinstance(c, list) and c[0] == v.VENV_PY][0]
ok("import toolkit.config_modules" in sm[-1] and "oyaml" in sm[-1], "restore: smoke imports torch and the toolkit")
for why, setrc, pat in (("smoke fails", {"smoke": 1}, "smoke import failed"), ("unpack fails", {"unpack": 2}, "unpack failed")):
    RC.update(unpack=0, smoke=0, pack=0); RC.update(setrc)
    OUT.clear(); open(v.VENV_PY, "w").write("x") if not os.path.exists(v.VENV_PY) else None
    r = v.env_restore(REPO)
    ok(r is False and pat in OUT[-1]["reason"] and not os.path.exists(root + "/venv") and not os.path.exists(root + "/ai-toolkit"),
       f"restore: {why} -> False, reason logged, half-unpacked venv + toolkit removed")
    os.makedirs(root + "/venv/bin"); os.makedirs(root + "/ai-toolkit"); open(v.VENV_PY, "w").write("x")
RC.update(unpack=0, smoke=0, pack=0); DL["fail"] = True; OUT.clear()
r = v.env_restore(REPO)
ok(r is False and "503" in OUT[-1]["reason"], "restore: download error -> False with the error, normal build follows")
DL["fail"] = False
ok(not os.path.exists(root + "/venv"), "restore: a failed restore leaves no half-built venv for the normal build")
os.makedirs(root + "/venv/bin"); os.makedirs(root + "/ai-toolkit"); open(v.VENV_PY, "w").write("x")

# ------------------------------------------------------------------ save
REPO_FILES.clear(); UPLOADED.clear(); DELETED.clear(); OUT.clear(); CMDS.clear()
PRIVATE[0] = False
v.env_save(REPO)
ok(OUT[-1]["ok"] is False and "not a private repo" in OUT[-1]["error"] and not UPLOADED, "save: refuses a public repo")
PRIVATE[0] = True
now = datetime(2026, 12, 3)
mk = lambda p, d: types.SimpleNamespace(path=p, last_commit=types.SimpleNamespace(date=now - timedelta(days=d)))
TREE[:] = [mk("env/env_old1.tar.zst", 9), mk("env/env_old2.tar.zst", 5), mk("env/env_old3.tar.zst", 1)]
REPO_FILES.update(t.path for t in TREE)
OUT.clear()
v.env_save(REPO)
res = OUT[-1]
ok(res["ok"] and res["uploaded"] == "env/" + fp["name"] and UPLOADED == ["env/" + fp["name"]], "save: packed + uploaded to env/<name>")
pk = [c for c in CMDS if isinstance(c, list) and "-cf" in c][0]
ok(pk[:2] == ["nice", "-n"] and "zstd" in " ".join(pk) and "content/venv" in " ".join(pk) and "content/ai-toolkit" in " ".join(pk), "save: pack command = nice tar | zstd with venv + toolkit", str(pk))
ok(sorted(DELETED) == ["env/env_old1.tar.zst", "env/env_old2.tar.zst"] and res["pruned"] == DELETED,
   "save: keeps this upload + the newest older one (2 archives), deletes the rest", str(DELETED))
ok(not os.path.exists(v.ENV_CACHE + "/" + fp["name"]), "save: local archive removed after the upload")
UPLOADED.clear(); OUT.clear()
v.env_save(REPO)
ok(OUT[-1]["ok"] and OUT[-1]["note"].startswith("SKIPPED") and not UPLOADED, "save: archive of this fingerprint already there -> SKIPPED")
v.env_save(REPO, force=True)
ok(UPLOADED == ["env/" + fp["name"]], "save: force=True (--env-cache-refresh) uploads again")
RC["smoke"] = 1; UPLOADED.clear(); OUT.clear(); REPO_FILES.discard("env/" + fp["name"])
v.env_save(REPO)
ok(OUT[-1]["ok"] is False and "smoke failed" in OUT[-1]["error"] and not UPLOADED, "save: a broken env is never uploaded")
RC["smoke"] = 0; RC["pack"] = 1; OUT.clear()
v.env_save(REPO)
ok(OUT[-1]["ok"] is False and "pack failed" in OUT[-1]["error"] and not UPLOADED, "save: pack failure reported, nothing uploaded")
RC["pack"] = 0
# a venv whose python is a uv-managed interpreter outside /content: that folder is carried too
uvroot = str(tmp / "uvpy" / "cpython-3.12-linux").replace("\\", "/")
os.makedirs(uvroot + "/bin")
real_rp = v._realpath
v._realpath = lambda p: uvroot + "/bin/python3.12" if p == v.VENV_PY else real_rp(p)
ok(uvroot in v._env_members(), "members: the uv-managed Python the venv points to is packed too")
v._realpath = real_rp
ok(len(v._env_members()) == 2, "members: a venv whose python lives inside it adds nothing")

# ------------------------------------------------------------------ setup() script
def build_script(env_cache):
    os.remove(v.VENV_PY) if os.path.exists(v.VENV_PY) else None
    pops = []
    v.subprocess = types.SimpleNamespace(run=lambda *a, **k: types.SimpleNamespace(returncode=1, stdout="", stderr=""), Popen=lambda *a, **k: pops.append(a),
                                         DEVNULL=-3, STDOUT=-2)
    v._pg = lambda p: []
    OUT.clear(); v.setup(env_cache)
    return open(root + "/setup_env.sh").read()


off = build_script(None)
ok("env_restore" not in off and "env_save" not in off and "ENV_BUILT" in off, "setup() without env_cache: the old script (no restore, no save)")
on = build_script({"repo": REPO, "refresh": False})
ok("env_restore('someone/private-runs')" in on and on.index("env_restore") < on.index("[1/4]") and "env_save('someone/private-runs', force=False)" in on
   and on.rindex("env_save") > on.index("ENV_BUILT\n"), "setup(env_cache): restore first (exit 0 when restored), save after the build")
ref = build_script({"repo": REPO, "refresh": True})
ok("env_restore" not in ref and "force=True" in ref, "setup(refresh): no restore, save with force")
ok("nvidia-smi -L" in on and "cuda check skipped" in on, "build script: the cuda check is skipped on a machine without a GPU (env-build on CPU)")
GIT_BASH = os.path.join("C:/", "Program Files", "Git", "bin", "bash.exe")
BASH = next((b for b in (GIT_BASH, shutil.which("bash"), "/bin/bash") if b and os.path.exists(b)
             and real_sub.run([b, "-c", "true"], capture_output=True).returncode == 0), None)
if BASH:
    for n, t in (("off", off), ("on", on), ("refresh", ref)):
        open(root + f"/chk_{n}.sh", "w", newline=chr(10)).write(t)
        r = real_sub.run([BASH, "-n", root + f"/chk_{n}.sh"], capture_output=True, text=True)
        ok(r.returncode == 0, f"build script ({n}) is valid bash", r.stderr)
else:
    print("SKIP bash -n (no bash on this PC)")

# ------------------------------------------------------------------ PC side
import cc.stores as st
LOGS = []
cc.log = LOGS.append
cc.PLAN = st.make_plan(write=["hf://someone/private-runs"], read=["hf://someone/private-runs"])
C.ENV_CACHE, C.ENV_REFRESH = True, False
ok(ec.setup_call() == "setup(env_cache={'repo': 'someone/private-runs', 'refresh': False})", "PC: setup call carries the repo")
C.ENV_REFRESH = True
ok("'refresh': True" in ec.setup_call(), "PC: --env-cache-refresh -> refresh True")
C.ENV_CACHE = False
ok(ec.setup_call() == "setup()", "PC: --no-env-cache -> the old plain setup()")
C.ENV_CACHE, C.ENV_REFRESH = True, False
cc.PLAN = st.make_plan()
LOGS.clear()
ok(ec.setup_call() == "setup()" and any("env cache: off" in l for l in LOGS), "PC: no HF write location -> off, said so")
cc.PLAN = st.make_plan(write=["hf://someone/private-runs"], read=["hf://someone/private-runs"])


class FakeT:
    name = "fake"

    def __init__(self, restored=False, upload_ok=True, start_ok=True):
        self.puts, self.calls, self.stopped, self.restored, self.upload_ok, self.start_ok = [], [], False, restored, upload_ok, start_ok
        self.polls = 0

    def start(self):
        return self.start_ok

    def put(self, local, remote):
        self.puts.append(remote); return True

    def call(self, call, timeout=120):
        self.calls.append(call)
        if call.startswith("env_fingerprint"):
            return {"fp": "abc", "toolkit": "73c84b0", "python": "3.12", "cuda": "13"}
        if call.startswith("setup("):
            return {"state": "started"}
        if call.startswith("setup_status"):
            return {"state": "done", "stage": "", "tail": (["env cache: restored env_abc.tar.zst in 90s", "ENV_BUILT"] if self.restored else ["ENV_BUILT"])}
        if call.startswith("env_save_status"):
            self.polls += 1
            if self.polls < 2:
                return {"running": True, "tail": ["packing"], "result": {}}
            return {"running": False, "tail": ["done"], "result": ({"ok": True, "uploaded": "env/env_abc.tar.zst", "mb": 4100, "pruned": []} if self.upload_ok
                                                                    else {"ok": False, "error": "HfHubHTTPError 403"})}
        return {}

    def stop(self):
        self.stopped = True


cc.HF_TOKEN = None
C.env_get = lambda k, d=None: "tok" if k == "HF_TOKEN" else d
C.hf_token = lambda: "tok"
C.ENV_DIR = Path(tmp)
(C.ENV_DIR / "ai-toolkit.commit").write_text("x"); (C.ENV_DIR / "requirements.lock.txt").write_text("y")
C.VM_JOB = Path(v.__file__)
st_hf = cc.PLAN.hf_write()
ec.time.sleep = lambda s: None
ad = type(cc.PLAN.adapter(st_hf))
ad.check = lambda self: (True, "someone/private-runs: private, reachable")
LOGS.clear()
ok(ec.env_build("colab", "lt_envbuild", go=True) is False and any("refused" in l and "403" in l for l in LOGS), "env-build --where colab (no transport) is refused, no session created")
ok(ec.env_build("colab", "lora01", go=True, transport=FakeT()) is False and any("never uses the session 'lora01'" in l for l in LOGS), "env-build refuses the training session lora01")
t = FakeT(); LOGS.clear()
ok(ec.env_build("colab", "lt_envbuild", go=False, transport=t) is True and not t.calls and any("DRY RUN" in l for l in LOGS), "env-build: dry run does nothing")
t = FakeT(); LOGS.clear()
r = ec.env_build("colab", "lt_envbuild", go=True, transport=t, poll=0)
ok(r is True and t.stopped and any(c.startswith("setup(env_cache=") for c in t.calls) and "/content/.hf_token" in t.puts and "/content/env/requirements.lock.txt" in t.puts
   and any("env archive in the repo" in l for l in LOGS), "env-build --go: uploads files, builds, waits for the archive, releases the machine")
t = FakeT(restored=True); LOGS.clear()
ok(ec.env_build("colab", "lt_envbuild", go=True, transport=t, poll=0) is True and t.stopped and not any(c.startswith("env_save_status") for c in t.calls)
   and any("already in the repo" in l for l in LOGS), "env-build: matching archive already there -> restored + smoke ok, nothing to upload")
t = FakeT(upload_ok=False); LOGS.clear()
ok(ec.env_build("colab", "lt_envbuild", go=True, transport=t, poll=0) is False and t.stopped and any("NOT uploaded" in l and "403" in l for l in LOGS),
   "env-build: upload error -> reported, machine still released")
t = FakeT(start_ok=False)
ok(ec.env_build("colab", "lt_envbuild", go=True, transport=t) is False and not t.stopped, "env-build: machine did not start -> False")
t = FakeT(); ok(ec.env_build("colab", "lt_envbuild", go=True, keep=True, transport=t, poll=0) is True and not t.stopped, "env-build --keep keeps the machine")
ad.check = lambda self: (False, "someone/private-runs is PUBLIC")
t = FakeT(); ok(ec.env_build("colab", "lt_envbuild", go=True, transport=t) is False and not t.calls, "env-build: public repo -> refused before anything runs")

# ------------------------------------------------------------------ flags
cc.single_instance = lambda: None
GOT = {}
ec.env_build = lambda where, session, go=False, keep=False, **k: GOT.update(where=where, session=session, go=go, keep=keep, cache=C.ENV_CACHE, refresh=C.ENV_REFRESH) or True
for args, want in ((["env-build"], dict(where="wsl", session="lt_envbuild", go=False, cache=True, refresh=False)),
                   (["env-build", "--where", "wsl", "--go", "--env-cache-refresh"], dict(where="wsl", go=True, refresh=True)),
                   (["env-build", "--env-session", "lt_x", "--no-env-cache"], dict(session="lt_x", cache=False))):
    GOT.clear(); sys.argv = ["cc_train.py", *args]
    try:
        cc_train.main()
    except SystemExit:
        pass
    ok(all(GOT.get(k) == x for k, x in want.items()), f"flags {' '.join(args)} -> {want}", str(GOT))

print("\nALL PASSED (local fakes; tar + zstd + HF upload/download on a real VM UNVERIFIED)" if not FAILS else f"\nFAILED: {len(FAILS)}\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
