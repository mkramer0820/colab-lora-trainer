"""LoRA trainer, VM side. Uploaded to /content/vm_job.py by cc_train.py and driven through `colab ssh`.

Every public function prints one line `@@JSON {...}` that cc_train.py parses. Long jobs (env build, training) run as their own
processes (setsid), so a dropped connection never kills them.

Run a function from a shell on the VM (this is what cc_train.py does over `colab ssh`; no Jupyter kernel involved):
    python3 /content/vm_job.py <function> '<json args>'
    python3 /content/vm_job.py gpu
    python3 /content/vm_job.py file_sizes '[["/content/a.bin"]]'            JSON array  = positional arguments
    python3 /content/vm_job.py status '{"name": "run1", "steps": 3000}'      JSON object = keyword arguments
    python3 /content/vm_job.py write_config '{"args": ["run1", 3000, 1], "kwargs": {"rank": 32}}'   both
    python3 /content/vm_job.py --b64 <function> <urlsafe-base64 of the JSON>   same, quoting-proof (used by cc_train.py)
Exit code 0 and one @@JSON line on success; a traceback on stderr and exit code 1 on error.
Old way (still works): `colab exec` with `import vm_job; vm_job.<function>(...)`.
Project settings (trigger, file prefix, Drive folder) come from project.json, uploaded next to this file.
"""
import glob, json, os, re, shutil, subprocess, time, zipfile, hashlib

C = os.environ.get("VM_JOB_ROOT", "/content")   # VM_JOB_ROOT only for local tests with fakes
VENV_PY = f"{C}/venv/bin/python"
TOOLKIT = f"{C}/ai-toolkit"
DATA_DIR = f"{C}/dataset"
POS, NEG = f"{C}/ds/positive", f"{C}/ds/notrigger"
OUT = f"{C}/output"
def _project():
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project.json")
    return json.load(open(f)) if os.path.exists(f) else {}


PROJECT = _project()
CAP_TRIGGER = PROJECT.get("trigger", "mytrgr")          # written inline in every trigger caption, e.g. "wearing the mytrgr"
PREFIX = PROJECT.get("file_prefix", "mylora")           # images are <prefix>_<id>.png; no-trigger images are <prefix>_nNNN.png
ZIP_NAME = f"{C}/dataset.zip"
REPO = "krea/Krea-2-Raw"   # default model (krea2); other models come from models.json (uploaded next to this file)


def model_cfg(model="krea2"):
    """Registry entry from models.json (cli/models.json on the PC). Falls back to the built-in Krea 2 values."""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models.json")
    if os.path.exists(f):
        reg = json.load(open(f))
        if model not in reg:
            raise KeyError(f"MISSING model {model!r} in models.json (have: {[k for k in reg if not k.startswith('_')]})")
        return reg[model]
    if model != "krea2":
        raise FileNotFoundError("MISSING models.json next to vm_job.py")
    return {"arch": "krea2", "train_repo": REPO, "sample_steps": 20, "sample_guidance": 4.0, "eval_repo": "krea/Krea-2-Turbo",
            "eval_label": "Krea 2 Turbo (bf16, 8 steps)", "eval_steps": 8, "eval_guidance": 1.0, "model_kwargs": {}}
TOKEN_FILE = f"{C}/.hf_token"

# Monitor set rendered at every save: the first 8 prompts of eval_prompts.json (write real scenes from your own use), read from
# eval_prompts.json uploaded next to this file. Order matters: levels 1-3 render only the first 4. {trigger} is replaced by the project trigger.
def _load_samples():
    import json
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_prompts.json")
    if os.path.exists(f):
        return [p["prompt"].replace("{trigger}", CAP_TRIGGER) for p in json.load(open(f))["prompts"]][:8]
    return [f"a photograph, medium shot of a person wearing the {CAP_TRIGGER}, three-quarter view"]


SAMPLES = _load_samples()

# Fallback levels. Start level comes from VRAM (80 GB class -> 0, 40 GB class -> 1); each out-of-memory crash moves up one level.
LEVELS = [   # samples: 20 steps everywhere (12 was too rough to judge); smaller cards render 4 prompts at 512 px
    dict(desc="full bf16, samples 1024px/20 steps, 8 prompts", quantize=False, res=[512, 1024], s_size=1024, s_steps=20, s_prompts=8),
    dict(desc="full bf16, samples 512px/20 steps, 4 prompts", quantize=False, res=[512, 1024], s_size=512, s_steps=20, s_prompts=4),
    dict(desc="qfloat8 transformer + text encoder, samples 512px/20 steps, 4 prompts", quantize=True, res=[512, 1024], s_size=512, s_steps=20, s_prompts=4),
    dict(desc="qfloat8, buckets 512+768, samples 512px/20 steps, 4 prompts", quantize=True, res=[512, 768], s_size=512, s_steps=20, s_prompts=4),
]


def _out(**kw):
    print("@@JSON " + json.dumps(kw), flush=True)


def _sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True)


def _pg(pattern):
    """pgrep without a shell: a shell's own command line would contain the pattern and always match."""
    r = subprocess.run(["pgrep", "-af", pattern], capture_output=True, text=True)
    return [l for l in r.stdout.strip().splitlines() if l and "pgrep" not in l]


def _tail(path, n=12):
    if not os.path.exists(path):
        return []
    txt = open(path, errors="replace").read().replace("\r", "\n")
    return [l for l in txt.splitlines() if l.strip()][-n:]


# ------------------------------------------------------------------ GPU
def gpu():
    r = _sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits")
    if r.returncode != 0:
        return _out(ok=False, name="none", vram_gb=0, error=r.stderr[-300:])
    name, mem = [x.strip() for x in r.stdout.strip().splitlines()[0].split(",")]
    _out(ok=True, name=name, vram_gb=round(int(mem) / 1024))


def pack_files(base_dir, rels, tar_path):
    """C6: tar the listed files (paths relative to base_dir, kept as the archive names) so the PC fetches a whole poll's new
    sample images with ONE scp connection. Missing files are skipped and reported."""
    import tarfile
    missing = []
    with tarfile.open(tar_path + ".part", "w") as t:
        for r in rels:
            f = os.path.join(base_dir, r)
            if os.path.isfile(f) and ".." not in r.split("/"):
                t.add(f, arcname=r)
            else:
                missing.append(r)
    os.replace(tar_path + ".part", tar_path)
    _out(ok=True, bytes=os.path.getsize(tar_path), missing=missing)


# ------------------------------------------------------------------ env (background)
def pack(src_dir, tar_path):
    """tar a folder (no compression: jpg/safetensors do not shrink) so the PC fetches it with ONE scp connection."""
    import tarfile
    if not os.path.isdir(src_dir):
        return _out(ok=False, error=f"MISSING {src_dir}")
    with tarfile.open(tar_path + ".part", "w") as t:
        t.add(src_dir, arcname=os.path.basename(src_dir.rstrip("/")))
    os.replace(tar_path + ".part", tar_path)
    _out(ok=True, bytes=os.path.getsize(tar_path))


def fetch_from_hub(repo, name, fname, size, opt=False, prefix=""):
    """Download <prefix>/<name>/<fname> (+ <name>/optimizer.pt when opt) from a private HF repo into the run folder. size = the byte
    count the file must have (None: no check, e.g. an eval on a PC without the file; the download itself is hash-checked by the
    hub library). Uses the token already on the VM."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return _out(ok=False, error="huggingface_hub not installed on the VM's system python")
    tok = open(TOKEN_FILE).read().strip() if os.path.exists(TOKEN_FILE) else None
    dst_d = f"{OUT}/{name}"; os.makedirs(dst_d, exist_ok=True)
    base = (prefix.strip("/") + "/" if prefix else "") + name
    got = {}
    try:
        for f, need in ((fname, size), ("optimizer.pt", None)):
            if f == "optimizer.pt" and not opt:
                continue
            try:
                pth = hf_hub_download(repo, f"{base}/{f}", token=tok, local_dir=f"{C}/hub_dl")
            except Exception as e:
                if f == "optimizer.pt" and ("EntryNotFound" in type(e).__name__ or "404" in str(e)):
                    continue                      # no optimizer on the Hub: resume the weights with a fresh optimizer
                raise
            if need is not None and os.path.getsize(pth) != need:
                return _out(ok=False, error=f"size mismatch on the Hub: {base}/{f} {os.path.getsize(pth)} != {need}")
            shutil.copyfile(pth, f"{dst_d}/{f}.part"); os.replace(f"{dst_d}/{f}.part", f"{dst_d}/{f}")
            got[f] = os.path.getsize(f"{dst_d}/{f}")
    except Exception as e:
        return _out(ok=False, error=f"{type(e).__name__}: {str(e)[:200]}")
    _out(ok=True, files=got)


def resume_from_drive(name, fname, size, opt=True):
    """Copy a resume checkpoint (+ optimizer.pt) from the Drive copy of the run to the run folder on the VM. No upload from
    the PC. ok only if the copy has exactly the size of the PC's file. size None (eval with --drive and no copy on the PC):
    take the file by its exact name only (the unnumbered final only when asked for by that name)."""
    src_d, dst_d = f"{DRIVE_ROOT}/{name}", f"{OUT}/{name}"
    src = f"{src_d}/{fname}"
    if not os.path.isdir(f"{C}/drive/MyDrive"):
        return _out(ok=False, error="Drive not mounted")
    if size is None:
        if not os.path.isfile(src) or os.path.getsize(src) == 0:
            return _out(ok=False, error=f"MISSING on Drive: {src}")
        os.makedirs(dst_d, exist_ok=True)
        shutil.copyfile(src, f"{dst_d}/{fname}.part"); os.replace(f"{dst_d}/{fname}.part", f"{dst_d}/{fname}")
        return _out(ok=True, optimizer=False, size=os.path.getsize(src))
    final = f"{src_d}/{name}.safetensors"   # AI Toolkit's last save has no step number: accept it when the size matches
    if (not os.path.isfile(src) or os.path.getsize(src) != size) and os.path.isfile(final) and os.path.getsize(final) == size:
        src = final
    if not os.path.isfile(src) or os.path.getsize(src) != size:
        return _out(ok=False, error=f"MISSING or different size on Drive: {src}")
    os.makedirs(dst_d, exist_ok=True)
    shutil.copyfile(src, f"{dst_d}/{fname}.part"); os.replace(f"{dst_d}/{fname}.part", f"{dst_d}/{fname}")
    opt = opt and os.path.isfile(f"{src_d}/optimizer.pt")
    if opt:
        shutil.copyfile(f"{src_d}/optimizer.pt", f"{dst_d}/optimizer.pt.part"); os.replace(f"{dst_d}/optimizer.pt.part", f"{dst_d}/optimizer.pt")
    _out(ok=True, optimizer=opt)


def clean_run_dir(name):
    """Move anything that is not a checkpoint, optimizer.pt, config or samples out of the run folder (AI Toolkit picks the
    newest name-prefixed file on resume)."""
    d = f"{OUT}/{name}"; moved = []
    for f in glob.glob(f"{d}/{name}*"):
        if os.path.isfile(f) and not f.endswith(".safetensors"):
            os.makedirs(f"{C}/.sha", exist_ok=True); shutil.move(f, f"{C}/.sha/{os.path.basename(f)}"); moved.append(f)
    _out(ok=True, moved=moved)


def rm_optimizer(name):
    """Delete a resume optimizer.pt that torch.load refuses (weights_only error); training then resumes the weights with a
    fresh optimizer."""
    f = f"{OUT}/{name}/optimizer.pt"
    ok = os.path.exists(f)
    if ok:
        os.replace(f, f + f".bad.{int(time.time())}")
    _out(ok=True, removed=ok)


def mkdirs(path):
    os.makedirs(path, exist_ok=True); _out(ok=True)


def file_sizes(paths):
    """Sizes of files already on the VM (missing -> -1), so an interrupted dataset upload resumes instead of restarting."""
    _out(sizes={p: (os.path.getsize(p) if os.path.exists(p) else -1) for p in paths})


def sha_check(path, sha256, size=None):
    """After a plain scp upload: size (when given) and sha256 of a file on the VM."""
    if not os.path.isfile(path):
        return _out(ok=False, error=f"MISSING {path}")
    if size is not None and os.path.getsize(path) != size:
        return _out(ok=False, error=f"size {os.path.getsize(path)} != {size}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    _out(ok=h.hexdigest() == sha256, bytes=os.path.getsize(path), error="" if h.hexdigest() == sha256 else "sha256 mismatch")


def smoke_write(path, n):
    open(path, "wb").write(b"x" * n); _out(ok=True, bytes=n)


def setup(env_cache=None):
    """Build the environment in the background. env_cache = {"repo": "<hf-user>/<private-repo>", "refresh": False} turns on the saved
    environment (C10): restore a matching archive instead of building, save one after a normal build. None = off (old behaviour)."""
    if _pg("setup_env.sh"):                       # a retried call must not start a second build
        return _out(state="started", note="already building")
    if os.path.exists(VENV_PY) and subprocess.run([VENV_PY, "-c", "import torch, oyaml, diffusers, transformers"],
                                                  capture_output=True).returncode == 0:
        return _out(state="done", note="SKIPPED: venv already built")
    lock = f"{C}/env/requirements.lock.txt" if os.path.isfile(f"{C}/env/requirements.lock.txt") else ""
    pin = open(f"{C}/env/ai-toolkit.commit").read().strip() if os.path.isfile(f"{C}/env/ai-toolkit.commit") else ""
    cache_repo = (env_cache or {}).get("repo") or ""
    restore = save = ""
    if cache_repo:
        pre = f"cd {C} && python3 -c \"import sys; sys.path.insert(0, '{C}'); import vm_job; sys.exit(0 if vm_job.env_restore({cache_repo!r}) else 3)\""
        if not (env_cache or {}).get("refresh"):
            restore = f"""echo "[0/4] saved environment (HF repo env/)"
if {pre}; then echo ENV_BUILT; exit 0; fi
"""
        force = bool((env_cache or {}).get("refresh"))
        save = (f"(cd {C} && setsid nohup python3 -c \"import sys; sys.path.insert(0, '{C}'); import vm_job; "
                f"vm_job.env_save({cache_repo!r}, force={force!r})\" > {C}/env_save.log 2>&1 &)" + chr(10))
    script = f"""set -euo pipefail
{restore}echo "[1/4] AI Toolkit source"
[ -d {TOOLKIT} ] || git clone -q https://github.com/ostris/ai-toolkit {TOOLKIT}
cd {TOOLKIT}
if [ -n "{pin}" ]; then git fetch -q origin; git checkout -q {pin}; echo "pinned {pin}"; else echo "MISSING pin -> latest $(git rev-parse --short HEAD)"; fi
git submodule update --init --recursive -q
echo "[2/4] uv"
pip install -q uv || pip install -q --break-system-packages uv
echo "[3/4] Python 3.12 venv"
[ -x {VENV_PY} ] || uv venv {C}/venv --python 3.12
echo "[4/4] packages (the long part)"
if [ -n "{lock}" ]; then uv pip install --python {VENV_PY} -r "{lock}"
else echo "MISSING lock file -> unpinned requirements"; uv pip install --python {VENV_PY} -r requirements.txt torch torchvision torchaudio; fi
if nvidia-smi -L >/dev/null 2>&1; then {VENV_PY} -c "import torch; assert torch.cuda.is_available(); x=torch.randn(1024,1024,device='cuda',dtype=torch.bfloat16); (x@x).sum().item(); print('torch', torch.__version__, 'cuda ok')"
else {VENV_PY} -c "import torch; print('torch', torch.__version__, 'built on a machine without a GPU: cuda check skipped')"; fi
echo ENV_BUILT
{save}"""
    open(f"{C}/setup_env.sh", "w").write(script)
    subprocess.Popen(["bash", f"{C}/setup_env.sh"], stdout=open(f"{C}/setup.log", "w"), stderr=subprocess.STDOUT,
                     start_new_session=True, stdin=subprocess.DEVNULL)
    _out(state="started")


# ------------------------------------------------------------------ C10 saved environment (UNVERIFIED on a real VM)
# After a normal env build the venv (+ AI Toolkit checkout + the uv-managed Python it points to) is packed into
# env_<fingerprint>.tar.zst and uploaded to the private HF repo under env/. A new VM with a matching archive downloads and unpacks it
# instead of building (minutes instead of ~15), smoke-imports torch + the toolkit, and falls back to the normal build on ANY failure.
ENV_PY = "3.12"          # the Python `uv venv` is asked for in setup()
ENV_KEEP = 2             # archives kept in the repo under env/ (newest first)
ENV_DIR_REPO = "env"
ENV_CACHE = f"{C}/env_cache"


def _env_cuda_major():
    """CUDA major of the packages the lock pins (nvidia-*-cuNN), else the driver's, else 'none' (CPU runtime without a lock)."""
    lock = f"{C}/env/requirements.lock.txt"
    if os.path.isfile(lock):
        majors = re.findall(r"^nvidia-[a-z0-9-]+-cu(\d+)==", open(lock).read(), re.M)
        if majors:
            return max(set(majors), key=majors.count)
    r = subprocess.run("nvidia-smi", shell=True, capture_output=True, text=True)
    m = re.search(r"CUDA Version:\s*(\d+)", r.stdout or "")
    return m.group(1) if m else "none"


def _env_fp():
    """Fingerprint of what the build produces: lock file + AI Toolkit commit + Python + CUDA major."""
    lock = f"{C}/env/requirements.lock.txt"; pin = f"{C}/env/ai-toolkit.commit"
    lock_b = open(lock, "rb").read() if os.path.isfile(lock) else b"NO-LOCK"
    pin_s = open(pin).read().strip() if os.path.isfile(pin) else "NO-PIN"
    cu = _env_cuda_major()
    fp = hashlib.sha256(lock_b + b"\0" + pin_s.encode() + b"\0" + ENV_PY.encode() + b"\0" + cu.encode()).hexdigest()[:16]
    return {"fp": fp, "name": f"env_{fp}.tar.zst", "python": ENV_PY, "cuda": cu, "toolkit": pin_s[:10]}


def env_fingerprint():
    _out(ok=True, **_env_fp())


_realpath = os.path.realpath


def _env_members():
    """Paths (absolute) the archive carries: venv, toolkit checkout, and the uv-managed Python the venv's interpreter lives in."""
    mem = [f"{C}/venv", TOOLKIT]
    try:
        real = _realpath(VENV_PY)
        root = os.path.dirname(os.path.dirname(real))
        if not real.startswith(_realpath(f"{C}/venv")) and root not in ("/", "/usr", "/usr/local", "") and os.path.isdir(root):
            mem.append(root)
    except OSError:
        pass
    return mem


def _env_pack_cmd(dst, members):
    rel = [m.lstrip("/") for m in members]   # relative to `-C /`
    return ["nice", "-n", "19", "tar", "-C", "/", "--use-compress-program", "zstd -T2 -3", "-cf", dst, *rel]


def _env_unpack_cmd(src):
    return ["tar", "-C", "/", "--use-compress-program", "zstd -d -T2", "-xf", src]


def _env_need_zstd():
    if shutil.which("zstd"):
        return True
    subprocess.run("apt-get install -y -qq zstd >/dev/null 2>&1", shell=True)
    return bool(shutil.which("zstd"))


def _env_smoke():
    """(ok, why). torch imports (and sees the GPU when this VM has one), the toolkit imports from its own folder."""
    if not os.path.exists(VENV_PY):
        return False, f"MISSING {VENV_PY}"
    gpu = bool(shutil.which("nvidia-smi")) and subprocess.run("nvidia-smi -L", shell=True, capture_output=True).returncode == 0
    code = ("import torch, oyaml, diffusers, transformers\n"
            + ("assert torch.cuda.is_available(), 'torch.cuda not available'\n"
               "x = torch.randn(256, 256, device='cuda', dtype=torch.bfloat16); (x @ x).sum().item()\n" if gpu else "")
            + "import toolkit.config_modules\nprint('smoke ok', torch.__version__, 'cuda' if torch.cuda.is_available() else 'cpu')\n")
    r = subprocess.run([VENV_PY, "-c", code], cwd=TOOLKIT, capture_output=True, text=True)
    if r.returncode != 0:
        return False, ((r.stderr or r.stdout or "").strip().splitlines() or ["smoke import failed"])[-1][:300]
    return True, (r.stdout or "").strip()


def _env_hf():
    """(HfApi, token) of this VM; installs huggingface_hub when the system python lacks it."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    try:
        from huggingface_hub import HfApi
    except ImportError:
        subprocess.run("python3 -m pip install -q huggingface_hub", shell=True)
        from huggingface_hub import HfApi
    tok = open(TOKEN_FILE).read().strip() if os.path.exists(TOKEN_FILE) else None
    return HfApi(token=tok), tok


def _env_wipe(members):
    for m in members:
        shutil.rmtree(m, ignore_errors=True)


def env_restore(repo):
    """On a fresh VM: download + unpack the archive that matches this build's fingerprint, then smoke-import. Returns True when the
    environment is ready; on ANY problem it logs the reason, removes what it unpacked and returns False (the caller builds normally)."""
    fp = _env_fp(); path = f"{ENV_DIR_REPO}/{fp['name']}"
    why = None
    try:
        api, tok = _env_hf()
        if path not in set(api.list_repo_files(repo)):
            why = f"no archive {path} in {repo} (first build for this fingerprint)"
        else:
            from huggingface_hub import hf_hub_download
            os.makedirs(ENV_CACHE, exist_ok=True)
            t0 = time.time()
            local = hf_hub_download(repo, path, token=tok, local_dir=ENV_CACHE)
            print(f"env cache: downloaded {path} ({os.path.getsize(local) >> 20} MB, {time.time() - t0:.0f}s)", flush=True)
            if not _env_need_zstd():
                why = "zstd missing and could not be installed"
            else:
                r = subprocess.run(_env_unpack_cmd(local), capture_output=True, text=True)
                if r.returncode != 0:
                    why = "unpack failed: " + ((r.stderr or "").strip().splitlines() or ["?"])[-1][:200]
                else:
                    ok, info = _env_smoke()
                    if ok:
                        print(f"env cache: restored {fp['name']} in {time.time() - t0:.0f}s ({info})", flush=True)
                        try:
                            os.remove(local)
                        except OSError:
                            pass
                        _out(ok=True, restored=True, **fp)
                        return True
                    why = "smoke import failed after unpack: " + info
    except Exception as e:
        why = f"{type(e).__name__}: {str(e)[:250]}"
    if why and not why.startswith("no archive"):
        _env_wipe(_env_members())   # half-unpacked or broken: the normal build must start clean
    print(f"env cache: NOT used ({why}) -> normal build", flush=True)
    _out(ok=True, restored=False, reason=why, **fp)
    return False


def env_save(repo, keep=ENV_KEEP, force=False):
    """After a normal build: smoke-test, pack, upload to <repo>/env/, prune to the newest `keep` archives. SKIPPED when the archive
    for this fingerprint is already there (force=True replaces it). Refuses a public repo. Never raises into the caller."""
    fp = _env_fp(); path = f"{ENV_DIR_REPO}/{fp['name']}"
    try:
        api, tok = _env_hf()
        if getattr(api.model_info(repo), "private", False) is not True:
            return _out(ok=False, error=f"{repo} is not a private repo: env archive NOT uploaded", **fp)
        if not force and path in set(api.list_repo_files(repo)):
            return _out(ok=True, note=f"SKIPPED: {path} already in {repo}", **fp)
        ok, info = _env_smoke()
        if not ok:
            return _out(ok=False, error="env not packed, smoke failed: " + info, **fp)
        if not _env_need_zstd():
            return _out(ok=False, error="zstd missing and could not be installed", **fp)
        os.makedirs(ENV_CACHE, exist_ok=True)
        dst = f"{ENV_CACHE}/{fp['name']}"
        t0 = time.time()
        r = subprocess.run(_env_pack_cmd(dst + ".part", _env_members()), capture_output=True, text=True)
        if r.returncode != 0:
            return _out(ok=False, error="pack failed: " + ((r.stderr or "").strip().splitlines() or ["?"])[-1][:200], **fp)
        os.replace(dst + ".part", dst)
        size = os.path.getsize(dst)
        print(f"env cache: packed {size >> 20} MB in {time.time() - t0:.0f}s", flush=True)
        api.upload_file(path_or_fileobj=dst, path_in_repo=path, repo_id=repo, repo_type="model", commit_message=f"env archive {fp['fp']}")
        os.remove(dst)
        pruned = []
        try:   # keep the newest `keep` archives (by commit date), delete the rest
            rows = [(f.last_commit.date if getattr(f, "last_commit", None) else None, f.path)
                    for f in api.list_repo_tree(repo, path_in_repo=ENV_DIR_REPO, expand=True)
                    if getattr(f, "path", "").endswith(".tar.zst")]
            rows.sort(key=lambda x: (x[1] == path, x[0].timestamp() if x[0] else 0), reverse=True)   # this upload first, then newest
            for _, p in rows[max(1, int(keep)):]:
                api.delete_file(p, repo_id=repo, repo_type="model", commit_message="env archive: keep newest")
                pruned.append(p)
        except Exception as e:
            print(f"env cache: prune skipped ({type(e).__name__}: {str(e)[:120]})", flush=True)
        _out(ok=True, uploaded=path, mb=size >> 20, seconds=round(time.time() - t0), pruned=pruned, **fp)
    except Exception as e:
        _out(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}", **fp)


def env_save_status():
    """Is the background env_save still running, its last log lines, and its result (the last @@JSON line of its log)."""
    res = {}
    try:
        for l in open(f"{C}/env_save.log", errors="replace"):
            if l.startswith("@@JSON "):
                res = json.loads(l[7:])
    except (OSError, ValueError):
        pass
    _out(ok=True, running=bool(_pg("vm_job.env_save")), tail=_tail(f"{C}/env_save.log", 8), result=res)


def hf_cache_list():
    """C3: list the files >1 MB in the model cache after a run, as [size, path relative to hf_cache/hub]. cc_train saves it as
    docs/runs/<model>_hf_cache_files.txt; the files the training really needed are then written into models.json as prefetch_files."""
    root = f"{C}/hf_cache/hub"
    files = []
    for d, _, names in os.walk(root):
        for n in names:
            f = os.path.join(d, n)
            if os.path.islink(f) or os.path.getsize(f) < (1 << 20):
                continue
            files.append([os.path.getsize(f), os.path.relpath(f, root).replace(os.sep, "/")])
    _out(ok=True, files=sorted(files, key=lambda x: x[1]))


_PREFETCH = r"""
import json, os, sys, time
repo_files, tokfile, cache = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]
os.environ["HF_HUB_DISABLE_XET"] = "1"
st = {"done": [], "failed": {}, "total": len(repo_files), "state": "running"}
def save():
    json.dump(st, open(cache + ".prefetch.json", "w"))
try:
    from huggingface_hub import hf_hub_download
except ImportError:
    os.system(sys.executable + " -m pip install -q huggingface_hub")
    from huggingface_hub import hf_hub_download
tok = open(tokfile).read().strip() if os.path.exists(tokfile) else None
for rf in repo_files:
    repo, fn = rf["repo"], rf["file"]
    for attempt in range(3):
        try:
            hf_hub_download(repo, fn, token=tok, cache_dir=cache)   # same cache layout as HF_HOME/hub: training finds it
            st["done"].append(repo + "/" + fn); st["failed"].pop(repo + "/" + fn, None); break
        except Exception as e:
            st["failed"][repo + "/" + fn] = (type(e).__name__ + ": " + str(e))[:150]; time.sleep(20 * (attempt + 1))
    save()
st["state"] = "done"; save()
"""


def prefetch_start(model):
    """C3: while the environment builds, download the model files listed in models.json `prefetch_files`
    ([{"repo": ..., "file": ...}, ...]) into the HF cache in the background. No list recorded -> SKIPPED (nothing happens).
    Idempotent: files already in the cache are not downloaded again."""
    files = model_cfg(model).get("prefetch_files") or []
    if not files:
        return _out(ok=True, note="SKIPPED: no prefetch_files recorded for this model")
    if not os.path.exists(TOKEN_FILE):
        return _out(ok=False, error=f"MISSING {TOKEN_FILE} (HF token)")
    if _pg("prefetch_loop.py"):
        return _out(ok=True, note="SKIPPED: already prefetching")
    open(f"{C}/prefetch_loop.py", "w").write(_PREFETCH)
    subprocess.Popen(["python3", f"{C}/prefetch_loop.py", json.dumps(files), TOKEN_FILE, f"{C}/hf_cache/hub"],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, stdin=subprocess.DEVNULL)
    _out(ok=True, files=len(files))


def setup_status():
    lines = _tail(f"{C}/setup.log", 8)
    running = bool(_pg("setup_env.sh"))
    if any("ENV_BUILT" in l for l in lines):
        state = "done"
    elif running:
        state = "running"
    elif os.path.exists(VENV_PY) and not os.path.exists(f"{C}/setup.log"):
        state = "done"
    else:
        state = "failed" if os.path.exists(f"{C}/setup.log") else "not_started"
    _out(state=state, stage=next((l for l in reversed(lines) if l.startswith("[")), ""), tail=lines[-6:])


# ------------------------------------------------------------------ dataset
def assemble(parts, sha256, dst=None):
    """Join uploaded parts into dst (default /content/dataset.zip) and verify the hash."""
    dataset = dst is None
    dst = dst or ZIP_NAME
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    # hash marker: never next to a checkpoint (AI Toolkit resumes from the newest file whose name starts with the run name,
    # and tried to torch.load "<ckpt>.safetensors.sha256": crash 2026-12-02)
    mark = dst + ".sha256" if dataset else f"{C}/.sha/{os.path.basename(dst)}.sha256"
    os.makedirs(os.path.dirname(mark), exist_ok=True)
    if all(not os.path.exists(p) for p in parts) and os.path.exists(mark) and open(mark).read() == sha256:
        return _out(ok=True, bytes=os.path.getsize(dst), note="already assembled")   # a retried call
    missing = [p for p in parts if not os.path.exists(p)]
    if missing:
        return _out(ok=False, error=f"MISSING parts {missing}")
    h = hashlib.sha256()
    with open(dst, "wb") as out:
        for p in parts:
            with open(p, "rb") as f:
                while True:
                    b = f.read(1 << 22)
                    if not b:
                        break
                    h.update(b); out.write(b)
    if h.hexdigest() != sha256:
        return _out(ok=False, error="sha256 mismatch: upload corrupted, re-upload")
    open(mark, "w").write(sha256)
    for p in parts:
        os.remove(p)
    _out(ok=True, bytes=os.path.getsize(dst))


def prepare_data():
    src = ZIP_NAME
    if not os.path.isfile(src):
        return _out(ok=False, error=f"MISSING {src}")
    for d in (DATA_DIR, f"{C}/ds"):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(DATA_DIR); os.makedirs(POS); os.makedirs(NEG)
    with zipfile.ZipFile(src) as z:
        for m in z.infolist():
            base = os.path.basename(m.filename)
            if m.is_dir() or base.startswith(".") or "__MACOSX" in m.filename or base.endswith(".bak.png"):
                continue
            if base.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".txt")):
                with z.open(m) as s, open(os.path.join(DATA_DIR, base), "wb") as d:
                    shutil.copyfileobj(s, d)
    imgs = sorted(f for f in os.listdir(DATA_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg", ".webp")))
    errors, n_reg = [], 0
    for f in imgs:
        stem = os.path.splitext(f)[0]
        txt = os.path.join(DATA_DIR, stem + ".txt")
        if not os.path.exists(txt):
            errors.append(f"MISSING caption {f}"); continue
        cap = open(txt, encoding="utf-8").read()
        reg = re.match(r"^%s_n\d{3}$" % re.escape(PREFIX), stem) is not None
        if reg:
            n_reg += 1
            if CAP_TRIGGER in cap:
                errors.append(f"no-trigger caption has a trigger: {f}")
        elif cap.count(CAP_TRIGGER) != 1:
            errors.append(f"caption needs '{CAP_TRIGGER}' exactly once: {f}")
        dst = NEG if reg else POS
        shutil.copy2(os.path.join(DATA_DIR, f), dst); shutil.copy2(txt, dst)
    _out(ok=not errors, images=len(imgs), positive=len(imgs) - n_reg, notrigger=n_reg, errors=errors[:20])


# ------------------------------------------------------------------ training
def _run_paths(name):
    return dict(cfg=f"{C}/{name}.yaml", log=f"{C}/train_{name}.log", run_dir=f"{OUT}/{name}", level=f"{C}/{name}.level")


def write_config(name, steps, level, save_every=250, lr=1e-4, rank=32, model="krea2", batch=1, gc=True, sample_every=None, largest_only=False):
    import yaml  # PyYAML ships with Colab's system Python
    L = LEVELS[level]
    M = model_cfg(model)
    mdl = {"name_or_path": M["train_repo"], "arch": M["arch"], "quantize": L["quantize"], "quantize_te": L["quantize"],
           "low_vram": False}
    if M.get("model_kwargs"):
        mdl["model_kwargs"] = M["model_kwargs"]
    if L["quantize"]:
        mdl.update(qtype="qfloat8", qtype_te="qfloat8")
    ds = lambda folder: {"folder_path": folder, "caption_ext": "txt", "caption_dropout_rate": 0.0, "shuffle_tokens": False,
                         "cache_latents_to_disk": True, "resolution": [max(L["res"])] if largest_only else list(L["res"]), "flip_x": True}
    cfg = {"job": "extension", "config": {"name": name, "process": [{
        "type": "sd_trainer", "training_folder": OUT, "device": "cuda:0",
        # no trigger_word: AI Toolkit would prepend it to every caption that lacks it, i.e. to the no-trigger images
        "network": {"type": "lora", "linear": rank, "linear_alpha": rank},
        "save": {"dtype": "float16", "save_every": save_every, "max_step_saves_to_keep": 20},
        "datasets": [ds(POS), ds(NEG)],
        "train": {"batch_size": batch, "steps": steps, "gradient_accumulation": 1, "train_unet": True, "train_text_encoder": False,
                  "gradient_checkpointing": gc, "noise_scheduler": "flowmatch", "timestep_type": "linear",
                  "optimizer": "adamw8bit", "lr": lr, "dtype": "bf16", "cache_text_embeddings": True},
        "model": mdl,
        "sample": {"sampler": "flowmatch", "sample_every": sample_every or save_every, "width": L["s_size"], "height": L["s_size"],
                   "prompts": SAMPLES[:L["s_prompts"]], "neg": "", "seed": 42,
                   "walk_seed": False, "guidance_scale": M["sample_guidance"], "sample_steps": M["sample_steps"]},
    }]}, "meta": {"name": "[name]", "version": "1.0"}}
    P = _run_paths(name)
    with open(P["cfg"], "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    txt = open(P["cfg"]).read()
    assert "trigger_word" not in txt
    open(P["level"], "w").write(str(level))
    open(P["level"] + ".model", "w").write(model)
    _out(ok=True, level=level, desc=L["desc"] + f" | model {model} ({M['train_repo']})", cfg=P["cfg"])


def probe_result(name, steps):
    """C1: outcome of one settings-probe run: reached `steps`, out of memory, still running; peak VRAM (nvidia-smi sampler) and
    seconds per step parsed from the tqdm line of the log (last value, i.e. after warm-up). Peaks are split by phase: pre (load,
    text-encoder caching, step-0 sample), train (steps 1..N-1: what the probe judges), post (final sample render, save)."""
    P = _run_paths(name)
    txt = open(P["log"], errors="replace").read().replace("\r", "\n") if os.path.exists(P["log"]) else ""
    prog = re.findall(r"(\d+)/%d \[" % steps, txt)
    rate = re.findall(r"([0-9.]+)\s*(s/it|it/s)", txt)
    sec = 0.0
    if rate:
        v, u = rate[-1]
        sec = float(v) if u == "s/it" else (1 / float(v) if float(v) else 0.0)
    try:
        vj = json.load(open(f"{C}/{name}.vram.json"))
    except Exception:
        vj = {}
    peak = vj.get("peak_mb", 0)
    q = _sh("nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits").stdout.strip()
    total = int(q.splitlines()[0]) if q else 0
    final = bool(glob.glob(f"{P['run_dir']}/{name}.safetensors")) or bool(glob.glob(f"{P['run_dir']}/*.safetensors"))
    _out(running=bool(_running(name)), step=int(prog[-1]) if prog else 0, oom=bool(re.search(r"out of memory|OutOfMemoryError|OOM", txt)),
         done=final, sec_per_step=round(sec, 2), peak_gb=round(peak / 1024, 1),
         peak_pre_gb=round(vj.get("peak_pre_mb", 0) / 1024, 1), peak_train_gb=round(vj.get("peak_train_mb", 0) / 1024, 1),
         peak_post_gb=round(vj.get("peak_post_mb", 0) / 1024, 1), train_samples=vj.get("train_samples", 0), total_gb=round(total / 1024, 1), tail=_tail(P["log"], 4))


def probe_cleanup(name):
    """C1: remove a probe run's folder and config (no checkpoints are kept)."""
    P = _run_paths(name)
    subprocess.run(["pkill", "-f", f"run.py {P['cfg']}"])
    shutil.rmtree(P["run_dir"], ignore_errors=True)
    _out(ok=True)


def _running(name):
    return [l for l in _pg(f"run.py {C}/{name}.yaml") if VENV_PY in l]


def start(name):
    P = _run_paths(name)
    if _running(name):
        return _out(ok=True, note="SKIPPED: already training")
    if not os.path.exists(TOKEN_FILE):
        return _out(ok=False, error=f"MISSING {TOKEN_FILE} (HF token)")
    env = {**os.environ, "HF_TOKEN": open(TOKEN_FILE).read().strip(), "HF_HOME": f"{C}/hf_cache",
           "HF_HUB_DISABLE_XET": "1",            # Xet CDN answered 429 Too Many Requests on shared Colab IPs; plain HTTPS download
           "HF_HUB_DOWNLOAD_TIMEOUT": "60", "HF_HUB_ETAG_TIMEOUT": "60"}
    env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    if os.path.exists(P["log"]):
        os.replace(P["log"], P["log"] + f".{int(time.time())}")
    p = subprocess.Popen([VENV_PY, "-u", "run.py", P["cfg"]], cwd=TOOLKIT, stdout=open(P["log"], "w"),
                         stderr=subprocess.STDOUT, env=env, start_new_session=True, stdin=subprocess.DEVNULL)
    probe_start(name)
    time.sleep(20)
    if p.poll() is not None:
        return _out(ok=False, error="died during startup", tail=_tail(P["log"], 20))
    _out(ok=True, pid=p.pid)


# Memory probe (A5): samples nvidia-smi every 5 s while training runs and keeps the PEAK of the current training process, so
# status shows the real peak instead of a 2-minute snapshot. A new training process (restart, new OOM level) resets it.
_PROBE = r"""
import json, os, re, subprocess, sys, time
cfg, out = sys.argv[1], sys.argv[2]
# phases (from the tqdm step counter in the training log): pre = model load, text-encoder caching, step-0 sample, first step;
# train = steps 1..N-1 (what the settings probe judges); post = step N onward (final sample render, save)
log = os.path.join(os.path.dirname(cfg), "train_" + os.path.basename(cfg)[:-5] + ".log")
st = {"peak_mb": 0, "total_mb": 0, "pid": 0, "samples": 0, "peak_pre_mb": 0, "peak_train_mb": 0, "peak_post_mb": 0, "train_samples": 0}
def phase():
    try:
        with open(log, "rb") as f:
            f.seek(0, 2); f.seek(max(0, f.tell() - 8192))
            m = re.findall(r"(\d+)/(\d+) \[", f.read().decode("utf-8", "replace").replace("\r", "\n"))
    except Exception:
        return "pre"
    if not m:
        return "pre"
    k, n = int(m[-1][0]), int(m[-1][1])
    return "pre" if k < 1 else ("train" if k < n else "post")
try:
    st.update(json.load(open(out)))
except Exception:
    pass
while True:
    r = subprocess.run(["pgrep", "-af", "run.py " + cfg], capture_output=True, text=True)
    pids = [l.split()[0] for l in r.stdout.splitlines() if l and "pgrep" not in l and "venv/bin/python" in l]
    pid = int(pids[0]) if pids else 0
    if pid and pid != st["pid"]:
        st.update(pid=pid, peak_mb=0, samples=0, peak_pre_mb=0, peak_train_mb=0, peak_post_mb=0, train_samples=0)   # new process -> new peaks
    if pid:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True).stdout.strip().splitlines()
        try:
            used, total = [int(x) for x in q[0].split(",")]
            ph = phase()
            st.update(peak_mb=max(st["peak_mb"], used), total_mb=total, samples=st["samples"] + 1)
            st["peak_%s_mb" % ph] = max(st["peak_%s_mb" % ph], used)
            if ph == "train":
                st["train_samples"] += 1
        except Exception:
            pass
    st["updated"] = time.time()
    json.dump(st, open(out + ".tmp", "w")); os.replace(out + ".tmp", out)
    time.sleep(3)
"""


def probe_start(name):
    """Start the VRAM peak sampler once (idempotent). Output: /content/<name>.vram.json"""
    P = _run_paths(name)
    if not _pg(f"vram_probe.py {P['cfg']}"):
        open(f"{C}/vram_probe.py", "w").write(_PROBE)
        subprocess.Popen(["python3", f"{C}/vram_probe.py", P["cfg"], f"{C}/{name}.vram.json"], stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True, stdin=subprocess.DEVNULL)
    return True


def stop(name):
    subprocess.run(["pkill", "-f", f"run.py {C}/{name}.yaml"])
    time.sleep(5)
    _out(ok=True, running=bool(_running(name)))


def status(name, steps):
    P = _run_paths(name)
    txt = open(P["log"], errors="replace").read().replace("\r", "\n") if os.path.exists(P["log"]) else ""
    prog = re.findall(r"(\d+)/%d \[" % steps, txt)
    loss = re.findall(r"loss: ([0-9.]+e[+-]\d+|[0-9.]+)", txt)
    oom = bool(re.search(r"out of memory|OutOfMemoryError|OOM", txt))
    ck = sorted(glob.glob(f"{P['run_dir']}/*.safetensors"))
    final = [f for f in ck if not re.search(r"_\d{6,}\.safetensors$", f)]
    q = _sh("nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits").stdout.strip()
    used, total, util = ([int(x) for x in q.split(",")] + [0, 0, 0])[:3] if q else (0, 0, 0)
    files = [os.path.relpath(f, P["run_dir"]) for f in ck + glob.glob(f"{P['run_dir']}/samples/*") +
             glob.glob(f"{P['run_dir']}/optimizer.pt")]
    try:
        peak = json.load(open(f"{C}/{name}.vram.json")).get("peak_mb", 0)
    except Exception:
        peak = 0
    _out(vram_peak_gb=round(peak / 1024, 1), running=bool(_running(name)), step=int(prog[-1]) if prog else 0, steps=steps, loss=loss[-1] if loss else "",
         oom=oom, final=bool(final), level=int(open(P["level"]).read()) if os.path.exists(P["level"]) else -1,
         vram_used_gb=round(used / 1024, 1), vram_total_gb=round(total / 1024), util=util, ckpts=len(ck),
         files={f: os.path.getsize(os.path.join(P["run_dir"], f)) for f in files},
         opt_mtime=int(os.path.getmtime(f"{P['run_dir']}/optimizer.pt")) if os.path.exists(f"{P['run_dir']}/optimizer.pt") else 0,
         tail=_tail(P["log"], 4))


# ------------------------------------------------------------------ optional Drive copy (only if you ran `colab drivemount`)
DRIVE_ROOT = f"{C}/drive/MyDrive/" + PROJECT.get("drive_folder", "lora/training")
DRIVE_STATE = f"{C}/drive_sync.json"
_LOOP = r"""
import glob, json, os, shutil, sys, time
run_dir, dst, state = sys.argv[1], sys.argv[2], sys.argv[3]
st = {"mounted": False, "copied": 0, "last": "", "error": "", "done": {}}
if os.path.exists(state):
    try:
        st.update(json.load(open(state)))
        st.setdefault("done", {})
    except Exception:
        pass
# "done" remembers (size, mtime) of each SOURCE file already copied. Drive does not keep exact timestamps, so comparing
# against the copy's mtime re-copied everything every minute (bug seen 2026-12-01).
while True:
    st["mounted"] = os.path.isdir("/content/drive/MyDrive")
    if st["mounted"]:
        try:
            for src in glob.glob(run_dir + "/*.safetensors") + glob.glob(run_dir + "/samples/*") + glob.glob(run_dir + "/optimizer.pt"):
                rel = os.path.relpath(src, run_dir)
                sig = [os.path.getsize(src), int(os.path.getmtime(src))]
                d = os.path.join(dst, rel)
                if st["done"].get(rel) == sig and os.path.exists(d):
                    continue
                # never adopt the unnumbered final checkpoint by size: every run's final has the same size (2026-12-02: the
                # step-4000 final was skipped because run 1's step-3000 final was already on Drive)
                final_name = os.path.basename(run_dir) + ".safetensors"
                if rel != final_name and not st["done"].get(rel) and os.path.exists(d) and os.path.getsize(d) == sig[0]:
                    st["done"][rel] = sig; continue           # copied by an older copier: adopt it
                if time.time() - os.path.getmtime(src) < 60:  # still being written
                    continue
                os.makedirs(os.path.dirname(d), exist_ok=True)
                shutil.copyfile(src, d + ".part"); os.replace(d + ".part", d)
                st["done"][rel] = sig; st["copied"] += 1; st["last"] = rel
            st["error"] = ""
        except Exception as e:
            st["error"] = str(e)[:200]
    json.dump(st, open(state, "w"))
    time.sleep(60)
"""


def drive_sync_start(name):
    """Start the background Drive copier once (idempotent). It idles until Drive is mounted, so mounting later works too."""
    P = _run_paths(name)
    if _pg(f"drive_loop.py {P['run_dir']}"):
        return drive_status(name)
    open(f"{C}/drive_loop.py", "w").write(_LOOP)
    subprocess.Popen(["python3", f"{C}/drive_loop.py", P["run_dir"], f"{DRIVE_ROOT}/{name}", DRIVE_STATE],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True,
                     stdin=subprocess.DEVNULL)
    time.sleep(2)
    drive_status(name)


def drive_sync_restart(name):
    """Replace a running copier with the current code (keeps its record of copied files). Training is not touched."""
    subprocess.run(["pkill", "-f", "drive_loop.py"])
    time.sleep(2)
    drive_sync_start(name)


def drive_status(name):
    st = json.load(open(DRIVE_STATE)) if os.path.exists(DRIVE_STATE) else {}
    running = bool(_pg(f"drive_loop.py {_run_paths(name)['run_dir']}"))
    _out(loop=running, mounted=os.path.isdir(f"{C}/drive/MyDrive"), copied=st.get("copied", 0), last=st.get("last", ""),
         error=st.get("error", ""), dst=f"{DRIVE_ROOT}/{name}")


def drive_files(name):
    d = f"{DRIVE_ROOT}/{name}"
    files = {os.path.relpath(f, d): os.path.getsize(f) for f in glob.glob(d + "/**/*", recursive=True) if os.path.isfile(f)}
    _out(dst=d, files=files)


# ------------------------------------------------------------------ Hub upload (C4, C8): the VM writes the run straight to a private HF repo
HUB_STATE = f"{C}/hub_sync.json"
_HUB_LOOP = r"""
import glob, hashlib, json, os, subprocess, sys, time
run_dir, name, repo, state, tokfile = sys.argv[1:6]
steps = int(sys.argv[6]) if len(sys.argv) > 6 and sys.argv[6] else 0
prefix = sys.argv[7].strip("/") if len(sys.argv) > 7 else ""
base = (prefix + "/" if prefix else "") + name
vm_dir = os.path.dirname(tokfile)
os.environ["HF_HUB_DISABLE_XET"] = "1"
t_start = time.time()
META_EVERY = 300      # status.json + train.log at most every 5 minutes while training (one commit with the rest), at once after the final
st = {"uploaded": 0, "last": "", "error": "", "pending": 0, "done": {}, "repo": repo, "meta_sig": "", "meta_at": 0}
if os.path.exists(state):
    try:
        st.update(json.load(open(state)))
    except Exception:
        pass
tok = open(tokfile).read().strip() if os.path.exists(tokfile) else None
api = None
have = None   # sizes already on the Hub (a resumed run does not re-upload what is there with the same size)
def save():
    st["updated"] = time.time()
    json.dump(st, open(state + ".tmp", "w")); os.replace(state + ".tmp", state)
def meta():
    # status = vm_job.status() (step, loss, running, checkpoint list), log = the last 3000 lines of the training log
    stt = {}
    if steps:
        r = subprocess.run([sys.executable, os.path.join(vm_dir, "vm_job.py"), "status", json.dumps({"name": name, "steps": steps})],
                           capture_output=True, text=True)
        for l in r.stdout.splitlines():
            if l.startswith("@@JSON "):
                stt = json.loads(l[7:])
    lg = os.path.join(vm_dir, "train_" + name + ".log")
    lines = open(lg, errors="replace").read().replace("\r", "\n").splitlines()[-3000:] if os.path.exists(lg) else []
    sig = hashlib.sha1((json.dumps({k: stt.get(k) for k in ("step", "running", "final", "ckpts", "loss", "oom")}) + "\n".join(lines[-40:])).encode()).hexdigest()
    return stt, "\n".join(lines) + "\n", sig
while True:
    try:
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=tok)
            api.create_repo(repo, private=True, exist_ok=True)
            if api.repo_info(repo).private is False:
                raise RuntimeError(repo + " is PUBLIC: not uploading")
        if have is None:
            have = {}
            try:
                for e in api.list_repo_tree(repo, path_in_repo=base, recursive=True):
                    if getattr(e, "size", None) is not None:
                        have[e.path] = e.size
            except Exception:
                pass
        todo = []
        for src in (sorted(glob.glob(run_dir + "/*.safetensors")) + glob.glob(run_dir + "/optimizer.pt") + sorted(glob.glob(run_dir + "/samples/*"))):
            rel = os.path.relpath(src, run_dir).replace(os.sep, "/")
            sig = [os.path.getsize(src), int(os.path.getmtime(src))]
            if st["done"].get(rel) == sig:
                continue
            if rel != name + ".safetensors" and rel != "optimizer.pt" and have.get(f"{base}/{rel}") == sig[0]:
                st["done"][rel] = sig; continue          # numbered checkpoints/samples already on the Hub with the same size: never re-sent
            if rel == "optimizer.pt" and sig[1] < t_start - 60 and not st["done"].get(rel):
                st["done"][rel] = sig; continue          # the one resumed from the Hub/Drive/PC, not written by this run
            todo.append((src, rel, sig))
        # a file goes up once it has been still for 60 s (optimizer.pt with its checkpoint)
        st["pending"] = len(todo)                 # counts files still being written too, so "pending 0" really means all uploaded
        ready = [t for t in todo if time.time() - os.path.getmtime(t[0]) >= 60]
        final_here = os.path.exists(run_dir + "/" + name + ".safetensors")
        ops = [(src, f"{base}/{rel}") for src, rel, sig in ready]
        if steps and any(rel == name + ".safetensors" for _, rel, _ in ready):
            # the unnumbered final is also stored as <name>_<steps>.safetensors (resume/eval pick by number); same bytes = no extra space
            numbered = f"{name}_{steps:09d}.safetensors"
            if not os.path.exists(run_dir + "/" + numbered) and have.get(f"{base}/{numbered}") is None:
                ops.append((run_dir + "/" + name + ".safetensors", f"{base}/{numbered}"))
        stt, logtxt, msig = meta()
        meta_due = msig != st.get("meta_sig") and (final_here or time.time() - st.get("meta_at", 0) >= META_EVERY)
        if final_here and msig != st.get("meta_sig"):
            st["pending"] += 1                    # status/log of the finished run still has to go up
        if meta_due or ops:
            from huggingface_hub import CommitOperationAdd
            cops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=src) for src, dst in ops]
            if meta_due:
                cops.append(CommitOperationAdd(path_in_repo=f"{base}/status.json", path_or_fileobj=json.dumps(stt, indent=1).encode()))
                cops.append(CommitOperationAdd(path_in_repo=f"{base}/train.log", path_or_fileobj=logtxt.encode()))
            api.create_commit(repo_id=repo, operations=cops, commit_message=f"{name}: {len(ready)} file(s)" + (" + status/log" if meta_due else ""))
            for src, rel, sig in ready:
                st["done"][rel] = sig
            st["uploaded"] += len(ready); st["pending"] -= len(ready)
            if ready:
                st["last"] = ready[-1][1]
            if meta_due:
                st["meta_sig"], st["meta_at"] = msig, time.time()
                if final_here:
                    st["pending"] -= 1
        st["error"] = ""
    except Exception as e:
        st["error"] = ("STORE FAIL " + repo + ": " + type(e).__name__ + ": " + str(e))[:220]
        api = None
    save()
    time.sleep(60)
"""


def hub_sync_start(name, repo, steps=None, prefix=""):
    """C4/C8: start the background Hub uploader once (idempotent). Each new checkpoint, optimizer.pt and sample goes to
    <repo>/<prefix>/<name>/<file> once it has been still for 60 s, together with status.json + train.log, in one commit per cycle
    (private repo, token from the VM). The unnumbered final is also stored under its step number (steps). Runs in the AI Toolkit venv."""
    P = _run_paths(name)
    if not os.path.exists(TOKEN_FILE):
        return _out(ok=False, error=f"MISSING {TOKEN_FILE} (HF token)")
    if not _pg(f"hub_loop.py {P['run_dir']}"):
        open(f"{C}/hub_loop.py", "w").write(_HUB_LOOP)
        subprocess.Popen([VENV_PY if os.path.exists(VENV_PY) else "python3", f"{C}/hub_loop.py", P["run_dir"], name, repo, HUB_STATE,
                          TOKEN_FILE, str(int(steps or 0)), prefix or ""],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, stdin=subprocess.DEVNULL)
        time.sleep(2)
    hub_status(name)


def hub_status(name):
    st = json.load(open(HUB_STATE)) if os.path.exists(HUB_STATE) else {}
    _out(ok=True, loop=bool(_pg(f"hub_loop.py {_run_paths(name)['run_dir']}")), uploaded=st.get("uploaded", 0), last=st.get("last", ""),
         pending=st.get("pending", 0), error=st.get("error", ""), repo=st.get("repo", ""), updated=st.get("updated", 0))


def smoke_fake_run(name):
    """Smoke test only: fake checkpoint + sample in the run folder, backdated so the copier takes them at once."""
    P = _run_paths(name)
    os.makedirs(P["run_dir"] + "/samples", exist_ok=True)
    for f, n in ((f"{P['run_dir']}/{name}_000000250.safetensors", 2 << 20), (f"{P['run_dir']}/samples/s_000000250_0.jpg", 50_000)):
        open(f, "wb").write(os.urandom(n)); os.utime(f, (time.time() - 120, time.time() - 120))
    _out(ok=True)


def smoke_drive_cleanup(name):
    d = f"{DRIVE_ROOT}/{name}"
    shutil.rmtree(d, ignore_errors=True)
    _out(ok=not os.path.exists(d))


# ------------------------------------------------------------------ LoRA merge for eval profiles (Z-Image Turbo + DistillPatch)
# An eval profile can add a second LoRA (e.g. DiffSynth-Studio/Z-Image-Turbo-DistillPatch on Z-Image Turbo). AI Toolkit's sampler takes
# ONE lora file, so the two are summed into one: concatenating the low-rank factors is exact (B1 A1 + B2 A2 = [B1 B2] [A1; A2]),
# the result has rank r1 + r2. UNVERIFIED on a GPU: key names of the real files are assumed (see _lora_parts).
_LORA_A = re.compile(r"^(?P<m>.+)\.(?P<n>lora_A|lora_down)(?P<d>\.default)?\.weight$")
_LORA_B = re.compile(r"^(?P<m>.+)\.(?P<n>lora_B|lora_up)(?P<d>\.default)?\.weight$")
_LORA_PREFIXES = ("diffusion_model.", "transformer.", "base_model.model.")


def _lora_parts(sd):
    """{module path without prefix: {"A": array, "B": array, "alpha": float}} and the key style of the file
    {prefix, a, b, d (".default" or ""), alpha (bool)}. Raises ValueError on keys that are not plain linear LoRA."""
    mods, style = {}, {"prefix": None, "a": "lora_A", "b": "lora_B", "d": "", "alpha": False}
    for k, v in sd.items():
        ma, mb = _LORA_A.match(k), _LORA_B.match(k)
        mt = ma or mb
        if mt:
            m, pre = mt["m"], ""
            for p in _LORA_PREFIXES:
                if m.startswith(p):
                    pre, m = p, m[len(p):]
                    break
            if style["prefix"] is None:
                style.update(prefix=pre, d=mt["d"] or "")
            style["a" if ma else "b"] = mt["n"]
            if v.ndim != 2:
                raise ValueError(f"{k}: only plain linear LoRA can be merged (shape {tuple(v.shape)})")
            mods.setdefault(m, {})["A" if ma else "B"] = v
        elif k.endswith(".alpha"):
            m = k[:-len(".alpha")]
            for p in _LORA_PREFIXES:
                if m.startswith(p):
                    m = m[len(p):]
                    break
            style["alpha"] = True
            mods.setdefault(m, {})["alpha"] = float(v.reshape(-1)[0])
        else:
            raise ValueError(f"unsupported LoRA key {k!r} (not lora_A/lora_B/lora_down/lora_up/alpha)")
    bad = [m for m, d in mods.items() if "A" not in d or "B" not in d]
    if bad:
        raise ValueError(f"LoRA modules without both factors: {bad[:3]}")
    if style["prefix"] is None:
        style["prefix"] = ""
    return mods, style


def merge_lora_dicts(main, patch, patch_scale=1.0):
    """Sum of two LoRAs as one (numpy dicts name -> array). Output keys follow `main`'s naming. Returns (dict, rank)."""
    import numpy as np
    M, style = _lora_parts(main)
    Pt, _ = _lora_parts(patch)
    rM = max(d["A"].shape[0] for d in M.values())
    rP = max(d["A"].shape[0] for d in Pt.values())
    R = rM + rP
    dt = next(iter(M.values()))["A"].dtype
    out = {}
    for mod in sorted(set(M) | set(Pt)):
        ref = M.get(mod) or Pt.get(mod)
        n_in, n_out = ref["A"].shape[1], ref["B"].shape[0]
        for src in (M.get(mod), Pt.get(mod)):
            if src is not None and (src["A"].shape[1] != n_in or src["B"].shape[0] != n_out):
                raise ValueError(f"module {mod}: shapes differ between the two LoRAs")
        A = np.zeros((R, n_in), dtype=np.float32); B = np.zeros((n_out, R), dtype=np.float32)
        for src, off, mult in ((M.get(mod), 0, 1.0), (Pt.get(mod), rM, patch_scale)):
            if src is None:
                continue
            r = src["A"].shape[0]
            scale = (src["alpha"] / r if "alpha" in src else 1.0) * mult
            A[off:off + r] = src["A"].astype(np.float32); B[:, off:off + r] = src["B"].astype(np.float32) * scale
        pre = style["prefix"] + mod
        out[f"{pre}.{style['a']}{style['d']}.weight"] = A.astype(dt)
        out[f"{pre}.{style['b']}{style['d']}.weight"] = B.astype(dt)
        if style["alpha"]:
            out[f"{pre}.alpha"] = np.array(float(R), dtype=np.float32)   # scale alpha/R = 1: the factors already carry theirs
    return out, R


def merge_loras(main_path, patch_path, out_path, patch_scale=1.0):
    """Files in, file out (atomic). Returns the rank of the merged LoRA. Needs numpy + safetensors (in the AI Toolkit venv)."""
    from safetensors.numpy import load_file, save_file
    out, R = merge_lora_dicts(load_file(main_path), load_file(patch_path), patch_scale)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    save_file(out, out_path + ".part", metadata={"merged_from": os.path.basename(main_path) + " + " + os.path.basename(patch_path),
                                                 "patch_scale": str(patch_scale)})
    os.replace(out_path + ".part", out_path)
    return R


def prepare_profile_loras(cfg, log=print):
    """Called by the eval drivers when the profile has `extra_lora` {repo, file, scale}: downloads the patch LoRA (HF cache,
    token from the environment) and writes <out_dir>/_merged/<slug>.safetensors for every candidate. Returns the candidates with
    path = merged file, rank = merged rank, source = the original checkpoint. Raises on any problem (the driver then fails the
    profile with the message; results of other profiles are untouched)."""
    from huggingface_hub import hf_hub_download
    x = cfg["extra_lora"]
    patch = hf_hub_download(x["repo"], x["file"])
    log(f"extra LoRA {x['repo']}/{x['file']} -> {patch}")
    cands = []
    for c in cfg["candidates"]:
        dst = os.path.join(cfg["out_dir"], "_merged", c["slug"] + ".safetensors")
        if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(c["path"]):
            R = merge_loras(c["path"], patch, dst, float(x.get("scale", 1.0)))
        else:
            from safetensors import safe_open
            with safe_open(dst, "np") as f:
                R = next(f.get_tensor(k).shape[0] for k in f.keys() if "lora_A" in k or "lora_down" in k)
        log(f"  {c['slug']}: merged with the patch -> rank {R}")
        cands.append(dict(c, path=dst, rank=R, source=c["path"]))
    return cands


# ------------------------------------------------------------------ Turbo eval after training
# Krea 2 Turbo reference images with AI Toolkit's own sampler (diffusers at the pinned commit has no Krea 2 pipeline).
# One run.py per checkpoint: Turbo base + pretrained_lora_path, lr 0, samples rendered at step 0, then the process is killed.
EVAL_DIR = f"{C}/eval_turbo"
_EVAL_DRIVER = r"""
import glob, json, os, re, subprocess, sys, time, yaml
from PIL import Image, ImageDraw, ImageFont
CFG = json.load(open(sys.argv[1])); E = json.load(open(CFG["prompts"])); OUT = CFG["out_dir"]; P = E["prompts"]
if CFG.get("extra_lora"):   # eval profile with a second LoRA (Z-Image Turbo + DistillPatch): merged into one file per checkpoint first
    sys.path.insert(0, CFG["vm_dir"])
    try:
        import vm_job
        CFG["candidates"] = vm_job.prepare_profile_loras(CFG, lambda m: print(m, flush=True))
    except Exception as e:
        os.makedirs(OUT, exist_ok=True)
        json.dump({"phase": "failed", "error": "profile LoRA merge failed: " + type(e).__name__ + ": " + str(e)[:300], "done": 0, "total": 0},
                  open(OUT + "/progress.json", "w"))
        print("FATAL profile LoRA merge failed: " + type(e).__name__ + ": " + str(e)[:400], flush=True); sys.exit(1)
# scenes (tier quick/full, written by eval_start): subset + size per scene; IDX = scene number in the prompts file (NN.jpg)
SC = CFG.get("scenes") or [{"i": i, "w": p["w"], "h": p["h"]} for i, p in enumerate(P)]
IDX = [s["i"] for s in SC]; P = [dict(P[s["i"]], w=s["w"], h=s["h"]) for s in SC]
DUMMY = OUT + "/_dummy"; os.makedirs(DUMMY, exist_ok=True)
if not os.path.exists(DUMMY + "/d.png"):
    Image.new("RGB", (1024, 1024), (40, 40, 40)).save(DUMMY + "/d.png"); open(DUMMY + "/d.txt", "w").write("a grey square")
def prog(**k):
    k["time"] = time.strftime("%H:%M:%S"); json.dump(k, open(OUT + "/progress.json", "w")); print(json.dumps(k), flush=True)
done = 0; total = len(CFG["candidates"]) * len(P)
for ci, c in enumerate(CFG["candidates"]):
    d = f"{OUT}/{c['slug']}"
    if len(glob.glob(d + "/*.jpg")) >= len(P):
        done += len(P); continue
    name = "ev_" + c["slug"]
    samples = [{"prompt": p["prompt"], "width": p["w"], "height": p["h"], "seed": E["seed"], "network_multiplier": E["multiplier"]} for p in P]
    cfg = {"job": "extension", "config": {"name": name, "process": [{
        "type": "sd_trainer", "training_folder": OUT + "/_runs", "device": "cuda:0",
        "network": {"type": "lora", "linear": c.get("rank", 32), "linear_alpha": c.get("rank", 32), "pretrained_lora_path": c["path"]},
        "save": {"dtype": "float16", "save_every": 10**6},
        "datasets": [{"folder_path": DUMMY, "caption_ext": "txt", "cache_latents_to_disk": True, "resolution": [1024]}],
        "train": {"batch_size": 1, "steps": 1, "lr": 0.0, "optimizer": "adamw8bit", "dtype": "bf16", "train_unet": True,
                  "train_text_encoder": False, "gradient_checkpointing": True, "noise_scheduler": "flowmatch", "cache_text_embeddings": True},
        "model": {"name_or_path": CFG["eval_repo"], "arch": CFG["arch"], "quantize": CFG["quantize"], "quantize_te": CFG["quantize"],
                  "low_vram": False, **({"qtype": "qfloat8", "qtype_te": "qfloat8"} if CFG["quantize"] else {})},
        "sample": {"sampler": "flowmatch", "sample_every": 10**6, "width": 1024, "height": 1024, "neg": "", "seed": E["seed"],
                   "walk_seed": False, "guidance_scale": CFG["eval_guidance"], "sample_steps": CFG["eval_steps"], "samples": samples},
    }]}, "meta": {"name": "[name]", "version": "1.0"}}
    cp = f"{OUT}/{name}.yaml"; yaml.safe_dump(cfg, open(cp, "w"), sort_keys=False)
    sdir = f"{OUT}/_runs/{name}/samples"
    for old in glob.glob(sdir + "/*"): os.remove(old)
    log = f"{OUT}/{name}.log"
    p = subprocess.Popen([CFG["venv_py"], "-u", "run.py", cp], cwd=CFG["toolkit"], stdout=open(log, "w"), stderr=subprocess.STDOUT,
                         start_new_session=True)
    t0 = last_t = time.time(); last_n = -1; err = None
    while True:
        n = len(glob.glob(sdir + "/*.*"))
        if n != last_n: last_n, last_t = n, time.time()
        prog(phase=f"{c['label']} ({ci + 1}/{len(CFG['candidates'])})", done=done + n, total=total)
        if n >= len(P): time.sleep(5); break
        if p.poll() is not None: err = "died: " + " | ".join(open(log, errors="replace").read().splitlines()[-4:])[:400]; break
        if time.time() - last_t > 25 * 60: err = "stalled 25 min"; break
        time.sleep(15)
    subprocess.run(["pkill", "-f", "run.py " + cp])
    os.makedirs(d, exist_ok=True)
    imgs = sorted(glob.glob(sdir + "/*.*"), key=lambda f: int(re.search(r"_(\d+)\.\w+$", f).group(1)))
    for i, f in enumerate(imgs[:len(P)]):
        Image.open(f).convert("RGB").save(f"{d}/{IDX[i]:02d}.jpg", quality=95)
    done += len(P)
    if err: print(f"{c['label']}: {err}", flush=True); open(f"{OUT}/errors.txt", "a").write(f"{c['label']}: {err}\n")
# grids: one sheet per prompt (columns = checkpoints) and one overview (rows = prompts, columns = checkpoints)
def font(sz):
    for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if os.path.exists(f): return ImageFont.truetype(f, sz)
    return ImageFont.load_default()
cands = CFG["candidates"]; f1, f2 = font(22), font(16)
for k, pr in enumerate(P):
    i = IDX[k]
    ims = [Image.open(f"{OUT}/{c['slug']}/{i:02d}.jpg") if os.path.exists(f"{OUT}/{c['slug']}/{i:02d}.jpg") else None for c in cands]
    W = 760; H = int(W * pr["h"] / pr["w"])
    sheet = Image.new("RGB", (W * len(cands), H + 70), (20, 20, 20)); dr = ImageDraw.Draw(sheet)
    dr.text((8, 6), f"{i:02d} {pr['label']} | {pr.get('style', '')} | {CFG['eval_label']}, LoRA {E['multiplier']}", fill=(255, 220, 90), font=f1)
    for j, (c, im) in enumerate(zip(cands, ims)):
        dr.text((j * W + 8, 38), c["label"], fill=(230, 230, 230), font=f2)
        if im: im = im.resize((W - 6, H - 6)); sheet.paste(im, (j * W + 3, 70 + 3))
    sheet.save(f"{OUT}/turbo_{i:02d}_{re.sub(r'[^a-z0-9]+', '_', pr['label'].lower())[:30]}.jpg", quality=86)
prog(phase="done", done=done, total=total)
"""


# Two-tier eval (C2). quick: the most telling scenes at a smaller size, for SCREENING many (8+) checkpoints; full: every scene
# at its own size, for the final pick. Both use the model's eval_steps: cutting steps (old quick = 20) softened fine detail and
# pointed at the wrong MOSS checkpoint on 2026-12-03 (1500/2750 looked best at 20 steps/768 px, 3000 won at full).
# The quick list lives in the prompts file ("quick": {"labels": [...], "size": 768}); without it: the first 8 scenes.
# A "steps" key there is ignored unless it is an explicit override (`"steps_override": N`).
QUICK_DEFAULT = {"labels": None, "size": 768, "steps_override": None}


def eval_scenes(E, tier="full", eval_steps=8):
    """Prompts JSON (dict) + tier -> (scenes [{i, w, h}], steps, label suffix). Raises KeyError on an unknown quick label."""
    P = E["prompts"]
    if tier == "full":
        return [{"i": i, "w": p["w"], "h": p["h"]} for i, p in enumerate(P)], eval_steps, ""
    if tier != "quick":
        raise ValueError(f"unknown eval tier {tier!r} (quick or full)")
    q = {**QUICK_DEFAULT, **(E.get("quick") or {})}
    if q["labels"]:
        by = {p["label"]: i for i, p in enumerate(P)}
        missing = [l for l in q["labels"] if l not in by]
        if missing:
            raise KeyError(f"MISSING quick scene labels in the prompts file: {missing}")
        idx = sorted(by[l] for l in q["labels"])
    else:
        idx = list(range(min(8, len(P))))
    scenes = []
    for i in idx:
        w, h = P[i]["w"], P[i]["h"]
        s = q["size"] / min(w, h) if q["size"] else 1.0
        scenes.append({"i": i, "w": int(round(w * s / 32)) * 32, "h": int(round(h * s / 32)) * 32})
    steps = min(int(q["steps_override"]), int(eval_steps)) if q.get("steps_override") else eval_steps
    return scenes, steps, f" | quick: {q['size']} px, {len(scenes)} scenes"


def eval_stop():
    """Stop ONLY the eval's own processes (driver + the AI Toolkit run.py it started per checkpoint); the VM, the env and the
    checkpoints stay. Safe to run twice."""
    for pat in ("eval_driver.py", "eval_fast.py", f"run.py {OUT}/ev_"):
        subprocess.run(["pkill", "-f", pat])
    time.sleep(3)
    _out(ok=True, running=bool(eval_running()))


def eval_running():
    return _pg("eval_driver.py") + _pg("eval_fast.py")


def eval_start(name, every=500, first=1500, model=None, steps=None, final=True, driver="toolkit", tier="full", batch=2, profile=None):
    """Turbo reference images for checkpoints (every `every` steps from `first`, plus the final). Own process; safe to rerun.
    driver: toolkit = one AI Toolkit run.py per checkpoint (tested); fast = eval_fast.py, model loaded once (UNVERIFIED).
    tier: full = all scenes at full size/steps -> eval_turbo/; quick = quick scenes, smaller, fewer steps -> eval_turbo/quick/.
    profile: a named entry of the model's `eval_profiles` in models.json (own eval_repo / steps / guidance, optional extra_lora merged
    into every checkpoint); its output goes to eval_turbo/<out_subdir>/ so it never mixes with the default sheets."""
    import glob, json, re
    if driver not in ("toolkit", "fast"):
        return _out(ok=False, error=f"unknown eval driver {driver!r} (toolkit or fast)")
    if eval_running():
        return _out(ok=True, note="SKIPPED: eval already running")
    run_dir = _run_paths(name)["run_dir"]
    cands = []
    for f in sorted(glob.glob(f"{run_dir}/{name}_*.safetensors")):
        m = re.search(r"_(\d+)\.safetensors$", f)
        if m and ((steps is not None and int(m.group(1)) in steps) or
                  (steps is None and int(m.group(1)) >= first and int(m.group(1)) % every == 0)):
            cands.append({"label": f"step {int(m.group(1))}", "slug": f"s{int(m.group(1)):05d}", "path": f})
    if final and os.path.exists(f"{run_dir}/{name}.safetensors"):
        cands.append({"label": "final", "slug": "final", "path": f"{run_dir}/{name}.safetensors"})
    if not cands:
        return _out(ok=False, error=f"MISSING checkpoints in {run_dir}")
    prompts = f"{C}/eval_prompts.json"
    if not os.path.exists(prompts):
        return _out(ok=False, error=f"MISSING {prompts}")
    txt = open(prompts, encoding="utf-8").read()
    if "{trigger}" in txt:   # the prompts file is re-uploaded on every run, so substituting in place is safe
        open(prompts, "w", encoding="utf-8").write(txt.replace("{trigger}", CAP_TRIGGER))
    level = int(open(_run_paths(name)["level"]).read()) if os.path.exists(_run_paths(name)["level"]) else 0
    if model is None:   # the model this run was trained with
        mf = _run_paths(name)["level"] + ".model"
        model = open(mf).read().strip() if os.path.exists(mf) else "krea2"
    M = model_cfg(model)
    prof = {}
    if profile:
        prof = (M.get("eval_profiles") or {}).get(profile)
        if not prof:
            return _out(ok=False, error=f"unknown eval profile {profile!r} for model {model} (have: {sorted(M.get('eval_profiles') or {})})")
        M = {**M, **{k: v for k, v in prof.items() if k.startswith("eval_")}}
    scenes, ev_steps, suffix = None, M["eval_steps"], ""   # full: no scene list in the config = every scene, as before
    if tier != "full":
        try:
            scenes, ev_steps, suffix = eval_scenes(json.load(open(prompts)), tier, M["eval_steps"])
        except (KeyError, ValueError) as e:
            return _out(ok=False, error=str(e))
    base_dir = f"{EVAL_DIR}/{prof.get('out_subdir', profile)}" if profile else EVAL_DIR
    out_dir = base_dir if tier == "full" else f"{base_dir}/quick"
    os.makedirs(out_dir, exist_ok=True)
    script = f"{C}/eval_driver.py" if driver == "toolkit" else f"{C}/eval_fast.py"
    if driver == "fast" and not os.path.exists(script):
        return _out(ok=False, error=f"MISSING {script} (cc_train.py uploads cli/eval_fast.py for --eval-driver fast)")
    cfg = {"prompts": prompts, "out_dir": out_dir, "candidates": cands, "venv_py": VENV_PY, "toolkit": TOOLKIT,
           "quantize": LEVELS[level]["quantize"], "arch": M["arch"], "eval_repo": M["eval_repo"],
           "eval_label": M["eval_label"] + suffix, "eval_steps": ev_steps, "eval_guidance": M["eval_guidance"],
           "scenes": scenes, "tier": tier, "driver": driver, "batch": max(1, int(batch)),
           "profile": profile, "extra_lora": prof.get("extra_lora"), "vm_dir": C}
    json.dump(cfg, open(f"{out_dir}/config.json", "w"), indent=1)
    if driver == "toolkit":
        open(script, "w").write(_EVAL_DRIVER)
    env = {**os.environ, "HF_TOKEN": open(TOKEN_FILE).read().strip(), "HF_HOME": f"{C}/hf_cache",
           "HF_HUB_DISABLE_XET": "1",            # Xet CDN answered 429 Too Many Requests on shared Colab IPs; plain HTTPS download
           "HF_HUB_DOWNLOAD_TIMEOUT": "60", "HF_HUB_ETAG_TIMEOUT": "60"}
    env.pop("HF_HUB_ENABLE_HF_TRANSFER", None)
    open(f"{EVAL_DIR}/active.json", "w").write(json.dumps({"out_dir": out_dir, "driver": driver, "tier": tier, "profile": profile}))
    p = subprocess.Popen([VENV_PY, "-u", script, f"{out_dir}/config.json"], cwd=C,
                         stdout=open(f"{C}/eval_turbo.log", "w"), stderr=subprocess.STDOUT, env=env, start_new_session=True,
                         stdin=subprocess.DEVNULL)
    time.sleep(10)
    _out(ok=True, pid=p.pid, candidates=[c["label"] for c in cands], alive=p.poll() is None, scenes=len(scenes) if scenes else None,
         driver=driver, tier=tier, out_dir=out_dir, profile=profile)


def eval_status():
    import glob, json
    prog = {}
    try:   # progress of the eval started last (quick tier writes into eval_turbo/quick/)
        act = json.load(open(f"{EVAL_DIR}/active.json")).get("out_dir", EVAL_DIR)
    except Exception:
        act = EVAL_DIR
    try:
        prog = json.load(open(f"{act}/progress.json"))
    except Exception:
        pass
    files = []
    dirs = [EVAL_DIR, f"{EVAL_DIR}/quick"] + [os.path.dirname(f) for pat in ("*/config.json", "*/*/config.json") for f in glob.glob(f"{EVAL_DIR}/{pat}")]
    for d in dict.fromkeys(dirs):   # the default sheets, quick/, and every profile folder (turbo/, turbo/quick/)
        files += (sorted(glob.glob(f"{d}/turbo_*.jpg")) + glob.glob(f"{d}/errors.txt") + glob.glob(f"{d}/timing.json")
                  + sorted(glob.glob(f"{d}/s[0-9]*/*.jpg")) + sorted(glob.glob(f"{d}/final/*.jpg")))   # full-size images
    _out(ok=True, running=bool(eval_running()), progress=prog, files=files, tail=_tail(f"{C}/eval_turbo.log", 8))


# ------------------------------------------------------------------ shell entry point
def _cli(argv):
    """python3 vm_job.py <function> '<json args>'   |   python3 vm_job.py --b64 <function> <base64 json>"""
    import base64, sys, traceback
    try:
        if argv and argv[0] == "--b64":
            fn, raw = argv[1], base64.urlsafe_b64decode(argv[2].encode()).decode()
        else:
            fn, raw = argv[0], (argv[1] if len(argv) > 1 else "[]")
        spec = json.loads(raw)
        args, kw = [], {}
        if isinstance(spec, list):
            args = spec
        elif isinstance(spec, dict):
            if spec and set(spec) <= {"args", "kwargs"}:
                args, kw = spec.get("args", []), spec.get("kwargs", {})
            else:
                kw = spec
        f = globals().get(fn)
        if fn.startswith("_") or not callable(f) or getattr(f, "__module__", None) != __name__:
            raise SystemExit(f"MISSING function {fn!r} in vm_job.py")
        r = f(*args, **kw)
        if r is not None:
            _out(result=r)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    _cli(sys.argv[1:])
