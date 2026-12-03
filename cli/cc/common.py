"""Shared settings (module-level names, changed by the command line in cc_train.py), logging, .env access and the single-instance lock."""
import json, os, shutil, subprocess, sys, time
from pathlib import Path


# ------------------------------------------------------------------ settings
ROOT      = Path(__file__).resolve().parents[2]          # repo root
PROJECT_JSON = ROOT / "project.json"
PROJECT   = json.load(open(PROJECT_JSON)) if PROJECT_JSON.exists() else {}
SESSION   = PROJECT.get("session", "lora01")
GPU_ASK   = ["--gpu", "A100", "--high-mem"]
ALLOWED   = ("A100",)                      # anything else is released and the request retried
NAME      = PROJECT.get("default_name", "mylora_krea2_r32")
STEPS     = 2500
ZIP       = ROOT / "out" / "dataset.zip"
RANK, LR, SAVE_EVERY = 32, 1e-4, 250   # override with --rank / --lr / --save-every
BATCH_SET, GC_SET = False, False   # True when --batch / --no-gc were given (the probe's recorded best then does not apply)
BATCH, GC, SAMPLE_EVERY, LEVEL, FRESH_OPT = 1, True, None, None, False   # --batch / --no-gc / --sample-every / --level
LOCAL_OUT = ROOT / "out" / NAME                              # checkpoints + samples land here (out/ is git-ignored)
ANY_A100  = False                                         # --any-a100: also try without --high-mem (may give a 40 GB A100)
QUIET     = False                                         # --quiet: raw CLI responses go to the log file only
BEEP      = False                                         # --beep: beep when an A100 is assigned
STATE     = {"phase": "start"}                              # start / acquiring / setup / training: decides what Ctrl-C does
ENV_DIR   = Path(__file__).resolve().parents[1] / "env"          # pinned AI Toolkit commit + package lock (v0.2's working env)
VM_JOB    = Path(__file__).resolve().parents[1] / "vm_job.py"
EVAL_PROMPTS = Path(__file__).resolve().parents[1] / "prompts" / "eval_prompts.json"
MODELS_JSON  = Path(__file__).resolve().parents[1] / "models.json"           # --model registry (krea2, moss, flux3_klein)
MODEL     = "krea2"   # training samples + Turbo eval: your own test scenes
C_VM      = "/content"                         # VM-side working folder
UPLOAD_WORKERS = 1                     # --upload-workers: parallel `colab upload` parts (the scp path is always one connection)
PART_MB   = 16                         # colab upload drops larger files (100 MB failed every time, 20 MB worked)
RETRY_SEC = (90, 180)
A100_40   = False                              # --a100-40: only plain A100 requests (the 40 GB card), no --high-mem
ASK_MIN   = 15                                # how long one request waits for Colab to assign a GPU (--ask-min)                       # wait between A100 requests (random in range)
POLL_SEC  = 120
COLAB     = shutil.which("colab") or "colab"
COLAB_CONFIG = None      # --colab-config / COLAB_CONFIG: separate colab session-state file (keeps a test session apart from the training one)
SSH_KEY_FLAG = None      # --ssh-key
USE_SSH   = True         # vm() over `colab ssh` (vm_job.py from the shell); --no-ssh = old `colab exec` only
USE_SCP   = True         # files over scp through `colab ssh --proxy-mode`; --no-scp = old `colab upload/download` (16 MB parts)
SSH_DEFAULT_KEY = "~/.ssh/colab_ed25519.pub"
LOG       = ROOT / "out" / "cc_train.log"


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d ") + line + "\n")


def log_raw(title, text):
    """Full, untruncated CLI output: on screen (unless --quiet) and in the log file."""
    block = f"RAW {title}:\n" + "\n".join("    " + l for l in (text or "(empty)").strip().splitlines() or ["(empty)"]) + "\n"
    if not QUIET:
        print(block, end="", flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + block)


# ------------------------------------------------------------------ ssh transport
def env_get(key):
    """Environment variable, else the line KEY=value in ROOT/.env."""
    v = os.environ.get(key, "")
    envf = ROOT / ".env"
    if not v and envf.exists():
        for l in envf.read_text(encoding="utf-8").splitlines():
            if l.strip().startswith(key + "="):
                v = l.split("=", 1)[1].strip().strip('"').strip("'")
    return v


STORAGE_JSON = Path(__file__).resolve().parents[1] / "storage.json"


def storage():
    """cli/storage.json + HF_RUNS_REPO from .env / environment (wins)."""
    import json as _j
    cfg = _j.load(open(STORAGE_JSON)) if STORAGE_JSON.exists() else {}
    cfg["hub_repo"] = env_get("HF_RUNS_REPO") or cfg.get("hub_repo", "")
    cfg.setdefault("order", ["hub", "drive", "upload"])
    return cfg


BUSY = "Already-active SSH session"   # colab allows ONE `colab ssh` connection per runtime (HTTP 429 for a second)


def hf_token():
    return env_get("HF_TOKEN")


DRIVE_WAIT = 300   # seconds to wait for you to approve the Drive sign-in before moving on without it


TURBO_EVAL = True
EVAL_MAX_MIN = 120
EVAL_DRIVER = "toolkit"   # --eval-driver: toolkit = one run.py per checkpoint (tested); fast = cli/eval_fast.py (UNVERIFIED)
EVAL_TIER   = "full"      # --eval-tier: full = all scenes, full size/steps; quick = quick scenes from the prompts file
EVAL_BATCH  = 2           # --eval-batch: images per render call in the fast driver (falls back to 1 on OOM)
EVAL_FAST   = Path(__file__).resolve().parents[1] / "eval_fast.py"


MAX_LEVEL = 3


def go_pid():
    """PID of a running `go` (from the lock file), or 0."""
    try:
        pid = int(LOCK.read_text().strip())
    except (OSError, ValueError):
        return 0
    return pid if pid and _pid_alive(pid) else 0


LOCK = ROOT / "out" / "cc_train.lock"


def _pid_alive(pid):
    if os.name == "nt":   # never os.kill on Windows: it terminates the process
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
        return str(pid) in r.stdout
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def single_instance():
    """Two 'go' windows share one session name: one window's cleanup (colab stop after a timed-out request) killed
    the GPU the other had just got (2026-12-01 21:50). Refuse to start a second one."""
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            old = int(LOCK.read_text().strip())
        except ValueError:
            old = 0
        if old and old != os.getpid() and _pid_alive(old):
            sys.exit(f"ANOTHER cc_train go is already running (PID {old}). Close that window first, or end it with:  "
                     f"taskkill /PID {old}")
    LOCK.write_text(str(os.getpid()))
    import atexit
    atexit.register(lambda: LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()) and LOCK.unlink())
