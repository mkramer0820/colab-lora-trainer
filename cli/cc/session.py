"""Getting a VM and preparing it: acquire an A100, bootstrap (uploads, env build, dataset, resume files), Drive mount."""
import hashlib, random, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from . import common as C
from . import colab as co
from . import train as tr


def session_hardware(name=None):
    """Hardware string `colab sessions` reports for the named session ('A100', 'CPU', ...), '' if not listed."""
    name = name or C.SESSION
    rc, out, err = co.colab("sessions", timeout=120, label="colab sessions")
    for line in (out or "").splitlines():
        if line.strip().startswith(f"[{name}]"):
            for part in line.split("|"):
                if part.strip().lower().startswith("hardware:"):
                    return part.split(":", 1)[1].strip()
            return "?"
    return ""


def _is_gpu(hw):
    return bool(hw) and hw.upper() not in ("CPU", "?", "TPU") and not hw.upper().startswith("V5E") and not hw.upper().startswith("V6E")


def drop_non_gpu(where):
    """A session with our name that is NOT a GPU (Colab sometimes leaves a CPU runtime under the name after a failed GPU
    request, 2026-12-03) blocks every later request. Release it. Returns True if one was released."""
    hw = session_hardware()
    if hw and not _is_gpu(hw):
        C.log(f"{where}: session '{C.SESSION}' is a {hw} runtime, not a GPU -> releasing it")
        co.colab("stop", "-s", C.SESSION, timeout=180)
        return True
    return False


def acquire():
    """Reuse the session if it is alive AND a GPU, else request an A100 until one is assigned."""
    C.log(f"looking for an existing session '{C.SESSION}' to re-attach (a 'not found' here is normal on a fresh start)")
    hw = session_hardware()
    if not hw:
        # Not listed: never touch it over ssh/scp. The colab ssh proxy CREATES a (CPU) runtime under the name when none
        # exists, and Colab refuses ssh on CPU runtimes (HTTP 403) -> the run hung on a CPU 'lora01' (2026-12-03).
        C.log(f"no session '{C.SESSION}' listed -> requesting a new GPU")
        g = None
    elif not _is_gpu(hw):
        C.log(f"re-attach: session '{C.SESSION}' is a {hw} runtime, not a GPU -> releasing it")
        co.colab("stop", "-s", C.SESSION, timeout=180)
        g = None
    else:
        g = co.vm("gpu()", timeout=60) if co.upload(C.VM_JOB, "/content/vm_job.py", tries=1) else None
    if g and g.get("ok"):
        C.log(f"session {C.SESSION} alive: {g['name']} {g['vram_gb']} GB")
        return g
    if g is not None:
        drop_non_gpu("re-attach")   # alive but gpu() said no GPU
    C.STATE["phase"] = "acquiring"
    n = 0
    while True:
        n += 1
        ask = ["--gpu", "A100"] if C.A100_40 else C.GPU_ASK if not C.ANY_A100 or n % 2 else ["--gpu", "A100"]
        C.log(f"attempt {n}: requesting {' '.join(ask[1:])} (waits up to {C.ASK_MIN} min for Colab to assign one)")
        tr.write_status({"line": f"attempt {n}: requesting {' '.join(ask[1:])}"})
        rc, out, err = co.colab_wait(["new", "-s", C.SESSION, *ask], C.ASK_MIN * 60, f"attempt {n}")
        if rc == 0:
            hw = session_hardware()
            if hw and not _is_gpu(hw):
                C.log(f"attempt {n}: Colab assigned a {hw} runtime instead of a GPU -> releasing it")
                co.colab("stop", "-s", C.SESSION, timeout=180)
                time.sleep(random.randint(*C.RETRY_SEC)); continue
            g = None
            for _ in range(3):   # a real GPU whose first call drops must not be released by mistake
                g = co.vm("gpu()", timeout=120) if co.upload(C.VM_JOB, "/content/vm_job.py") else None
                if g and g.get("ok"):
                    break
                time.sleep(10)
            if g and g.get("ok") and any(a in g["name"] for a in C.ALLOWED):
                C.log(f"GOT {g['name']} {g['vram_gb']} GB after {n} attempt(s)")
                if C.BEEP:
                    try:
                        import winsound
                        for _ in range(5):
                            winsound.Beep(1000, 300); time.sleep(0.2)
                    except Exception:
                        print("\a" * 5, flush=True)
                return g
            C.log(f"attempt {n}: got {g['name'] if g else 'unknown'} -> not allowed, releasing")
            co.colab("stop", "-s", C.SESSION, timeout=180)
        else:
            C.log(f"attempt {n}: no A100 ({(err or out).strip().splitlines()[-1][:160] if (err or out).strip() else rc})")
            C.log_raw(f"attempt {n}: colab new {' '.join(ask)} -> rc={rc}", (out or "") + ("\n--- stderr ---\n" + err if err else ""))
        if rc == 124:   # we stopped waiting; release anything Colab assigns late so it does not burn units
            co.colab("stop", "-s", C.SESSION, timeout=180)
        else:
            drop_non_gpu(f"attempt {n}")   # a failed request can leave a CPU runtime under our name
        if C.ANY_A100 and "--high-mem" in ask:
            C.log("  trying a plain A100 (40 GB is fine) right away")
            continue
        wait = random.randint(*C.RETRY_SEC)
        C.log(f"  retry in {wait}s (Ctrl-C to quit)")
        time.sleep(wait)


def bootstrap(g, drive=False, data=True):
    C.STATE["phase"] = "setup"
    C.STATE["drive_ok"] = False
    C.STATE.pop("resume", None)   # set by push_resume() below when the resume files went up during the env build
    if not co.upload(C.VM_JOB, "/content/vm_job.py"):
        return False
    if not co.upload(C.PROJECT_JSON, "/content/project.json"):
        C.log(f"MISSING {C.PROJECT_JSON} -> stopping (trigger and file prefix come from it)")
        return False
    if not co.upload(C.MODELS_JSON, "/content/models.json"):
        C.log("MISSING models.json on the VM -> stopping (needed for --model)")
        return False
    if not co.upload(C.EVAL_PROMPTS, "/content/eval_prompts.json"):   # training sample prompts are read from it
        C.log("MISSING sample prompts on the VM -> training samples fall back to one simple prompt")
    for f in ("ai-toolkit.commit", "requirements.lock.txt"):
        if (C.ENV_DIR / f).exists():
            co.vm("mkdirs('/content/env')", timeout=60)
            co.upload(C.ENV_DIR / f, f"/content/env/{f}")
    tok = C.hf_token()
    tmp = Path(tempfile.gettempdir()) / "lt_hf_token.txt"
    tmp.write_text(tok, encoding="utf-8")
    try:
        if not co.upload(tmp, "/content/.hf_token"):
            return False
    finally:
        tmp.unlink(missing_ok=True)
    from . import envcache
    s = co.vm(envcache.setup_call())
    if not s:
        return False
    if drive:   # env build runs in the background: ask for Drive now, while you are still at the screen
        C.STATE["drive_ok"] = mount_drive()
    def dataset():
        # dataset: upload in parts, join + verify on the VM
        d = co.vm("prepare_data()", timeout=600)
        if d and d.get("ok"):
            C.log(f"dataset already on VM: {d['positive']} trigger + {d['notrigger']} no-trigger")
            return True
        if co._use_scp():   # whole zip over scp, sha256-verified on the VM; parts below are the fallback
            try:
                if co.put_big_scp(C.ZIP, f"{C.C_VM}/dataset.zip"):
                    d = co.vm("prepare_data()", timeout=600)
                    if not d or not d.get("ok"):
                        C.log(f"ERROR dataset: {d}"); sys.exit(1)
                    C.log(f"dataset ok: {d['positive']} trigger + {d['notrigger']} no-trigger")
                    return True
            except RuntimeError as e:
                C.log(f"ERROR {e}"); return False
        h = hashlib.sha256(); parts = []
        tmpd = Path(tempfile.gettempdir()) / "lt_zip_parts"; shutil.rmtree(tmpd, ignore_errors=True); tmpd.mkdir()
        # parts are re-split each time (cheap, local); names and sizes are deterministic, so VM-side parts can be reused
        with open(C.ZIP, "rb") as f:
            i = 0
            while True:
                b = f.read(C.PART_MB << 20)
                if not b:
                    break
                h.update(b); p = tmpd / f"part{i:03d}"; p.write_bytes(b); parts.append(p); i += 1
        remote = [f"/content/{p.name}" for p in parts]
        have = (co.vm(f"file_sizes({remote!r})", timeout=60) or {}).get("sizes", {})
        todo = [(i, p) for i, p in enumerate(parts, 1) if have.get(f"/content/{p.name}") != p.stat().st_size]
        C.log(f"uploading dataset: {len(parts)} parts of {C.PART_MB} MB, {len(parts) - len(todo)} already on the VM")
        bad = co.upload_parts([(i, p, f"/content/{p.name}") for i, p in todo], len(parts))
        if bad:
            C.log(f"ERROR: part {bad} failed 3 times. Parts already uploaded stay on the VM; the next try resumes.")
            return "upload_failed"
        shutil.rmtree(tmpd, ignore_errors=True)
        a = co.vm(f"assemble({[f'/content/{p.name}' for p in parts]!r}, {h.hexdigest()!r})", timeout=600)
        if not a or not a.get("ok"):
            C.log(f"ERROR dataset assemble: {a}"); return False
        d = co.vm("prepare_data()", timeout=600)
        if not d or not d.get("ok"):
            C.log(f"ERROR dataset: {d}"); sys.exit(1)
        C.log(f"dataset ok: {d['positive']} trigger + {d['notrigger']} no-trigger")
        return True
    # the env build runs in the background on the VM; the dataset needs only plain Python, so upload it meanwhile
    r = dataset() if data else True   # eval-only: no dataset, no resume
    if r is not True:
        return r
    from .stores import StoreError
    try:
        rstep = tr.resume_step() if data else None   # resume files go up during the env build too (A1), unless training already runs on this VM
    except StoreError as e:
        C.log(f"STOP: {e}. Not starting: an unreadable HF repo could hide a checkpoint and the run would restart at step 0")
        sys.exit(1)
    if rstep and C.STEPS > rstep:
        if not (co.vm(f"status({C.NAME!r}, {C.STEPS})") or {}).get("running"):
            C.log(f"putting the resume checkpoint (step {rstep}) on the VM while the environment builds")
            C.STATE["resume"] = tr.push_resume()
    t0 = time.time()
    while s.get("state") not in ("done", "failed"):
        time.sleep(30)
        s = co.vm("setup_status()") or {"state": "unreachable"}
        if s["state"] == "unreachable":
            return False
        C.log(f"  env build {int(time.time()-t0)//60}m: {s.get('stage','')}")
        tr.write_status({"line": f"env build {int(time.time()-t0)//60}m: {s.get('stage','')}"})
    if s["state"] == "failed":
        C.log("ERROR env build failed:\n  " + "\n  ".join(s.get("tail", [])))
        sys.exit(1)
    C.log("env ready")
    return True


def mount_drive(wait=C.DRIVE_WAIT):
    """Google asks you to approve Drive access for this VM, in this terminal. If nobody approves within `wait` seconds,
    give up and carry on: training never waits on Drive, and the PC downloads run regardless."""
    print("\a", end="", flush=True)   # beep
    C.log("=" * 70)
    C.log(f"GOOGLE DRIVE SIGN-IN ({wait // 60} min, then skipped; training never waits on it):")
    C.log("  1. approve in the browser tab that opens")
    C.log("  2. come back to THIS window and press ENTER")
    C.log("=" * 70)
    p = subprocess.Popen([C.COLAB, *co.colab_cfg(), "drivemount", "-s", C.SESSION])
    try:
        rc = p.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        p.kill(); p.wait()
        C.log(f"Drive mount skipped (no approval in {wait}s). Training continues with PC downloads only. "
            f"To add Drive later, in another terminal:  colab drivemount -s {C.SESSION}")
        return False
    # `colab drivemount` exits 0 even when the mount itself raised "mount failed": check on the VM instead
    d = co.vm(f"drive_status({C.NAME!r})", timeout=60) or {}
    ok = bool(d.get("mounted"))
    C.log("Drive mounted (checked on the VM)" if ok else
        f"Drive NOT mounted (rc {rc}). Training continues with PC downloads. Retry in another terminal:  colab drivemount -s {C.SESSION}")
    return ok
