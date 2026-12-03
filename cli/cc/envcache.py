"""C10 saved environment, PC side (UNVERIFIED on a real VM): which settings `go` hands to the VM's setup(), and `cc_train.py env-build`.

The VM side is vm_job.env_restore / env_save: a normal build is packed into env_<fingerprint>.tar.zst (fingerprint = lock file + AI Toolkit
commit + Python + CUDA major) and uploaded to the private HF repo under env/; a new VM with a matching archive unpacks it instead of building
and smoke-imports it, any failure -> normal build. At most 2 archives stay in the repo.

  cc_train.py env-build                  build in WSL on this PC (--where wsl is the default; needs /content writable in WSL, python3, git, pip)
  cc_train.py env-build --where colab    REFUSED: Colab CPU runtimes refuse ssh/scp (HTTP 403), nothing can be uploaded to or run on them
  cc_train.py env-build --env-cache-refresh   rebuild and replace the archive of this fingerprint
  go / eval / probe: --no-env-cache = never use or write the archive; --env-cache-refresh = build normally and replace it
Dry run by default: env-build only prints what it would do until --go.
"""
import base64, json, subprocess, sys, tempfile, time
from pathlib import Path
from . import common as C
from . import colab as co

PROTECTED = ("lora01",)   # the training session name: env-build must never create, use or stop it


def setup_arg():
    """The env_cache argument for vm_job.setup(): {"repo", "refresh"}, or None (feature off / no HF write location)."""
    if not C.ENV_CACHE:
        return None
    hw = C.PLAN.hf_write() if C.PLAN else None
    if not hw:
        C.log("env cache: off (no HF write location: set HF_RUNS_REPO in .env or storage.write)")
        return None
    return {"repo": hw.repo, "refresh": bool(C.ENV_REFRESH)}


def setup_call():
    a = setup_arg()
    return "setup()" if a is None else f"setup(env_cache={a!r})"


# ------------------------------------------------------------------ transports (the VM is a Colab CPU session or WSL on this PC)
class ColabCpu:
    name = "Colab CPU runtime"

    def __init__(self, session):
        self.session = session

    def start(self):
        C.SESSION = self.session
        rc, out, err = co.colab("new", "-s", self.session, timeout=900)
        if rc != 0:
            C.log(f"FAIL colab new -s {self.session}: {(err or out).strip()[-300:]}")
            return False
        return True

    def put(self, local, remote):
        return co.upload(local, remote)

    def call(self, call, timeout=120):
        return co.vm(call, timeout=timeout)

    def stop(self):
        co.colab("stop", "-s", self.session, timeout=180)


class Wsl:
    """WSL on this PC. /content must exist and be writable there (the VM code uses /content paths):
       wsl -e sudo mkdir -p /content ; wsl -e sudo chown $USER /content   (once)"""
    name = "WSL"

    def __init__(self):
        self.t = None

    def _run(self, argv, inp=None, timeout=600):
        try:
            r = subprocess.run(["wsl", *argv], input=inp, capture_output=True, text=True, timeout=timeout)
            return r.returncode, r.stdout or "", r.stderr or ""
        except (OSError, subprocess.TimeoutExpired) as e:
            return 124, "", f"{type(e).__name__}: {e}"

    def start(self):
        rc, out, err = self._run(["-e", "bash", "-lc", "mkdir -p /content/env && test -w /content && python3 --version && git --version"], timeout=60)
        if rc != 0:
            C.log("FAIL WSL: /content is not writable or python3/git are missing. Once:  wsl -e sudo mkdir -p /content  then  "
                  "wsl -e sudo chown $USER /content   " + (err or out).strip()[-200:])
            return False
        return True

    def put(self, local, remote):
        rc, win, _ = self._run(["-e", "wslpath", "-a", str(local)], timeout=30)
        if rc != 0:
            return False
        rc, _, err = self._run(["-e", "bash", "-lc", f"mkdir -p \"$(dirname '{remote}')\" && cp '{win.strip()}' '{remote}'"], timeout=120)
        return rc == 0

    def call(self, call, timeout=120):
        fn, args, kw = co.parse_call(call)
        payload = base64.urlsafe_b64encode(json.dumps({"args": args, "kwargs": kw}).encode()).decode()
        rc, out, err = self._run(["-e", "bash", "-lc", f"python3 /content/vm_job.py --b64 {fn} {payload}"], timeout=timeout + 30)
        return co._json_line(out) if rc == 0 else None

    def stop(self):
        pass


# ------------------------------------------------------------------ env-build
def env_build(where="wsl", session=None, go=False, keep=False, transport=None, poll=30, max_min=90):
    """Build the environment on a CPU machine and upload env_<fingerprint>.tar.zst to the HF repo. Returns True when an archive is in
    the repo at the end (uploaded now, or was already there and restores fine)."""
    session = session or C.ENV_SESSION
    if where == "colab" and transport is None:
        C.log("STOP: env-build --where colab is refused: Colab refuses ssh/scp on CPU runtimes (HTTP 403), so the build cannot be driven or "
              "uploaded. Use --where wsl (WSL on this PC). No Colab session was created."); return False
    if where == "colab" and session in PROTECTED:
        C.log(f"STOP: env-build never uses the session '{session}' (training). Use --env-session NAME (default lt_envbuild)."); return False
    hw = C.PLAN.hf_write()
    if not hw:
        C.log("STOP: env-build needs an HF write location (HF_RUNS_REPO + HF_TOKEN in .env, or storage.write)"); return False
    if not C.hf_token():
        C.log("STOP: HF_TOKEN missing in .env (needs write access to the repo)"); return False
    okk, msg = C.PLAN.adapter(hw).check()
    C.log(f"env-build: {msg}")
    if not okk:
        return False
    arg = {"repo": hw.repo, "refresh": bool(C.ENV_REFRESH)}
    C.log(f"env-build plan: {'Colab CPU runtime, session ' + session if where == 'colab' else 'WSL on this PC'} -> setup(env_cache={arg}) -> "
          f"wait for the archive upload -> {'keep the machine' if keep else 'release it'}. Archives kept in {hw.repo}/env/: 2.")
    if not go:
        C.log("DRY RUN: add --go to do it. Needs a free CPU runtime (no GPU units) and the pinned env files in cli/env/."); return True
    t = transport or (ColabCpu(session) if where == "colab" else Wsl())
    if not t.start():
        return False
    ok = False
    try:
        for f in (C.VM_JOB,):
            if not t.put(f, "/content/vm_job.py"):
                C.log(f"FAIL upload {f}"); return False
        for f in ("ai-toolkit.commit", "requirements.lock.txt"):
            if (C.ENV_DIR / f).exists() and not t.put(C.ENV_DIR / f, f"/content/env/{f}"):
                C.log(f"FAIL upload {f}"); return False
        tmp = Path(tempfile.gettempdir()) / "lt_hf_token.txt"
        tmp.write_text(C.hf_token(), encoding="utf-8")
        try:
            if not t.put(tmp, "/content/.hf_token"):
                C.log("FAIL upload token"); return False
        finally:
            tmp.unlink(missing_ok=True)
        fp = t.call("env_fingerprint()", timeout=60) or {}
        C.log(f"fingerprint {fp.get('fp')}: toolkit {fp.get('toolkit')}, python {fp.get('python')}, cuda {fp.get('cuda')}")
        s = t.call(f"setup(env_cache={arg!r})", timeout=120)
        if not s:
            C.log("FAIL setup() did not answer"); return False
        t0 = time.time()
        while s.get("state") not in ("done", "failed") and time.time() - t0 < max_min * 60:
            time.sleep(poll)
            s = t.call("setup_status()", timeout=120) or {"state": "unreachable"}
            if s["state"] == "unreachable":
                C.log("FAIL machine unreachable"); return False
            C.log(f"  env build {int(time.time() - t0) // 60}m: {s.get('stage', '')}")
        if s.get("state") != "done":
            C.log("ERROR env build failed or timed out:\n  " + "\n  ".join(s.get("tail", []))); return False
        tail = "\n".join(s.get("tail", []))
        if "env cache: restored" in tail or any("restored" in l for l in s.get("tail", [])):
            C.log("an archive for this fingerprint was already in the repo and unpacked + smoke-imported fine: nothing to upload "
                  "(--env-cache-refresh rebuilds and replaces it)")
            return True
        st = {}
        while time.time() - t0 < max_min * 60:   # the archive is packed + uploaded by a separate process after the build
            st = t.call("env_save_status()", timeout=120) or {}
            C.log(f"  archive: {'packing/uploading...' if st.get('running') else 'finished'} {(st.get('tail') or [''])[-1][:100]}")
            if st and not st.get("running"):
                break
            time.sleep(poll)
        res = st.get("result") or {}
        if res.get("ok") and (res.get("uploaded") or res.get("note", "").startswith("SKIPPED")):
            C.log(f"env archive in the repo: {res.get('uploaded') or res.get('note')} ({res.get('mb', '?')} MB), pruned {res.get('pruned') or 'nothing'}")
            ok = True
        else:
            C.log(f"ERROR env archive NOT uploaded: {res.get('error') or st.get('tail')}")
        return ok
    finally:
        if keep:
            C.log(f"machine kept ({t.name})")
        else:
            t.stop(); C.log("machine released")
