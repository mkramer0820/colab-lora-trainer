"""check (dry run), smoke (CPU session plumbing test), sshtest (ssh/scp test on an existing session), dataset part merge."""
import hashlib, json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from . import common as C
from . import colab as co
from . import train as tr
from . import session as se


# ------------------------------------------------------------------ steps
def merge_parts(folder):
    """--zip <folder>: merge every *.zip in the folder (e.g. the Drive copy, dataset_partNN.zip)
    into one local zip at out/<folder name>_merged.zip. Rebuilds only if a part is newer than the merged zip.
    Duplicate names across parts: first wins, printed as SKIPPED."""
    import zipfile
    parts = sorted(folder.glob("*.zip"))
    if not parts:
        sys.exit(f"MISSING: no *.zip in {folder}")
    dst = C.ROOT / "out" / f"{folder.name}_merged.zip"
    if dst.exists() and dst.stat().st_mtime >= max(p.stat().st_mtime for p in parts):
        print(f"merged zip up to date: {dst}")
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        bak = dst.with_name(dst.stem + time.strftime("_%Y%m%d_%H%M%S") + ".zip")
        dst.rename(bak)
        print(f"old merged zip kept as {bak.name}")
    tmp = dst.with_suffix(".tmp")
    seen = set()
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as out:
        for p in parts:
            with zipfile.ZipFile(p) as z:
                for n in z.namelist():
                    if n.endswith("/"):
                        continue
                    if n in seen:
                        print(f"SKIPPED duplicate {n} in {p.name}")
                        continue
                    seen.add(n)
                    out.writestr(n, z.read(n))
    tmp.replace(dst)
    png = [n for n in seen if n.lower().endswith(".png")]
    print(f"merged {len(parts)} parts -> {dst} ({len(png)} images)")
    return dst


def check():
    ok = True
    rc, out, err = co.colab("sessions", timeout=120)
    if rc != 0:
        ok = False; C.log(f"ERROR colab login: {(err or out).strip()[-400:]}\n  fix: run  colab --auth=oauth2 sessions  once (browser login)")
    else:
        C.log("colab CLI + login ok")
    if C.STATE.get("eval_only"):
        C.log("zip: SKIPPED (eval only, no dataset needed)")
    elif not C.ZIP.exists():
        ok = False; C.log(f"MISSING {C.ZIP}")
    else:
        import zipfile
        names = zipfile.ZipFile(C.ZIP).namelist()
        png = [n for n in names if n.endswith(".png")]
        C.log(f"zip ok: {C.ZIP.stat().st_size/1e6:.0f} MB, {len(png)} images ({sum('_n' in n for n in png)} no-trigger)")
    d = co.openssh_dir()
    if d:
        C.log(f"ok      Windows OpenSSH used explicitly: {d}")
    elif os.name == "nt":
        C.log("ERROR   Windows OpenSSH not found (Settings > Optional features > OpenSSH Client). Git Bash's ssh does not work here.")
        ok = False
    else:
        C.log(f"ssh/scp from PATH: {shutil.which('ssh')} / {shutil.which('scp')}")
    k = co.ssh_key()
    if k["exists"]:
        C.log(f"ssh key ok: {k['pub']} (from {k['source']})")
    else:
        miss = [str(x) for x in (k["pub"], k["priv"]) if not x.exists()]
        if C.USE_SSH or C.USE_SCP:
            ok = False
        C.log(f"MISSING ssh key file(s) {', '.join(miss)} (from {k['source']}). Create it:  {co.ssh_keygen_hint()}\n"
            "  or point to another key: --ssh-key PATH, or COLAB_SSH_KEY=PATH in .env")
    if k["exists"] and rc == 0 and f"[{C.SESSION}]" in out:
        r_rc, r_out, r_err = co.ssh("true", timeout=90, label="ssh test")
        if r_rc == 0:
            C.log(f"ssh to session {C.SESSION} ok")
        else:
            ok = False; C.log(f"ERROR ssh to session {C.SESSION} failed (rc {r_rc}): {(r_err or r_out).strip()[-300:]}")
    elif k["exists"]:
        C.log(f"SKIPPED ssh test: no running session '{C.SESSION}'")
    C.log("HF token " + ("found (.env or HF_TOKEN)" if C.hf_token() else "MISSING -> add a line HF_TOKEN=hf_... to .env"))
    ok &= bool(C.hf_token())
    for f in (C.VM_JOB, C.PROJECT_JSON, C.MODELS_JSON, C.EVAL_PROMPTS, C.ENV_DIR / "ai-toolkit.commit", C.ENV_DIR / "requirements.lock.txt"):
        C.log(("ok      " if f.exists() else "MISSING ") + str(f))
        ok &= f.exists() or f.parent == C.ENV_DIR   # env files optional (unpinned build)
    M = C.registry()[C.MODEL]
    C.log(f"model {C.MODEL}: train {M['train_repo']} | sheets {M['eval_label']} | status {M['status']} | run name {C.NAME}, {C.STEPS} steps")
    try:   # gated repos (FLUX.3) need the licence accepted on huggingface.co with the token's account
        from huggingface_hub import HfApi
        repos = {M["train_repo"], M["eval_repo"]}
        for pr in (M.get("eval_profiles") or {}).values():   # eval profiles: their base repo and the extra LoRA repo
            repos |= {pr.get("eval_repo", M["eval_repo"])} | ({pr["extra_lora"]["repo"]} if pr.get("extra_lora") else set())
        for repo in sorted(repos):
            try:
                api = HfApi(token=C.hf_token())
                # model_info passes on gated repos even without access; auth_check fails like the real download does
                (api.auth_check(repo) if hasattr(api, "auth_check") else api.model_info(repo, files_metadata=True))
                C.log(f"ok      HF access {repo}")
            except Exception as e:
                ok = False; C.log(f"ERROR   HF access {repo}: {type(e).__name__} -> open https://huggingface.co/{repo} and accept the licence")
    except ImportError:
        C.log("SKIPPED HF access check (pip install huggingface_hub to enable)")
    from .stores import StoreError
    plan = C.storage_plan()
    C.log("storage: " + plan.describe())
    seen_locs = []
    for loc in plan.write + plan.read:
        if loc.raw in seen_locs:
            continue
        seen_locs.append(loc.raw)
        good, txt = plan.adapter(loc).check()
        ok &= good
        C.log(("ok      " if good else "ERROR   ") + f"store {loc.raw}: {txt}")
    if C.PC_COPY != "full" and not plan.write:
        ok = False; C.log(f"ERROR   --pc-copy {C.PC_COPY} but no write location: nothing would keep the checkpoints. Set HF_RUNS_REPO in .env, "
                          "storage.write in cc_config.local.yaml, or use --pc-copy full")
    ck, rem = tr.newest_ckpt(), None
    try:
        rem = tr.remote_newest() if not C.STATE.get("eval_only") else None
    except StoreError as e:
        ok = False; C.log(f"ERROR   {e}")
    if rem and (not ck or rem[1] > ck[1]) and C.STEPS > rem[1]:
        C.log(f"resume: newest checkpoint is in the HF repo: {rem[0]} (step {rem[1]}"
              + (f"; this PC has step {ck[1]}" if ck else "; none on this PC") + f") -> trains {rem[1]}..{C.STEPS}; the VM downloads it itself")
    elif ck and C.STEPS > ck[1]:
        opt = C.LOCAL_OUT / "optimizer.pt"
        C.log(f"resume: {ck[0].name} (step {ck[1]}) -> trains {ck[1]}..{C.STEPS}; optimizer.pt "
            + (f"present ({opt.stat().st_size / 1e6:.0f} MB)" if opt.exists() else
               "MISSING: resumes the weights with a fresh optimizer (fine for a short top-up, worse for a long one)")
            + (" [--fresh-optimizer: not uploaded]" if C.FRESH_OPT else ""))
    elif ck:
        C.log(f"resume: newest local checkpoint is step {ck[1]} >= --steps {C.STEPS}: nothing to train (raise --steps)")
    else:
        C.log("resume: no numbered checkpoint in the output folder: a new run starting at step 0")
    try:
        C.LOCAL_OUT.mkdir(parents=True, exist_ok=True)
        (C.LOCAL_OUT / ".write_test").write_text("ok"); (C.LOCAL_OUT / ".write_test").unlink()
        C.log(f"this PC's run folder: {C.LOCAL_OUT} ({len(list(C.LOCAL_OUT.glob('*.safetensors')))} checkpoints there now); "
              f"--pc-copy {C.PC_COPY}: " + {"full": "everything is downloaded", "light": "samples only", "none": "nothing is downloaded"}[C.PC_COPY])
    except OSError as e:
        ok = False; C.log(f"ERROR cannot write checkpoint folder {C.LOCAL_OUT}: {e}  -> pass --out DIR")
    C.log("CHECK PASSED" if ok else "CHECK FAILED")
    return ok


def smoke(drive=False):
    """CLI plumbing test on a CPU session: new, upload, exec, download, stop. Measures upload speed."""
    C.SESSION = C.SESSION + "smoke"
    C.log("smoke: creating CPU session " + C.SESSION)
    rc, out, err = co.colab("new", "-s", C.SESSION, timeout=600)
    if rc != 0:
        C.log(f"FAIL new: {(err or out).strip()[-400:]}"); return False
    ok = False
    try:
        C.log("smoke 1/5: upload vm_job.py")
        if not co.upload(C.VM_JOB, "/content/vm_job.py"):
            C.log("FAIL upload vm_job.py"); return False
        C.log("smoke 2/5: run code on the VM")
        g = co.vm("gpu()", timeout=60)
        C.log(f"exec ok: vm_job imported, gpu() -> {g}" if g is not None else "FAIL exec")
        if g is None:
            return False
        blob = os.urandom(20 << 20); sha = hashlib.sha256(blob).hexdigest()
        tmp = Path(tempfile.gettempdir()) / "lt_smoke.bin"; tmp.write_bytes(blob)
        C.log("smoke 3/5: upload 20 MB")
        t0 = time.time(); up = co.upload(tmp, "/content/lt_smoke.bin", tries=1); dt = max(time.time() - t0, 0.1)
        if not up:
            C.log("FAIL upload 20 MB"); return False
        mbps = 20 / dt
        C.log(f"upload 20 MB in {dt:.1f}s = {mbps:.1f} MB/s -> dataset zip ~{C.ZIP.stat().st_size/1e6/mbps/60:.0f} min" if C.ZIP.exists() else f"upload {mbps:.1f} MB/s")
        a = co.vm(f"assemble(['/content/lt_smoke.bin'], {sha!r})", timeout=120)
        C.log(f"sha check on VM: {'ok' if a and a.get('ok') else 'FAIL ' + str(a)}")
        C.log("smoke 4/5: download 5 MB")
        co.vm("smoke_write('/content/back.bin', 5242880)", timeout=60)
        back = Path(tempfile.gettempdir()) / "lt_back.bin"
        t0 = time.time(); dn = co.download("/content/back.bin", back)
        C.log(f"download 5 MB: {'ok' if dn and back.stat().st_size == 5 << 20 else 'FAIL'} ({time.time()-t0:.1f}s)")
        tmp.unlink(missing_ok=True); back.unlink(missing_ok=True)
        ok = bool(a and a.get("ok") and dn)
        if drive and ok:
            C.log("smoke 5/5: Drive mount + copy")
            ok = smoke_drive()
    finally:
        co.colab("stop", "-s", C.SESSION, timeout=180); C.log("smoke session stopped")
    C.log("SMOKE PASSED" if ok else "SMOKE FAILED")
    return ok


def smoke_drive():
    """Mount Drive (interactive), fake a checkpoint + sample, let the copier move them, check, clean up the test folder."""
    tname = "lt_smoke_test"
    if not se.mount_drive():
        return False
    co.vm(f"smoke_fake_run({tname!r})")
    co.vm(f"drive_sync_start({tname!r})")
    for _ in range(8):
        time.sleep(15)
        f = (co.vm(f"drive_files({tname!r})", timeout=60) or {}).get("files", {})
        if len(f) >= 2:
            break
    d = co.vm(f"drive_status({tname!r})", timeout=60) or {}
    ok = len(f) >= 2
    C.log(f"Drive copy: {'ok' if ok else 'FAIL'} -> {d.get('dst')} {sorted(f)} {d.get('error', '')}")
    c = co.vm(f"smoke_drive_cleanup({tname!r})", timeout=120) or {}
    C.log(f"Drive test folder removed: {c.get('ok')}")
    return ok


def sshtest(go=False, mb=400):
    """Test the ssh transport on an EXISTING session (--session NAME; never the training session): ssh command, vm_job from
    the shell, scp up/down of an mb-MB dummy file with speed. Dry run unless --go (it writes /content/sshtest_* on the VM)."""
    k = co.ssh_key()
    C.log(f"ssh: {co.openssh_dir() or shutil.which('ssh')} | scp: {(co.openssh_dir() / 'scp.exe') if co.openssh_dir() else shutil.which('scp')}")
    C.log(f"sshtest on session '{C.SESSION}', key {k['pub']} (from {k['source']}), dummy file {mb} MB, {'GO' if go else 'DRY RUN (add --go)'}")
    if not k["exists"]:
        C.log(f"MISSING ssh key. Create it:  {co.ssh_keygen_hint()}"); return False
    rc, out, err = co.colab("sessions", timeout=120)
    if f"[{C.SESSION}]" not in out:
        C.log(f"MISSING session '{C.SESSION}' (colab sessions lists: {out.strip()[:200]!r}). Create it first, e.g.  colab new -s {C.SESSION}")
        return False
    if not go:
        C.log("plan: ssh true | ssh uname -a | upload vm_job.py | vm_job gpu from the shell | vm_job file_sizes with a JSON list | "
            f"scp {mb} MB up + sha256 on the VM + scp down + compare")
        return True
    res = {}
    def step(name, ok, info=""):
        res[name] = ok; C.log(f"  {'PASS' if ok else 'FAIL'} {name} {info}")
    t0 = time.time(); r, o, e = co.ssh("true", 90); step("ssh true", r == 0, f"rc={r} {time.time() - t0:.1f}s {(e or '').strip()[-200:]}")
    t0 = time.time(); r, o, e = co.ssh("uname -a; whoami; python3 --version; python3 -c 'import yaml; print(\"yaml ok\")'; nproc; df -h /content | tail -1", 90)
    step("ssh shell commands", r == 0, f"{time.time() - t0:.1f}s\n      " + (o or e).strip().replace("\n", "\n      "))
    r, o, e = co.ssh("echo 'a b' \"c d\" $HOME; cd /content && pwd", 90)
    step("ssh quoting + cwd", r == 0 and "/content" in o, repr((o or e).strip()))
    step("upload vm_job.py (scp)", co.scp_put(C.VM_JOB, "/content/vm_job.py"))
    g = co.vm("gpu()", 90); step("vm_job gpu() over ssh", g is not None, str(g))
    f = co.vm("file_sizes(['/content/vm_job.py', '/content/nope'])", 90)
    step("vm_job file_sizes over ssh", bool(f) and f["sizes"]["/content/nope"] == -1 and f["sizes"]["/content/vm_job.py"] > 0, str(f))
    w = co.vm("write_config('sshtest_run', 10, 1, save_every=5, lr=0.0001, rank=8, model='krea2', batch=1, gc=True, sample_every=None)", 90)
    step("vm_job kwargs (write_config) over ssh", w is not None, str(w)[:200])
    r, o, e = co.ssh("cd /content && python3 vm_job.py gpu; python3 vm_job.py file_sizes '[[\"/content/vm_job.py\"]]'", 90)
    step("vm_job from the shell, plain JSON", r == 0 and o.count("@@JSON") == 2, (o or e).strip()[-300:])
    tmp = Path(tempfile.gettempdir()) / "lt_sshtest.bin"
    blk = os.urandom(1 << 20)
    with open(tmp, "wb") as fh:
        for _ in range(mb):
            fh.write(blk)
    sha = co.file_sha256(tmp)
    try:
        t0 = time.time(); up = co.scp_put(tmp, "/content/sshtest_big.bin", tries=1); dt = time.time() - t0
        step("scp up", up, f"{mb} MB in {dt:.1f}s = {mb * 1.048576 / max(dt, 0.01):.1f} MB/s")
        c = co.vm(f"sha_check('/content/sshtest_big.bin', {sha!r}, {tmp.stat().st_size})", 300)
        step("sha256 on the VM", bool(c and c.get("ok")), str(c))
        back = Path(tempfile.gettempdir()) / "lt_sshtest_back.bin"
        t0 = time.time(); dn = co.scp_get("/content/sshtest_big.bin", back, tries=1); dt = time.time() - t0
        step("scp down", dn and back.exists() and co.file_sha256(back) == sha, f"{mb} MB in {dt:.1f}s = {mb * 1.048576 / max(dt, 0.01):.1f} MB/s")
        back.unlink(missing_ok=True)
    finally:
        tmp.unlink(missing_ok=True)
        co.ssh("rm -f /content/sshtest_big.bin /content/sshtest_run.yaml /content/sshtest_run.level*", 60)
    # one-connection limit: hold one connection open, try a second without waiting
    holder = subprocess.Popen([C.COLAB, *co.colab_cfg(), "ssh", "-s", C.SESSION, "-i", str(k["pub"]), "--", "bash", "-lc", "sleep 40"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, env=co._env())
    try:
        time.sleep(12)
        r, o, e = co.colab("ssh", "-s", C.SESSION, "-i", str(k["pub"]), "--", "bash", "-lc", "true", timeout=90)
        busy = C.BUSY in (e or "") + (o or "")
        C.log(f"  INFO one-connection limit: second `colab ssh` while one is open -> rc={r}, {'REFUSED (429, limit confirmed)' if busy else 'ACCEPTED (no limit seen)'}")
        res["one-connection limit measured"] = True
    finally:
        holder.terminate()
        try:
            holder.wait(timeout=30)
        except subprocess.TimeoutExpired:
            holder.kill()
    ok = all(res.values())
    C.log("SSHTEST PASSED" if ok else "SSHTEST FAILED: " + ", ".join(k for k, v in res.items() if not v))
    return ok
