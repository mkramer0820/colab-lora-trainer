"""Reference sheets (eval) after training, or on their own with `cc_train.py eval`.
Driver (--eval-driver toolkit|fast) and tier (--eval-tier full|quick) come from cc.common (EVAL_DRIVER, EVAL_TIER, EVAL_BATCH)."""
import json, shutil, sys, time
from pathlib import Path
from . import common as C
from . import colab as co


def profile_cfg(profile):
    """The registry's eval_profiles entry for the chosen model ({} for the default profile). SystemExit when it does not exist."""
    if not profile:
        return {}
    profs = C.registry()[C.MODEL].get("eval_profiles") or {}
    if profile not in profs:
        sys.exit(f"unknown eval profile {profile!r} for model {C.MODEL} (have: {', '.join(sorted(profs)) or 'none'})")
    return profs[profile]


def after_training(steps=None, final=True):
    """End of go, same VM, before it is released: every profile of the model's `eval_after_go` list (default: just the default
    sheets). Z-Image: A = Base sheets -> eval_turbo/, then B = Turbo + DistillPatch -> eval_turbo/turbo/. A failure of a profile after
    the first is logged and does not stop the others or the VM release. --profile NAME on the command line runs only that one."""
    names = [C.PROFILE] if getattr(C, "PROFILE", None) else (C.registry()[C.MODEL].get("eval_after_go") or ["default"])
    for i, p in enumerate(names):
        prof = None if p == "default" else p
        try:
            turbo_eval(steps, final, prof)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            if i == 0:
                raise
            C.log(f"eval profile '{p}' FAILED: {type(e).__name__}: {str(e)[:300]}. The results of the other profile(s) are kept; "
                  f"rerun it alone with:  cc_train.py eval --model {C.MODEL} --profile {p} --ckpts ...")


def turbo_eval(steps=None, final=True, profile=None):
    """After training, on the same VM: render reference images on the model's eval_repo (models.json) for every 500-step checkpoint from 1500 and
    the final one, then download the grids to <out>/eval_turbo/ (profile: <out>/eval_turbo/<subfolder>/)."""
    prof = profile_cfg(profile)
    if not co.upload(C.EVAL_PROMPTS, "/content/eval_prompts.json"):
        C.log("eval SKIPPED: upload of eval_prompts.json failed"); return
    if C.EVAL_DRIVER == "fast" and not co.upload(C.EVAL_FAST, "/content/eval_fast.py"):
        C.log("eval SKIPPED: upload of eval_fast.py failed (or use --eval-driver toolkit)"); return
    r = co.vm(eval_call(steps, final, profile), timeout=60)
    if not r or not r.get("ok"):
        C.log(f"eval SKIPPED{' (profile ' + profile + ')' if profile else ''}: {r}"); return
    label = prof.get("eval_label") or C.registry()[C.MODEL]["eval_label"]
    C.log(f"reference sheets started ({label}{', profile ' + profile + ' UNVERIFIED' if profile else ''}, driver {C.EVAL_DRIVER}"
          f"{' UNVERIFIED' if C.EVAL_DRIVER == 'fast' else ''}, tier {C.EVAL_TIER}): {', '.join(r['candidates'])} x "
          f"{r.get('scenes') or 18} scenes (5-15 min per checkpoint at full tier + one model download)")
    t0 = time.time()
    try:
        st = _wait_eval(t0)
    except BaseException as e:   # Ctrl-C or any error: stop only this eval's own job, keep the VM
        try:
            co.vm("eval_stop()", timeout=60, tries=1)
        except BaseException:
            C.log("WARN could not stop the eval job on the VM (session unreachable?)")
        co.keep_notice("eval interrupted (Ctrl-C), its render job on the VM was stopped" if isinstance(e, KeyboardInterrupt)
                       else f"eval stopped early ({type(e).__name__}: {str(e)[:120]}), its render job on the VM was stopped")
        raise
    _fetch_eval(st, profile)


def _wait_eval(t0):
    """Poll eval_status every minute until the render job ends; returns the last status."""
    st = {}
    while time.time() - t0 < C.EVAL_MAX_MIN * 60:
        time.sleep(60)
        st = co.vm("eval_status()", timeout=60) or {}
        pr = st.get("progress", {})
        C.log(f"eval sheets: {pr.get('phase', '?')} {pr.get('done', 0)}/{pr.get('total', '?')}")
        try:
            from . import train as _tr
            _tr.write_status({"phase": "eval", "line": f"eval sheets: {pr.get('phase', '?')} {pr.get('done', 0)}/{pr.get('total', '?')} images"})
        except Exception:
            pass
        if st and not st.get("running"):
            break
    else:
        C.log(f"eval still running after {C.EVAL_MAX_MIN} min -> downloading what exists")
    return st


def _own(f, profile, sub0):
    """Does this VM file belong to the profile's folder (profile given) or to the default sheets (no profile)?"""
    parts = Path(f).relative_to("/content/eval_turbo").parts
    if profile:
        return bool(parts) and parts[0] == sub0.parts[0]
    dirs = {(p.get("out_subdir") or n) for n, p in (C.registry()[C.MODEL].get("eval_profiles") or {}).items()}
    return not parts or parts[0] not in dirs


def _fetch_eval(st, profile=None):
    """Download the sheets and images of a finished (or timed-out) eval. profile: only its own folder (eval_turbo/<subfolder>/)."""
    prof = profile_cfg(profile)
    sub0 = Path(prof.get("out_subdir") or profile) if profile else Path(".")
    prog_err = (st.get("progress") or {}).get("error")
    if prog_err:
        C.log(f"eval{' profile ' + profile if profile else ''} ERROR: {prog_err}")
    files = [f for f in st.get("files", []) if _own(f, profile, sub0)]
    if st.get("tail") and not files:
        C.log("eval produced no grids. Last log lines:\n  " + "\n  ".join(st["tail"]))
        if C.EVAL_DRIVER == "fast":
            C.log("  the fast driver is UNVERIFIED on a GPU: rerun with  --eval-driver toolkit  (the tested one)")
    dest = C.LOCAL_OUT / "eval_turbo" / sub0
    sub = Path(".") if C.EVAL_TIER == "full" else Path("quick")   # quick tier: <folder>/quick/ (never mixes with full)
    remote = "/content/eval_turbo" + (f"/{sub0.as_posix()}" if profile else "")
    if files and co._use_scp() and fetch_packed(remote, dest):
        n = sum(1 for f in files if Path(f).parent == Path("/content/eval_turbo") / sub0 / sub)
        C.log(f"  eval sheets + full-size images -> {dest / sub} ({n} sheets, one transfer)")
        C.log(f"  full-size images: {dest / sub}\\<checkpoint>\\NN.jpg (NN = scene number on the sheets)")
        _cards(dest / sub)
        return
    for f in files:
        rel = Path(f).relative_to("/content/eval_turbo")   # sheets at the top, full-size images in <checkpoint>/NN.jpg
        if co.download(f, C.LOCAL_OUT / "eval_turbo" / rel) and rel.parent in (sub0, sub0 / "quick"):
            C.log(f"  eval -> {C.LOCAL_OUT / 'eval_turbo' / rel}")
    C.log(f"  full-size images: {dest / sub}\\<checkpoint>\\NN.jpg (NN = scene number on the sheets)")
    _cards(dest / sub)


def _cards(folder):
    """Overview card + one card per image with prompt and settings (cli/make_eval_cards.py). Never fails the eval."""
    try:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from make_eval_cards import make_cards
        make_cards(folder, C.EVAL_PROMPTS, log=C.log)
    except Exception as e:
        C.log(f"cards SKIPPED: {type(e).__name__}: {e} (run cli/make_eval_cards.py by hand)")


def eval_call(steps=None, final=True, profile=None):
    """The vm_job.eval_start(...) call. Default driver/tier/batch/profile -> exactly the call older versions sent."""
    call = f"eval_start({C.NAME!r}, model={C.MODEL!r}, steps={steps!r}, final={final!r}"
    if C.EVAL_DRIVER != "toolkit":
        call += f", driver={C.EVAL_DRIVER!r}"
    if C.EVAL_TIER != "full":
        call += f", tier={C.EVAL_TIER!r}"
    if C.EVAL_BATCH != 2:
        call += f", batch={int(C.EVAL_BATCH)}"
    if profile:
        call += f", profile={profile!r}"
    return call + ")"


def fetch_packed(remote_dir, dest):
    """Whole VM folder -> dest with one tar + ONE scp connection (instead of one connection per file)."""
    import tarfile, tempfile
    tar_vm = remote_dir.rstrip("/") + ".tar"
    r = co.vm(f"pack({remote_dir!r}, {tar_vm!r})", timeout=600) or {}
    if not r.get("ok"):
        C.log(f"  pack {remote_dir} failed ({r.get('error', 'unreachable')}) -> file by file"); return False
    tmp = Path(tempfile.gettempdir()) / Path(tar_vm).name
    if not co.scp_get(tar_vm, tmp):
        return False
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tmp) as t:
        for m in t.getmembers():
            parts = Path(m.name).parts[1:]          # drop the top folder name
            if not parts or m.isdir():
                continue
            if ".." in parts or Path(m.name).is_absolute():
                continue                              # never write outside dest
            out = dest.joinpath(*parts); out.parent.mkdir(parents=True, exist_ok=True)
            with t.extractfile(m) as src, open(out, "wb") as f:
                shutil.copyfileobj(src, f)
    tmp.unlink(missing_ok=True)
    return True


def parse_ckpts(text):
    """'3000,3500,final' -> ([3000, 3500], True)."""
    steps, final = [], False
    for t in (x.strip().lower() for x in text.split(",") if x.strip()):
        if t == "final":
            final = True
        else:
            steps.append(int(t))
    return steps, final


def local_ckpts(steps, final):
    """Local files for the requested checkpoints. Returns ([(vm_name, local_path)], [missing labels])."""
    have, missing = [], []
    for s in steps:
        f = C.LOCAL_OUT / f"{C.NAME}_{s:09d}.safetensors"
        (have.append((f.name, f)) if f.exists() else missing.append(str(s)))
    if final:
        f = C.LOCAL_OUT / f"{C.NAME}.safetensors"
        (have.append((f.name, f)) if f.exists() else missing.append("final"))
    return have, missing


def put_ckpt(vm_name, f, opt=False, size=None):
    """Put one checkpoint (+ optimizer.pt when opt) into the VM's run folder. The sources are the plan's `read` locations in order,
    first that has the file wins: hf://... (private HF repo, the VM downloads it), drive (Drive copy on the VM, only with --drive),
    local (upload from this PC). f None = no copy on this PC: only the HF repo / Drive can serve it (size = its size from the HF
    listing, checked after the download)."""
    plan = C.storage_plan()
    size = f.stat().st_size if f is not None else size
    for loc in plan.read:
        ad = plan.adapter(loc)
        if loc.kind == "hf_repo":
            r = co.vm(ad.vm_fetch_call(C.NAME, vm_name, size, opt), timeout=1800) or {}
            if r.get("ok"):
                C.log(f"  {vm_name}: downloaded from the Hub ({loc.raw})"
                      + ("" if not opt or "optimizer.pt" in (r.get("files") or {}) else " (no optimizer.pt there: fresh optimizer)")); return True
            C.log(f"  {vm_name}: Hub not used ({r.get('error', 'unreachable')})")
        elif loc.kind == "drive_mount":
            r = co.vm(ad.vm_fetch_call(C.NAME, vm_name, size if f is not None else None, opt), timeout=900 if f is None else 600) or {}
            if r.get("ok"):
                C.log(f"  {vm_name}: copied from the Drive copy on the VM" + ("" if f is not None else " (not on this PC)")); return True
            C.log(f"  {vm_name}: Drive not used ({r.get('error', 'unreachable')})")
        elif loc.kind == "local" and f is not None:
            if co.upload_big(f, f"/content/output/{C.NAME}/{vm_name}"):
                if opt and (f.parent / "optimizer.pt").exists():
                    co.upload_big(f.parent / "optimizer.pt", f"/content/output/{C.NAME}/optimizer.pt")
                C.log(f"  {vm_name}: uploaded from this PC"); return True
    if f is None:
        C.log(f"  {vm_name}: MISSING in every read location ({', '.join(l.raw for l in plan.read) or 'none configured'})")
    return False


def eval_only(ckpt_text, keep=False, drive=False, profile=None):
    """`cc_train.py eval --ckpts 3000,3500,final`: GPU + env, put those checkpoints on the VM (Drive copy on the VM when
    mounted, else upload from <out>), render the reference sheets, download, release the VM (unless --keep).
    No dataset upload, no training."""
    from . import session as se, checks as chk
    steps, final = parse_ckpts(ckpt_text)
    n = len(steps) + (1 if final else 0)
    if getattr(C, "EVAL_TIER", "full") == "quick" and n <= 4:
        C.log(f"NOTE: --eval-tier quick with {n} checkpoints. Quick is for screening 8+ checkpoints; with 4 or fewer the full "
              "tier costs little more and is what a final pick should use (drop --eval-tier quick).")
    have, missing = local_ckpts(steps, final)
    sizes = {}
    if missing:   # not on this PC: the HF repo (or Drive with --drive) serves them; images still come back to <out> on this PC
        from .stores import StoreError
        name_of = lambda s: f"{C.NAME}_{int(s):09d}.safetensors" if s != "final" else f"{C.NAME}.safetensors"
        try:
            from . import train as _tr
            remote, _loc = _tr.remote_run()
        except StoreError as e:
            remote = {}
            C.log(f"HF listing failed: {e}")
        on_hf = [m for m in missing if name_of(m) in remote]
        gone = [m for m in missing if m not in on_hf]
        if gone and not drive:
            sys.exit(f"MISSING checkpoints: {', '.join(gone)} (not in {C.LOCAL_OUT}, not in the HF read locations "
                     f"{[l.raw for l in C.storage_plan().hf_read()] or 'none configured'}). Add --drive to try the Drive copy, or set HF_RUNS_REPO")
        if on_hf:
            C.log(f"not on this PC: {', '.join(on_hf)} -> taken from the HF repo on the VM")
        if gone:
            C.log(f"not on this PC or the HF repo: {', '.join(gone)} -> taken from Google Drive on the VM (--drive)")
        for m in missing:
            have.append((name_of(m), None)); sizes[name_of(m)] = remote.get(name_of(m))
        Path(C.LOCAL_OUT).mkdir(parents=True, exist_ok=True)
    if not have:
        sys.exit("nothing to render: pass --ckpts, e.g. --ckpts 3000,3500,final")
    C.log(f"eval only: {', '.join(n for n, _ in have)} | model {C.MODEL} | out {C.LOCAL_OUT}")
    C.STATE["eval_only"] = True
    if not chk.check():
        sys.exit(1)
    g = se.acquire()
    if se.bootstrap(g, drive, data=False) is not True:
        co.keep_notice("eval STOPPED: setup failed"); sys.exit(1)
    co.vm(f"mkdirs('/content/output/{C.NAME}')", timeout=60)
    for vm_name, f in have:
        if not put_ckpt(vm_name, f, opt=False, size=sizes.get(vm_name)):
            co.keep_notice(f"eval STOPPED: could not put {vm_name} on the VM"); sys.exit(1)
    C.STATE["phase"] = "eval"
    turbo_eval(steps=steps, final=final, profile=profile)
    if not keep:
        co.colab("stop", "-s", C.SESSION, timeout=180); C.log("VM released")
