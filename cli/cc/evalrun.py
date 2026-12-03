"""Reference sheets (eval) after training, or on their own with `cc_train.py eval`.
Driver (--eval-driver toolkit|fast) and tier (--eval-tier full|quick) come from cc.common (EVAL_DRIVER, EVAL_TIER, EVAL_BATCH)."""
import json, shutil, sys, time
from pathlib import Path
from . import common as C
from . import colab as co


def turbo_eval(steps=None, final=True):
    """After training, on the same VM: render reference images on the model's eval_repo (models.json) for every 500-step checkpoint from 1500 and
    the final one (+ Wistfall stack test if Drive is mounted), then download the grids to <out>/eval_turbo/."""
    if not co.upload(C.EVAL_PROMPTS, "/content/eval_prompts.json"):
        C.log("eval SKIPPED: upload of eval_prompts.json failed"); return
    if C.EVAL_DRIVER == "fast" and not co.upload(C.EVAL_FAST, "/content/eval_fast.py"):
        C.log("eval SKIPPED: upload of eval_fast.py failed (or use --eval-driver toolkit)"); return
    r = co.vm(eval_call(steps, final), timeout=60)
    if not r or not r.get("ok"):
        C.log(f"eval SKIPPED: {r}"); return
    C.log(f"reference sheets started ({json.load(open(C.MODELS_JSON))[C.MODEL]['eval_label']}, driver {C.EVAL_DRIVER}"
          f"{' UNVERIFIED' if C.EVAL_DRIVER == 'fast' else ''}, tier {C.EVAL_TIER}): {', '.join(r['candidates'])} x "
          f"{r.get('scenes') or 18} scenes (5-15 min per checkpoint at full tier + one model download)")
    t0, st = time.time(), {}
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
    if st.get("tail") and not st.get("files"):
        C.log("eval produced no grids. Last log lines:\n  " + "\n  ".join(st["tail"]))
    dest = C.LOCAL_OUT / "eval_turbo"
    sub = Path(".") if C.EVAL_TIER == "full" else Path("quick")   # quick tier: eval_turbo/quick/ (never mixes with full)
    if st.get("files") and co._use_scp() and fetch_packed("/content/eval_turbo", dest):
        n = sum(1 for f in st["files"] if Path(f).parent == Path("/content/eval_turbo") / sub)
        C.log(f"  eval sheets + full-size images -> {dest / sub} ({n} sheets, one transfer)")
        C.log(f"  full-size images: {dest / sub}\\<checkpoint>\\NN.jpg (NN = scene number on the sheets)")
        return
    for f in st.get("files", []):
        rel = Path(f).relative_to("/content/eval_turbo")   # sheets at the top, full-size images in <checkpoint>/NN.jpg
        if co.download(f, dest / rel) and rel.parent in (Path("."), Path("quick")):
            C.log(f"  eval -> {dest / rel}")
    C.log(f"  full-size images: {dest / sub}\\<checkpoint>\\NN.jpg (NN = scene number on the sheets)")


def eval_call(steps=None, final=True):
    """The vm_job.eval_start(...) call. Default driver/tier/batch -> exactly the call older versions sent."""
    call = f"eval_start({C.NAME!r}, model={C.MODEL!r}, steps={steps!r}, final={final!r}"
    if C.EVAL_DRIVER != "toolkit":
        call += f", driver={C.EVAL_DRIVER!r}"
    if C.EVAL_TIER != "full":
        call += f", tier={C.EVAL_TIER!r}"
    if C.EVAL_BATCH != 2:
        call += f", batch={int(C.EVAL_BATCH)}"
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


def put_ckpt(vm_name, f, opt=False):
    """Put one checkpoint (+ optimizer.pt when opt) into the VM's run folder, trying the sources in storage.json order:
    hub (private HF repo, fastest), drive (copy on the VM), upload (from this PC)."""
    S = C.storage()
    for src in S["order"]:
        if src == "hub" and S["hub_repo"]:
            r = co.vm(f"fetch_from_hub({S['hub_repo']!r}, {C.NAME!r}, {vm_name!r}, {f.stat().st_size}, opt={opt!r})",
                      timeout=1800) or {}
            if r.get("ok"):
                C.log(f"  {vm_name}: downloaded from the Hub ({S['hub_repo']})"); return True
            C.log(f"  {vm_name}: Hub not used ({r.get('error', 'unreachable')})")
        elif src == "drive":
            r = co.vm(f"resume_from_drive({C.NAME!r}, {vm_name!r}, {f.stat().st_size}, opt={opt!r})", timeout=600) or {}
            if r.get("ok"):
                C.log(f"  {vm_name}: copied from the Drive copy on the VM"); return True
            C.log(f"  {vm_name}: Drive not used ({r.get('error', 'unreachable')})")
        elif src == "upload":
            if co.upload_big(f, f"/content/output/{C.NAME}/{vm_name}"):
                if opt and (f.parent / "optimizer.pt").exists():
                    co.upload_big(f.parent / "optimizer.pt", f"/content/output/{C.NAME}/optimizer.pt")
                C.log(f"  {vm_name}: uploaded from this PC"); return True
    return False


def eval_only(ckpt_text, keep=False, drive=False):
    """`cc_train.py eval --ckpts 3000,3500,final`: GPU + env, put those checkpoints on the VM (Drive copy on the VM when
    mounted, else upload from <out>), render the reference sheets, download, release the VM (unless --keep).
    No dataset upload, no training."""
    from . import session as se, checks as chk
    steps, final = parse_ckpts(ckpt_text)
    have, missing = local_ckpts(steps, final)
    if missing:
        sys.exit(f"MISSING local checkpoints in {C.LOCAL_OUT}: {', '.join(missing)}")
    if not have:
        sys.exit("nothing to render: pass --ckpts, e.g. --ckpts 3000,3500,final")
    C.log(f"eval only: {', '.join(n for n, _ in have)} | model {C.MODEL} | out {C.LOCAL_OUT}")
    C.STATE["eval_only"] = True
    if not chk.check():
        sys.exit(1)
    g = se.acquire()
    if se.bootstrap(g, drive, data=False) is not True:
        C.log("STOP: setup failed. VM kept; run eval again to retry, or stop to release it."); sys.exit(1)
    co.vm(f"mkdirs('/content/output/{C.NAME}')", timeout=60)
    for vm_name, f in have:
        if not put_ckpt(vm_name, f, opt=False):
            C.log(f"STOP: could not put {vm_name} on the VM. VM kept."); sys.exit(1)
    C.STATE["phase"] = "eval"
    turbo_eval(steps=steps, final=final)
    if not keep:
        co.colab("stop", "-s", C.SESSION, timeout=180); C.log("VM released")
