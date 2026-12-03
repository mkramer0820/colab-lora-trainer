"""Training control on the VM: resume upload, start, checkpoint download (sync), OOM fallback, status.json + watch, run-note stats."""
import json, os, re, shutil, time
from pathlib import Path
from . import common as C
from . import colab as co


def newest_ckpt():
    """(path, step) of the newest numbered checkpoint in LOCAL_OUT, or None."""
    ck = sorted(C.LOCAL_OUT.glob(f"{C.NAME}_*.safetensors"))
    m = ck and re.search(r"_(\d{6,})\.safetensors$", ck[-1].name)
    return (ck[-1], int(m.group(1))) if m else None


def remote_run():
    """(files, location): {file: size} of this run in the first HF read location that holds it ({} and the first location when none
    does), or ({}, None) when no HF location is configured. Raises StoreError when a listing FAILS (unknown is not 'empty')."""
    plan = C.storage_plan()
    locs = plan.hf_read()
    for loc in locs:
        files = plan.adapter(loc).list(C.NAME)
        if files:
            return files, loc
    return {}, (locs[0] if locs else None)


def remote_newest():
    """(file name, step, size, location) of the highest-numbered checkpoint in the HF read locations, or None."""
    files, loc = remote_run()
    best = None
    for n, sz in files.items():
        m = re.fullmatch(re.escape(C.NAME) + r"_(\d{6,})\.safetensors", n)
        if m and (best is None or int(m.group(1)) > best[1]):
            best = (n, int(m.group(1)), sz, loc)
    return best


def resume_step():
    """Step of the newest checkpoint to resume from, on this PC or in the HF repo; None when there is none. Raises StoreError."""
    loc, rem = newest_ckpt(), remote_newest()
    steps = [x[1] for x in (loc, rem) if x]
    return max(steps) if steps else None


def push_resume():
    """Put the newest step checkpoint + optimizer on the VM (from the HF repo when it has a newer one than this PC, else by the read
    order: HF, Drive if on, this PC) so a fresh VM resumes instead of restarting.
    Returns the step, 0 when there is nothing to resume, or None when it failed (then do NOT start)."""
    from .stores import StoreError
    ck = sorted(C.LOCAL_OUT.glob(f"{C.NAME}_*.safetensors"))
    try:
        rem = remote_newest()
    except StoreError as e:
        C.log(f"ERROR resume: {e}. Not starting: an unreadable HF repo could hide a checkpoint and the run would restart at step 0")
        return None
    lstep = int(re.search(r"_(\d{6,})\.safetensors$", ck[-1].name).group(1)) if ck else -1
    if not ck and not rem:
        return 0
    co.vm(f"mkdirs('/content/output/{C.NAME}')", timeout=60)
    from .evalrun import put_ckpt   # read order from the storage plan
    if rem and rem[1] > lstep:
        name, step = rem[0], rem[1]
        C.log(f"newest checkpoint is in the HF repo (step {step}; this PC has {'step %d' % lstep if ck else 'none'})")
        if not put_ckpt(name, None, opt=not C.FRESH_OPT, size=rem[2]):
            return None
    else:
        name, step = ck[-1].name, lstep
        if not put_ckpt(ck[-1].name, ck[-1], opt=not C.FRESH_OPT):
            return None
    c = co.vm(f"clean_run_dir({C.NAME!r})", timeout=60) or {}
    if c.get("moved"):
        C.log(f"  moved out of the run folder: {c['moved']}")
    C.log(f"resume from {name} (step {step})")
    return step


def start(level):
    c = co.vm(f"write_config({C.NAME!r}, {C.STEPS}, {level}, save_every={C.SAVE_EVERY}, lr={C.LR}, rank={C.RANK}, model={C.MODEL!r}, batch={C.BATCH}, gc={C.GC}, sample_every={C.SAMPLE_EVERY})")
    if not c or not c.get("ok"):
        return False
    C.log(f"level {level}: {c['desc']}")
    s = co.vm(f"start({C.NAME!r})", timeout=120)
    if not s or not s.get("ok"):
        C.log(f"ERROR start: {s}"); return False
    C.log("training started" if "pid" in (s or {}) else s.get("note", ""))
    return True


def fetch_samples(rels):
    """C6: download several sample images with one tar + one scp. Falls back to one download per file when packing or the
    transfer fails (then nothing is lost, only slower). Returns how many files arrived."""
    import tarfile, tempfile
    if len(rels) < 2:
        return sum(1 for r in rels if co.download(f"/content/output/{C.NAME}/{r}", C.LOCAL_OUT / r))
    tar_vm = f"/content/samples_batch_{C.NAME}.tar"
    r = co.vm(f"pack_files('/content/output/{C.NAME}', {list(rels)!r}, {tar_vm!r})", timeout=300) or {}
    tmp = Path(tempfile.gettempdir()) / Path(tar_vm).name
    got, want = 0, set(rels) - set(r.get("missing") or [])
    if r.get("ok") and co.scp_get(tar_vm, tmp):
        base = C.LOCAL_OUT.resolve()
        with tarfile.open(tmp) as t:
            for m in t.getmembers():
                dst = (C.LOCAL_OUT / m.name).resolve()
                if not m.isfile() or m.name not in want or base not in dst.parents:
                    continue                         # never write outside the run folder
                dst.parent.mkdir(parents=True, exist_ok=True)
                with t.extractfile(m) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f)
                got += 1
        tmp.unlink(missing_ok=True)
    for rel in sorted(want):
        if not (C.LOCAL_OUT / rel).exists() and co.download(f"/content/output/{C.NAME}/{rel}", C.LOCAL_OUT / rel):
            got += 1
    return got


def pc_wants(rel, full=False):
    """--pc-copy: full = everything, light = samples only, none = nothing. full=True forces everything (rescue copy)."""
    mode = "full" if full else C.PC_COPY
    return mode == "full" or (mode == "light" and rel.startswith("samples/"))


def sync(files, seen, final=False, opt_mtime=0, full=False):
    """Download checkpoints/samples that are new or changed. While training, only files whose size held steady since the
    last poll (finished writing). optimizer.pt is rewritten in place at every save, so it is fetched with each new checkpoint.
    Which files come to this PC depends on --pc-copy (full / light = samples / none); full=True overrides it."""
    got, batch = 0, []
    for rel, size in sorted(files.items()):
        if rel == "optimizer.pt" or not pc_wants(rel, full):
            continue
        loc = C.LOCAL_OUT / rel
        is_final = final and rel == f"{C.NAME}.safetensors"
        # the unnumbered final of an older run has the same size as the new one: fetch it once per run regardless
        if loc.exists() and loc.stat().st_size == size and not (is_final and not seen.get("_final_have")):
            continue
        if not final and seen.get(rel) != size:
            continue
        if rel.startswith("samples/") and co._use_scp():
            batch.append(rel); continue   # C6: all new samples of this poll come in one tar (one ssh connection, not one each)
        if co.download(f"/content/output/{C.NAME}/{rel}", loc):
            got += 1
            if is_final:
                seen["_final_have"] = size
    if batch:
        got += fetch_samples(batch)
    # optimizer.pt is overwritten in place at every save (same size each time), so track its save time instead:
    # fetch it once its mtime has held still for one poll and differs from the copy we have.
    om = opt_mtime or 0
    if om and pc_wants("optimizer.pt", full) and seen.get("_opt_seen") == om and seen.get("_opt_have") != om:
        if co.download(f"/content/output/{C.NAME}/optimizer.pt", C.LOCAL_OUT / "optimizer.pt"):
            got += 1; seen["_opt_have"] = om
    fin, num = C.LOCAL_OUT / f"{C.NAME}.safetensors", C.LOCAL_OUT / f"{C.NAME}_{C.STEPS:09d}.safetensors"
    if final and pc_wants(f"{C.NAME}.safetensors", full) and fin.exists() and seen.get("_final_have") and not num.exists():   # A2: resume finds the true last step
        shutil.copyfile(fin, num)
        C.log(f"  final checkpoint also saved as {num.name} (resume picks the highest-numbered file)")
    keep = {k: seen[k] for k in ("_opt_have", "_final_have") if k in seen}
    seen.clear(); seen.update(files); seen.update(keep); seen["_opt_seen"] = om
    return got


def save_cache_listing():
    """C3: after a run, record the model cache file list (>1 MB) in docs/runs/<model>_hf_cache_files.txt, once per model, over the
    run's own ssh connection. Never raises. Copy the files training needed into models.json as prefetch_files to enable prefetch."""
    dst = C.ROOT / "docs" / "runs" / f"{C.MODEL}_hf_cache_files.txt"
    if dst.exists():
        return None
    r = co.vm("hf_cache_list()", timeout=120) or {}
    if not r.get("ok") or not r.get("files"):
        C.log("model cache listing SKIPPED (VM did not answer or cache empty)"); return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text("# size_bytes  path relative to hf_cache/hub (models--<org>--<name>/snapshots/<rev>/<file>); recorded by cc_train after a run\n" +
                   "".join(f"{sz} {p}\n" for sz, p in r["files"]), encoding="utf-8")
    C.log(f"model cache listing -> {dst} ({len(r['files'])} files). To enable prefetch, put the needed ones into cli/models.json "
          f"as prefetch_files: [{{\"repo\": \"org/name\", \"file\": \"path/in/repo\"}}, ...]")
    return dst


def wait_hub_upload(name, max_min=15, every=30):
    """C4: before the VM is released, wait until the VM's Hub uploader has nothing pending (final checkpoint included).
    Gives up after max_min minutes with a clear line; never raises. Returns True when everything is uploaded."""
    t0 = time.time()
    while time.time() - t0 < max_min * 60:
        hs = co.vm(f"hub_status({name!r})", timeout=60) or {}
        if hs.get("ok") and not hs.get("pending") and hs.get("loop"):
            C.log(f"Hub upload complete ({hs.get('uploaded', 0)} files this session, last {hs.get('last', '-')})"); return True
        C.log(f"waiting for the Hub upload: {hs.get('pending', '?')} pending" + (f", ERROR {hs['error']}" if hs.get("error") else ""))
        time.sleep(every)
    C.log(f"STORE FAIL: the HF upload is NOT finished after {max_min} min: files still on the VM would be lost when it is released."
          + (" Checkpoints are on the PC anyway; use scripts/push_ckpts_to_hub.py to upload them" if C.PC_COPY == "full" else
             " --pc-copy is not full, so go downloads them to this PC now"))
    return False


def next_oom_step(level, batch, gc):
    """Smarter out-of-memory fallback, in this order (each step resumes from the last checkpoint):
    1. gradient checkpointing off -> turn it on, same level and batch
    2. batch > 1 -> batch 1, same level
    3. otherwise the next memory level (as before)
    Returns (level, batch, gc, why), or None when nothing is left (level 3, batch 1, checkpointing on)."""
    if not gc:
        return level, batch, True, "gradient checkpointing was off -> turned on (same level, same batch)"
    if batch > 1:
        return level, 1, gc, f"batch {batch} -> 1 (same level, checkpointing on)"
    if level < C.MAX_LEVEL:
        return level + 1, batch, gc, f"level {level} -> {level + 1} (batch 1, checkpointing on)"
    return None


def handle_oom(st):
    """Called when status shows an out-of-memory crash. Applies the next fallback step, restarts, returns True;
    False when nothing is left. --level / --batch / --no-gc only set the starting point: this changes BATCH and GC."""
    nxt = next_oom_step(st["level"], C.BATCH, C.GC)
    if not nxt:
        return False
    level, C.BATCH, C.GC, why = nxt
    peak = f", VRAM peak {st['vram_peak_gb']} of {st['vram_total_gb']} GB" if st.get("vram_peak_gb") else ""
    C.log(f"OUT OF MEMORY at step {st['step']} (level {st['level']}{peak}) -> {why}; resuming from the last checkpoint"
        + ("" if st.get("ckpts") else " (no checkpoint yet: this restarts at step 0)"))
    co.vm(f"stop({C.NAME!r})")
    start(level)
    return True


def session_listed():
    """True/False: does `colab sessions` still list SESSION? None when the listing itself failed (unknown)."""
    rc, out, err = co.colab("sessions", timeout=120)
    if rc != 0:
        return None
    return f"[{C.SESSION}]" in out


def run_note_path():
    return C.ROOT / "docs" / "runs" / f"{time.strftime('%Y-%m-%d')}_{C.NAME}.md"


def append_run_note(polls, peak_gb):
    """End of go: append steps/min, peak VRAM and the checkpoint list to docs/runs/<date>_<run>.md (created as a stub if it does
    not exist; existing text is never changed)."""
    run = [(t, s_) for t, s_ in polls if s_ is not None]
    spm = ""
    if len(run) >= 2 and run[-1][0] > run[0][0] and run[-1][1] > run[0][1]:
        spm = f"{(run[-1][1] - run[0][1]) / ((run[-1][0] - run[0][0]) / 60):.1f}"
    ck = sorted(f.name for f in C.LOCAL_OUT.glob("*.safetensors"))
    f = run_note_path()
    new = not f.exists()
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a", encoding="utf-8") as fh:
        if new:
            fh.write(f"# {C.NAME} ({time.strftime('%Y-%m-%d')}) - auto-created stub, add settings, outputs, results and decisions\n")
        fh.write(f"\n## Auto stats (cc_train, {time.strftime('%Y-%m-%d %H:%M')})\n"
                 f"- model {C.MODEL}, steps {C.STEPS}, rank {C.RANK}, lr {C.LR}, batch {C.BATCH}, gradient checkpointing {'on' if C.GC else 'off'}, "
                 f"save every {C.SAVE_EVERY}\n"
                 f"- speed: {spm or 'n/a'} steps/min (this go run)\n"
                 f"- peak VRAM: {peak_gb or 'n/a'} GB\n"
                 f"- checkpoints in {C.LOCAL_OUT}: {', '.join(ck) if ck else 'none'}\n")
    return f


def status_file():
    return C.LOCAL_OUT / "status.json"


def fmt_status(st, got, dtxt):
    peak = f" (peak {st['vram_peak_gb']})" if st.get("vram_peak_gb") else ""
    return (f"step {st['step']}/{C.STEPS} | loss {st['loss']} | VRAM {st['vram_used_gb']}/{st['vram_total_gb']} GB{peak} | "
            f"GPU {st['util']}% | level {st['level']} b{C.BATCH} {'gc' if C.GC else 'no-gc'} | ckpts {st['ckpts']} | +{got} files | {dtxt}")


def write_status(doc):
    """A4b: `go` owns the single ssh connection Colab allows, so it writes what it sees to <out>/status.json after every
    poll; `cc_train.py watch` and `status` read that file instead of opening a second connection."""
    f = status_file()
    doc = {**doc, "updated": time.time(), "updated_str": time.strftime("%Y-%m-%d %H:%M:%S"), "session": C.SESSION,
           "name": C.NAME, "steps": C.STEPS, "phase": C.STATE.get("phase", ""), "pid": os.getpid()}
    try:
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(doc), encoding="utf-8"); os.replace(tmp, f)
    except OSError:
        pass   # a reader has it open right now; the next poll rewrites it


def watch(every=30, once=False, out=print):
    """Read-only monitor: shows the status.json written by the running `go`. Makes NO colab/ssh call, so it never
    competes with `go` for the single ssh connection."""
    f = status_file()
    while True:
        if not f.exists():
            out(time.strftime("%H:%M:%S ") + f"no status yet ({f}). Is `go` running for run '{C.NAME}'?")
        else:
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
                age = int(time.time() - d["updated"])
                gone = d.get("pid") and not C._pid_alive(d["pid"])
                flags = (", go NOT running (PID gone)" if gone else "") + (", STALE" if age > 2 * C.POLL_SEC + 60 and not gone else "")
                out(f"{d.get('line', '')}  [{d.get('phase', '')}, updated {age}s ago{flags}]")
            except (OSError, ValueError, KeyError) as e:
                out(time.strftime("%H:%M:%S ") + f"status.json unreadable ({e}); retrying")
        if once:
            return
        try:
            time.sleep(every)
        except KeyboardInterrupt:
            return
