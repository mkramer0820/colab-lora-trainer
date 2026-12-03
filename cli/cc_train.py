"""LoRA training through the Colab CLI, run from your PC (Windows PowerShell 7, or any shell with Python 3.10+).

Project settings (trigger, file prefix, session name, default run name) are in project.json at the repo root.

    python cli/cc_train.py smoke [--drive]  tests every CLI step on a small CPU session (new/upload/exec/download/stop), then releases it
    Options for every command: --zip PATH (dataset zip), --out DIR (checkpoint download folder)
    python cli/cc_train.py check      dry run: CLI + login, zip, HF token, files. Creates no session, spends nothing.
    python cli/cc_train.py go         get an A100 (retries until one is free), set up, upload, train, monitor, download
                                      every checkpoint to Drive, recover from out-of-memory and lost sessions, stop the VM.
    python cli/cc_train.py probe --model <m> [--go] [--candidates 1:off,2:on,3:on,4:on] [--keep]
                                      settings probe: ~10 steps per (batch, checkpointing) candidate on the largest bucket, picks the
                                      fastest under 90% VRAM, writes best_<vram>gb into models.json; `go` then uses it (UNVERIFIED on a GPU).
                                      Dry run without --go.
    python cli/cc_train.py status     one status line from the running session
    python cli/cc_train.py watch      read-only monitor of the running `go` (reads <out>/status.json; no colab call, so it never
                                      competes with go for the single ssh connection Colab allows). --once, --every N
    python cli/cc_train.py eval --ckpts 3000,3500,final   reference sheets only for those checkpoints (GPU, no training)
                                      --eval-tier quick|full (default full), --eval-driver toolkit|fast (default toolkit;
                                      fast = model loaded once, UNVERIFIED), --eval-batch N (fast only, default 2)
    python cli/cc_train.py stop       stop training and release the VM (checkpoints already downloaded stay)
    python cli/cc_train.py sshtest [--go] [--mb 400] --session NAME   test the ssh transport on an EXISTING session

Transport (track A0): every VM call runs over `colab ssh` (vm_job.py called from the shell) and files move with scp through
`colab ssh --proxy-mode`; the Jupyter kernel is not used (only `colab drivemount`, new, stop, sessions). If ssh fails the call
falls back to `colab exec` / `colab upload` once and logs WARN. --no-ssh / --no-scp switch the new path off.
SSH key: --ssh-key, else COLAB_SSH_KEY in .env, else ~/.ssh/colab_ed25519.pub (`check` prints which one it uses).

Ctrl-C during `go` only stops this script; the VM keeps training. Run `go` again to re-attach (it reuses the session).
"""
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # the `cc` package sits next to this file
from cc import common as C
from cc import colab as co
from cc import train as tr
from cc import session as se
from cc import evalrun as ev
from cc import checks as chk
from cc import probe as probe_mod


def go(keep=False, drive=False):
    if not chk.check():
        sys.exit(1)
    first, setup_fails = True, 0
    while True:   # one pass per session
        g = se.acquire()
        M = json.load(open(C.MODELS_JSON))[C.MODEL]
        level = C.LEVEL if C.LEVEL is not None else (M["level_80"] if g["vram_gb"] >= 70 else M["level_40"])
        if first:
            probe_mod.apply_best(M, g["vram_gb"])
        b = se.bootstrap(g, drive)
        if b is not True:
            setup_fails += 1
            alive = co.vm("gpu()", timeout=60, tries=1)
            if setup_fails >= 3 or (b == "upload_failed" and alive):
                co.colab("stop", "-s", C.SESSION, timeout=180)
                C.log(f"STOP: setup failed {setup_fails}x ({'dataset upload' if b == 'upload_failed' else 'session unreachable'}). "
                    "VM released so it stops costing units. Send me the RAW lines above.")
                sys.exit(1)
            C.log(f"setup failed ({setup_fails}/3), session {'still alive' if alive else 'gone'} -> retrying"); continue
        setup_fails = 0
        st = co.vm(f"status({C.NAME!r}, {C.STEPS})") or {}
        if not st.get("running"):
            pushed = C.STATE.pop("resume", "unset")   # bootstrap already uploaded the resume files during the env build
            if pushed == "unset":                    # replacement session, or nothing to resume: push now
                pushed = tr.push_resume()
            if pushed is None:
                C.log("STOP: checkpoint upload failed, not starting (it would retrain from step 0). VM kept; run go again to retry.")
                sys.exit(1)
            level = level if C.LEVEL is not None else max(level, st.get("level", -1))   # --level wins over the VM record
            if not tr.start(level):
                C.log("start failed -> new session"); continue
        C.STATE["phase"] = "training"
        if drive and not C.STATE.get("drive_ok"):   # retry once after start if the early mount was missed
            if not first:
                C.log("new session: Drive has to be mounted again on it")
            C.STATE["drive_ok"] = se.mount_drive()
        first = False
        co.vm(f"drive_sync_start({C.NAME!r})")
        hub = C.storage().get("hub_repo") or ""
        if hub:   # C4: each new checkpoint + optimizer.pt is also uploaded to the private Hub repo from the VM (UNVERIFIED on a real VM)
            h0 = co.vm(f"hub_sync_start({C.NAME!r}, {hub!r})", timeout=60) or {}
            C.log(f"Hub upload from the VM -> {hub}/{C.NAME}/ " + ("started" if h0.get("ok") else f"NOT started: {h0.get('error', h0)}"))
        seen, fails, crash_step, polls, peak = {}, 0, -1, [], 0
        while True:
            time.sleep(C.POLL_SEC)
            st = co.vm(f"status({C.NAME!r}, {C.STEPS})")
            if st is None:
                fails += 1
                tr.write_status({"line": f"session unreachable ({fails}x in a row)", "unreachable": fails})
                if fails >= 3:
                    listed = tr.session_listed()   # A5: abandon only when Colab no longer lists the session
                    if listed is False:
                        C.log(f"session unreachable {fails}x and `colab sessions` no longer lists '{C.SESSION}' -> getting a new "
                            "one, will resume from the last downloaded checkpoint")
                        break
                    C.log(f"session unreachable {fails}x but " + ("`colab sessions` still lists it" if listed else
                        "`colab sessions` failed too") + " -> NOT abandoning, polling again (a Drive prompt or a busy ssh "
                        "connection can look like this)")
                continue
            fails = 0
            polls.append((time.time(), st["step"] if st.get("running") else None)); peak = max(peak, st.get("vram_peak_gb", 0) or 0)
            got = tr.sync(st["files"], seen, opt_mtime=st.get("opt_mtime", 0))
            dr = co.vm(f"drive_status({C.NAME!r})", timeout=60) or {}
            dtxt = f"Drive {dr.get('copied', 0)} copied" if dr.get("mounted") else "Drive off"
            if dr.get("error"):
                dtxt += f" ERROR {dr['error'][:80]}"
            if hub:
                hs = co.vm(f"hub_status({C.NAME!r})", timeout=60) or {}
                dtxt += f" | Hub {hs.get('uploaded', 0)} up, {hs.get('pending', 0)} pending" + (f" ERROR {hs['error'][:80]}" if hs.get("error") else "")
            line = tr.fmt_status(st, got, dtxt)
            C.log(line)
            tr.write_status({"line": line, "status": {k: v for k, v in st.items() if k != "files"}, "drive": dtxt})
            if st["running"]:
                continue
            if st["final"]:
                time.sleep(30); fs = co.vm(f"status({C.NAME!r}, {C.STEPS})") or st
                tr.sync(fs["files"], seen, final=True, opt_mtime=fs.get("opt_mtime", 0)); seen["_opt_seen"] = fs.get("opt_mtime", 0)
                tr.sync(fs["files"], seen, final=True, opt_mtime=fs.get("opt_mtime", 0))
                C.log(f"DONE. Checkpoints in {C.LOCAL_OUT}")
                if hub:
                    tr.wait_hub_upload(C.NAME)
                try:
                    tr.save_cache_listing()
                except Exception as e:
                    C.log(f"model cache listing SKIPPED: {e}")
                C.STATE["phase"] = "done"; tr.write_status({"line": f"DONE: step {fs['step']}/{C.STEPS}, checkpoints in {C.LOCAL_OUT}"})
                try:   # checkpoint comparison grid: rows = steps, columns = sample prompts
                    from make_grid import make_grid
                    labs = [p["label"] for p in json.load(open(C.EVAL_PROMPTS))["prompts"]] if C.EVAL_PROMPTS.exists() else None
                    g = make_grid(str(C.LOCAL_OUT), labs)
                    if g:
                        C.log(f"comparison grid: {g}")
                except Exception as e:
                    C.log(f"grid SKIPPED: {e}")
                try:
                    C.log(f"run note stats appended to {tr.append_run_note(polls, peak)}")
                except Exception as e:
                    C.log(f"run note stats SKIPPED: {e}")
                if C.TURBO_EVAL:
                    ev.turbo_eval()
                if not keep:
                    co.colab("stop", "-s", C.SESSION, timeout=180); C.log("VM released")
                return
            if st["oom"] and tr.handle_oom(st):
                continue
            tail = "\n".join(st.get("tail", []))
            if "429" in tail or "Too Many Requests" in tail:
                C.log("model download refused by Hugging Face (429 Too Many Requests) -> waiting 5 min, then retrying "
                    "(download resumes from the cache)")
                time.sleep(300); tr.start(st["level"]); continue
            if "Weights only load failed" in tail and not C.STATE.get("opt_dropped"):
                C.STATE["opt_dropped"] = True
                C.log("optimizer.pt could not be loaded (torch weights_only) -> moved aside on the VM; resuming the step "
                    "checkpoint with a fresh optimizer")
                co.vm(f"stop({C.NAME!r})"); co.vm(f"rm_optimizer({C.NAME!r})", timeout=60); tr.start(st["level"]); continue
            if crash_step == st["step"]:
                C.log("ERROR: crashed twice at the same step, not an out-of-memory error. Stopping. Last log lines:\n  " +
                    "\n  ".join(st.get("tail", [])))
                sys.exit(1)
            crash_step = st["step"]
            C.log("training died -> restarting once from the last save. Last log lines:\n  " + "\n  ".join(st.get("tail", [])))
            tr.start(st["level"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "smoke", "go", "status", "stop", "sshtest", "watch", "eval", "probe"])
    ap.add_argument("--session", help=f"Colab session name (default {C.SESSION})")
    ap.add_argument("--colab-config", help="separate colab session-state file, passed to every colab call as `colab --config FILE` "
                    "(default: COLAB_CONFIG in .env, else colab's own file)")
    ap.add_argument("--ssh-key", help="SSH public key for `colab ssh` (default: COLAB_SSH_KEY in .env, else ~/.ssh/colab_ed25519.pub)")
    ap.add_argument("--no-ssh", action="store_true", help="old transport: VM calls through `colab exec` (the Jupyter kernel)")
    ap.add_argument("--no-scp", action="store_true", help="old transport: files through `colab upload/download` (16 MB parts)")
    ap.add_argument("--go", action="store_true", help="sshtest or probe: really run (default is a dry run)")
    ap.add_argument("--mb", type=int, default=400, help="sshtest: size of the dummy file in MB (default 400)")
    ap.add_argument("--upload-workers", type=int, default=1, help="parallel part uploads in the `colab upload` fallback "
                    "(default 1; ignored by scp, which is one connection). Test 2 on a real VM before relying on it")
    ap.add_argument("--every", type=int, default=30, help="watch: seconds between reads of status.json (default 30)")
    ap.add_argument("--once", action="store_true", help="watch: print once and exit")
    ap.add_argument("--ckpts", help="eval: checkpoints to render, e.g. 3000,3500,final (eval only: no training, no dataset)")
    ap.add_argument("--eval-driver", choices=["toolkit", "fast"], default="toolkit",
                    help="eval/go: toolkit (default, tested) = one AI Toolkit run.py per checkpoint; fast = cli/eval_fast.py, "
                    "model loaded once, LoRA swapped per checkpoint, batched (UNVERIFIED: not yet run on a GPU)")
    ap.add_argument("--eval-tier", choices=["full", "quick"], default="full",
                    help="eval/go: full (default) = all 18 scenes at full size/steps -> eval_turbo\\; quick = the 8 'quick' scenes "
                    "of the prompts file at 768 px, max 20 steps -> eval_turbo\\quick\\ (screen every checkpoint, then full for the picks)")
    ap.add_argument("--eval-batch", type=int, default=2, help="eval/go with --eval-driver fast: images per render call "
                    "(default 2; drops to 1 on out-of-memory or peak VRAM > 90%%)")
    ap.add_argument("--candidates", help="probe: batch:gc list, e.g. 1:off,2:on,3:on,4:on (default)")
    ap.add_argument("--keep", action="store_true", help="keep the VM after training (for eval)")
    ap.add_argument("--ask-min", type=int, help=f"go: minutes one GPU request waits before giving up and retrying (default {C.ASK_MIN})")
    ap.add_argument("--model", default="krea2", help="base model id from cli/models.json: krea2 (default), moss, flux3_klein")
    ap.add_argument("--a100-40", action="store_true", help="go: request only the plain A100 (40 GB), never --high-mem")
    ap.add_argument("--retry-sec", type=int, help="go: seconds between GPU requests (default 90-180, random)")
    ap.add_argument("--no-eval", action="store_true", help="go: skip the reference sheets after training (render later with `eval`)")
    ap.add_argument("--drive", action="store_true", help="go/smoke: mount Google Drive on the VM (browser approval in this "
                    "terminal) and copy checkpoints + samples to MyDrive/<drive_folder from project.json>/<name>/ as well")
    ap.add_argument("--any-a100", action="store_true", help="go: alternate requests with and without --high-mem, to also "
                    "accept a 40 GB A100 (trains with smaller samples, falls back to 8-bit if it runs out of memory)")
    ap.add_argument("--quiet", action="store_true", help="do not print full raw CLI responses on screen (still logged)")
    ap.add_argument("--beep", action="store_true", help="go: beep 5 times when an A100 is assigned")
    ap.add_argument("--name", help=f"run name = checkpoint prefix and output folder (default {C.NAME})")
    ap.add_argument("--steps", type=int, help=f"training steps (default {C.STEPS})")
    ap.add_argument("--zip", help=f"dataset zip, or a folder of part zips merged locally (default {C.ZIP})")
    ap.add_argument("--rank", type=int, help="LoRA rank = alpha (default 32)")
    ap.add_argument("--lr", type=float, help="learning rate (default 1e-4)")
    ap.add_argument("--save-every", type=int, help="checkpoint every N steps (default 250)")
    ap.add_argument("--sample-every", type=int, help="render training samples every N steps (default = --save-every)")
    ap.add_argument("--fresh-optimizer", action="store_true", help="resume: upload only the checkpoint, not optimizer.pt")
    ap.add_argument("--batch", type=int, help="batch size (default 1)")
    ap.add_argument("--no-gc", action="store_true", help="gradient checkpointing off: faster, more VRAM")
    ap.add_argument("--level", type=int, choices=range(4), help="force memory level 0-3 (1 = 4 samples at 512 px, faster)")
    ap.add_argument("--prompts", help="training-sample + reference-sheet prompts JSON: a path, or a file name in cli/prompts/ "
                    "(default: the model's 'prompts' entry in models.json, else eval_prompts.json)")
    ap.add_argument("--out", help=f"where checkpoints download to (default {C.LOCAL_OUT})")
    a = ap.parse_args()
    C.BEEP = a.beep
    if a.session:
        C.SESSION = a.session
    C.SSH_KEY_FLAG = a.ssh_key
    C.UPLOAD_WORKERS = max(1, a.upload_workers)
    C.COLAB_CONFIG = a.colab_config or C.env_get("COLAB_CONFIG") or None
    C.USE_SSH, C.USE_SCP = not a.no_ssh, not a.no_scp
    if a.name:
        C.NAME = a.name
        if not a.out:
            C.LOCAL_OUT = C.ROOT / "out" / C.NAME
    if a.steps:
        C.STEPS = a.steps
    C.RANK = a.rank or C.RANK
    C.LR = a.lr or C.LR
    C.SAVE_EVERY = a.save_every or C.SAVE_EVERY
    C.SAMPLE_EVERY = a.sample_every or C.SAMPLE_EVERY
    C.BATCH = a.batch or C.BATCH
    C.GC = not a.no_gc
    C.BATCH_SET, C.GC_SET = bool(a.batch), bool(a.no_gc)   # given on the command line: the probe's recorded best must not override
    C.LEVEL = a.level
    C.FRESH_OPT = a.fresh_optimizer
    C.QUIET = a.quiet
    C.ANY_A100 = a.any_a100
    C.A100_40 = a.a100_40
    C.EVAL_DRIVER, C.EVAL_TIER, C.EVAL_BATCH = a.eval_driver, a.eval_tier, max(1, a.eval_batch)
    reg = json.load(open(C.MODELS_JSON))
    if a.model not in reg or a.model.startswith("_"):
        sys.exit(f"MISSING model {a.model!r} in {C.MODELS_JSON} (have: {', '.join(k for k in reg if not k.startswith('_'))})")
    C.MODEL = a.model
    pr = a.prompts or reg[C.MODEL].get("prompts")   # per-project sample/eval prompts live in cli/prompts/
    if pr:
        C.EVAL_PROMPTS = Path(pr) if (a.prompts and Path(pr).exists()) else C.EVAL_PROMPTS.parent / pr
    if not a.name and C.MODEL != "krea2":   # never resume another model's run by accident
        C.NAME = f"{C.PROJECT.get('file_prefix', 'mylora')}_{C.MODEL}_r32"
        if not a.out:
            C.LOCAL_OUT = C.ROOT / "out" / C.NAME
    if not a.steps:
        C.STEPS = reg[C.MODEL].get("steps", C.STEPS)
    if a.retry_sec is not None:
        C.RETRY_SEC = (max(10, a.retry_sec), max(10, a.retry_sec) + 15)
    if a.ask_min:
        C.ASK_MIN = max(1, a.ask_min)
    if a.zip:
        C.ZIP = Path(a.zip)
        if C.ZIP.is_dir():
            C.ZIP = chk.merge_parts(C.ZIP)
    if a.out:
        C.LOCAL_OUT = Path(a.out)
    if a.cmd == "check":
        sys.exit(0 if chk.check() else 1)
    if a.cmd == "sshtest":
        sys.exit(0 if chk.sshtest(a.go, a.mb) else 1)
    if a.cmd == "smoke":
        sys.exit(0 if chk.smoke(a.drive) else 1)
    if a.cmd == "go":
        try:
            C.single_instance()
            C.TURBO_EVAL = not a.no_eval
            go(a.keep, a.drive)
        except KeyboardInterrupt:
            ph = C.STATE["phase"]
            if ph in ("start", "acquiring"):
                # a request may still be assigned server-side after we stop waiting: release it so it does not burn units
                co.colab("stop", "-s", C.SESSION, timeout=180)
                C.log("stopped. No training was running; any pending A100 request was released.")
            elif ph == "setup":
                C.log("stopped during setup. The VM is still assigned (costs units). Run  go  again to continue setup, "
                    "or  stop  to release it.")
            else:
                C.log("stopped watching. The VM keeps training; run  go  again to re-attach, or  stop  to end it.")
    if a.cmd == "probe":
        C.single_instance()
        sys.exit(0 if probe_mod.probe(probe_mod.parse_candidates(a.candidates), go=a.go, keep=a.keep) else 1)
    if a.cmd == "eval":
        C.single_instance()
        ev.eval_only(a.ckpts or "", keep=a.keep, drive=a.drive)
        sys.exit(0)
    if a.cmd == "watch":
        tr.watch(a.every, a.once)
    if a.cmd == "status":
        pid = C.go_pid()
        if pid and tr.status_file().exists():   # go owns the single ssh connection: read its status.json instead
            print(f"go is running (PID {pid}); showing its status.json, no ssh call:")
            tr.watch(once=True)
            print(tr.status_file().read_text(encoding="utf-8"))
        else:
            print(json.dumps(co.vm(f"status({C.NAME!r}, {C.STEPS})"), indent=1))
    if a.cmd == "stop":
        co.vm(f"stop({C.NAME!r})"); co.colab("stop", "-s", C.SESSION, timeout=180); C.log("training stopped, VM released")


if __name__ == "__main__":
    main()
