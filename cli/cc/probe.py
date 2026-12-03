"""Settings probe (C1): `cc_train.py probe --model <m>` tries (batch, gradient checkpointing) candidates on a real GPU,
measures peak VRAM and seconds/step, picks the fastest that stays under 90% of the card and records it in cli/models.json as
`best_<vram>gb = {"batch": b, "gc": bool}`. `go` then uses it as the default (--batch / --no-gc / --level override).

VRAM is judged on the TRAINING STEPS only: the VM sampler tags each nvidia-smi reading with the phase read from the log's step
counter (pre = model load + text-encoder caching + step-0 sample, train = steps 1..N-1, post = final sample render + save) and the
table shows all three. Caveat: nvidia-smi sees PyTorch's reserved memory, so a high caching peak that is never given back can still
show in the train column; such rows are flagged "~pre" (train peak within 3% of the pre peak) and need a closer look.

Each candidate: its own run name `<NAME>_probe_b<b>_gc<0|1>`, 10 steps on the LARGEST resolution bucket only, one sample
render at the end, no checkpoints kept (save_every is huge, the run folder is removed). OOM = candidate failed, go on.
Needs a GPU session (acquire + bootstrap like `go`), so it costs units. Dry run by default: without --go it only prints the plan.
The pure parts (pick_best, write_best, best_for) are tested locally; the GPU flow is UNVERIFIED until run once.
"""
import json, time
from . import common as C
from . import colab as co

BASELINE = (1, True)   # the default setup: the table shows every candidate's gain over it
DEFAULT_CANDIDATES = [BASELINE, (1, False), (2, True), (3, True), (4, True)]   # (batch, gradient checkpointing)
PROBE_STEPS = 10
MAX_FRACTION = 0.90
CURRENT = {"name": None}   # run name of the probe job that is on the VM right now
WAIT_MIN = 40   # give up on one candidate after this many minutes (model download + load + 10 steps + 1 sample)


def parse_candidates(text):
    """'1:off,2:on,3:on' -> [(1, False), (2, True), (3, True)]; empty -> defaults."""
    if not text:
        return list(DEFAULT_CANDIDATES)
    out = []
    for part in text.split(","):
        b, _, g = part.strip().partition(":")
        out.append((int(b), g.strip().lower() not in ("off", "0", "no", "false")))
    return out


def key_for(vram_gb):
    return f"best_{int(round(vram_gb))}gb"


def train_peak(r):
    """Peak VRAM (GB) during the training steps; falls back to the whole-run peak when no step was sampled."""
    return r.get("peak_train_gb") or r.get("peak_gb", 0)


def ips(r):
    return r["batch"] / r["sec_per_step"] if r.get("ok") and r.get("sec_per_step") else None


def pick_best(results, total_gb, max_fraction=MAX_FRACTION):
    """results: dicts with batch, gc, ok, sec_per_step, peak_gb. The fastest in images/s (batch / sec_per_step) among the ok ones
    with peak < max_fraction * total_gb; ties go to the smaller batch. None when nothing qualifies."""
    good = [r for r in results if r.get("ok") and r.get("sec_per_step", 0) > 0 and train_peak(r) < max_fraction * total_gb]
    if not good:
        return None
    return max(good, key=lambda r: (r["batch"] / r["sec_per_step"], -r["batch"]))


def write_best(models_json, model, vram_gb, batch, gc):
    """Record the pick in models.json (timestamped backup first, never silent)."""
    import shutil
    path = C.Path(models_json)
    reg = json.loads(path.read_text(encoding="utf-8"))
    shutil.copyfile(path, str(path) + f".bak{int(time.time())}")
    reg[model][key_for(vram_gb)] = {"batch": int(batch), "gc": bool(gc)}
    path.write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return key_for(vram_gb)


def best_for(model_cfg, vram_gb):
    """The recorded {"batch", "gc"} for this card size, or None."""
    b = model_cfg.get(key_for(vram_gb))
    return b if isinstance(b, dict) and "batch" in b else None


def apply_best(model_cfg, vram_gb):
    """go: use the recorded best unless --batch / --no-gc were given. Sets C.BATCH / C.GC and logs it."""
    b = best_for(model_cfg, vram_gb)
    if not b:
        return False
    if C.BATCH_SET or C.GC_SET:
        C.log(f"settings probe has best batch {b['batch']} gc {'on' if b['gc'] else 'off'} for {int(round(vram_gb))} GB; "
              "--batch/--no-gc given, not using it")
        return False
    C.BATCH, C.GC = int(b["batch"]), bool(b["gc"])
    C.log(f"using the recorded best settings for {int(round(vram_gb))} GB: batch {C.BATCH}, gradient checkpointing "
          f"{'on' if C.GC else 'off'} (cli/models.json {key_for(vram_gb)}; override with --batch / --no-gc)")
    return True


def table(results, total_gb):
    """Per candidate: result, peak VRAM per phase (pre = load/caching/step-0 sample, train = steps, post = final sample), s/step,
    images/s and the gain over the baseline (batch 1, gradient checkpointing on) when that one ran ok."""
    base = next((ips(r) for r in results if (r["batch"], r["gc"]) == BASELINE and ips(r)), None)
    lines = [f"{'batch':>5} {'gc':>4} {'result':>7} {'train GB':>8} {'pre GB':>7} {'post GB':>8} {'s/step':>7} {'img/s':>6} {'vs b1 gc-on':>11}"]
    for r in results:
        res = "ok" if r.get("ok") else ("OOM" if r.get("oom") else "failed")
        v = ips(r)
        tp, pre = train_peak(r), r.get("peak_pre_gb", 0)
        flag = "~pre" if r.get("peak_train_gb") and pre and tp >= 0.97 * pre else ""
        gain = "-" if not (v and base) else ("baseline" if (r["batch"], r["gc"]) == BASELINE else f"{(v / base - 1) * 100:+.0f}%")
        lines.append(f"{r['batch']:>5} {'on' if r['gc'] else 'off':>4} {res:>7} {str(tp or '-') + flag:>8} {r.get('peak_pre_gb') or '-':>7} "
                     f"{r.get('peak_post_gb') or '-':>8} {r.get('sec_per_step', 0) or '-':>7} {f'{v:.2f}' if v else '-':>6} {gain:>11}")
    lines.append(f"(card {total_gb} GB; a candidate qualifies when its TRAIN peak is below {int(MAX_FRACTION * 100)}% = {MAX_FRACTION * total_gb:.1f} GB; "
                 "'~pre' = train peak is within 3% of the pre peak: possibly reserved memory left over from caching, not the steps)")
    return "\n".join(lines)


def stop_own_job():
    """Early exit: stop and remove only the probe job that is running now (never the VM, never anything else). Never raises."""
    name = CURRENT.get("name")
    if not name:
        return
    try:
        co.vm(f"stop({name!r})", timeout=60, tries=1)
        co.vm(f"probe_cleanup({name!r})", timeout=60, tries=1)
    except BaseException:
        C.log(f"WARN could not stop the probe job {name} on the VM (session unreachable?); it ends by itself after 10 steps")
    CURRENT["name"] = None


def run_one(level, batch, gc):
    """One candidate on the VM. Returns the result dict. Never raises on OOM; a vanished session returns failed."""
    name = f"{C.NAME}_probe_b{batch}_gc{int(gc)}"
    CURRENT["name"] = name   # so an early exit can stop exactly this job
    res = dict(batch=batch, gc=gc, ok=False, oom=False)
    c = co.vm(f"write_config({name!r}, {PROBE_STEPS}, {level}, save_every=100000, lr={C.LR}, rank={C.RANK}, model={C.MODEL!r}, "
              f"batch={batch}, gc={gc}, sample_every={PROBE_STEPS}, largest_only=True)")
    if not c or not c.get("ok"):
        return res
    s = co.vm(f"start({name!r})", timeout=120)
    if not s or not s.get("ok"):
        res["tail"] = (s or {}).get("tail"); return res
    t0, r = time.time(), {}
    while time.time() - t0 < WAIT_MIN * 60:
        time.sleep(20)
        r = co.vm(f"probe_result({name!r}, {PROBE_STEPS})", timeout=60) or {}
        if r.get("oom") or r.get("done") or (r and not r.get("running")):
            break
    co.vm(f"stop({name!r})")
    co.vm(f"probe_cleanup({name!r})", timeout=60)
    CURRENT["name"] = None
    res.update(oom=bool(r.get("oom")), ok=bool(r.get("done")) and not r.get("oom") and r.get("step", 0) >= PROBE_STEPS - 1,
               peak_gb=r.get("peak_gb", 0), peak_pre_gb=r.get("peak_pre_gb", 0), peak_train_gb=r.get("peak_train_gb", 0),
               peak_post_gb=r.get("peak_post_gb", 0), sec_per_step=r.get("sec_per_step", 0), total_gb=r.get("total_gb", 0), tail=r.get("tail"))
    return res


def probe(candidates, go=False, keep=False):
    """Entry point for `cc_train.py probe`."""
    from . import session as se
    M = json.load(open(C.MODELS_JSON))[C.MODEL]
    if not go:
        C.log(f"DRY RUN: would acquire an A100 and try, for model {C.MODEL}: " +
              ", ".join(f"batch {b} gc {'on' if g else 'off'}" for b, g in candidates) +
              f" ({PROBE_STEPS} steps each, largest bucket, own run names, nothing kept). Add --go to spend GPU time.")
        return True
    try:
        g = se.acquire()
    except KeyboardInterrupt:
        # no VM yet: a request may still be assigned later and burn units, so release it (same rule as `go`)
        co.colab("stop", "-s", C.SESSION, timeout=180)
        C.log("probe stopped while waiting for a GPU; the pending request was released. Nothing was running.")
        return False
    level = C.LEVEL if C.LEVEL is not None else (M["level_80"] if g["vram_gb"] >= 70 else M["level_40"])
    if se.bootstrap(g, False) is not True:
        co.keep_notice("probe STOPPED: setup failed"); return False
    results = []
    release = not keep
    try:
        for b, gc in candidates:
            C.log(f"probe: batch {b}, gradient checkpointing {'on' if gc else 'off'} ...")
            r = run_one(level, b, gc); results.append(r)
            C.log(f"  -> {'ok' if r['ok'] else 'OOM' if r['oom'] else 'FAILED'} train peak {train_peak(r)} GB (pre {r.get('peak_pre_gb', 0)}, post {r.get('peak_post_gb', 0)}), {r.get('sec_per_step', 0)} s/step"
                  + ("" if r["ok"] or r["oom"] else f" tail: {r.get('tail')}"))
        total = next((r["total_gb"] for r in results if r.get("total_gb")), g["vram_gb"])
        C.log("\n" + table(results, total))
        best = pick_best(results, total)
        if best:
            k = write_best(C.MODELS_JSON, C.MODEL, g["vram_gb"], best["batch"], best["gc"])
            C.log(f"BEST: batch {best['batch']}, gradient checkpointing {'on' if best['gc'] else 'off'} -> cli/models.json {C.MODEL}.{k} "
                  "(commit it so the other PC gets it)")
        else:
            C.log("no candidate qualified (all failed or above 90% of the card): models.json unchanged")
    except BaseException as e:   # Ctrl-C, SystemExit, any error: stop only the probe's own job, keep the VM
        release = False
        interrupted = isinstance(e, KeyboardInterrupt)
        stop_own_job()
        co.keep_notice("probe interrupted (Ctrl-C), its training job on the VM was stopped" if interrupted else
                       f"probe stopped early ({type(e).__name__}: {str(e)[:120]}), its training job on the VM was stopped")
        if not interrupted:
            raise
        return False
    finally:
        if release:
            co.colab("stop", "-s", C.SESSION, timeout=180); C.log("VM released")
    return True
