"""Settings probe (C1): `cc_train.py probe --model <m>` tries (batch, gradient checkpointing) candidates on a real GPU,
measures peak VRAM and seconds/step, picks the fastest that stays under 90% of the card and records it in cli/models.json as
`best_<vram>gb = {"batch": b, "gc": bool}`. `go` then uses it as the default (--batch / --no-gc / --level override).

Each candidate: its own run name `<NAME>_probe_b<b>_gc<0|1>`, 10 steps on the LARGEST resolution bucket only, one sample
render at the end, no checkpoints kept (save_every is huge, the run folder is removed). OOM = candidate failed, go on.
Needs a GPU session (acquire + bootstrap like `go`), so it costs units. Dry run by default: without --go it only prints the plan.
The pure parts (pick_best, write_best, best_for) are tested locally; the GPU flow is UNVERIFIED until run once.
"""
import json, time
from . import common as C
from . import colab as co

DEFAULT_CANDIDATES = [(1, False), (2, True), (3, True), (4, True)]   # (batch, gradient checkpointing)
PROBE_STEPS = 10
MAX_FRACTION = 0.90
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


def pick_best(results, total_gb, max_fraction=MAX_FRACTION):
    """results: dicts with batch, gc, ok, sec_per_step, peak_gb. The fastest in images/s (batch / sec_per_step) among the ok ones
    with peak < max_fraction * total_gb; ties go to the smaller batch. None when nothing qualifies."""
    good = [r for r in results if r.get("ok") and r.get("sec_per_step", 0) > 0 and r.get("peak_gb", 0) < max_fraction * total_gb]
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
    lines = [f"{'batch':>5} {'gc':>4} {'result':>8} {'peak GB':>8} {'s/step':>7} {'img/s':>6}"]
    for r in results:
        res = "ok" if r.get("ok") else ("OOM" if r.get("oom") else "failed")
        ips = f"{r['batch'] / r['sec_per_step']:.2f}" if r.get("ok") and r.get("sec_per_step") else "-"
        lines.append(f"{r['batch']:>5} {'on' if r['gc'] else 'off':>4} {res:>8} {r.get('peak_gb', 0):>8} "
                     f"{r.get('sec_per_step', 0) or '-':>7} {ips:>6}")
    lines.append(f"(card {total_gb} GB; a candidate qualifies below {int(MAX_FRACTION * 100)}% = {MAX_FRACTION * total_gb:.1f} GB)")
    return "\n".join(lines)


def run_one(level, batch, gc):
    """One candidate on the VM. Returns the result dict. Never raises on OOM; a vanished session returns failed."""
    name = f"{C.NAME}_probe_b{batch}_gc{int(gc)}"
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
    res.update(oom=bool(r.get("oom")), ok=bool(r.get("done")) and not r.get("oom") and r.get("step", 0) >= PROBE_STEPS - 1,
               peak_gb=r.get("peak_gb", 0), sec_per_step=r.get("sec_per_step", 0), total_gb=r.get("total_gb", 0), tail=r.get("tail"))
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
    g = se.acquire()
    level = C.LEVEL if C.LEVEL is not None else (M["level_80"] if g["vram_gb"] >= 70 else M["level_40"])
    if se.bootstrap(g, False) is not True:
        C.log("probe STOPPED: setup failed. VM kept; run again or `stop`."); return False
    results = []
    try:
        for b, gc in candidates:
            C.log(f"probe: batch {b}, gradient checkpointing {'on' if gc else 'off'} ...")
            r = run_one(level, b, gc); results.append(r)
            C.log(f"  -> {'ok' if r['ok'] else 'OOM' if r['oom'] else 'FAILED'} peak {r.get('peak_gb', 0)} GB, {r.get('sec_per_step', 0)} s/step"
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
    finally:
        if not keep:
            co.colab("stop", "-s", C.SESSION, timeout=180); C.log("VM released")
    return True
