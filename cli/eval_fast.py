"""Fast eval driver (track C2): reference sheets for several LoRA checkpoints with the base model loaded ONCE. UNVERIFIED on a GPU.

What it does (on the VM, in the AI Toolkit venv, as its own process started by vm_job.eval_start(driver="fast")):
  1. loads the eval model once through AI Toolkit's own model class (get_model_class + load_model: the trainer's code path),
  2. encodes every scene prompt (and the empty negative) once, then drops the text encoder from the GPU,
  3. creates the LoRA network once (rank read from the checkpoint header) and per checkpoint only loads its weights,
  4. renders through the toolkit's own BaseModel.generate_images (same sampler, seed and multiplier as the old driver),
     with same-size scenes batched (--eval-batch, default 2); OOM or peak VRAM > 90 % -> batch 1 for the rest of the run,
  5. checks the swap: the first scene rendered under two different checkpoints must differ, else it stops (exit 2),
  6. writes the same outputs as the old driver: <out_dir>/<slug>/NN.jpg (NN = scene number in the prompts file),
     turbo_NN_<scene>.jpg sheets, progress.json (phase/done/total + batch, peak VRAM, s/image) and timing.json.

Run (vm_job.py does this; never by hand on the PC):
    /content/venv/bin/python -u /content/eval_fast.py /content/eval_turbo/config.json
The config is written by vm_job.eval_start (same keys as the old driver's config plus scenes, tier, batch, driver).
Safe to rerun: images that already exist are skipped. No dry-run mode: it only renders and writes into out_dir.

Everything that touches AI Toolkit's API sits in the `_tk_*` functions and ToolkitRenderer, marked UNVERIFIED: written from
memory of ostris/ai-toolkit (pinned commit in cli/env/ai-toolkit.commit) without the source at hand. The scheduling logic
(scene selection, batching by size, OOM fallback, swap check, progress, sheets) is plain Python and tested locally with a
fake renderer in scripts/test_cc_fast_eval.py.
"""
import glob, hashlib, inspect, json, os, re, struct, sys, time

PEAK_LIMIT = 0.90          # fraction of the card; above it (at batch > 1) the rest of the run renders at batch 1
SWAP_MIN_DIFF = 0.5        # mean abs pixel difference (0-255) below which two checkpoints count as "same image"


# ------------------------------------------------------------------ plain logic (tested locally)
class Fatal(Exception):
    """Stop the whole eval (wrong API, swap had no effect, ...)."""


class SwapError(Fatal):
    pass


class Replan(Exception):
    """Raised from on_batch to stop the current render call and re-plan the remaining scenes (batch size changed)."""


class BatchUnsupported(Exception):
    """The batched render path did not return one image per prompt."""


def is_oom(e):
    return type(e).__name__ == "OutOfMemoryError" or "out of memory" in str(e).lower()


def tier_size(w, h, short):
    """Scale (w, h) so the short side is `short`, rounded to 32 px. short None = unchanged."""
    if not short:
        return w, h
    s = short / min(w, h)
    return int(round(w * s / 32)) * 32, int(round(h * s / 32)) * 32


def scene_list(CFG, E):
    """Scenes to render: CFG['scenes'] ([{i, w, h}], written by vm_job.eval_start) else every prompt at its own size.
    Returns [{i, prompt, label, style, w, h}] in the given order."""
    P = E["prompts"]
    sc = CFG.get("scenes") or [{"i": i, "w": p["w"], "h": p["h"]} for i, p in enumerate(P)]
    return [{"i": s["i"], "prompt": P[s["i"]]["prompt"], "label": P[s["i"]]["label"], "style": P[s["i"]].get("style", ""),
             "w": s["w"], "h": s["h"]} for s in sc]


def plan_batches(scenes, batch):
    """Group scenes by (w, h) in order of first appearance, then cut each group into batches of <= batch."""
    groups = {}
    for s in scenes:
        groups.setdefault((s["w"], s["h"]), []).append(s)
    out = []
    for g in groups.values():
        out += [g[k:k + max(1, batch)] for k in range(0, len(g), max(1, batch))]
    return out


def img_path(out, slug, i):
    return f"{out}/{slug}/{i:02d}.jpg"


def file_fp(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def lora_rank(path):
    """LoRA rank from a .safetensors header (no torch): first dim of any 'lora_down' weight. None if not found."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    for k, v in hdr.items():
        if k != "__metadata__" and "lora_down" in k and isinstance(v, dict) and v.get("shape"):
            return int(v["shape"][0])
    for k, v in hdr.items():          # other naming (lora_A)
        if k != "__metadata__" and "lora_A" in k and isinstance(v, dict) and v.get("shape"):
            return int(v["shape"][0])
    return None


def img_diff(a, b):
    """Mean absolute pixel difference (0-255) of two image files (b resized to a)."""
    from PIL import Image, ImageChops, ImageStat
    A = Image.open(a).convert("RGB"); B = Image.open(b).convert("RGB")
    if B.size != A.size:
        B = B.resize(A.size)
    return sum(ImageStat.Stat(ImageChops.difference(A, B)).mean) / 3


class Runner:
    """Renders every candidate x scene through a renderer with this interface (ToolkitRenderer on the VM, a fake in tests):
        load_lora(path)                              swap checkpoint weights
        render_batches(batches, opts, on_batch)      render; call on_batch(batch, [PIL images]) after each batch
        peak_frac()                                  peak VRAM / card of the last batch (0 if unknown)
        free()                                       empty caches after an OOM
    """

    def __init__(self, CFG, E, scenes, renderer, log=print):
        self.CFG, self.E, self.scenes, self.R, self.log = CFG, E, scenes, renderer, log
        self.out = CFG["out_dir"]
        self.batch = max(1, int(CFG.get("batch", 2)))
        self.cands = CFG["candidates"]
        self.total = len(self.cands) * len(scenes)
        self.done = 0
        self.peak = 0.0
        self.errors = []
        self.notes = []
        self.verified = None          # None = not yet, True = passed, "skipped: ..." = could not check
        self.fp = {}
        self.timing = {"candidates": {}}
        self.phase = "start"
        self.opts = {"steps": CFG["eval_steps"], "guidance": CFG["eval_guidance"], "seed": E["seed"],
                     "multiplier": E["multiplier"]}

    # -------------------------------------------------- progress / errors
    def prog(self, **k):
        d = {"phase": self.phase, "done": self.done, "total": self.total, "batch": self.batch, "driver": "fast",
             "tier": self.CFG.get("tier", "full"), "peak_vram_pct": round(self.peak * 100, 1)}
        d.update(k)
        d["time"] = time.strftime("%H:%M:%S")
        tmp = self.out + "/progress.json.tmp"
        json.dump(d, open(tmp, "w")); os.replace(tmp, self.out + "/progress.json")
        print(json.dumps(d), flush=True)

    def error(self, msg):
        self.errors.append(msg); self.log(msg)
        open(f"{self.out}/errors.txt", "a").write(msg + "\n")

    def note(self, msg):
        self.notes.append(msg); self.log("NOTE " + msg)

    # -------------------------------------------------- swap check
    def _fp(self, c):
        if c["slug"] not in self.fp:
            self.fp[c["slug"]] = file_fp(c["path"]) if os.path.exists(c["path"]) else c["slug"]
        return self.fp[c["slug"]]

    def check_swap(self, c):
        """After c's first scene is saved: compare it with the same scene of another checkpoint whose FILE differs
        (a final copied to _NNNN has the same weights and must not count)."""
        if self.verified is True:
            return
        i = self.scenes[0]["i"]
        mine = img_path(self.out, c["slug"], i)
        for o in self.cands:
            other = img_path(self.out, o["slug"], i)
            if o is c or not os.path.exists(other) or self._fp(o) == self._fp(c):
                continue
            d = img_diff(mine, other)
            if d < SWAP_MIN_DIFF:
                raise SwapError(f"LoRA swap had no effect: scene {i:02d} is the same image for {o['label']} and {c['label']} "
                                f"(mean diff {d:.2f}). Weights did not load; use --eval-driver toolkit.")
            self.verified = True
            self.log(f"swap check passed: scene {i:02d} differs between {o['label']} and {c['label']} (mean diff {d:.1f})")
            return

    # -------------------------------------------------- one candidate
    def render_candidate(self, ci, c):
        todo = [s for s in self.scenes if not os.path.exists(img_path(self.out, c["slug"], s["i"]))]
        self.done += len(self.scenes) - len(todo)
        if not todo:
            return 0
        self.phase = f"{c['label']} ({ci + 1}/{len(self.cands)})"
        os.makedirs(f"{self.out}/{c['slug']}", exist_ok=True)
        self.prog()
        self.R.load_lora(c["path"])
        failed, fails_in_row, rendered = set(), 0, [0]
        ref_i = self.scenes[0]["i"]
        while True:
            todo = [s for s in todo if s["i"] not in failed and not os.path.exists(img_path(self.out, c["slug"], s["i"]))]
            if not todo:
                break
            batches = plan_batches(todo, self.batch)
            nb = [0]

            def on_batch(b, imgs):
                for s, im in zip(b, imgs):
                    p = img_path(self.out, c["slug"], s["i"])
                    im.convert("RGB").save(p + ".part", format="JPEG", quality=95); os.replace(p + ".part", p)
                    self.done += 1; rendered[0] += 1
                    if s["i"] == ref_i:
                        self.check_swap(c)
                nb[0] += 1
                pf = self.R.peak_frac() or 0.0
                self.peak = max(self.peak, pf)
                self.prog()
                if self.batch > 1 and pf > PEAK_LIMIT:
                    self.note(f"peak VRAM {pf * 100:.0f}% > {PEAK_LIMIT * 100:.0f}% at batch {self.batch} -> batch 1")
                    self.batch = 1
                    raise Replan()

            try:
                self.R.render_batches(batches, self.opts, on_batch)
                fails_in_row = 0
            except Replan:
                fails_in_row = 0
            except Fatal:
                raise
            except Exception as e:
                msg = f"{type(e).__name__}: {str(e)[:300]}"
                if self.batch > 1:
                    why = "out of memory" if is_oom(e) else f"batched render failed ({msg})"
                    self.note(f"{why} at batch {self.batch} -> batch 1 for the rest of the run")
                    self.batch = 1
                else:
                    bad = batches[nb[0]][0] if nb[0] < len(batches) else todo[0]
                    failed.add(bad["i"]); fails_in_row += 1
                    self.error(f"{c['label']} scene {bad['i']:02d}: {'OUT OF MEMORY' if is_oom(e) else msg}")
                    self.done += 1
                    if fails_in_row >= 3:
                        raise Fatal(f"3 renders in a row failed at batch 1; last: {msg}")
                try:
                    self.R.free()
                except Exception:
                    pass
        return rendered[0]

    def run(self):
        for ci, c in enumerate(self.cands):
            t0 = time.time()
            n = self.render_candidate(ci, c)
            if n:
                dt = time.time() - t0
                self.timing["candidates"][c["slug"]] = {"images": n, "seconds": round(dt, 1), "s_per_image": round(dt / n, 1)}
                self.log(f"{c['label']}: {n} images in {dt:.0f} s ({dt / n:.1f} s/image, batch {self.batch})")
        if self.verified is None:
            self.verified = "skipped: fewer than two different checkpoints rendered"
        return self


# ------------------------------------------------------------------ sheets (same layout as the old driver)
def _font(sz):
    from PIL import ImageFont
    for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"]:
        if os.path.exists(f):
            return ImageFont.truetype(f, sz)
    return ImageFont.load_default()


def make_sheets(CFG, E, scenes, out):
    """One sheet per scene (columns = checkpoints): turbo_NN_<label>.jpg, NN = scene number in the prompts file."""
    from PIL import Image, ImageDraw
    cands = CFG["candidates"]; f1, f2 = _font(22), _font(16)
    made = []
    for pr in scenes:
        i = pr["i"]
        ims = [Image.open(img_path(out, c["slug"], i)) if os.path.exists(img_path(out, c["slug"], i)) else None for c in cands]
        W = 760; H = int(W * pr["h"] / pr["w"])
        sheet = Image.new("RGB", (W * len(cands), H + 70), (20, 20, 20)); dr = ImageDraw.Draw(sheet)
        dr.text((8, 6), f"{i:02d} {pr['label']} | {pr.get('style', '')} | {CFG['eval_label']}, LoRA {E['multiplier']}",
                fill=(255, 220, 90), font=f1)
        for j, (c, im) in enumerate(zip(cands, ims)):
            dr.text((j * W + 8, 38), c["label"], fill=(230, 230, 230), font=f2)
            if im:
                sheet.paste(im.convert("RGB").resize((W - 6, H - 6)), (j * W + 3, 70 + 3))
        p = f"{out}/turbo_{i:02d}_{re.sub(r'[^a-z0-9]+', '_', pr['label'].lower())[:30]}.jpg"
        sheet.save(p, quality=86); made.append(p)
    return made


# ------------------------------------------------------------------ AI Toolkit adapter (UNVERIFIED: needs a GPU + the venv)
def _filter_kwargs(fn, kw):
    """Drop keyword arguments fn does not accept (defends against small API differences between toolkit versions)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return kw
    if any(p.kind == p.VAR_KEYWORD for p in params.values()):
        return kw
    return {k: v for k, v in kw.items() if k in params}


def _tk_import(toolkit):
    """UNVERIFIED: module paths at the pinned AI Toolkit commit."""
    if toolkit not in sys.path:
        sys.path.insert(0, toolkit)
    os.chdir(toolkit)   # run.py runs from here; some toolkit code resolves paths relative to cwd
    try:
        from toolkit.config_modules import ModelConfig, NetworkConfig, GenerateImageConfig
        from toolkit.util.get_model import get_model_class
        from toolkit.lora_special import LoRASpecialNetwork
    except ImportError as e:
        raise Fatal(f"AI Toolkit API not found ({e}). The fast driver expects toolkit.config_modules "
                    "(ModelConfig, NetworkConfig, GenerateImageConfig), toolkit.util.get_model.get_model_class and "
                    "toolkit.lora_special.LoRASpecialNetwork. Use --eval-driver toolkit.")
    return ModelConfig, NetworkConfig, GenerateImageConfig, get_model_class, LoRASpecialNetwork


def _tk_load_model(CFG, ModelConfig, get_model_class):
    """UNVERIFIED: mirrors BaseSDTrainProcess.run(): ModelClass(device, model_config, dtype, noise_scheduler) + load_model()."""
    mdl = {"name_or_path": CFG["eval_repo"], "arch": CFG["arch"], "quantize": CFG["quantize"], "quantize_te": CFG["quantize"],
           "low_vram": False}
    if CFG["quantize"]:
        mdl.update(qtype="qfloat8", qtype_te="qfloat8")
    mc = ModelConfig(**mdl)
    Cls = get_model_class(mc)
    sched = None
    try:
        if hasattr(Cls, "get_train_scheduler"):
            sched = Cls.get_train_scheduler()
        else:
            from toolkit.sampler import get_sampler
            sched = get_sampler("flowmatch", {"prediction_type": "epsilon"}, "sd")
    except Exception as e:
        print(f"WARN no scheduler from the toolkit ({e}); the model class builds its own", flush=True)
    sd = Cls(**_filter_kwargs(Cls.__init__, dict(device="cuda:0", model_config=mc, dtype="bf16", noise_scheduler=sched)))
    sd.load_model()
    return sd


def _tk_encode(sd, prompt):
    """UNVERIFIED: BaseModel.encode_prompt(prompt, force_all=True) -> PromptEmbeds (as generate_images does)."""
    try:
        return sd.encode_prompt(prompt, force_all=True)
    except TypeError:
        return sd.encode_prompt(prompt)


def _to(emb, dev=None, dtype=None):
    if not hasattr(emb, "to"):
        return emb
    if dtype is None:
        return emb.to(dev)
    try:
        return emb.to(dev, dtype=dtype)
    except TypeError:
        return emb.to(dev)


def _tk_concat(embs):
    """UNVERIFIED: PromptEmbeds of several prompts -> one batch. toolkit.prompt_utils.concat_prompt_embeds first; different
    token lengths need padding, which is only done when an attention mask exists (else BatchUnsupported -> batch 1)."""
    try:
        from toolkit.prompt_utils import concat_prompt_embeds
        return concat_prompt_embeds(embs)
    except Exception as first:
        import torch
        from toolkit.prompt_utils import PromptEmbeds
        te = [e.text_embeds for e in embs]
        am = [getattr(e, "attention_mask", None) for e in embs]
        if not all(hasattr(t, "shape") for t in te) or any(m is None for m in am):
            raise BatchUnsupported(f"cannot batch these prompt embeddings ({first})")
        L = max(t.shape[1] for t in te)
        pad = lambda t, v: torch.nn.functional.pad(t, (0, 0, 0, L - t.shape[1]), value=v) if t.dim() == 3 else \
            torch.nn.functional.pad(t, (0, L - t.shape[1]), value=v)
        pooled = [getattr(e, "pooled_embeds", None) for e in embs]
        return PromptEmbeds([torch.cat([pad(t, 0) for t in te]),
                             torch.cat(pooled) if all(p is not None for p in pooled) else None],
                            attention_mask=torch.cat([pad(m, 0) for m in am]))


class _CapturePipe:
    """Wraps the generation pipeline and keeps every image of each call (the toolkit's generate_single_image returns only
    images[0]; with a batch we need all of them). Everything else goes to the real pipeline."""

    def __init__(self, pipe, cap):
        object.__setattr__(self, "_p", pipe); object.__setattr__(self, "_cap", cap)

    def __call__(self, *a, **k):
        out = self._p(*a, **k)
        ims = getattr(out, "images", None)
        if ims is None and isinstance(out, (tuple, list)) and out:
            ims = out[0]
        self._cap.append(list(ims) if ims is not None else [])
        return out

    def __getattr__(self, n):
        return getattr(self._p, n)

    def __setattr__(self, n, v):
        setattr(self._p, n, v)


class ToolkitRenderer:
    """UNVERIFIED end to end: the real renderer on the VM."""

    def __init__(self, CFG, log=print):
        import torch
        self.torch, self.CFG, self.log = torch, CFG, log
        (self.ModelConfig, self.NetworkConfig, self.GenerateImageConfig, self.get_model_class,
         self.Net) = _tk_import(CFG["toolkit"])
        self.sd = self.net = None
        self.emb, self.uncond, self.rank = {}, None, None
        self.tmp = CFG["out_dir"] + "/_tmp"; os.makedirs(self.tmp, exist_ok=True)
        self._last_norm = None

    def load(self):
        self.sd = _tk_load_model(self.CFG, self.ModelConfig, self.get_model_class)

    def encode(self, scenes):
        with self.torch.no_grad():
            for s in scenes:
                self.emb[s["i"]] = _to(_tk_encode(self.sd, s["prompt"]), "cpu")
            self.uncond = _to(_tk_encode(self.sd, ""), "cpu")

    def make_network(self, rank):
        """UNVERIFIED: mirrors the trainer's LoRASpecialNetwork(...) + force_to + apply_to + sd.network = net."""
        sd, torch = self.sd, self.torch
        mc = sd.model_config
        nc = self.NetworkConfig(**_filter_kwargs(self.NetworkConfig.__init__, dict(type="lora", linear=rank, linear_alpha=rank)))
        model = sd.get_model_to_train() if hasattr(sd, "get_model_to_train") else getattr(sd, "unet", None)
        if model is None:
            raise Fatal("no transformer on the loaded model (get_model_to_train / unet missing). Use --eval-driver toolkit.")
        kw = dict(text_encoder=sd.text_encoder, unet=model, lora_dim=rank, multiplier=1.0, alpha=rank, train_unet=True,
                  train_text_encoder=False, network_config=nc, network_type="lora",
                  transformer_only=getattr(nc, "transformer_only", True), is_transformer=getattr(sd, "is_transformer", True),
                  base_model=sd, is_sdxl=bool(getattr(mc, "is_xl", False) or getattr(mc, "is_ssd", False)))
        for f in ("is_v2", "is_v3", "is_pixart", "is_auraflow", "is_flux", "is_lumina2", "is_ssd", "is_vega"):
            kw[f] = bool(getattr(mc, f, False))
        if getattr(sd, "target_lora_modules", None):
            kw["target_lin_modules"] = sd.target_lora_modules
        net = self.Net(**_filter_kwargs(self.Net.__init__, kw))
        net.force_to(sd.device_torch, dtype=torch.float32)   # the trainer keeps LoRA weights in fp32 too
        if hasattr(net, "_update_torch_multiplier"):
            net._update_torch_multiplier()
        net.apply_to(sd.text_encoder, getattr(sd, "unet", None) or model, False, True)
        net.eval()
        # no merge into the base weights: a render aborted mid-call (OOM, batch re-plan) would leave the LoRA merged in and
        # the next call would merge it twice. Hooked LoRA = same math, results near-identical to the old driver (not bitwise).
        try:
            net.can_merge_in = False
        except Exception as e:
            self.log(f"WARN could not switch off LoRA merging ({e}); do not trust images rendered after an OOM")
        sd.network = net
        self.net, self.rank = net, rank

    def drop_text_encoder(self):
        """UNVERIFIED: move the text encoder off the GPU (prompts are cached). Replaced by a stub so generate_images'
        device presets cannot bring it back; encode_prompt is never called after this (see render_batches)."""
        sd, torch = self.sd, self.torch
        te = sd.text_encoder
        try:
            sd.text_encoder_to("cpu")
        except Exception:
            for t in (te if isinstance(te, (list, tuple)) else [te]):
                try:
                    t.to("cpu")
                except Exception:
                    pass

        class _NoTE(torch.nn.Module):
            def __init__(self, src):
                super().__init__()
                self.dtype = getattr(src, "dtype", torch.bfloat16); self.device = torch.device("cpu")

            def forward(self, *a, **k):
                raise RuntimeError("text encoder dropped by eval_fast.py (prompts are pre-encoded)")
        stub = [_NoTE(t) for t in te] if isinstance(te, (list, tuple)) else _NoTE(te)
        try:
            sd.text_encoder = stub
        except Exception as e:
            self.log(f"WARN text encoder kept on CPU, not replaced ({e})")
        import gc
        gc.collect(); torch.cuda.empty_cache()

    def _lora_norm(self):
        sdict = self.net.state_dict()
        keys = [k for k in sdict if "lora_up" in k or "lora_B" in k] or list(sdict)
        return float(sum(sdict[k].float().abs().sum().item() for k in keys[:64]))

    def load_lora(self, path):
        """UNVERIFIED: ToolkitNetworkMixin.load_weights(file). Checks that the weights really changed."""
        r = lora_rank(path)
        if r and self.rank and r != self.rank:
            raise Fatal(f"rank {r} in {os.path.basename(path)} != network rank {self.rank}; render it in a separate eval")
        self.net.load_weights(path)
        n = self._lora_norm()
        if n == 0.0:
            raise Fatal(f"{os.path.basename(path)}: LoRA up-weights are all zero after load_weights -> keys did not match the "
                        "network. Use --eval-driver toolkit.")
        if self._last_norm is not None and n == self._last_norm:
            self.log(f"WARN {os.path.basename(path)}: LoRA weights look unchanged after the swap (the image check decides)")
        self._last_norm = n

    def peak_frac(self):
        t = self.torch.cuda
        return t.max_memory_reserved(0) / t.get_device_properties(0).total_memory

    def free(self):
        import gc
        gc.collect(); self.torch.cuda.empty_cache()

    def render_batches(self, batches, opts, on_batch):
        """UNVERIFIED: ONE BaseModel.generate_images call for all batches (one config per batch). The instance's
        generate_single_image is wrapped so it gets our cached (and, for a batch, concatenated) embeddings, a generator per
        image, and a pipeline wrapper that keeps all images. Batch 1 passes the toolkit's own generator unchanged."""
        sd, torch = self.sd, self.torch
        dev, dt = sd.device_torch, getattr(sd, "torch_dtype", torch.bfloat16)
        plan, cfgs = [], []
        for b in batches:
            n = len(b)
            cond = self.emb[b[0]["i"]] if n == 1 else _tk_concat([self.emb[s["i"]] for s in b])
            unc = self.uncond if n == 1 else _tk_concat([self.uncond] * n)
            plan.append((b, cond, unc))
            s = b[0]
            kw = dict(prompt=s["prompt"], width=s["w"], height=s["h"], num_inference_steps=opts["steps"],
                      guidance_scale=opts["guidance"], negative_prompt="", seed=opts["seed"],
                      network_multiplier=opts["multiplier"], output_ext="jpg", output_folder=self.tmp,
                      output_path=f"{self.tmp}/last.jpg")
            cfgs.append(self.GenerateImageConfig(**_filter_kwargs(self.GenerateImageConfig.__init__, kw)))
        k = [0]
        orig = sd.generate_single_image

        def gsi(pipeline, gen_config, conditional_embeds, unconditional_embeds, generator, extra, *a, **kw):
            b, cond, unc = plan[k[0]]
            n = len(b)
            torch.cuda.reset_peak_memory_stats(0)
            cap = []
            gens = generator if n == 1 else [torch.Generator(device="cpu").manual_seed(opts["seed"]) for _ in b]
            img = orig(_CapturePipe(pipeline, cap) if n > 1 else pipeline, gen_config, _to(cond, dev, dt), _to(unc, dev, dt),
                       gens, extra, *a, **kw)
            imgs = [img] if n == 1 else (cap[-1] if cap else [])
            if len(imgs) != n or not all(hasattr(x, "save") for x in imgs):
                raise BatchUnsupported(f"pipeline returned {len(imgs)} images for a batch of {n}")
            k[0] += 1
            on_batch(b, imgs)
            return img

        old_cache = getattr(sd, "sample_prompts_cache", None)
        sd.generate_single_image = gsi
        sd.encode_prompt = lambda *a, **kw: self.uncond           # never reaches the (dropped) text encoder
        sd.sample_prompts_cache = [{"conditional": self.uncond, "unconditional": self.uncond} for _ in cfgs]
        try:
            gi = sd.generate_images
            if "sampler" in _filter_kwargs(gi, {"sampler": 1}):
                gi(cfgs, sampler="flowmatch")
            else:
                gi(cfgs)
        finally:
            for a in ("generate_single_image", "encode_prompt"):
                sd.__dict__.pop(a, None)
            sd.sample_prompts_cache = old_cache


# ------------------------------------------------------------------ entry point
def main(argv):
    CFG = json.load(open(argv[0])); E = json.load(open(CFG["prompts"])); out = CFG["out_dir"]
    os.makedirs(out, exist_ok=True)
    scenes = scene_list(CFG, E)
    log = lambda m: print(m, flush=True)
    if CFG.get("extra_lora"):   # eval profile with a second LoRA (Z-Image Turbo + DistillPatch): one merged file per checkpoint first
        try:
            sys.path.insert(0, CFG["vm_dir"])
            import vm_job
            CFG["candidates"] = vm_job.prepare_profile_loras(CFG, log)
        except Exception as e:
            msg = "profile LoRA merge failed: " + type(e).__name__ + ": " + str(e)[:300]
            json.dump({"phase": "failed", "error": msg, "done": 0, "total": 0}, open(out + "/progress.json", "w"))
            log("FATAL " + msg)
            return 1
    run = Runner(CFG, E, scenes, None, log)
    t_start = time.time()
    need = any(not os.path.exists(img_path(out, c["slug"], s["i"])) for c in CFG["candidates"] for s in scenes)
    code = 0
    try:
        if need:
            run.phase = "loading model"; run.prog()
            R = ToolkitRenderer(CFG, log)
            t0 = time.time(); R.load(); run.timing["load_s"] = round(time.time() - t0, 1)
            run.phase = "encoding prompts"; run.prog()
            t0 = time.time(); R.encode(scenes)
            rank = lora_rank(CFG["candidates"][0]["path"]) or int(CFG.get("rank", 32))
            R.make_network(rank)
            R.drop_text_encoder(); run.timing["encode_s"] = round(time.time() - t0, 1)
            log(f"model loaded in {run.timing['load_s']} s, {len(scenes)} prompts encoded, LoRA rank {rank}")
            run.R = R
            run.run()
    except Fatal as e:
        run.error(f"FATAL {e}"); code = 2 if isinstance(e, SwapError) else 1
    except Exception as e:
        import traceback; traceback.print_exc()
        run.error(f"FATAL {type(e).__name__}: {str(e)[:400]}"); code = 1
    try:
        make_sheets(CFG, E, scenes, out)
    except Exception as e:
        run.error(f"sheets failed: {e}")
    run.timing.update(total_s=round(time.time() - t_start, 1), batch_end=run.batch, peak_vram_pct=round(run.peak * 100, 1),
                      swap_check=run.verified, notes=run.notes, errors=run.errors)
    json.dump(run.timing, open(out + "/timing.json", "w"), indent=1)
    run.phase = "done" if code == 0 else "failed"
    run.prog(done=run.total if code == 0 and not run.errors else run.done)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
