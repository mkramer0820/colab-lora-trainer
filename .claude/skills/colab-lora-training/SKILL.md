---
name: colab-lora-training
description: Train image LoRAs (Krea 2, MOSS-Image, FLUX.3 Klein, Z-Image, other AI Toolkit models) on Google Colab A100s from a Windows PC with the colab CLI; dataset review, captions, settings, storage, eval and the lessons learned.
---

# Colab LoRA training (AI Toolkit + colab CLI)

The tooling is this repo. Read `README.md`, `docs/GUIDE.md` and `docs/DATASET.md` before touching anything.

## The setup that works
- **PC side:** `cli/cc_train.py`, in one terminal window. `config` -> `check` -> `go` -> `watch` -> `eval`. `go` gets an A100, builds (or unpacks) the
  pinned env, uploads, trains, renders the eval sheets and cards, and releases the VM. `--model` picks an entry from `cli/models.json`.
- **Config:** `cc_config.yaml` (committed, placeholders only) + `cc_config.local.yaml` (your values, git-ignored); a flag always wins; `config` shows the source of each value.
- **Storage:** the VM writes checkpoints, `optimizer.pt`, samples, `status.json` and the log to your **private** Hugging Face repo (`HF_RUNS_REPO`, write token in `.env`);
  resume and eval read it first; Drive is an optional fallback (`--drive`, off by default). Never adopt the unnumbered final checkpoint by name + size.
- **VM side:** `cli/vm_job.py`. Every function prints `@@JSON {...}`, is safe to run twice, and runs long work as its own process (setsid).
- **Environment:** AI Toolkit pinned to `cli/env/ai-toolkit.commit`, a uv Python 3.12 venv from `requirements.lock.txt` (never Colab's system Python). A saved
  archive `env_<fingerprint>.tar.zst` in the HF repo (`env/`, newest 2 kept) skips the build; any failure falls back to a normal build. `env-build` makes it in WSL only.

## GPU and session rules
- Train on an A100 40 GB or larger. An L4 24 GB is for generating with the finished LoRA.
- Levels: 0 = full bf16 with 8 samples at 1024 px; 1 = 4 samples at 512 px; 2 = qfloat8; 3 = smaller buckets. On out-of-memory the tool goes gradient checkpointing on,
  then batch 1, then the next level, and resumes.
- Getting an A100 can take 10-49 min. `--a100-40 --retry-sec 30 --ask-min 10` works best; an 80 GB request usually gets 503.
- **One ssh connection per VM** (`go` owns it; `watch` reads `status.json`). Never open your own `colab ssh` to a training VM.
- **Colab refuses ssh on CPU runtimes (403).** Never run the tool against a session name `colab sessions` does not list (the proxy creates a CPU runtime under it);
  a CPU runtime under the training session name is released, never re-attached.
- Test sessions: a separate colab state file (`--colab-config`), CPU only, and stop only what you started.

## Hard lessons (each one cost a GPU or hours)
1. **Never run two `go` processes on one session name** (one window's cleanup stopped the other's new A100). `go` uses a lock file.
2. **Hugging Face Xet CDN 429** on shared Colab IPs killed training at step 0. Set `HF_HUB_DISABLE_XET=1`; on a 429 wait 5 min and restart.
3. **`colab drivemount` blocks the notebook kernel** until the sign-in finishes. Drive is optional; approve in the browser AND press Enter in the terminal.
4. **colab CLI calls get dropped.** Retry every call, make every remote step idempotent, print a heartbeat.
5. **Uploads of 100 MB or more fail** over the old transport: use scp (sha256-checked) or 16 MB resumable parts.
6. **`pgrep -f` matches its own shell.** Use a pgrep that runs without a shell.
7. **Download everything you will judge** before releasing the VM, or make sure the HF upload is confirmed (the tool downloads the checkpoints anyway if it is not).
8. **Keep the PC awake** while downloading. A reclaimed VM loses whatever was not uploaded yet.

## Dataset lessons (quality beat quantity)
- **Fewer, reviewed images beat many unreviewed ones.** Review contact sheets (`cli/make_cards.py`: file name and caption on every card) and cut shots posed for the camera,
  near-duplicates, muddy images, wrong anatomy and no-trigger images that protect against nothing.
- **Cover views on purpose:** back, rear three-quarter, profile, top-down, low, far, partly hidden; show the subject engaging with something.
- **References must be right before generating**: one wrong reference poisons every job.
- **A no-trigger set of about 25-30%** of look-alikes (things your concept could be confused with) stops leakage.
- **Captions:** the trigger written inline ("wearing the mytrgr"), no `trigger_word` in the config (AI Toolkit would prepend it to no-trigger captions too), caption dropout 0,
  describe the view and action, never the parts of the thing you are teaching.
- **Rejected images are moved aside,** never deleted.

## Training settings (first tested run, Krea 2)
rank 32, alpha 32, lr 1e-4, adamw8bit, bf16; flowmatch with linear timesteps; buckets 512 + 1024, flip_x; gradient checkpointing, cached text embeddings, batch 1 (batch 2 on small models);
a save every 250 steps. **Steps:** aim for about 18 passes over the trigger images, train to about 1.5x that and pick a checkpoint: earlier ones leak onto look-alikes, later ones let the
dataset's look creep into every style. **Train on the undistilled Base or Raw, judge on what you will actually use** (Turbo, Distilled, SFT).

## Eval that actually tells you something
- **Use real scenes from your own use**, each in a different style: action at depth, groups, back views, look-alike traps, two no-trigger controls. Show the scene names on the grid and sheets.
- **Tiers:** `full` (default) = every scene at its own size and the model's full steps: pick on this. `quick` = fewer scenes at a smaller size, still full steps: for screening 8+ checkpoints only.
- **Cards:** `cards\overview.jpg` (scenes x checkpoints) and one card per image with prompt and settings.
- **Profiles (Z-Image):** A = Z-Image Base, 30 steps, CFG 4; B = Turbo + the DistillPatch LoRA, 8 steps, CFG 1 (**unverified**: the patch targets LoRAs trained on Turbo). A failing B never blocks the VM release. Pick on A.
- **Final test:** a batch on the model you will actually use, 3 checkpoints x strength 0.7-1.0, the same seed throughout, LoRA files on local disk.
