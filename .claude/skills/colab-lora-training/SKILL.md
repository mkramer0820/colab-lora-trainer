---
name: colab-lora-training
description: Train image LoRAs (Krea 2, MOSS-Image, FLUX.3 Klein, other AI Toolkit models) on Google Colab A100s from a Windows PC with the colab CLI; dataset review, captions, settings, eval and every lesson learned.
---

# Colab LoRA training (AI Toolkit + colab CLI)

The tooling is this repo. Read `README.md`, `docs/GUIDE.md` and `docs/DATASET.md` before touching anything.

## The setup that works
- **PC side:** `cli/cc_train.py`, in one terminal window.
  - `check` → `go`. `go` gets an A100, builds the pinned env, uploads, trains, downloads, renders the eval sheets and releases the VM.
  - `--model` picks an entry from `cli/models.json`.
- **VM side:** `cli/vm_job.py`. Every function prints `@@JSON {...}`, is safe to run twice, and runs long work as its own
  process (setsid).
- **Environment:** AI Toolkit pinned to the commit in `cli/env/ai-toolkit.commit`, with a uv Python 3.12 venv from
  `requirements.lock.txt`. Never Colab's system Python 3.13.
- **Outputs:** `--out` to a local Google Drive for desktop folder. It syncs by itself. Never mount Drive on the VM in the hot path.

## GPU rules
- Train on an A100 40 GB or larger. The L4 24 GB is for generating with the finished LoRA.
- Ask which card first and set the level up front:
  - level 0 = full bf16 with 8 samples at 1024 px;
  - level 1 = full bf16 with 4 samples at 512 px;
  - level 2 = qfloat8;
  - level 3 = smaller buckets.
- On out-of-memory, go up one level and resume.
- Getting an A100 took 10–49 min (2026-12). `--a100-40 --retry-sec 30 --ask-min 10` works best. An 80 GB request usually
  gets 503 straight away.

## Hard lessons (each one cost a GPU or hours)
1. **Never run two `go` processes on one session name.** One window's cleanup after a timed-out request ran `colab stop` and
   killed the A100 the other had just got. `go` now uses a lock file.
2. **Hugging Face Xet CDN 429 Too Many Requests** (shared Colab IPs) killed training at step 0, and Colab then reclaimed the
   idle VM. Fix: set `HF_HUB_DISABLE_XET=1`, and on a 429 wait 5 min and restart instead of counting it as a crash.
3. **`colab drivemount` blocks the notebook kernel** until the sign-in finishes, so every status call queues behind it. Never
   mount during startup. Use `--out` to the local Drive folder instead.
4. **colab CLI calls get dropped** (exec, upload). Retry every call, make every remote step idempotent, and print a heartbeat
   every 30 s so a hang looks different from a failure.
5. **Uploads of 100 MB or more fail.** Use 16 MB parts with resume and a sha256 check.
6. **`pgrep -f` matches its own shell.** Use a pgrep that runs without a shell (`_pg`).
7. **Download everything the user will judge** (full-size eval images, not only the sheets) before releasing the VM.
8. **Keep the PC awake:** `powercfg /change standby-timeout-ac 0`. Downloads only happen while the script runs. Training keeps
   going on the VM, but a reclaimed VM loses whatever hadn't been downloaded yet.

## Dataset lessons (quality beat quantity)
- **154 reviewed images beat 329.** Review full card sheets (`cli/make_cards.py`: file name and caption on every card) and cut:
  - images posed for the camera, including fights where the torso faces the viewer while the head turns to the opponent;
  - near-duplicates;
  - muddy or unreadable images;
  - wrong anatomy (mask on the back of the head, oversized head);
  - no-trigger images that protect against nothing.
- **Cover views on purpose:** back, rear three-quarter, profile, top-down, low, far, partly hidden. Every shot should be a fight
  or an interaction where he looks at what he's engaging.
- **References must be right before generating.** A wrong turnaround (closed back with eye holes) or wrong horn pitch
  poisons every job.
- **No-trigger set of about 25–30%:** horned helmets, skull heads, other masks, and creatures whose horns could be confused
  with the mask. This fixed horn bleed.
- **Captions:**
  - the trigger written inline ("wearing the mytrgr"), with no `trigger_word` in the config, because AI Toolkit would prepend
    it to the no-trigger captions too;
  - caption dropout 0;
  - describe the view and action, never the mask's parts;
- **Rejected images are moved to `out/rejected/`,** never deleted, and the generator never remakes them unless named with
  `--only`.

## Training settings (first tested run, Krea 2)
- rank 32, alpha 32, lr 1e-4, adamw8bit, bf16;
- flowmatch with linear timesteps;
- buckets 512 + 1024, flip_x;
- gradient checkpointing, cached text embeddings, batch 1;
- a save every 250 steps.

**Steps:** aim for about 18 passes over the trigger images; with 112 trigger images that's 2000–3000 steps. Train to about
1.5× that and pick a checkpoint. In our run, 2500–3000 was best: earlier ones leaked horns onto other heads, and later ones let
the dataset's look (ink splatter, shredded cloak) creep into every style.

**Train on the undistilled Base or Raw, judge on what you'll actually use** (Turbo, Distilled, SFT).

## Eval that actually tells you something
- **Never use generic test prompts.** Use real scenes from your own use, each in a different style, with:
  - fights at depth, groups, back views;
  - look-alike traps (for a horned object: a horned ogre, a horned helmet, a stag and ram);
  - two no-trigger controls.
- **Show the scene names** on the progress grid and sheets.
- **Final test: a batch on the model you'll actually use.** 3 checkpoints × strength 0.7–1.0,
  the same seed throughout, and LoRA files copied to local disk, never read from Drive.
