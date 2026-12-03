# Guide

## Setup (once)
1. **Python 3.10+ on your PC**, then:
```
pip install google-colab-cli huggingface_hub
```
2. **Colab sign-in:**
```
colab --auth=oauth2 sessions
```
3. **Hugging Face:** copy `.env.example` to `.env` and set `HF_TOKEN` (a **write** token) and `HF_RUNS_REPO=<hf-user>/<runs-repo>` (a **private**
   model repo you created). For gated models (FLUX.3 Klein), accept the licence on the model page with the same account. `check` tests access.
4. **`project.json`:** set `trigger`, `file_prefix` and `default_name`. Everything else you may want to set once goes in `cc_config.local.yaml`.
5. **Dataset:** a zip in the format of [DATASET.md](DATASET.md), passed with `--zip` (or `project.zip` in the config).

## Configuration (`cc_config.yaml`)
`cc_config.yaml` is committed: every setting at its default, commented out, placeholders only. **Your values go in `cc_config.local.yaml`**
(same keys, git-ignored, read after it). Order, later wins:

| # | Layer | Example |
|---|---|---|
| 1 | built-in default | rank 32, lr 1e-4 |
| 2 | `cli/models.json` entry | `zimage`: batch 2 |
| 3 | `cc_config.yaml` (`train:` then `models.<m>:`) | committed defaults |
| 4 | `cc_config.local.yaml` | your values |
| 5 | `--config FILE` | a one-off file (not the colab session file, that is `--colab-config`) |
| 6 | environment / `.env` | `CC_TRAIN_BATCH=2`, `HF_RUNS_REPO` |
| 7 | **command-line flag** | always wins; a list flag replaces the list |

`python cli/cc_train.py config --model <m> [flags]` prints the merged values with their sources and the storage plan. Unknown keys, wrong types
and bad values are errors that name the key path; a token-like value in a yaml file is refused (secrets stay in `.env`). Boolean flags work
both ways: `--gc/--no-gc`, `--ssh/--no-ssh`, `--any-a100/--no-any-a100`, `--eval/--no-eval`, `--env-cache/--no-env-cache`.

## Storage: where a run lives
Locations are plain strings in `storage.write` / `storage.read` (or `--write` / `--read`):

| Location | Meaning | Status |
|---|---|---|
| `hf://<hf-user>/<runs-repo>[/folder]` | private Hugging Face model repo (a public repo is refused) | built, default with `HF_RUNS_REPO` |
| `drive` | Google Drive mounted on the VM; off unless `--drive` | built, optional fallback |
| `local` | this PC (`out\<run name>\`) | built |
| `hf://buckets/...`, rclone `remote:path`, `s3://`, `gs://` | | **not built**: rejected with an error naming the location |

The VM writes checkpoints, the latest `optimizer.pt`, samples, `status.json` and `train.log` to the repo (one commit per cycle). Resume and
`eval` read the repo first, then this PC. An unreadable repo stops `go` (it must never look like "no checkpoints", which would retrain from step 0).
`--pc-copy full|light|none`: what `go` downloads while training (everything / samples only / nothing; default full). If the upload is not confirmed at
the end, `go` downloads the checkpoints anyway before the VM is released. The unnumbered final checkpoint is never adopted by name and size; it is
also stored as `<run>_<steps>.safetensors`.

## Commands

| Command | What it does |
|---|---|
| `python cli/cc_train.py check [--model M]` | Dry run: CLI login, zip, token, model access, files. Spends nothing |
| `python cli/cc_train.py go [options]` | Get an A100, set up, upload, train, download, render test sheets, release the VM |
| `python cli/cc_train.py config [--model M]` | The merged settings with the source of each value, and the storage plan |
| `python cli/cc_train.py watch` | Read-only monitor of a running `go` (reads `status.json`, no Colab call) |
| `python cli/cc_train.py eval --ckpts 2500,3000,final [--eval-tier quick] [--profile NAME]` | Render the test sheets and cards for chosen checkpoints on a fresh VM, then release it |
| `python cli/cc_train.py probe --model M [--go]` | Time batch / gradient-checkpointing candidates for ~10 steps each (**unverified**; dry run without `--go`) |
| `python cli/cc_train.py env-build [--go]` | Build the saved environment in WSL (`--where wsl`, default) and upload it. **Unverified** |
| `python cli/cc_train.py status` | One status line from the running session |
| `python cli/cc_train.py stop` | Stop training and release the VM (downloaded checkpoints stay) |
| `python cli/cc_train.py smoke` | Tests every CLI step on a small CPU session |
| `python cli/make_cards.py` | Dataset contact sheets for review |
| `python cli/make_grid.py out\<run>` | Checkpoint × sample grid (also made automatically at the end of `go`) |

## `go` options

| Option | Default | Meaning |
|---|---|---|
| `--model` | `krea2` | Base model from `cli/models.json` |
| `--name` | from `project.json` | Run name = checkpoint prefix and output folder. Without it, a non-default model gets its own name |
| `--steps` | from `models.json` | Training steps (a save every 250) |
| `--a100-40` | off | Ask only for a plain A100 (usually 40 GB). The most reliable way to get one |
| `--any-a100` | off | Try 80 GB first, then 40 GB straight after |
| `--retry-sec N` | 90–180 | Seconds between GPU requests (minimum 10; 30 works) |
| `--ask-min N` | 15 | Minutes one request may wait in Colab's queue |
| `--out DIR` | `out\<name>` | Download folder. A local Google Drive for desktop folder syncs to the cloud by itself |
| `--beep` | off | Beep when a GPU is assigned |
| `--quiet` | off | Raw CLI responses go to the log file only |
| `--no-eval` | off | Skip the test sheets after training |
| `--keep` | off | Keep the VM after training |

Example:
```
python cli/cc_train.py go --model flux3_klein --steps 3000 --a100-40 --retry-sec 30 --ask-min 10 --beep --quiet --out out\mylora_flux3
```

## What `go` does
1. **Gets a GPU.** It requests an A100 until one is free, and releases anything that isn't an A100.
2. **Builds the environment:** AI Toolkit at the commit in `cli/env/ai-toolkit.commit`, a uv Python 3.12 venv, and packages
   from `requirements.lock.txt` (about 15 minutes), **or** unpacks a matching saved environment from your HF repo (see below).
3. **Uploads** the dataset in 16 MB resumable parts with a sha256 check, plus `vm_job.py`, `project.json`, `models.json` and
   `eval_prompts.json`.
4. **Checks every caption,** splits off the no-trigger images, writes the AI Toolkit config, and starts training as its own
   process. The first minutes are the model download.
5. **Every 2 minutes:**
   - prints a status line (step, loss, VRAM, checkpoints);
   - downloads new checkpoints, samples and `optimizer.pt`;
   - on out-of-memory, drops one level and resumes;
   - a Hugging Face 429 waits 5 minutes, then retries;
   - a crash gets one restart.
6. **After training:**
   - makes `progress_grid.jpg`;
   - renders every scene in `cli/prompts/eval_prompts.json` for every 500-step checkpoint from 1500, plus the final one, on the
     model in `eval_repo` (a model with `eval_after_go` profiles, e.g. `zimage`, renders each profile on the same VM before releasing it;
     a failing second profile is logged and never blocks the release);
   - makes the eval cards (`eval_turbo\cards\`);
   - downloads the sheets and the full-size images;
   - releases the VM.
7. **Restarts are safe.** The same command re-attaches to a live session, or gets a new GPU and resumes from the newest
   checkpoint in the download folder.

## Levels (settings per card)

| Level | Settings | Used when |
|---|---|---|
| 0 | full bf16, 8 samples at 1024 px | 80 GB card, or small models on 40 GB |
| 1 | full bf16, 4 samples at 512 px | Krea 2 on 40 GB |
| 2 | qfloat8 model + text encoder | after an out-of-memory error |
| 3 | qfloat8, buckets 512 + 768 | after a second out-of-memory error |

## Models

| | Krea 2 | MOSS-Image | FLUX.3 Klein | Z-Image Base (untested) |
|---|---|---|---|---|
| Trains on | `krea/Krea-2-Raw` (12.9B) | `OpenMOSS-Team/MOSS-Image-Base` (5B) | `black-forest-labs/flux-3-image-klein-base` (5.6B, gated) | `Tongyi-MAI/Z-Image` (6B) |
| Level on 40 / 80 GB | 1 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Default steps | 4000 | 3000 | 3000 | 3000 |
| Training samples | 20 steps, CFG 4 | 30 steps, CFG 3 | 30 steps, CFG 3.5 | 30 steps, CFG 4 |
| Test sheets | Krea 2 Turbo, 8 steps, CFG 1 | MOSS-Image SFT, 30 steps, CFG 3 | Klein Base, 40 steps, CFG 3.5 (AI Toolkit can't load the distilled package) | A: Z-Image Base, 30 steps, CFG 4; B: Turbo + DistillPatch, 8 steps, CFG 1 |
| Use the LoRA on | Krea 2 Turbo | MOSS SFT or Base | Klein Distilled or Base | Z-Image Base (Turbo: unverified) |

## Eval: tiers, cards, profiles
- **Full tier (default):** every scene at its own size and the model's full step count. **Pick the checkpoint here.** Output: `eval_turbo\`.
- **Quick tier (`--eval-tier quick`):** the scenes listed under `quick.labels` in the prompts file, at `quick.size` px on the short side, still the
  **full step count** (cutting steps softens detail). For screening 8 or more checkpoints only. Output: `eval_turbo\quick\`, never mixed with full.
- **Drivers:** `--eval-driver toolkit` (one AI Toolkit run per checkpoint; the original) or `fast` (loads the model once, swaps the LoRA, batches
  same-size scenes; `--eval-batch N`; **unverified** on some models: fall back to `toolkit` if it fails).
- **Cards:** after each download, `cards\overview.jpg` (rows = scenes, columns = checkpoints) and `cards\<checkpoint>\NN_<scene>.jpg` with the prompt and settings.
  Rebuild by hand: `python cli/make_eval_cards.py --dir "out\<run>\eval_turbo" --prompts cli/prompts/eval_prompts.json`.
- **Profiles:** `eval_profiles` in `cli/models.json` define extra renders (own repo, steps, CFG, optional extra LoRA) into `eval_turbo\<folder>\`;
  `eval_after_go` lists what `go` renders on the VM it already has; `eval --profile NAME` renders one alone. `zimage`: **A** = Z-Image Base, 30 steps,
  CFG 4 (default sheets); **B** `turbo` = Z-Image Turbo, 8 steps, CFG 1, your LoRA + `DiffSynth-Studio/Z-Image-Turbo-DistillPatch` summed into one
  LoRA per checkpoint (exact: the low-rank factors are concatenated, rank 32+32). **Unverified:** that the patch (made for LoRAs trained on Turbo)
  composes with a Base-trained LoRA, and its key names. Pick on A.

## Saved environment (unverified on a real VM)
After a normal build the venv, the AI Toolkit checkout and the Python it uses are packed into `env_<fingerprint>.tar.zst` and uploaded to
`<runs-repo>/env/` (the newest 2 are kept). Fingerprint = lock file + toolkit commit + Python + CUDA major. A new VM with a matching archive
downloads, unpacks and smoke-imports it (torch + CUDA when a GPU is present, the toolkit), instead of building; any failure is logged and the
normal build runs. `--no-env-cache` = never use or write it; `--env-cache-refresh` = build normally and replace it. `env-build` makes the archive
without renting a GPU, **in WSL** (`--where wsl`, default; needs `/content` writable in WSL, python3, git, pip): **Colab refuses ssh on CPU runtimes
(HTTP 403), so `--where colab` is refused.**

## Sessions and ssh
`go` owns the single `colab ssh` connection a VM allows; use `watch` to look. The tool never ssh/scp's to a session name that `colab sessions` does
not list: the Colab proxy would create a CPU runtime under that name, and Colab refuses ssh on CPU runtimes (403). A CPU runtime under the training
session name is released, never re-attached.

## Reading the results
- **Look-alike (BLEED) scenes:** in the `BLEED` scenes, similar things that are not your concept must keep their own look. Early checkpoints usually leak.
- **No-trigger controls:** the object must never appear.
- **Style creep:** if every style starts to look like your dataset, go back a checkpoint or add more style variety.
- Then test 2–3 checkpoints at strength 0.7–1.0 on the model you'll actually use, with the same seed throughout.

## Troubleshooting

| Log line | Meaning | Do |
|---|---|---|
| `no A100 (... Service Unavailable)` | None free | Nothing: it retries. 80 GB requests fail like this most of the time |
| `attempt N: still running` until a timeout | The request was held in a queue | Nothing: it retries. Shorten `--ask-min` to fail faster |
| `ANOTHER cc_train go is already running` | A second window is open | Close it, or `taskkill /PID <pid>` |
| `model download refused (429)` | Hugging Face rate limit | Nothing: it waits and resumes |
| `VM status: still running` again and again | The kernel is blocked (usually by `colab drivemount`) | `colab status -s <session>`: if BUSY, run `colab restart-kernel -s <session>` |
| `ERROR HF access` | Gated repo or bad token | Accept the licence on the model page |
| `session unreachable 3x` | Colab took the VM back | Run the same command again; it resumes |
| `OUT OF MEMORY ... level N+1` | Too big for this card | Nothing: it drops a level |

Keep the PC awake (`powercfg /change standby-timeout-ac 0`). Downloads happen only while the script runs.

## Adding a model
1. Find the model's folder under AI Toolkit's `extensions_built_in/diffusion_models/` at the pinned commit. Read its `arch`,
   its default repo and its sampling defaults.
2. Add an entry to `cli/models.json`:
   - `arch`, `train_repo`, `sample_steps`, `sample_guidance`;
   - `eval_repo`, `eval_label`, `eval_steps`, `eval_guidance`;
   - `level_40`, `level_80`, `steps`;
   - `status: "untested"`.
3. Run `check --model <id>`, then a short test: `go --model <id> --name test_<id> --steps 100`.
