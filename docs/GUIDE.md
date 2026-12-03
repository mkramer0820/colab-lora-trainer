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
3. **Hugging Face:** put `HF_TOKEN=hf_...` in `.env`, copied from `.env.example`. For gated models (FLUX.3 Klein), accept the
   licence on the model page with the same account. `check` tests access.
4. **`project.json`:** set `trigger`, `file_prefix`, `session` and `default_name`.
5. **Dataset:** `out\dataset.zip`, in the format of [DATASET.md](DATASET.md).

## Commands

| Command | What it does |
|---|---|
| `python cli/cc_train.py check [--model M]` | Dry run: CLI login, zip, token, model access, files. Spends nothing |
| `python cli/cc_train.py go [options]` | Get an A100, set up, upload, train, download, render test sheets, release the VM |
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
python cli/cc_train.py go --model flux3_klein --steps 3000 --a100-40 --retry-sec 30 --ask-min 10 --beep --quiet --out "G:\My Drive\lora\mylora_flux3"
```

## What `go` does
1. **Gets a GPU.** It requests an A100 until one is free, and releases anything that isn't an A100.
2. **Builds the environment:** AI Toolkit at the commit in `cli/env/ai-toolkit.commit`, a uv Python 3.12 venv, and packages
   from `requirements.lock.txt`. About 1–2 minutes.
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
   - renders every scene in `cli/eval_prompts.json` for every 500-step checkpoint from 1500, plus the final one, on the
     model in `eval_repo`;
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

| | Krea 2 | MOSS-Image | FLUX.3 Klein |
|---|---|---|---|
| Trains on | `krea/Krea-2-Raw` (12.9B) | `OpenMOSS-Team/MOSS-Image-Base` (5B) | `black-forest-labs/flux-3-image-klein-base` (5.6B, gated) |
| Level on 40 / 80 GB | 1 / 0 | 0 / 0 | 0 / 0 |
| Default steps | 4000 | 3000 | 3000 |
| Training samples | 20 steps, CFG 4 | 30 steps, CFG 3 | 30 steps, CFG 3.5 |
| Test sheets | Krea 2 Turbo, 8 steps, CFG 1 | MOSS-Image SFT, 30 steps, CFG 3 | Klein Base, 40 steps, CFG 3.5 (AI Toolkit can't load the distilled package) |
| Use the LoRA on | Krea 2 Turbo | MOSS SFT or Base | Klein Distilled or Base |

## Reading the results
- **Bleed:** in the `BLEED` scenes, other heads must keep their own shape. Early checkpoints usually leak.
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
