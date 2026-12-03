# colab-lora-trainer

Train image LoRAs on **Google Colab A100s from your own PC**, without babysitting a notebook. One command:
1. gets an A100, retrying until one is free;
2. builds a pinned [AI Toolkit](https://github.com/ostris/ai-toolkit) environment (or unpacks a saved one);
3. uploads your dataset and trains as a background process;
4. sends checkpoints, optimizer, samples, status and log from the VM straight to **your private Hugging Face repo** (no Google Drive, and no copy on your PC, needed);
5. survives dropped connections, out-of-memory errors and lost sessions (resume from the repo);
6. renders test sheets and cards for each checkpoint, then releases the GPU.

Everything except the original path (`go`, `watch`, `eval --eval-driver toolkit`, one model) was built and tested with fakes only and is
**unverified on a real GPU**; each such part says so.

Supported base models (`--model`):

| Model | `--model` | Status |
|---|---|---|
| Krea 2 (train on Raw, use on Turbo) | `krea2` (default) | tested |
| FLUX.3 Klein (train on Base) | `flux3_klein` | tested |
| MOSS-Image (train on Base, sheets on SFT) | `moss` | tested |
| Z-Image Base (+ an extra Turbo eval profile) | `zimage` | **untested** |

"Untested" means the config was written from AI Toolkit's source and has not been run end to end. More models: add an entry to
`cli/models.json` ([guide](docs/GUIDE.md#adding-a-model)).

**New to this? Read [docs/FOR_DUMMIES.md](docs/FOR_DUMMIES.md): every step for Windows PowerShell 7, one command per line, with what you should see.**

## What is in the box
- **One config file.** `cc_config.yaml` (committed defaults and comments, placeholders only). Your real values go in `cc_config.local.yaml`
  (git-ignored, same keys). Order, later wins: default < `cli/models.json` < `cc_config.yaml` < `cc_config.local.yaml` < `--config FILE` <
  environment / `.env` < **command-line flag (always wins; a list flag replaces, it never appends)**. Typos are errors that name the key.
  `python cli/cc_train.py config --model <m>` prints every value and where it came from.
- **Storage as plain locations.** `hf://<hf-user>/<runs-repo>[/folder]` (a private Hugging Face model repo, the default when `HF_RUNS_REPO` is set),
  `drive` (optional fallback, off unless `--drive`), `local` (this PC). Adapters live in `cli/cc/stores/`; `hf://buckets/...`, rclone remotes
  and s3/gs are rejected with an error that names them (not built). `--pc-copy full|light|none` = what `go` downloads while training.
- **Eval tiers.** `eval --eval-tier full` (default): every scene at its own size and the model's full steps; this is the one to pick a checkpoint on.
  `--eval-tier quick`: the telling scenes at a smaller size, still the full step count; for screening 8+ checkpoints, never for the pick.
- **Eval cards.** After every eval download: `cards\overview.jpg` (scenes x checkpoints) and one card per image with the prompt and settings.
- **Eval profiles.** A model can define extra renders on the same VM. `zimage`: **A** = Z-Image Base (30 steps, CFG 4) and **B** = `--profile turbo`:
  Z-Image Turbo, 8 steps, CFG 1, your LoRA plus the DistillPatch LoRA summed into one (**unverified**: the patch was made for LoRAs trained on Turbo).
  If B fails, A is kept and the GPU is still released. Pick on A.
- **Saved environment.** The first normal build is packed into `env_<fingerprint>.tar.zst` in your HF repo under `env/` (the newest 2 kept); a new VM
  with a matching archive unpacks it instead of building and falls back to a normal build on any failure. `env-build` makes it without renting a GPU,
  **in WSL only** (`--where wsl`, the default): Colab refuses ssh on CPU runtimes (HTTP 403), so `--where colab` is refused. **Unverified.**
- **Safe sessions.** One `colab ssh` connection per VM (`go` owns it, `watch` reads `status.json`); the PC never ssh/scp's to a session that
  `colab sessions` does not list (the proxy would create a useless CPU runtime under that name).

## Quick start (details: [docs/FOR_DUMMIES.md](docs/FOR_DUMMIES.md))
```
pip install -r requirements.txt
pip install google-colab-cli
colab --auth=oauth2 sessions
Copy-Item .env.example .env
python cli/cc_train.py config --model krea2
python cli/cc_train.py check --model krea2 --zip "<your-dataset>.zip"
python cli/cc_train.py go --model krea2 --zip "<your-dataset>.zip" --pc-copy light --a100-40
python cli/cc_train.py watch --model krea2
python cli/cc_train.py eval --model krea2 --ckpts 2500,3000,final
```
Edit `.env` (HF token + private runs repo) and `project.json` (trigger, file prefix) before `check`. Results: checkpoints in your HF repo
(and in `out\<run name>\` unless `--pc-copy light`), samples and `progress_grid.jpg` in `out\<run name>\`, eval sheets, full-size images and
`cards\` in `out\<run name>\eval_turbo\`. Ctrl-C only stops the PC script; training continues on the VM; run the same command again to re-attach.

## Tests (no Colab, no cost, no network)
```
Get-ChildItem scripts\test_cc_*.py | ForEach-Object { python $_.FullName }
```

## Docs
- [docs/FOR_DUMMIES.md](docs/FOR_DUMMIES.md): start here. Step-by-step first run.
- [docs/GUIDE.md](docs/GUIDE.md): every option, storage, eval tiers and profiles, saved environment, troubleshooting.
- [docs/DATASET.md](docs/DATASET.md): dataset format, captions, the no-trigger set, review tools.
- [docs/LESSONS.md](docs/LESSONS.md): settings that worked, and what broke, from real runs.
- [docs/MODELS.md](docs/MODELS.md): VRAM per model for training (A100 40/80 GB) and generating (L4 24 GB).
- `.claude/skills/colab-lora-training/SKILL.md`: the same knowledge as an agent skill.

## Notes
- Training needs an A100 40 GB or more. An L4 24 GB is fine for generating with the finished LoRA.
- Your model licences apply (Krea 2 Community License, FLUX Kommunity License, MOSS-Image Apache-2.0, Z-Image Apache-2.0).
- Not affiliated with Google, Krea, Black Forest Labs, OpenMOSS, Tongyi-MAI or Ostris.

MIT license.
