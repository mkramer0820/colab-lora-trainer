# colab-lora-trainer

Train image LoRAs on **Google Colab A100s from your own PC**, without babysitting a notebook. A single command:
1. gets an A100, retrying until one is free;
2. builds a pinned [AI Toolkit](https://github.com/ostris/ai-toolkit) environment;
3. uploads your dataset and trains as a background process;
4. downloads checkpoints and samples as they're saved;
5. survives dropped connections, out-of-memory errors and lost sessions;
6. renders test sheets for each checkpoint, then releases the GPU.

Supported base models (`--model`):

| Model | `--model` | Status |
|---|---|---|
| Krea 2 (train on Raw, use on Turbo) | `krea2` (default) | tested |
| MOSS-Image (train on Base, sheets on SFT) | `moss` | untested |
| FLUX.3 Klein (train on Base) | `flux3_klein` | tested |

"Untested" means the config was written from AI Toolkit's source and has not yet been run end to end. Others can be added in
`cli/models.json` ([guide](docs/GUIDE.md#adding-a-model)).

**New to this? Read [docs/FOR_DUMMIES.md](docs/FOR_DUMMIES.md): every step, copy and paste, no experience needed.**

## Quick start (Windows PowerShell 7; any OS with Python 3.10+ works)

1. **Requirements:**
   - Colab Pro with A100 access;
   - the Colab CLI: `pip install google-colab-cli`, then sign in once with `colab --auth=oauth2 sessions`;
   - a Hugging Face token.
2. **Configure:**
   - copy `.env.example` to `.env` and put in your `HF_TOKEN`;
   - edit `project.json`: your trigger word, file prefix and run name.
3. **Dataset:** zip your images and captions to `out\dataset.zip` (format in [docs/DATASET.md](docs/DATASET.md)).
4. **Check** (spends nothing):
```
python cli/cc_train.py check
```
5. **Train:**
```
python cli/cc_train.py go --steps 3000 --a100-40 --retry-sec 30 --ask-min 10 --beep --quiet
```
6. **Watch** from a second window (read-only):
```
Get-Content out\cc_train.log -Tail 20 -Wait
```

Results land in `out\<run name>\`:
- a checkpoint every 250 steps;
- `samples\` and `progress_grid.jpg`;
- `eval_turbo\`: test sheets per checkpoint, plus the full-size images.

Ctrl-C only stops the PC script; training continues on the VM. Run the same command again to re-attach or resume.

## More commands (all except `go`/`watch`/`eval --eval-driver toolkit` are **unverified on a real GPU**: built and tested with fakes only)
```
python cli/cc_train.py eval --ckpts 2500,3000,final --eval-tier quick
python cli/cc_train.py eval --ckpts 3000,final --eval-driver fast
python cli/cc_train.py probe --model flux3_klein
python cli/cc_train.py probe --model flux3_klein --go
```
- `eval --eval-tier quick`: 8 scenes at 768 px, at most 20 steps, into `eval_turbo\quick\`; screen every checkpoint cheaply, then render the full sheets for the picks.
- `eval --eval-driver fast`: loads the model once and swaps the LoRA per checkpoint instead of one AI Toolkit run per checkpoint (**unverified**: the AI Toolkit calls in `cli/eval_fast.py` have never run). Default stays `toolkit`.
- `probe`: tries batch / gradient-checkpointing candidates for ~10 steps each and records the fastest in `cli/models.json` as `best_<vram>gb`; `go` then uses it unless you pass `--batch` / `--no-gc`. Dry run without `--go`.
- Hub upload: set `hub_repo` in `cli/storage.json` (a **private** Hugging Face repo, needs a write token) and the VM uploads each checkpoint while training; resume downloads from it.
- Model prefetch: `prefetch_files` in `cli/models.json` (empty until you record a file list from your own run).

## Tests (no Colab, no cost)
```
python scripts/test_cc_transport.py
python scripts/test_cc_flow.py
python scripts/test_cc_eval.py
python scripts/test_cc_fast_eval.py
python scripts/test_cc_probe.py
python scripts/test_cc_hub.py
python scripts/test_cc_prefetch.py
python scripts/test_cc_samples.py
python scripts/test_cc_keepvm.py
```

## Docs
- [docs/FOR_DUMMIES.md](docs/FOR_DUMMIES.md): start here. Plain step-by-step guide for a first run.
- [docs/GUIDE.md](docs/GUIDE.md): full guide, every option, troubleshooting.
- [docs/DATASET.md](docs/DATASET.md): dataset format, captions, the no-trigger set, review tools.
- [docs/LESSONS.md](docs/LESSONS.md): settings that worked, and everything that broke, from a first real LoRA.
- [docs/MODELS.md](docs/MODELS.md): VRAM per model for training (A100 40/80 GB) and generating (L4 24 GB).
- `.claude/skills/colab-lora-training/SKILL.md`: the same knowledge as an agent skill.

## Notes
- Training needs an A100 40 GB or more. An L4 24 GB is fine for generating with the finished LoRA.
- Your model licences apply: Krea 2 Community License, FLUX Kommunity License, MOSS-Image Apache-2.0.
- Not affiliated with Google, Krea, Black Forest Labs, OpenMOSS or Ostris.

MIT license.
