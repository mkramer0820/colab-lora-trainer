# For dummies: train your first LoRA, start to finish (Windows PowerShell 7)

No experience needed. Copy and paste **one line at a time** into PowerShell 7, inside the repo folder. Every step says what you should see.
Hands-on time is about 30 minutes; the rest is waiting for the GPU and the training (1-2 hours).

## What is happening, in plain words
- A **LoRA** is a small add-on file that teaches an image model one new thing (a character, an object, a style).
- You give it **images with one short text caption each**. It practises on them and saves a checkpoint every 250 steps.
- The practising runs on a **rented Google Colab GPU** (an A100). Your PC only steers it; nothing heavy runs on your PC.
- The rented computer (the **VM**) writes every checkpoint to **your private Hugging Face repo**. You do not need Google Drive.
- At the end you look at test pictures and **pick the checkpoint that looks best**. That file is your LoRA.

## What you need
1. A PC with **Windows PowerShell 7**, **Python 3.10+** and **git**.
2. A **Google account with Colab Pro** (A100 access). Rented time costs Colab units.
3. A free **Hugging Face account**, with (a) a token that has **write** access and (b) one **private** model repo for your runs.
4. **Your images** (about 100-200) plus one `.txt` caption per image, in one zip. Format: [DATASET.md](DATASET.md).

## 1. Install (once per PC)
Check your tools. You should see a version number for each (Python 3.10 or higher):
```
python --version
git --version
pwsh --version
```
Get the code and go into the folder:
```
git clone <url of this repository>
cd colab-lora-trainer
```
(You should now see `colab-lora-trainer` in your prompt.) Install the Python packages and the Colab command line tool:
```
pip install -r requirements.txt
pip install google-colab-cli
```
(Optional, if you prefer `uv`: `winget install astral-sh.uv`, then `uv tool install google-colab-cli`. The VM builds its own Python 3.12 with `uv`; you do not install that.)

Sign in to Google once:
```
colab --auth=oauth2 sessions
```
You should see a browser tab: sign in with the Google account that has Colab Pro and allow access. Back in PowerShell you should see an
empty list of sessions (that is fine).

Make the key the PC uses to talk to the VM (press Enter at every question):
```
ssh-keygen -t ed25519 -f $HOME\.ssh\colab_ed25519 -C colab
```
You should see "Your public key has been saved in ...colab_ed25519.pub". Windows needs the OpenSSH client for this (Settings > Optional
features > OpenSSH Client); Git Bash's ssh does not work here.

## 2. Hugging Face: token and private repo (once)
1. huggingface.co/settings/tokens > **Create new token** > type **Write** > copy it.
2. huggingface.co/new > **Model** > name it e.g. `my-lora-runs` > set it to **Private** > create. Your repo id is `<hf-user>/<runs-repo>`
   (for example `alice/my-lora-runs`).
3. Some models (FLUX.3 Klein) are gated: open the model page once and click "accept the licence" with the same account.

## 3. `.env` (once)
```
Copy-Item .env.example .env
notepad .env
```
In Notepad replace the two placeholders and save:
```
HF_TOKEN=hf_...your write token...
HF_RUNS_REPO=<hf-user>/<runs-repo>
```
**Never share or commit `.env`** (git ignores it).

## 4. `project.json` and `cc_config.local.yaml` (once per LoRA)
Open `project.json` and set `trigger` (a made-up word that does not exist, e.g. `zq7widget`) and `file_prefix` (the start of your file names, e.g. `mylora`).
Your own settings go in a new file `cc_config.local.yaml` (git-ignored; every possible key is listed, commented out, in `cc_config.yaml`):
```
notepad cc_config.local.yaml
```
Paste this, change the placeholders, save:
```yaml
project:
  model: krea2
  zip: "<your-dataset>.zip"
storage:
  pc_copy: light
train:
  steps: 3000
```
Show what will really be used, and where each value comes from (nothing is spent):
```
python cli/cc_train.py config --model krea2
```
You should see one line per setting like `train.steps = 3000 (cc_config.local.yaml)`, ending with a line `storage plan: write ['hf://<hf-user>/<runs-repo>'] ...`.
A typo in the yaml stops here with an error that names the key. A flag on the command line always beats the file.

## 5. Check (costs nothing)
```
python cli/cc_train.py check --model krea2 --zip "<your-dataset>.zip"
```
You should see lines starting `ok` (colab login, zip with image count, ssh key, HF token found, HF access, store ... private) and finish with
`CHECK PASSED`. Fix every `MISSING` / `ERROR` line first and run it again. Typical ones: no zip (wrong path), no ssh key (step 1), HF repo is
PUBLIC (make it private), gated model not accepted.

## 6. Train (spends Colab units)
```
python cli/cc_train.py go --model krea2 --zip "<your-dataset>.zip" --pc-copy light --a100-40 --retry-sec 30 --ask-min 10 --beep
```
You should see `attempt 1: requesting A100` and a retry every 30 s until `GOT NVIDIA A100...` (minutes to hours). Then `env build ...`
(about 15 minutes the first time; later runs unpack the saved environment, see below), dataset upload, `training started`, and every 2 minutes
a status line (step, loss, VRAM, checkpoints). `--pc-copy light` = only samples come to your PC; the checkpoints are in your HF repo.
Leave the window open. If it closes or you press Ctrl-C, training keeps running on the VM: run the same command again to re-attach.

## 7. Watch (optional, second PowerShell window)
```
python cli/cc_train.py watch --model krea2
```
You should see the same status lines, read from a file (it makes no Colab call). Never open your own `colab ssh` to the training VM while `go`
runs: Colab allows one ssh connection per VM.

## 8. Results
When `go` prints `DONE` and `VM released`:
- `out\<run name>\progress_grid.jpg`: one row per checkpoint, one column per test prompt;
- `out\<run name>\samples\`: the training samples;
- `out\<run name>\eval_turbo\`: test sheets per checkpoint, full-size images `<checkpoint>\NN.jpg`, and `cards\` (`overview.jpg` = scenes x
  checkpoints, plus one card per image with its prompt and settings);
- your HF repo: `<run name>/<run name>_<step>.safetensors`, `optimizer.pt`, samples, `status.json`, `train.log`.

Check that the GPU is gone:
```
colab sessions
```
You should see an empty list.

## 9. Pick the checkpoint (eval)
Open `cards\overview.jpg`. If you trained with `--pc-copy light`, `eval` reads the checkpoints from your HF repo. Render the **full tier** for
your finalists (every scene at its own size and the model's full steps; this is the one to pick on):
```
python cli/cc_train.py eval --model krea2 --ckpts 2500,3000,final
```
You should see `reference sheets started ...` and a progress line per minute, then the sheets and cards in `eval_turbo\` and `VM released`.
To screen **8 or more** checkpoints first, add `--eval-tier quick` (smaller size, still the full step count; results in `eval_turbo\quick\`;
never pick from it). Pick the checkpoint where your thing looks right and does **not** leak onto the look-alike (`BLEED`) and no-trigger scenes.
Z-Image has a second eval profile (Turbo + DistillPatch, **unverified**) in `eval_turbo\turbo\`; `go` renders both on the same VM, and
you can rerun one alone:
```
python cli/cc_train.py eval --model zimage --ckpts 3000
python cli/cc_train.py eval --model zimage --ckpts 3000 --profile turbo
```

## Faster next time: the saved environment (optional, unverified)
The first normal `go` packs the environment into `env_<fingerprint>.tar.zst` in your HF repo (`env/`); the next VM unpacks it instead of building.
To build it without renting a GPU, use WSL on your PC (Colab CPU runtimes refuse ssh, so a Colab CPU build is refused). Once, in WSL:
```
wsl -e sudo mkdir -p /content
wsl -e sudo chown $USER /content
```
Then (the first line is a dry run that only prints the plan):
```
python cli/cc_train.py env-build
python cli/cc_train.py env-build --go
```
Use `--no-env-cache` to ignore the archive, `--env-cache-refresh` to rebuild and replace it.

## If something goes wrong
| What you see | What to do |
|---|---|
| You closed the window or pressed Ctrl-C during `go` | Training keeps running. Run the same `go` again: it re-attaches and resumes. |
| Ctrl-C during `probe` or `eval` | Only that job stops; the **VM is still rented and costing units**. Run `go`/`eval` again to reuse it, or release it: `python cli/cc_train.py stop --model krea2` (or `colab stop -s <session>`). |
| `403` / "Forbidden" when talking to a Colab **CPU** runtime | Colab refuses ssh on CPU runtimes. Never build the environment there; use a GPU run or WSL (`env-build --where wsl`). |
| `colab ssh` says 429 / busy | Only one ssh connection per VM: close any manual `colab ssh` window; `watch` is the safe way to look. |
| A session you did not start is listed in `colab sessions` | Stop it: `colab stop -s <name>`. Running `go` against a name Colab does not list can create a useless CPU runtime under that name; the tool now refuses that. |
| Google Drive sign-in (only with `--drive`) | Approve in the browser tab **and then press Enter in the PowerShell window** that asked. Drive is optional: skip `--drive`. |
| `HF repo ... is PUBLIC` | Make the repo private on huggingface.co; checkpoints are never put in a public repo. |
| `GatedRepoError` / `ERROR HF access` | Accept the model's licence on its Hugging Face page with the account that owns your token. |
| "out of memory" | Automatic: gradient checkpointing, then batch 1, then a smaller level; it resumes from the last checkpoint. |
| "another go is already running" | One `go` at a time. Close the other window, or `taskkill /PID <number> /F`. |
| Not sure a GPU is still rented | `colab sessions`; release leftovers with `colab stop -s <session>`. |

## Words you will see
- **Checkpoint**: a saved snapshot of the LoRA (`..._000002500.safetensors` = after 2500 steps).
- **Step**: one training update. More is not always better: too many and it copies the training images.
- **Trigger word**: the made-up word that switches your LoRA on in a prompt.
- **Strength**: how strongly the LoRA is applied when you use it (start at 0.8).
- **Tier**: `full` = every scene, own size, full steps (for the pick); `quick` = fewer scenes, smaller (for screening).

More: [GUIDE.md](GUIDE.md) (every option), [LESSONS.md](LESSONS.md) (what worked and what broke), [MODELS.md](MODELS.md) (GPU memory per model).
