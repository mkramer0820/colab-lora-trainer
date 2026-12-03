# For dummies: train your first LoRA, start to finish

No experience needed. You copy and paste the commands, one line at a time. Total hands-on time is about 30 minutes plus waiting.

## What is happening, in plain words
- A **LoRA** is a small add-on file that teaches an image model one new thing (a character, an object, a style).
- You give it **images with a short text caption each**. It practises on them (about 1-2 hours) and saves a checkpoint every 250 steps.
- The practising runs on a **rented Google Colab GPU** (an A100). Your PC only steers it; nothing heavy runs on your PC.
- At the end you look at test pictures and **pick the checkpoint that looks best**. That file is your LoRA.

## What you need
1. A PC with **Python 3.10+** and **PowerShell** (Windows) or any terminal.
2. A **Google account with Colab Pro** (the A100 GPU). Rented time costs Colab units.
3. A free **Hugging Face account and token** (a password-like key that lets the VM download the model). Some models (FLUX.3) also need you to click "accept licence" on their Hugging Face page, with the same account.
4. **Your images** (about 100-200) plus one `.txt` caption per image. Format: [DATASET.md](DATASET.md).

## One-time setup
Run each line in PowerShell, inside the repo folder.
```
pip install google-colab-cli
colab --auth=oauth2 sessions
```
A browser opens: sign in to Google once.
```
Copy-Item .env.example .env
```
Open `.env` in a text editor and replace `hf_your_token_here` with your Hugging Face token. **Never share or commit `.env`.**
```
ssh-keygen -t ed25519 -f $HOME\.ssh\colab_ed25519 -C colab
```
(Press Enter at the questions. This makes the key the PC uses to talk to the VM.)

Open `project.json` and change:
- `trigger`: a made-up word that does not exist, e.g. `zq7mask`. You write it in every caption.
- `file_prefix`: the start of your image file names, e.g. `mylora` (files are `mylora_001.png`, `mylora_001.txt`).

## Every run
**1. Put your dataset in one zip** at `out\dataset.zip` (images and captions at the top level of the zip, not in a folder).
Each caption must contain your trigger word exactly once. Images that must NOT show your thing (look-alikes, other objects) are named `<prefix>_n001.png` and have captions **without** the trigger.

**2. Check everything (costs nothing):**
```
python cli/cc_train.py check
```
Fix every line that says `MISSING` or `ERROR`, then run it again until it passes.

**3. Start training (spends Colab units):**
```
python cli/cc_train.py go --a100-40 --retry-sec 30 --ask-min 10 --beep --quiet
```
It keeps asking for a GPU until it gets one (can take minutes to hours), builds the environment (~15 min), uploads your dataset and trains.
Leave the window open. It downloads every checkpoint to `out\<run name>\` as they appear.

**4. Watch it (optional, in a second PowerShell window):**
```
python cli/cc_train.py watch
```

**5. When it says `DONE`:** open `out\<run name>\progress_grid.jpg` (one row per checkpoint, one column per test prompt) and the pictures in `eval_turbo\`. Pick the checkpoint where your thing looks right and does **not** leak onto other things. Usually that is step 2500-3000 of 3000.

**6. The GPU is released automatically** at the end. Check with `colab sessions` (it should list nothing).

## If something goes wrong
| What you see | What to do |
|---|---|
| You closed the window or pressed Ctrl-C | Training keeps running on the VM. Run the same `go` command again: it re-attaches and resumes. |
| You pressed Ctrl-C during `probe` or `eval` | Only that job is stopped; the **VM is still rented and costing units**. Run `go`/`eval` again to reuse it, or release it: `python cli/cc_train.py stop` (or `colab stop -s <session>`). |
| "out of memory" | Automatic: it retries with safer settings and resumes. |
| "another go is already running" | Only one `go` at a time. Close the other window. |
| `GatedRepoError` | Accept the model's licence on its Hugging Face page, with the account that owns your token. |
| Not sure if a GPU is still rented | `colab sessions`. Release leftovers with `colab stop -s <session>`. |

## Words you will see
- **Checkpoint**: a saved snapshot of the LoRA (`..._000002500.safetensors` = after 2500 steps).
- **Step**: one training update. More steps is not always better: too many and it overfits (copies the training images).
- **Trigger word**: the made-up word that switches your LoRA on in a prompt.
- **VM**: the rented computer in Google's cloud.
- **Strength**: how strongly the LoRA is applied when you use it (start at 0.8).

More detail: [GUIDE.md](GUIDE.md) (every option), [LESSONS.md](LESSONS.md) (what worked and what broke), [MODELS.md](MODELS.md) (which model needs how much GPU memory).
