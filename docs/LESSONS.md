# Lessons from real runs (Colab A100 40 GB)

One person's experience across several concept LoRAs and four base models. Not a recipe.

## Settings that worked

| Setting | Value |
|---|---|
| Rank / alpha | 32 / 32 |
| Learning rate | 1e-4, constant, adamw8bit |
| Precision | bf16, full weights; gradient checkpointing; text embeddings cached |
| Batch | 1 (2 on the smaller models) |
| Resolution | buckets 512 + 1024, `flip_x` |
| Noise | flowmatch, linear timesteps |
| Caption dropout | 0; trigger inline; no `trigger_word` |
| Data | a reviewed set of ~100-200 images, about a quarter of them no-trigger look-alikes, as two datasets |
| Steps | 3000-4000, saving every 250. **Best usually 2500-3000** (about 18 passes over the trigger images) |

What the checkpoints showed:
- **Early (1500-2000):** the concept leaked onto look-alikes.
- **Middle (2500-3000):** clean.
- **Late (3500 and later):** the dataset's look crept into every style.

## Dataset
- **Fewer, better images won** over a larger unreviewed set.
- **Biggest problem: everything posed for the camera.** The LoRA learns that the subject always faces you. Make it face what it engages.
- **Wrong reference images poison everything.**
- **A no-trigger set of look-alikes fixed the leaking.**
- **Generated back views were hard.** Hand-made references fixed it.

## Infrastructure (most of the pain)
1. **Getting an A100** took 10-49 minutes and up to 13 requests. 80 GB requests nearly always got 503; plain A100 requests queued for minutes.
2. **Two scripts on one session name:** one timed out, cleaned up, and stopped the GPU the other had just got. Now there is a lock file.
3. **Hugging Face 429 Too Many Requests** from the Xet CDN (shared Colab IPs) killed training at step 0; the idle GPU was then reclaimed. Fix: `HF_HUB_DISABLE_XET=1`, plus wait and retry.
4. **`colab drivemount` blocks the kernel** until its sign-in finishes. Drive is now optional and off by default; the VM writes to your HF repo instead.
5. **Uploads of 100 MB or more failed** over the old transport. Now scp with a sha256 check, or 16 MB resumable parts.
6. **CLI calls get dropped.** Retry everything, make every remote step safe to repeat, and print a heartbeat.
7. **`pgrep -f` matched its own shell.** Use a pgrep that runs without a shell.
8. **A sleeping PC stops downloads,** and a reclaimed VM loses whatever had not come down (or been uploaded) yet.
9. **Download or upload everything before releasing the VM,** including the full-size test images.
10. **Generic sample prompts tell you nothing.** Use real scenes, traps for look-alikes, and no-trigger controls.
11. **One ssh connection per VM.** A second `colab ssh` gets a 429; use `watch`.
12. **Colab CPU runtimes refuse ssh (403).** Calling `colab ssh` on a session name that is not listed makes the proxy create a CPU runtime under that name. The tool never does that now, and the saved environment is built in WSL, not on a Colab CPU runtime.
13. **A fast eval driver is a risk until verified:** keep `--eval-driver toolkit` as the fallback.
14. **Cutting eval steps (an old "quick" tier) softened detail.** Quick now means a smaller size with the full step count; pick on the full tier.
