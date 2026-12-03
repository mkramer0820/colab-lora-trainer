# Lessons from a first real LoRA (Krea 2, Colab A100 40 GB)

One concept LoRA (a horned mask), four versions. One person's experience, not a recipe.

## Settings that worked

| Setting | Value |
|---|---|
| Rank / alpha | 32 / 32 |
| Learning rate | 1e-4, constant, adamw8bit |
| Precision | bf16, full weights; gradient checkpointing; text embeddings cached |
| Batch | 1 |
| Resolution | buckets 512 + 1024, `flip_x` |
| Noise | flowmatch, linear timesteps |
| Caption dropout | 0; trigger inline; no `trigger_word` |
| Data | 112 trigger images + 42 no-trigger (27%), as two datasets |
| Steps | 4000, saving every 250. **Best: 2500–3000**, about 18 passes over the trigger images |

What the checkpoints showed:
- **1500–2000:** the object leaked onto look-alikes.
- **2500–3000:** clean.
- **3500 and later:** the dataset's look crept into every style.

## Dataset
- **Fewer, better images won.** 154 reviewed images beat 329 unreviewed ones.
- **Biggest problem: everything posed for the camera.** Even fights had the torso open to the viewer while only the head
  turned. The LoRA learns that the object always faces you. Make the subject face what it's engaging.
- **Wrong reference images poison everything.** One wrong rear view on a turnaround sheet gave every generated image a closed
  back with eye holes.
- **A no-trigger set of look-alikes fixed the leaking.**
- **Generated back views were hard.** The image API kept putting the object on the back of the head. Hand-made references
  fixed it.

## Infrastructure (most of the pain)
1. **Getting an A100** took 10–49 minutes and up to 13 requests. 80 GB requests nearly always got 503; plain A100 requests
   queued for minutes.
2. **Two scripts on one session name:** one timed out, cleaned up, and stopped the GPU the other had just got. Now there's
   a lock file.
3. **Hugging Face 429 Too Many Requests** from the Xet CDN (shared Colab IPs) killed training at step 0. The idle GPU was
   then reclaimed. Fix: `HF_HUB_DISABLE_XET=1`, plus wait and retry.
4. **`colab drivemount` blocks the kernel** until its sign-in finishes, so status calls queue behind it. Don't mount; download
   to a local Drive-for-desktop folder.
5. **Uploads of 100 MB or more failed.** Use 16 MB resumable parts.
6. **CLI calls get dropped.** Retry everything, make every remote step safe to repeat, and print a heartbeat.
7. **`pgrep -f` matched its own shell.** Use a pgrep that runs without a shell.
8. **A sleeping PC stops downloads,** and a reclaimed VM loses whatever hadn't come down yet.
9. **Download everything before releasing the VM,** including the full-size test images.
10. **Generic sample prompts tell you nothing.** Use real scenes, traps for look-alikes, and no-trigger controls.
