# VRAM per model

Estimates, except where marked measured. Training memory = transformer bf16 (2 bytes/parameter) + activations at 1024 px with
gradient checkpointing (about 6-10 GB). The text encoder is cached, then unloaded.

| Model | Transformer | Training, full bf16 | A100 40 GB | A100 80 GB | Generating (L4 24 GB) |
|---|---|---|---|---|---|
| Krea 2 (Raw -> Turbo) | 12.9B | ~34-38 GB (measured fit on 40 GB) | yes, level 1 | yes | yes, Turbo INT8 ~18-20 GB |
| MOSS-Image (Base) | 5B | batch 2 gc on: 17-21 GB, ~25 GB peak while caching (measured) | yes | yes | yes, INT8 |
| FLUX.3 Klein (Base) | 5.6B | batch 1 gc on: peak ~20 GB (measured) | yes | yes | yes, ~12 GB INT8 |
| Z-Image Base (+ Turbo) | 6B | ~20-24 GB (**untested**) | likely, batch 2 gc on | yes | yes |
| Qwen-Image 2.1 | 7B | ~24-28 GB | yes | yes | yes, INT8 |
| FLUX.1 dev | 12B | ~32-36 GB | yes | yes | yes, fp8 |
| SDXL | 2.6B | ~12-16 GB | yes | yes | yes |

Krea 2, MOSS-Image and FLUX.3 Klein have been run end to end. Z-Image is wired up from AI Toolkit's source and **untested**. The others need an
entry in `cli/models.json` ([guide](GUIDE.md#adding-a-model)).
