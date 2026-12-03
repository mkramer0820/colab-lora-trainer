# VRAM per model

Estimates, except where marked measured. Training memory = transformer bf16 (2 bytes/parameter) + activations at 1024 px with
gradient checkpointing (about 6–10 GB). The text encoder is cached, then unloaded.

| Model | Transformer | Training, full bf16 | A100 40 GB | A100 80 GB | Generating (L4 24 GB) |
|---|---|---|---|---|---|
| Krea 2 (Raw → Turbo) | 12.9B | ~34–38 GB (measured fit on 40 GB) | ✅ level 1 | ✅ | ✅ Turbo INT8 ~18–20 GB |
| MOSS-Image (Base) | 5B | ~18–22 GB | ✅ | ✅ | ✅ INT8 |
| FLUX.3 Klein (Base) | 5.6B | ~19–22 GB | ✅ | ✅ | ✅ ~12 GB INT8 |
| Qwen-Image 2.1 | 7B | ~24–28 GB | ✅ | ✅ | ✅ INT8 |
| FLUX.1 dev | 12B | ~32–36 GB | ✅ | ✅ | ✅ fp8 |
| SDXL | 2.6B | ~12–16 GB | ✅ | ✅ | ✅ |
| Z-Image Turbo | 6B | ~20–24 GB | ✅ | ✅ | ✅ |

Only Krea 2 is wired up and tested. MOSS-Image and FLUX.3 Klein are wired up but untested. The others need an entry in
`cli/models.json` ([guide](GUIDE.md#adding-a-model)).
