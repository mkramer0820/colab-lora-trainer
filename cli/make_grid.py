"""Checkpoint comparison grid from AI Toolkit training samples: one row per checkpoint step, one column per sample prompt.

    python cli/make_grid.py out\\mylora_krea2_r32
    python cli/make_grid.py out\\mylora_krea2_r32 --labels "3/4 view|back view|wide shot"

Reads <run folder>/samples/*__<step>_<prompt>.jpg|png, writes <run folder>/progress_grid.jpg (overwrites only that file).
Also called automatically by cc_train.py when a run finishes. Needs Pillow.
"""
import argparse, glob, os, re, sys
from PIL import Image, ImageDraw, ImageFont


def font(size):
    for p in ("C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def make_grid(run_dir, labels=None, cell=320):
    files = sorted(glob.glob(os.path.join(run_dir, "samples", "*.*")), key=os.path.getmtime)   # oldest first: after a resume the newer run's sample wins a shared step/prompt
    groups = {}
    for f in files:
        m = re.search(r"__(\d{6,})_(\d+)\.(jpg|jpeg|png|webp)$", os.path.basename(f), re.I)
        if m:
            groups.setdefault(int(m.group(1)), {})[int(m.group(2))] = f
    if not groups:
        print(f"MISSING: no samples in {os.path.join(run_dir, 'samples')}")
        return None
    steps = sorted(groups)
    n = max(max(g) for g in groups.values()) + 1
    labels = (labels or [])[:n] + [f"prompt {i}" for i in range(len(labels or []), n)]
    lab_w, head = 170, 46
    sheet = Image.new("RGB", (lab_w + n * cell, head + len(steps) * cell), (22, 22, 22))
    d = ImageDraw.Draw(sheet); big, small = font(26), font(19)
    for c, name in enumerate(labels):
        d.text((lab_w + c * cell + 8, 12), name[:28], fill=(235, 235, 235), font=small)
    for r, st in enumerate(steps):
        y = head + r * cell
        d.text((12, y + cell // 2 - 14), f"step {st}", fill=(255, 255, 255), font=big)
        for c in range(n):
            f = groups[st].get(c)
            if not f:
                d.text((lab_w + c * cell + 20, y + cell // 2), "MISSING", fill=(255, 90, 90), font=small); continue
            im = Image.open(f).convert("RGB"); im.thumbnail((cell - 6, cell - 6))
            sheet.paste(im, (lab_w + c * cell + (cell - im.width) // 2, y + (cell - im.height) // 2))
    out = os.path.join(run_dir, "progress_grid.jpg")
    sheet.save(out, quality=90)
    print(f"WROTE {out}  ({len(steps)} checkpoints x {n} prompts: steps {', '.join(map(str, steps))})")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--labels", help='column names separated by "|"')
    a = ap.parse_args()
    sys.exit(0 if make_grid(a.run_dir, a.labels.split("|") if a.labels else None) else 1)
