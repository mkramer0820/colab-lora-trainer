#!/usr/bin/env python3
"""Eval cards from a downloaded eval folder (runs on the PC, no GPU):

  cards/overview.jpg            rows = scenes, columns = checkpoints, settings in the title
  cards/<checkpoint>/NN_<label>.jpg   one image per card with scene, checkpoint, settings and the full prompt under it

  python cli/make_eval_cards.py --dir "out\\mylora_moss_r32\\eval_turbo\\quick" --prompts cli/prompts/eval_prompts.json
Reads <dir>/config.json (written by the eval) and <dir>/<checkpoint slug>/NN.jpg. Dry run with --dry-run (prints CARD / MISSING).
Cards are derived files: existing cards with the same name are replaced. Images are never touched.
`cc_train.py eval` runs this automatically after the download.
"""
import argparse, json, re, sys, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

BG, FG, HL, DIM = (18, 18, 18), (232, 232, 232), (255, 214, 90), (160, 160, 160)


def font(size, bold=False):
    names = (["arialbd.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"] if bold
             else ["arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except Exception:
            pass
    return ImageFont.load_default()


def slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:40]


def wrap(draw, text, fnt, width):
    """Wrap each paragraph to the pixel width."""
    lines = []
    for para in text.split("\n"):
        if not para.strip():
            lines.append(""); continue
        avg = max(1, draw.textlength("abcdefghijklmnopqrstuvwxyz", font=fnt) / 26)
        for ln in textwrap.wrap(para, max(20, int(width / avg))):
            while draw.textlength(ln, font=fnt) > width and " " in ln:   # rare overflow: shorten
                ln = ln.rsplit(" ", 1)[0]
            lines.append(ln)
    return lines


def settings_line(cfg, E, sc):
    return (f"{cfg.get('eval_label', '?')} | {cfg.get('eval_steps', '?')} steps | CFG {cfg.get('eval_guidance', '?')} | "
            f"seed {E.get('seed', '?')} | LoRA {E.get('multiplier', '?')} | {sc['w']}x{sc['h']} | tier {cfg.get('tier', 'full')}")


def single_card(img, title, settings, prompt, style, max_w=1024):
    if img.width > max_w:
        img = img.resize((max_w, int(img.height * max_w / img.width)))
    W, pad = img.width, 14
    f1, f2, f3 = font(24, True), font(17), font(16)
    tmp = ImageDraw.Draw(Image.new("RGB", (W, 10)))
    plines = wrap(tmp, prompt, f3, W - 2 * pad)
    slines = wrap(tmp, settings + (f" | style: {style}" if style else ""), f2, W - 2 * pad)
    h = pad + 32 + 22 * len(slines) + 10 + 20 * len(plines) + pad
    card = Image.new("RGB", (W, img.height + h), BG)
    card.paste(img.convert("RGB"), (0, 0))
    d = ImageDraw.Draw(card); y = img.height + pad
    d.text((pad, y), title, fill=HL, font=f1); y += 32
    for ln in slines:
        d.text((pad, y), ln, fill=DIM, font=f2); y += 22
    y += 10
    for ln in plines:
        d.text((pad, y), ln, fill=FG, font=f3); y += 20
    return card


def overview(cfg, E, scenes, prompts, cands, base, tw=360):
    f1, f2 = font(22, True), font(16)
    lab_w, head = 240, 80
    rows = [int(tw * sc["h"] / sc["w"]) for sc in scenes]
    sheet = Image.new("RGB", (lab_w + tw * len(cands), head + sum(r + 6 for r in rows)), BG)
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), f"{cfg.get('eval_label', '?')} | {cfg.get('eval_steps', '?')} steps | CFG {cfg.get('eval_guidance', '?')} | "
                    f"seed {E.get('seed', '?')} | LoRA {E.get('multiplier', '?')}", fill=HL, font=f1)
    for j, c in enumerate(cands):
        d.text((lab_w + j * tw + 8, 50), c["label"], fill=FG, font=f2)
    y = head
    for sc, rh in zip(scenes, rows):
        i = sc["i"]; p = prompts[i]
        for k, ln in enumerate(wrap(d, f"{i:02d} {p['label']}", f2, lab_w - 16)[:6]):
            d.text((8, y + 4 + 20 * k), ln, fill=FG, font=f2)
        for j, c in enumerate(cands):
            f = base / c["slug"] / f"{i:02d}.jpg"
            if f.exists():
                sheet.paste(Image.open(f).convert("RGB").resize((tw - 4, rh)), (lab_w + j * tw + 2, y))
            else:
                d.text((lab_w + j * tw + 10, y + rh // 2), "MISSING", fill=(220, 80, 80), font=f2)
        y += rh + 6
    return sheet


def make_cards(eval_dir, prompts_file, dry=False, log=print):
    base = Path(eval_dir)
    cfgf = base / "config.json"
    if not cfgf.exists():
        log(f"cards SKIPPED: MISSING {cfgf}"); return []
    cfg = json.loads(cfgf.read_text(encoding="utf-8"))
    E = json.loads(Path(prompts_file).read_text(encoding="utf-8"))
    P = E["prompts"]
    scenes = cfg.get("scenes") or [{"i": i, "w": p.get("w", 1024), "h": p.get("h", 1024)} for i, p in enumerate(P)]
    if max(s["i"] for s in scenes) >= len(P):
        log(f"cards SKIPPED: prompts file {prompts_file} has {len(P)} scenes, the eval used scene {max(s['i'] for s in scenes)}"
            " (wrong --prompts?)"); return []
    cands = cfg["candidates"]
    out = base / "cards"; made = []
    for c in cands:
        for sc in scenes:
            i = sc["i"]; f = base / c["slug"] / f"{i:02d}.jpg"
            dst = out / c["slug"] / f"{i:02d}_{slug(P[i]['label'])}.jpg"
            if not f.exists():
                log(f"MISSING {f}"); continue
            if dry:
                log(f"CARD {dst}"); continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            single_card(Image.open(f), f"{i:02d} {P[i]['label']}  |  {c['label']}", settings_line(cfg, E, sc),
                        P[i]["prompt"], P[i].get("style", "")).save(dst, quality=90)
            made.append(dst)
    ov = out / "overview.jpg"
    if dry:
        log(f"CARD {ov}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        overview(cfg, E, scenes, P, cands, base).save(ov, quality=88); made.append(ov)
        (out / "prompts_used.json").write_text(json.dumps(E, indent=1, ensure_ascii=False), encoding="utf-8")
        log(f"cards: {len(made) - 1} single cards + overview -> {out}")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="downloaded eval folder (has config.json), e.g. ...\\eval_turbo\\quick")
    ap.add_argument("--prompts", required=True, help="the prompts JSON the eval used")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sys.exit(0 if make_cards(a.dir, a.prompts, a.dry_run) is not None else 1)


if __name__ == "__main__":
    main()
