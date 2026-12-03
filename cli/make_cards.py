#!/usr/bin/env python3
"""Card sheets of the dataset for review: every image with its file name and caption (trigger stripped).

  python cli/make_cards.py                                   # all images -> out/cards/cards_NN_<prefix>.jpg
  python cli/make_cards.py --ids c009,p042 --name rejects    # only these ids -> out/cards/rejects_NN.jpg
Reads out/dataset/. Never touches the dataset. Existing sheets with the same name are replaced (they are derived files).
"""
import json as _json
import argparse, re, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ORDER = ["", "x", "v", "p", "m", "c", "d", "a", "n"]
NAMES = {"": "v1 base", "x": "x", "v": "v2 poses", "p": "pairs", "m": "matched", "c": "creatures", "d": "detail",
         "a": "angles", "n": "no-trigger reg"}
T, COLS, CAPH, PER = 300, 5, 70, 20


_P = Path(__file__).resolve().parent.parent / "project.json"
_PRJ = _json.load(open(_P)) if _P.exists() else {}
PREFIX, TRIGGER = _PRJ.get("file_prefix", "mylora"), _PRJ.get("trigger", "mytrgr")

def font(name, size):
    try:
        return ImageFont.truetype(name, size)
    except Exception:
        return ImageFont.load_default()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="out/dataset")
    ap.add_argument("--out", default="out/cards")
    ap.add_argument("--ids", help="comma-separated ids (e.g. 005,x002,c009); default: every image")
    ap.add_argument("--name", default="cards", help="file name prefix of the sheets")
    a = ap.parse_args()
    ds, od = Path(a.dataset), Path(a.out)
    od.mkdir(parents=True, exist_ok=True)
    want = [x.strip() for x in a.ids.split(",") if x.strip()] if a.ids else None
    groups, found = {}, set()
    for p in sorted(ds.glob(PREFIX + "_*.png")):
        i = p.stem.split("_", 1)[1]
        if want is not None and i not in want:
            continue
        found.add(i)
        pre = re.match(r"[a-z]*", i).group(0)
        t = p.with_suffix(".txt")
        cap = t.read_text(encoding="utf-8").strip() if t.exists() else "MISSING caption"
        groups.setdefault(pre if want is None else "", []).append((p, cap))
    if want is not None:
        for i in want:
            if i not in found:
                print(f"MISSING in {ds}: {PREFIX}_{i}.png")
    f, fh, fs = font("DejaVuSans-Bold.ttf", 17), font("DejaVuSans-Bold.ttf", 22), font("DejaVuSans.ttf", 13)
    pages, total = [], 0
    for pre in sorted(groups, key=lambda x: ORDER.index(x) if x in ORDER else 99):
        g = groups[pre]
        total += len(g)
        for k in range(0, len(g), PER):
            chunk = g[k:k + PER]
            rows = -(-len(chunk) // COLS)
            sheet = Image.new("RGB", (COLS * T, rows * (T + CAPH) + 36), (24, 24, 24))
            d = ImageDraw.Draw(sheet)
            title = a.name if want is not None else NAMES.get(pre, pre)
            d.text((8, 6), f"{title}  ({k + 1}-{k + len(chunk)} of {len(g)})", fill=(255, 220, 120), font=fh)
            for j, (p, cap) in enumerate(chunk):
                x, y = (j % COLS) * T, 36 + (j // COLS) * (T + CAPH)
                im = Image.open(p).convert("RGB")
                im.thumbnail((T - 6, T - 6))
                sheet.paste(im, (x + (T - im.width) // 2, y + (T - im.height) // 2))
                w = d.textlength(p.name, font=f)
                d.rectangle((x + 3, y + 3, x + 13 + w, y + 27), fill=(0, 0, 0))
                d.text((x + 8, y + 5), p.name, fill=(255, 255, 255), font=f)
                short = cap.split(TRIGGER, 1)[1].lstrip(", ") if TRIGGER in cap else cap
                for li, line in enumerate(textwrap.wrap(short, 44)[:4]):
                    d.text((x + 5, y + T + li * 16), line, fill=(190, 190, 190), font=fs)
            tag = f"_{pre or 'base'}" if want is None else ""
            out = od / f"{a.name}_{len(pages) + 1:02d}{tag}.jpg"
            sheet.save(out, quality=85)
            pages.append(out)
    print(f"{total} images, {len(pages)} sheets")
    for p in pages:
        print(p)


if __name__ == "__main__":
    main()
