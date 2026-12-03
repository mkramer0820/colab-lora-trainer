#!/usr/bin/env python3
"""Local test (no GPU): cli/make_eval_cards.py builds single cards + overview from a fake eval folder, reports MISSING,
dry run writes nothing, wrong prompts file is SKIPPED."""
import json, sys, tempfile
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cli"))
from make_eval_cards import make_cards

PR = Path(__file__).resolve().parents[1] / "cli" / "prompts" / "eval_prompts.json"
E = json.loads(PR.read_text(encoding="utf-8"))
d = Path(tempfile.mkdtemp())
sc = [{"i": i, "w": 384, "h": 256} for i in range(len(E["prompts"]))]
c = [{"label": "step 1500", "slug": "s01500"}, {"label": "step 2000", "slug": "s02000"}]
(d / "config.json").write_text(json.dumps({"eval_label": "fake", "eval_steps": 20, "eval_guidance": 3.0, "tier": "quick",
                                           "scenes": sc, "candidates": c}))
(d / "s01500").mkdir()
for s in sc:
    Image.new("RGB", (384, 256)).save(d / "s01500" / f"{s['i']:02d}.jpg")
logs = []
make_cards(d, PR, dry=True, log=logs.append)
assert not (d / "cards").exists(), "dry run wrote files"
assert sum(l.startswith("MISSING") for l in logs) == len(sc), logs
made = make_cards(d, PR, log=logs.append)
assert len(made) == len(sc) + 1 and (d / "cards" / "overview.jpg").exists() and (d / "cards" / "prompts_used.json").exists()
small = d / "small.json"; small.write_text(json.dumps({**E, "prompts": E["prompts"][:2]}))
logs.clear(); assert make_cards(d, small, log=logs.append) == [] and "SKIPPED" in logs[0]
print("test_cc_cards: OK")
