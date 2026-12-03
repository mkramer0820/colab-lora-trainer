# Dataset format

A zip (pass it with `--zip`, or set `project.zip` in your config; or a folder of part zips, which `--zip` merges) holds flat image + caption pairs
(subfolders are ignored):

```
mylora_001.png   mylora_001.txt      <- trigger image: caption contains the trigger exactly once
mylora_a014.png  mylora_a014.txt     <- any id after the prefix is fine
mylora_n001.png  mylora_n001.txt     <- no-trigger image: <prefix>_nNNN, caption must NOT contain the trigger
```

`file_prefix` and `trigger` come from `project.json`. Before training, the VM checks every pair. It stops on:
- a missing caption;
- a trigger caption without the trigger exactly once;
- a no-trigger caption that contains the trigger.

The no-trigger images train as a separate dataset.

## Captions
- Write the trigger **inline**: `oil painting, a person in a black coat holding the mytrgr, fighting a giant wolf, snowy forest, back view`.
- There is **no `trigger_word`** in the config on purpose: AI Toolkit would add it to every caption without it, including the no-trigger ones.
- Describe the style, the subject, the setting, the view and the action. **Don't describe the parts of the thing you are teaching;** the LoRA should learn those.
- Caption dropout is 0.

## No-trigger set (about 25-30% of the images)
- Look-alikes: other things of the same kind that the LoRA must not turn into yours.
- The same characters or scenes without the concept.
- Skip images that look like nothing in your trigger set. They teach nothing.

## Review before training
```
python cli/make_cards.py
```
This writes contact sheets to `out\cards\`, with the file name and caption on every image. Cut:
- shots posed for the camera;
- near-duplicates;
- muddy or tiny views of the subject;
- wrong anatomy;
- anything made from a wrong reference.

Cover every view on purpose: back, rear three-quarter, profile, top-down, low, far and partly hidden. Quality beats quantity: a small
reviewed set trains a better LoRA than a large unreviewed one.
