"""Local test for the one config file (C9): layer precedence (flag > env > --config > local yaml > yaml > models.json > default), per-model
blocks, list replace, validation errors with the key path, secret refusal, legacy fallback, `config` command, --write-yaml.
No network, no colab. Run: python scripts/test_cc_config.py"""
import io, json, os, sys, tempfile, contextlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cc_testkit import cc            # noqa: F401  (puts cli/ on sys.path)
from cc import config as cf, common as C
import cc_train

FAILS = []


def ok(c, m):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAILS.append(m)


tmp = Path(tempfile.mkdtemp(prefix="lt_cfg_test_"))
(tmp / "cli").mkdir()
MJ = tmp / "cli" / "models.json"
MJ.write_text(json.dumps({"_doc": "x", "a": {"steps": 1000, "batch": 2, "gc": True, "train_repo": "o/a", "eval_steps": 30},
                          "b": {"steps": 2000, "train_repo": "o/b"}}))


def write(name, text):
    (tmp / name).write_text(text, encoding="utf-8")


def load(model=None, extra=None, env=None):
    return cf.load(root=tmp, extra=extra, cli_model=model, env=lambda k: (env or {}).get(k, ""), models_json=MJ, storage_json=tmp / "none.json")


def parse(argv, model=None, extra=None, env=None):
    cfg = load(model, extra, env)
    return cc_train.build_parser(cf.arg_defaults(cfg)).parse_args(argv), cfg


# ---- defaults + registry layer + missing yaml
c = load("a")
ok(c.get("train", "rank") == 32 and c.source("train", "rank") == "default", "built-in default")
ok(c.get("train", "batch") == 2 and "models.json[a]" in c.source("train", "batch"), "models.json entry is the lowest model layer")
ok(c.get("train", "steps") == 1000, "registry steps")
ok(any("missing" in n for n in c.notes), "missing cc_config.yaml -> printed CONFIG note, defaults used")
ok(load("b").get("train", "batch") is None, "model without batch: None (default 1 / probe)")

# ---- yaml < local < --config < env < flag
write("cc_config.yaml", "train:\n  rank: 16\n  lr: 0.0002\nmodels:\n  a:\n    rank: 8\n    eval_steps: 12\n")
c = load("a")
ok(c.get("train", "rank") == 8 and "models.a" in c.source("train", "rank"), "models.<m> beats train: of the same file")
ok(load("b").get("train", "rank") == 16 and load("b").source("train", "rank") == "cc_config.yaml", "train: applies to a model without a block")
ok(c.get("train", "lr") == 0.0002, "yaml value")
ok(c.reg_overrides == {"a": {"eval_steps": 12}}, "registry key in models.<m> is an override, not a train value")
write("cc_config.local.yaml", "train:\n  rank: 24\n")
ok(load("b").get("train", "rank") == 24 and load("b").source("train", "rank") == "cc_config.local.yaml", "local yaml beats yaml")
write("extra.yaml", "train:\n  rank: 48\n")
ok(load("b", extra=tmp / "extra.yaml").get("train", "rank") == 48, "--config file beats local yaml")
ok(load("b", env={"CC_TRAIN_RANK": "64"}, extra=tmp / "extra.yaml").get("train", "rank") == 64, "env beats --config file")
a, _ = parse(["go", "--rank", "72"], "b", env={"CC_TRAIN_RANK": "64"})
ok(a.rank == 72, "flag beats env")
a, _ = parse(["go"], "b", env={"CC_TRAIN_RANK": "64"})
ok(a.rank == 64, "no flag: env value reaches the argument")

# ---- booleans: both directions on the command line
write("cc_config.yaml", "runtime:\n  any_a100: true\n  ssh: false\ntrain:\n  gc: false\n")
a, _ = parse(["go"], "b")
ok(a.any_a100 is True and a.ssh is False and a.gc is False, "config booleans become the defaults")
a, _ = parse(["go", "--no-any-a100", "--ssh", "--gc"], "b")
ok(a.any_a100 is False and a.ssh is True and a.gc is True, "flags turn a config boolean the other way")
a, _ = parse(["go", "--no-gc"], "b")
ok(a.gc is False, "--no-gc still works")
a, _ = parse(["go", "--no-eval"], "b")
ok(a.eval_after is False, "--no-eval still works")
a, _ = parse(["go"], "b")
ok(a.eval_after is True, "eval after training on by default")

# ---- lists replace
write("cc_config.yaml", "storage:\n  order: [hub, upload]\n")
ok(load("b").get("storage", "order") == ["hub", "upload"], "list from yaml")
ok(load("b", env={"CC_STORAGE_ORDER": "drive"}).get("storage", "order") == ["drive"], "env list replaces, never appends")

# ---- validation: key path in the message, no silent ignore
def errs(text):
    write("cc_config.yaml", text); return load("b").errors
e = errs("models:\n  a:\n    bach: 2\n")
ok(any("models.a.bach: unknown key" in x for x in e), f"unknown key names its path: {e}")
e = errs("train:\n  batch: two\n")
ok(any("train.batch" in x and "expected int" in x for x in e), f"wrong type: {e}")
e = errs("trian:\n  batch: 2\n")
ok(any("trian: unknown section" in x for x in e), f"unknown section: {e}")
e = errs("eval:\n  tier: huge\n")
ok(any("eval.tier" in x and "huge" in x for x in e), f"bad enum value: {e}")
e = errs("models:\n  nope:\n    batch: 2\n")
ok(any("models.nope: unknown model" in x for x in e), f"unknown model: {e}")
e = errs("train:\n  level: 7\n")
ok(any("train.level" in x for x in e), f"level out of range: {e}")
e = errs("storage:\n  hub_repo: " + "hf" + "_abcdefghijklmnopqrstuvwxyz\n")
ok(any("storage.hub_repo" in x and "secret" in x for x in e), f"token-like value refused: {e}")
e = errs("project:\n  zip: '" + "-----" + "BEGIN" + " PRIV" + "ATE KEY-----'\n")
ok(any("secret" in x for x in e), "PEM header refused")
e = errs(": : not yaml [")
ok(any("not readable YAML" in x for x in e), "broken YAML is an error")
write("cc_config.yaml", "train:\n  rank: 16\n")
ok(load("zzz").errors and "MISSING in cli/models.json" in load("zzz").errors[0], "unknown --model is an error naming models.json")
ok(load("b", extra=tmp / "nofile.yaml").errors and "MISSING file" in load("b", extra=tmp / "nofile.yaml").errors[0], "--config pointing nowhere is an error")
ok(load("b", env={"CC_TRAIN_BATCH": "x"}).errors, "bad env value is an error")

# ---- legacy storage.json / HF_RUNS_REPO
(tmp / "legacy.json").write_text(json.dumps({"hub_repo": "u/old", "order": ["hub", "upload"]}))
c = cf.load(root=tmp, cli_model="b", env=lambda k: "", models_json=MJ, storage_json=tmp / "legacy.json")
ok(c.get("storage", "hub_repo") == "u/old" and "legacy" in c.source("storage", "hub_repo"), "legacy storage.json read, labelled legacy")
c = cf.load(root=tmp, cli_model="b", env=lambda k: {"HF_RUNS_REPO": "u/new"}.get(k, ""), models_json=MJ, storage_json=tmp / "legacy.json")
ok(c.get("storage", "hub_repo") == "u/new", "HF_RUNS_REPO beats storage.json (as before)")

# ---- the model itself comes from the layers too
write("cc_config.yaml", "project:\n  model: b\n")
ok(load().model == "b", "project.model from the yaml")
ok(load("a").model == "a" and load(env={"CC_PROJECT_MODEL": "a"}).model == "a", "--model / env beat project.model")

# ---- the real committed config parses with no error and sets nothing active
real = cf.load(root=C.ROOT, models_json=C.MODELS_JSON, storage_json=tmp / "none.json", env=lambda k: "", cli_model="krea2")
ok(not real.errors, f"committed cc_config.yaml is valid: {real.errors}")
ok(all(s in ("default", "cli/models.json[krea2]") for _, s in real.values.values()), "committed cc_config.yaml changes no default")
real_txt = (C.ROOT / "cc_config.yaml").read_text(encoding="utf-8")
ok(not cf.SECRET.search(real_txt), "committed config has no secret and no personal value")

# ---- parse_with_config end to end (--model typed, --config typed, abbreviation)
old_root, old_mj, old_sj = C.ROOT, C.MODELS_JSON, C.STORAGE_JSON
C.ROOT, C.MODELS_JSON, C.STORAGE_JSON = tmp, MJ, tmp / "none.json"
os.environ.pop("HF_RUNS_REPO", None)
try:
    write("cc_config.yaml", "train:\n  rank: 16\nmodels:\n  a:\n    batch: 4\n")
    a, cfg, explicit = cc_train.parse_with_config(["go", "--model", "a", "--rank", "9"])
    ok(a.model == "a" and a.rank == 9 and a.batch == 4, "parse_with_config: flag over config, model block applied")
    ok(explicit == {"cmd", "model", "rank"}, f"explicit = what was typed: {explicit}")
    a, cfg, explicit = cc_train.parse_with_config(["go", "--mod", "a"])
    ok(a.model == "a" and a.batch == 4, "abbreviated --mod still finds the model block (second pass)")
    # the config command prints sources
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cc_train.config_cmd(*cc_train.parse_with_config(["config", "--model", "a", "--rank", "9"]))
    out = buf.getvalue()
    ok(rc == 0 and "train.rank" in out and "(arg)" in out and "models.a" in out, "config command shows the source of each value")
    # --write-yaml: dry run, no overwrite
    (tmp / "cli" / "storage.json").write_text(json.dumps({"hub_repo": "u/legacy", "order": ["hub", "drive", "upload"]}))
    C.STORAGE_JSON = tmp / "cli" / "storage.json"
    (tmp / "cc_config.local.yaml").unlink(missing_ok=True)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cc_train.config_cmd(*cc_train.parse_with_config(["config", "--model", "b", "--write-yaml"]))
    ok(rc == 0 and "DRY RUN" in buf.getvalue() and 'hub_repo: "u/legacy"' in buf.getvalue() and not (tmp / "cc_config.local.yaml").exists(),
       "--write-yaml: dry run prints the file and writes nothing")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cc_train.config_cmd(*cc_train.parse_with_config(["config", "--model", "b", "--write-yaml", "--go"]))
    ok(rc == 0 and (tmp / "cc_config.local.yaml").exists() and "u/legacy" in (tmp / "cc_config.local.yaml").read_text(), "--write-yaml --go writes cc_config.local.yaml")
    before = (tmp / "cc_config.local.yaml").read_text()
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cc_train.config_cmd(*cc_train.parse_with_config(["config", "--model", "b", "--write-yaml", "--go"]))
    ok(rc == 1 and "exists" in buf.getvalue() and (tmp / "cc_config.local.yaml").read_text() == before, "--write-yaml refuses to overwrite without --force")
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = cc_train.config_cmd(*cc_train.parse_with_config(["config", "--model", "b", "--write-yaml", "--go", "--force"]))
    ok(rc == 0 and list(tmp.glob("cc_config.local.yaml.bak_*")), "--force keeps a timestamped backup")
    # registry overrides reach the VM copy of models.json
    write("cc_config.yaml", "models:\n  a:\n    eval_steps: 12\n")
    a, cfg, _ = cc_train.parse_with_config(["go", "--model", "a"])
    cc_train.apply_config(cfg)
    C.ROOT = tmp
    f = C.registry_file()
    ok(f != MJ and json.load(open(f))["a"]["eval_steps"] == 12 and json.load(open(MJ))["a"]["eval_steps"] == 30,
       "models.<m> registry override goes into the uploaded copy; models.json itself is untouched")
    cc_train.apply_config(cf.load(root=tmp, cli_model="b", env=lambda k: "", models_json=MJ, storage_json=tmp / "none.json"))
    ok(C.registry_file() == MJ, "no override -> the committed models.json is uploaded as before")
finally:
    C.ROOT, C.MODELS_JSON, C.STORAGE_JSON = old_root, old_mj, old_sj
    C.REG_OVERRIDES.clear(); C.CONFIG = None

print("\nALL PASSED (local, no network)" if not FAILS else f"\nFAILED: {len(FAILS)}\n  " + "\n  ".join(FAILS))
sys.exit(1 if FAILS else 0)
