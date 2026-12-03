"""One config for cc_train (C9): cc_config.yaml, with CLI arguments always on top.

Layers, later wins, no exceptions (a CLI list REPLACES a config list, it never appends):
    built-in default < models.json[<model>] (train keys) < cc_config.yaml < cc_config.local.yaml < --config FILE
                     < environment / .env (CC_<SECTION>_<KEY>, e.g. CC_TRAIN_BATCH=2; HF_RUNS_REPO = storage.hub_repo) < CLI argument
Inside one file, `train:` is overridden by `models.<model>:` (per-model values).
cc_config.yaml is committed (placeholders only, no personal values). cc_config.local.yaml is git-ignored: your real values.
Secrets never go in a config file (HF_TOKEN etc. stay in .env); a token-like value is refused.

How the arguments win: every config value becomes the argparse DEFAULT of its flag (`arg_defaults`), so anything typed on the command
line replaces it. `explain` prints each value with its source; `cc_train.py config` shows it.
Pure functions, no network. Tested by scripts/test_cc_config.py.
"""
import json, os, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_YAML, LOCAL_YAML = "cc_config.yaml", "cc_config.local.yaml"
SECTIONS = ("project", "runtime", "storage", "train", "eval")

# kind: str int float bool list, a trailing ? = may be null. enum = allowed values. dest = argparse dest of the flag.
# section -> key -> (kind, default, dest)
SCHEMA = {
    "project": {
        "model":   ("str",  "krea2", "model"),
        "name":    ("str?", None,    "name"),
        "zip":     ("str?", None,    "zip"),
        "out":     ("str?", None,    "out"),
        "prompts": ("str?", None,    "prompts"),
    },
    "runtime": {
        "session":        ("str",  "lora01", "session"),
        "colab_config":   ("str?", None,   "colab_config"),
        "ssh_key":        ("str?", None,   "ssh_key"),
        "ssh":            ("bool", True,   "ssh"),
        "scp":            ("bool", True,   "scp"),
        "upload_workers": ("int",  1,      "upload_workers"),
        "ask_min":        ("int?", None,   "ask_min"),
        "retry_sec":      ("int?", None,   "retry_sec"),
        "any_a100":       ("bool", False,  "any_a100"),
        "a100_40":        ("bool", False,  "a100_40"),
        "quiet":          ("bool", False,  "quiet"),
        "beep":           ("bool", False,  "beep"),
        "env_cache":         ("bool", True,         "env_cache"),
        "env_cache_refresh": ("bool", False,        "env_cache_refresh"),
        "env_session":       ("str",  "lt_envbuild", "env_session"),
        "env_where":         ("str",  "wsl",         "where"),
    },
    "storage": {
        "write":    ("list", [],                         "write"),
        "read":     ("list", [],                         "read"),
        "drive":    ("bool", False,                      "drive"),
        "pc_copy":  ("str",  "full",                     "pc_copy"),
        "hub_repo": ("str",  "",                         None),
        "order":    ("list", ["hub", "drive", "upload"], None),
    },
    "train": {
        "steps":           ("int?",   None,  "steps"),
        "rank":            ("int",    32,    "rank"),
        "lr":              ("float",  1e-4,  "lr"),
        "save_every":      ("int",    250,   "save_every"),
        "sample_every":    ("int?",   None,  "sample_every"),
        "batch":           ("int?",   None,  "batch"),
        "gc":              ("bool?",  None,  "gc"),
        "level":           ("int?",   None,  "level"),
        "fresh_optimizer": ("bool",   False, "fresh_optimizer"),
    },
    "eval": {
        "driver":         ("str",  "toolkit", "eval_driver"),
        "tier":           ("str",  "full",    "eval_tier"),
        "batch":          ("int",  2,         "eval_batch"),
        "ckpts":          ("str?", None,      "ckpts"),
        "profile":        ("str?", None,      "profile"),
        "after_training": ("bool", True,      "eval_after"),
    },
}
ENUMS = {("runtime", "env_where"): ("colab", "wsl"), ("storage", "pc_copy"): ("none", "light", "full"), ("eval", "driver"): ("toolkit", "fast"), ("eval", "tier"): ("full", "quick"), ("train", "level"): (0, 1, 2, 3),
         ("storage", "order"): ("hub", "drive", "upload")}
TRAIN_KEYS = tuple(SCHEMA["train"])
# keys a models.<name>: block may hold besides TRAIN_KEYS: the model registry (cli/models.json) entry, overridden per run
REGISTRY_KEYS = ("prompts", "status", "arch", "train_repo", "sample_steps", "sample_guidance", "eval_repo", "eval_label", "eval_steps",
                 "eval_guidance", "level_80", "level_40", "model_kwargs", "use_lora_on", "notes", "prefetch_files")
SECRET = re.compile(r"\bhf_[A-Za-z0-9]{16,}|\bsk-[A-Za-z0-9_-]{16,}|-----BEGIN|\bgh[ps]_[A-Za-z0-9]{16,}")


# ------------------------------------------------------------------ files + validation
def _yaml():
    try:
        import yaml
        return yaml
    except ImportError:
        sys.exit("MISSING PyYAML (needed for cc_config.yaml): pip install pyyaml")


def read_yaml(path):
    """(dict, None) or ({}, error text). A missing file is not an error here (the caller decides)."""
    try:
        doc = _yaml().safe_load(Path(path).read_text(encoding="utf-8"))
    except Exception as e:
        return {}, f"{path}: not readable YAML ({type(e).__name__}: {str(e)[:200]})"
    if doc is None:
        return {}, None
    if not isinstance(doc, dict):
        return {}, f"{path}: top level must be a mapping of sections"
    return doc, None


def _kind_ok(kind, v):
    base, nullable = kind.rstrip("?"), kind.endswith("?")
    if v is None:
        return nullable
    if base == "bool":
        return isinstance(v, bool)
    if base == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if base == "float":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if base == "str":
        return isinstance(v, str)
    if base == "list":
        return isinstance(v, list) and all(isinstance(x, str) for x in v)
    return False


def _scan_secrets(v, path, errs):
    if isinstance(v, str) and SECRET.search(v):
        errs.append(f"{path}: looks like a token/secret. Secrets belong in .env (HF_TOKEN=...), never in a config file")
    elif isinstance(v, dict):
        for k, x in v.items():
            _scan_secrets(x, f"{path}.{k}" if path else str(k), errs)
    elif isinstance(v, list):
        for i, x in enumerate(v):
            _scan_secrets(x, f"{path}[{i}]", errs)


def _check_value(sec, key, kind, v, path, errs):
    if not _kind_ok(kind, v):
        errs.append(f"{path}: expected {kind.replace('?', ' or null')}, got {type(v).__name__} ({v!r})")
        return
    en = ENUMS.get((sec, key))
    if en and v is not None:
        for x in (v if isinstance(v, list) else [v]):
            if x not in en:
                errs.append(f"{path}: {x!r} is not one of {', '.join(map(str, en))}")


def validate(doc, where, known_models=None):
    """Error strings 'where: key.path: problem' for unknown keys, wrong types, bad values, secrets. [] when fine."""
    errs = []
    _scan_secrets(doc, "", errs)
    errs = [f"{where}: {e}" for e in errs]
    for sec, body in doc.items():
        if sec == "models":
            if not isinstance(body, dict):
                errs.append(f"{where}: models: must be a mapping of model name -> settings"); continue
            for m, mv in body.items():
                if known_models is not None and m not in known_models:
                    errs.append(f"{where}: models.{m}: unknown model (cli/models.json has: {', '.join(sorted(known_models))})")
                if not isinstance(mv, dict):
                    errs.append(f"{where}: models.{m}: must be a mapping"); continue
                for k, v in mv.items():
                    if k in TRAIN_KEYS:
                        _check_value("train", k, SCHEMA["train"][k][0], v, f"{where}: models.{m}.{k}", errs)
                    elif k not in REGISTRY_KEYS:
                        errs.append(f"{where}: models.{m}.{k}: unknown key")
            continue
        if sec not in SCHEMA:
            errs.append(f"{where}: {sec}: unknown section (have: {', '.join(SECTIONS)}, models)"); continue
        if body is None:
            continue
        if not isinstance(body, dict):
            errs.append(f"{where}: {sec}: must be a mapping"); continue
        for k, v in body.items():
            if k not in SCHEMA[sec]:
                errs.append(f"{where}: {sec}.{k}: unknown key (have: {', '.join(SCHEMA[sec])})")
            else:
                _check_value(sec, k, SCHEMA[sec][k][0], v, f"{where}: {sec}.{k}", errs)
    return errs


def _parse_env(kind, text):
    """Environment text -> typed value. ValueError on a bad one."""
    base = kind.rstrip("?")
    t = text.strip()
    if t == "" and kind.endswith("?"):
        return None
    if base == "bool":
        if t.lower() in ("1", "true", "yes", "on"):
            return True
        if t.lower() in ("0", "false", "no", "off"):
            return False
        raise ValueError(f"not a boolean: {text!r}")
    if base == "int":
        return int(t)
    if base == "float":
        return float(t)
    if base == "list":
        return [x.strip() for x in t.split(",") if x.strip()]
    return t


# ------------------------------------------------------------------ resolution
class Config:
    """Resolved settings for one model: self.values[(section, key)] = (value, source label). Built by load()."""

    def __init__(self):
        self.values, self.model, self.errors, self.notes = {}, "krea2", [], []
        self.reg_overrides = {}    # model -> {registry key: value} from models.<m>: blocks (config files only)
        self.files = []            # [(label, path)] that were read
        self.explicit_train = set()   # train keys set by something above the built-in default (the probe must not override them)

    def get(self, section, key):
        return self.values[(section, key)][0]

    def source(self, section, key):
        return self.values[(section, key)][1]


def _env_reader(root):
    """os.environ first, then KEY=value lines of ROOT/.env (same as common.env_get)."""
    envf = Path(root) / ".env"
    file_vals = {}
    if envf.exists():
        for l in envf.read_text(encoding="utf-8").splitlines():
            if "=" in l and not l.strip().startswith("#"):
                k, v = l.split("=", 1)
                file_vals[k.strip()] = v.strip().strip('"').strip("'")
    return lambda k: os.environ.get(k) or file_vals.get(k, "")


def pick_model(docs, env, cli_model=None):
    """CLI > env (CC_PROJECT_MODEL) > the last config file that sets project.model > krea2."""
    if cli_model:
        return cli_model
    if env("CC_PROJECT_MODEL"):
        return env("CC_PROJECT_MODEL")
    m = "krea2"
    for _, doc in docs:
        v = (doc.get("project") or {}).get("model")
        if isinstance(v, str):
            m = v
    return m


def load(root=ROOT, extra=None, cli_model=None, env=None, models_json=None, storage_json=None):
    """Resolve every layer for the chosen model. Returns a Config; cfg.errors lists every problem (callers print + exit)."""
    root = Path(root)
    cfg = Config()
    env = env or _env_reader(root)
    reg = {}
    mj = Path(models_json) if models_json else root / "cli" / "models.json"
    if mj.exists():
        reg = {k: v for k, v in json.load(open(mj)).items() if not k.startswith("_")}
    docs = []
    for label, p in ((CONFIG_YAML, root / CONFIG_YAML), (LOCAL_YAML, root / LOCAL_YAML)):
        if p.exists():
            d, e = read_yaml(p)
            cfg.errors += [e] if e else validate(d, label, set(reg) or None)
            docs.append((label, d)); cfg.files.append((label, str(p)))
    if not (root / CONFIG_YAML).exists():
        cfg.notes.append(f"CONFIG: {CONFIG_YAML} missing, using built-in defaults + legacy json (run: cc_train.py config --write-yaml)")
    if extra:
        p = Path(extra)
        if not p.exists():
            cfg.errors.append(f"--config {p}: MISSING file")
        else:
            d, e = read_yaml(p)
            label = f"--config {p.name}"
            cfg.errors += [e] if e else validate(d, label, set(reg) or None)
            docs.append((label, d)); cfg.files.append((label, str(p)))
    cfg.model = pick_model(docs, env, cli_model)
    if reg and cfg.model not in reg:
        cfg.errors.append(f"model {cfg.model!r}: MISSING in cli/models.json (have: {', '.join(sorted(reg))})")
    V = cfg.values
    for sec, body in SCHEMA.items():
        for k, (kind, default, dest) in body.items():
            V[(sec, k)] = (list(default) if isinstance(default, list) else default, "default")
    for k, v in (reg.get(cfg.model) or {}).items():                      # model-specific defaults from the registry
        if k in TRAIN_KEYS and v is not None:
            V[("train", k)] = (v, f"cli/models.json[{cfg.model}]"); cfg.explicit_train.add(k)
    sj = Path(storage_json) if storage_json else root / "cli" / "storage.json"
    if sj.exists():                                                         # legacy storage.json (superseded by cc_config.yaml storage:)
        try:
            old = json.load(open(sj))
            if old.get("hub_repo"):
                V[("storage", "hub_repo")] = (old["hub_repo"], "legacy cli/storage.json")
            if old.get("order"):
                V[("storage", "order")] = (list(old["order"]), "legacy cli/storage.json")
        except (OSError, ValueError):
            cfg.errors.append(f"{sj}: not readable JSON")
    for label, doc in docs:
        for sec in SECTIONS:
            for k, v in (doc.get(sec) or {}).items():
                if sec in SCHEMA and k in SCHEMA[sec]:
                    V[(sec, k)] = (v, label)
                    if sec == "train" and v is not None:
                        cfg.explicit_train.add(k)
        mv = (doc.get("models") or {}).get(cfg.model) or {}
        for k, v in mv.items():
            if k in TRAIN_KEYS:
                V[("train", k)] = (v, f"{label} models.{cfg.model}")
                if v is not None:
                    cfg.explicit_train.add(k)
            elif k in REGISTRY_KEYS:
                cfg.reg_overrides.setdefault(cfg.model, {})[k] = v
    if env("HF_RUNS_REPO"):                                                  # .env shortcut, as before
        V[("storage", "hub_repo")] = (env("HF_RUNS_REPO"), "env HF_RUNS_REPO")
    for sec, body in SCHEMA.items():                                         # CC_<SECTION>_<KEY>
        for k, (kind, default, dest) in body.items():
            name = f"CC_{sec.upper()}_{k.upper()}"
            raw = env(name)
            if raw != "" and raw is not None:
                try:
                    v = _parse_env(kind, raw)
                except ValueError as e:
                    cfg.errors.append(f"env {name}: {e}"); continue
                _check_value(sec, k, kind, v, f"env {name}", cfg.errors)
                V[(sec, k)] = (v, f"env {name}")
                if sec == "train" and v is not None:
                    cfg.explicit_train.add(k)
    return cfg


def arg_defaults(cfg):
    """{argparse dest: value} for every flag that has a config key. Pass to parser.set_defaults(): a flag on the command line then
    replaces it. Keys whose resolved value is None are left out (the flag's own default None stays)."""
    out = {}
    for sec, body in SCHEMA.items():
        for k, (kind, default, dest) in body.items():
            if dest:
                v = cfg.values[(sec, k)][0]
                if v is not None:
                    out[dest] = v
    return out


def arg_sources(cfg, explicit_dests):
    """{(section, key): source label} with CLI-given flags marked 'arg'."""
    dest_to_key = {dest: (sec, k) for sec, body in SCHEMA.items() for k, (_, _, dest) in body.items() if dest}
    src = {sk: s for sk, (_, s) in cfg.values.items()}
    for d in explicit_dests:
        if d in dest_to_key:
            src[dest_to_key[d]] = "arg"
    return src


def explain(cfg, final_args=None, explicit_dests=()):
    """Lines 'section.key = value   (source)' for the chosen model. final_args = the parsed argparse namespace (arg values win)."""
    src = arg_sources(cfg, explicit_dests)
    lines = [f"model: {cfg.model}   files: {', '.join(l for l, _ in cfg.files) or '(none)'}"]
    for sec, body in SCHEMA.items():
        for k, (kind, default, dest) in body.items():
            v = cfg.values[(sec, k)][0]
            if final_args is not None and dest and hasattr(final_args, dest) and dest in explicit_dests:
                v = getattr(final_args, dest)
            lines.append(f"{sec}.{k:<16} = {json.dumps(v):<40} ({src[(sec, k)]})")
    for m, o in cfg.reg_overrides.items():
        for k, v in o.items():
            lines.append(f"models.{m}.{k:<14} = {json.dumps(v):<40} (registry override)")
    return lines


def legacy_yaml_text(storage_json=None, root=ROOT, env=None):
    """Text for a cc_config.local.yaml built from the legacy storage.json / HF_RUNS_REPO (config --write-yaml). '' if nothing to carry."""
    env = env or _env_reader(root)
    sj = Path(storage_json) if storage_json else Path(root) / "cli" / "storage.json"
    hub = env("HF_RUNS_REPO")
    order = None
    if sj.exists():
        try:
            old = json.load(open(sj))
            hub = hub or old.get("hub_repo", "")
            order = old.get("order")
        except (OSError, ValueError):
            pass
    if not hub and not order:
        return ""
    lines = ["# written by cc_train.py config --write-yaml from the legacy json / .env (your real values; git-ignored)", "storage:"]
    if hub:
        lines.append(f'  hub_repo: "{hub}"')
    if order and order != ["hub", "drive", "upload"]:
        lines.append(f"  order: {json.dumps(order)}")
    return "\n".join(lines) + "\n"
