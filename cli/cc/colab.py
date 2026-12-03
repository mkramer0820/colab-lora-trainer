"""Everything that talks to Colab: colab CLI calls, VM calls over ssh (vm), scp / colab upload / download, big-file upload."""
import ast, base64, hashlib, json, os, shutil, subprocess, sys, tempfile, threading, time
from pathlib import Path
from . import common as C


def openssh_dir():
    """Windows OpenSSH (System32/OpenSSH under the Windows folder): used explicitly, never Git Bash's ssh/scp (its /bin/bash runs the
    ProxyCommand and drops the backslashes of Windows paths: sshtest 2026-12-02). None on other systems."""
    if os.name != "nt":
        return None
    d = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "OpenSSH"
    return d if (d / "ssh.exe").exists() and (d / "scp.exe").exists() else None


def _env():
    """Environment for child processes: Windows OpenSSH first on PATH, so `colab ssh` finds the right ssh.exe."""
    d = openssh_dir()
    return {**os.environ, "PATH": str(d) + os.pathsep + os.environ.get("PATH", "")} if d else None


def _run(argv, inp=None, timeout=600, label=None):
    """Run one command. Prints '... still running (Ns)' every 30 s so a slow step never looks like a hang."""
    try:
        p = subprocess.Popen(argv, stdin=subprocess.PIPE if inp is not None else subprocess.DEVNULL,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                             env=_env())
    except FileNotFoundError:
        if argv[0] == C.COLAB:
            sys.exit("MISSING: colab CLI. Install:  uv tool install google-colab-cli")
        return 127, "", f"MISSING program {argv[0]}"
    t0, first = time.time(), True
    label = label or f"{Path(argv[0]).stem} {argv[1] if len(argv) > 1 else ''}"
    while True:
        try:
            out, err = p.communicate(input=inp if first else None, timeout=30)
            return p.returncode, out, err
        except subprocess.TimeoutExpired:
            first = False
            el = int(time.time() - t0)
            if el >= timeout:
                p.kill(); p.communicate()
                return 124, "", f"timeout after {timeout}s"
            print(time.strftime("%H:%M:%S ") + f"  {label}: still running ({el // 60}m{el % 60:02d}s)", flush=True)


def colab_cfg():
    """['--config', FILE] when a separate colab state file is set, else []."""
    return ["--config", str(C.COLAB_CONFIG)] if C.COLAB_CONFIG else []


def colab(*args, inp=None, timeout=600, label=None):
    """Run one colab CLI command."""
    return _run([C.COLAB, *colab_cfg(), *args], inp=inp, timeout=timeout, label=label or f"colab {args[0]}")


def colab_wait(args, timeout, label):
    return colab(*args, timeout=timeout, label=label)

def parse_call(call):
    """'file_sizes([...], 3)' -> ('file_sizes', [[...], 3], {}). Literals only (all vm_job calls are)."""
    node = ast.parse(call, mode="eval").body
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
        raise ValueError(f"not a plain function call: {call[:80]}")
    return (node.func.id, [ast.literal_eval(x) for x in node.args],
            {k.arg: ast.literal_eval(k.value) for k in node.keywords})


def _json_line(out):
    m = [l for l in (out or "").splitlines() if l.startswith("@@JSON ")]
    return json.loads(m[-1][7:]) if m else None


def vm_ssh(call, timeout=120, tries=3):
    """vm_job.<call> through `colab ssh -- bash -lc "python3 /content/vm_job.py --b64 <function> <json>"`.
    Returns (result, transport_ok): result is the parsed @@JSON dict or None; transport_ok False means ssh itself
    failed (the caller may try the kernel instead)."""
    fn, args, kw = parse_call(call)
    payload = base64.urlsafe_b64encode(json.dumps({"args": args, "kwargs": kw}).encode()).decode()
    cmd = f"python3 /content/vm_job.py --b64 {fn} {payload}"
    for t in range(1, tries + 1):
        rc, out, err = ssh(cmd, timeout=timeout + 30, label=f"VM {fn}")
        r = _json_line(out)
        if rc == 0 and r is not None:
            return r, True
        msg = (err or out).strip()[-300:]
        C.log(f"  VM {fn} (ssh) try {t}/{tries} failed (rc={rc}): {msg}")
        C.log_raw(f"VM {fn} ssh try {t} rc={rc}", (out or "") + "\n--- stderr ---\n" + (err or ""))
        if "Traceback" in (err or "") and rc == 1:   # vm_job itself raised: the kernel would raise the same
            return None, True
        if "not found" in msg.lower():               # the session itself is gone
            return None, True
        if rc != 124:
            time.sleep(3)
    return None, False


def keep_notice(what):
    """Printed when a command exits early WITHOUT releasing the VM (Ctrl-C, error, failed setup): the VM stays assigned so a
    following go / eval re-attaches without a new GPU wait, but it keeps costing units until it is released."""
    cfg = (" --config " + str(C.COLAB_CONFIG)) if C.COLAB_CONFIG else ""
    C.log(f"{what}. The VM '{C.SESSION}' is STILL ASSIGNED and keeps costing units; it was NOT released, so a following "
          f"`cc_train.py go` / `eval` re-attaches without a new GPU wait. To release it: "
          f"python cli/cc_train.py stop --model {C.MODEL}   or   colab{cfg} stop -s {C.SESSION}")


def vm(call, timeout=120, tries=3):
    """Run vm_job.<call> on the VM; returns the parsed @@JSON dict, or None if the session is unreachable.
    Over `colab ssh` (own shell, never queues behind the Jupyter kernel). If ssh fails, ONE try through `colab exec` (WARN).
    Every vm_job function is safe to run twice, so retries are fine."""
    name = call.split("(")[0]
    if C.USE_SSH:
        r, ok = vm_ssh(call, timeout, tries)
        if ok:
            return r
        C.log(f"WARN VM {name}: ssh failed {tries}x -> one try through the Jupyter kernel (colab exec)")
        tries = 1
    code = ("import sys, importlib\nsys.path.insert(0, '/content')\nimport vm_job\nimportlib.reload(vm_job)\n"
            f"vm_job.{call}\n")
    for t in range(1, tries + 1):
        rc, out, err = colab("exec", "-s", C.SESSION, "--timeout", str(timeout), inp=code, timeout=timeout + 30,
                             label=f"VM {name}")
        r = _json_line(out)
        if rc == 0 and r is not None:
            return r
        msg = (err or out).strip()[-300:]
        C.log(f"  VM {name} try {t}/{tries} failed (rc={rc}): {msg}")
        C.log_raw(f"VM {name} try {t} rc={rc}", (out or "") + "\n--- stderr ---\n" + (err or ""))
        if "not found" in msg.lower():   # the session itself is gone: retrying will not help
            break
    return None


def ssh_key():
    """Resolve the SSH key: --ssh-key, then COLAB_SSH_KEY (.env / environment), then ~/.ssh/colab_ed25519.pub.
    Returns dict(pub, priv, source, exists). Never a hardcoded path: the key differs per PC."""
    if C.SSH_KEY_FLAG:
        raw, src = C.SSH_KEY_FLAG, "--ssh-key"
    elif C.env_get("COLAB_SSH_KEY"):
        raw, src = C.env_get("COLAB_SSH_KEY"), "COLAB_SSH_KEY"
    else:
        raw, src = C.SSH_DEFAULT_KEY, "default"
    p = Path(raw).expanduser()
    if p.suffix == ".pub":
        pub, priv = p, p.with_suffix("")
    else:
        pub, priv = p.with_name(p.name + ".pub"), p
    return {"pub": pub, "priv": priv, "source": src, "exists": pub.exists() and priv.exists()}


def ssh_keygen_hint():
    k = ssh_key()
    return f'ssh-keygen -t ed25519 -f "{k["priv"]}" -N ""'


SSH_GAP = 3.0        # seconds between our own colab ssh connections: Colab keeps a closed one "active" for a moment
_LAST_END = [0.0]
BUSY_WAITS = (5, 10, 15, 20, 30, 30, 30, 30)   # ~2.8 min of backoff before giving up on a busy connection


def _paced(fn):
    """Run fn() no sooner than SSH_GAP after our previous ssh/scp connection ended (back-to-back connections were the
    cause of 'connection busy' during eval downloads 2026-12-02: our own previous connection still closing)."""
    wait = SSH_GAP - (time.time() - _LAST_END[0])
    if wait > 0:
        time.sleep(wait)
    try:
        return fn()
    finally:
        _LAST_END[0] = time.time()


def _retry_busy(fn, waits=BUSY_WAITS):
    """Call fn() -> (rc, out, err), paced; when Colab answers 429 'Already-active SSH session' back off and retry (usually our
    own previous connection still closing; or a manual `colab ssh` window)."""
    for i in range(len(waits) + 1):
        rc, out, err = _paced(fn)
        if rc == 0 or C.BUSY not in (err or "") + (out or ""):
            return rc, out, err
        if i < len(waits):
            if i == 0:
                C.log("  ssh connection busy (Colab allows one at a time) -> backing off; if a manual `colab ssh` window is open, close it")
            time.sleep(waits[i])
    return rc, out, err


def ssh(cmd, timeout=120, label=None):
    """Run a shell command on the VM: colab ssh -s SESSION -i <key> -- bash -lc <cmd>. Returns (rc, stdout, stderr)."""
    k = ssh_key()
    if not k["exists"]:
        return 2, "", f"MISSING ssh key {k['pub']} (from {k['source']}). Create it:  {ssh_keygen_hint()}"
    return _retry_busy(lambda: colab("ssh", "-s", C.SESSION, "-i", str(k["pub"]), "--", "bash", "-lc", cmd,
                                     timeout=timeout, label=label or "ssh"))


def scp_cmd(src, dst):
    """scp argv for one transfer through `colab ssh --proxy-mode`; remote side is written root@colab:/path."""
    k = ssh_key()
    cfg = f' --config "{C.COLAB_CONFIG}"' if C.COLAB_CONFIG else ""
    proxy = f'"{C.COLAB}"{cfg} ssh --proxy-mode -s {C.SESSION} -i "{k["pub"]}"'
    d = openssh_dir()
    return [str(d / "scp.exe") if d else "scp", "-q", "-B", "-i", str(k["priv"]), "-o", f"ProxyCommand={proxy}", "-o", "StrictHostKeyChecking=no",
            "-o", f"UserKnownHostsFile={os.devnull}", "-o", "LogLevel=ERROR", "-o", "ServerAliveInterval=20",
            "-o", "IdentitiesOnly=yes", str(src), str(dst)]


def scp_put(local, remote, tries=3):
    local = Path(local); mb = local.stat().st_size / 1e6
    for t in range(1, tries + 1):
        t0 = time.time()
        rc, out, err = _retry_busy(lambda: _run(scp_cmd(local, f"root@colab:{remote}"), timeout=3600, label=f"scp up {local.name}"))
        if rc == 0:
            dt = max(time.time() - t0, 0.01)
            if mb > 20:
                C.log(f"  scp up {local.name}: {mb:.1f} MB in {dt:.1f}s = {mb / dt:.1f} MB/s")
            return True
        C.log(f"  scp up {local.name} try {t}/{tries} failed (rc={rc}): {(err or out).strip()[-200:]}")
        C.log_raw(f"scp up {local.name} try {t} rc={rc}", (out or "") + "\n--- stderr ---\n" + (err or ""))
        time.sleep(5)
    return False


def scp_get(remote, local, tries=3):
    local = Path(local); local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + ".part")
    for t in range(1, tries + 1):
        t0 = time.time()
        rc, out, err = _retry_busy(lambda: _run(scp_cmd(f"root@colab:{remote}", part), timeout=3600, label=f"scp down {Path(remote).name}"))
        if rc == 0 and part.exists():
            os.replace(part, local)
            dt = max(time.time() - t0, 0.01)
            if local.stat().st_size > 20e6:
                C.log(f"  scp down {local.name}: {local.stat().st_size / 1e6:.1f} MB in {dt:.1f}s = {local.stat().st_size / 1e6 / dt:.1f} MB/s")
            return True
        msg = (err or out).strip()[-200:]
        C.log(f"  scp down {remote} try {t}/{tries} failed (rc={rc}): {msg}")
        C.log_raw(f"scp down {remote} try {t} rc={rc}", (out or "") + "\n--- stderr ---\n" + (err or ""))
        if "No such file" in msg:
            break
        time.sleep(5)
    part.unlink(missing_ok=True)
    return False


def _use_scp():
    return C.USE_SCP and ssh_key()["exists"]


def upload(local, remote, tries=3):
    """One file to the VM: scp first; if that fails, the old `colab upload` (kernel route, files up to ~16 MB only)."""
    if _use_scp():
        if scp_put(local, remote, tries):
            return True
        C.log(f"WARN scp failed for {Path(local).name}")
        if Path(local).stat().st_size > C.PART_MB << 20:
            return False   # colab upload cannot take it; upload_big() splits it into parts
    return _upload_colab(local, remote, tries)


def _upload_colab(local, remote, tries=3):
    for t in range(1, tries + 1):
        rc, out, err = colab("upload", "-s", C.SESSION, str(local), remote, timeout=1800, label=f"upload {Path(local).name}")
        if rc == 0:
            return True
        C.log(f"  upload {Path(local).name} try {t}/{tries} failed: {(err or out).strip()[-200:]}")
        C.log_raw(f"upload {Path(local).name} try {t} rc={rc}", (out or "") + "\n--- stderr ---\n" + (err or ""))
        time.sleep(10)
    return False


def download(remote, local):
    if _use_scp():
        if scp_get(remote, local):
            return True
        C.log(f"WARN scp failed for {remote} -> colab download")
    return _download_colab(remote, local)


def _download_colab(remote, local):
    local = Path(local); local.parent.mkdir(parents=True, exist_ok=True)
    part = local.with_name(local.name + ".part")
    for t in range(1, 4):
        rc, out, err = colab("download", "-s", C.SESSION, remote, str(part), timeout=1800, label=f"download {Path(remote).name}")
        if rc == 0 and part.exists():
            os.replace(part, local)
            return True
        msg = (err or out).strip()[-200:]
        C.log(f"  download {remote} try {t}/3 failed: {msg}")
        C.log_raw(f"download {remote} try {t} rc={rc}", (out or "") + "\n--- stderr ---\n" + (err or ""))
        if "not found" in msg.lower():
            break
        time.sleep(10)
    return False


def upload_parts(todo, total, workers=None):
    """Upload parts through `colab upload` (HTTP; NOT ssh, which allows one connection). todo = [(index, local, remote)].
    workers > 1 uploads that many at once. Returns None when all went up, else the lowest index that failed."""
    from concurrent.futures import ThreadPoolExecutor
    workers = max(1, workers or C.UPLOAD_WORKERS)
    t0, lock, done, failed = time.time(), threading.Lock(), [0], []

    def one(item):
        i, p, r = item
        if failed:
            return
        if not _upload_colab(p, r):
            failed.append(i); return
        with lock:
            done[0] += 1; el = time.time() - t0
            C.log(f"  part {i}/{total} up ({done[0] * C.PART_MB / max(el, 1):.1f} MB/s, ~{(len(todo) - done[0]) * el / done[0] / 60:.0f} min left)")
    if workers == 1:
        for it in todo:
            one(it)
    else:
        C.log(f"  uploading {len(todo)} parts, {workers} at a time")
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(one, todo))
    return min(failed) if failed else None


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def put_big_scp(local, remote):
    """Whole file over scp (no parts), then sha256 check + move into place on the VM. False = fall back to parts."""
    local = Path(local)
    sha = file_sha256(local)
    stage = f"/content/big_parts/{local.name}"
    vm("mkdirs('/content/big_parts')", timeout=60)
    if not scp_put(local, stage):
        C.log(f"WARN scp of {local.name} failed -> falling back to 16 MB parts through colab upload")
        return False
    a = vm(f"assemble({[stage]!r}, {sha!r}, dst={remote!r})", timeout=600)
    ok = bool(a and a.get("ok"))
    C.log(f"  {local.name}: scp -> {'ok (sha256 verified)' if ok else 'ERROR ' + str(a)}")
    if not ok:
        raise RuntimeError(f"sha256/assemble failed for {local.name}: {a}")
    return True


def upload_big(local, remote):
    """Files over PART_MB: whole file over scp when available; else (colab upload drops files over ~20 MB) split into
    PART_MB parts, upload, join + sha256-check on the VM."""
    local = Path(local)
    if local.stat().st_size <= C.PART_MB << 20:
        return upload(local, remote)
    if _use_scp():
        try:
            if put_big_scp(local, remote):
                return True
        except RuntimeError as e:
            C.log(f"ERROR {e}"); return False
    h = hashlib.sha256(); parts = []
    tmpd = Path(tempfile.gettempdir()) / f"lt_big_{local.stem}"; shutil.rmtree(tmpd, ignore_errors=True); tmpd.mkdir()
    with open(local, "rb") as f:
        i = 0
        while True:
            b = f.read(C.PART_MB << 20)
            if not b:
                break
            h.update(b); p = tmpd / f"{local.name}.part{i:03d}"; p.write_bytes(b); parts.append(p); i += 1
    rparts = [f"/content/big_parts/{p.name}" for p in parts]
    vm("mkdirs('/content/big_parts')", timeout=60)
    have = (vm(f"file_sizes({rparts!r})", timeout=60) or {}).get("sizes", {})
    bad = upload_parts([(k, p, r) for k, (p, r) in enumerate(zip(parts, rparts), 1) if have.get(r) != p.stat().st_size], len(parts))
    if bad:
        C.log(f"ERROR upload {local.name}: part {bad}/{len(parts)} failed 3 times"); return False
    shutil.rmtree(tmpd, ignore_errors=True)
    a = vm(f"assemble({rparts!r}, {h.hexdigest()!r}, dst={remote!r})", timeout=600)
    ok = bool(a and a.get("ok"))
    C.log(f"  {local.name}: {len(parts)} parts -> {'ok' if ok else 'ERROR ' + str(a)}")
    return ok
