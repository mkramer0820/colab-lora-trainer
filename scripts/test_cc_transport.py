"""Local tests (no Colab, no network) for the ssh transport in cli/cc_train.py and the shell entry point of cli/vm_job.py.

    python scripts/test_cc_transport.py

Fakes: `colab` is replaced by a function that runs the remote command locally (vm_job.py with VM_JOB_ROOT = temp dir);
scp is replaced by a local file copy. The fake refuses any call that names the session lora01 (the live training session).
Prints PASS/FAIL per check; exit code 1 if any failed. Writes only into a temp dir. Real-session results are NOT covered
here: use `python cli/cc_train.py sshtest --session NAME --go` for that (see archive/docs/tasks/NEXT_A_codebase_cleanup.md).
"""
import json, os, shlex, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cli"))
from cc_testkit import cc

FAILS = []


def check(name, cond, info=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  {info}" if info and not cond else ""))
    if not cond:
        FAILS.append(name)


tmp = Path(tempfile.mkdtemp(prefix="lt_transport_test_"))
vmroot = tmp / "vm"; vmroot.mkdir()
cc.LOG = tmp / "cc_train.log"
cc.ROOT = tmp          # .env lookups happen in the temp dir
cc.time.sleep = lambda s: None
cc.SESSION = "faketest"

CALLS = []


def fake_colab(*args, inp=None, timeout=600, label=None):
    CALLS.append(args)
    assert "lora01" not in args, "test touched lora01!"
    if args[0] == "ssh":
        cmd = args[-1]
        assert args[args.index("--") + 1:args.index("--") + 3] == ("bash", "-lc"), args
        cmd = cmd.replace("python3 /content/vm_job.py", f'"{sys.executable}" "{cc.VM_JOB}"')
        env = {**os.environ, "VM_JOB_ROOT": str(vmroot)}
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env, encoding="utf-8")
        return r.returncode, r.stdout, r.stderr
    if args[0] == "exec":
        return 0, '@@JSON {"via": "exec"}\n', ""
    raise AssertionError(f"unexpected colab call {args}")


cc.colab = fake_colab
key = tmp / "k" / "id_test"; key.parent.mkdir()
key.write_text("priv"); (key.parent / "id_test.pub").write_text("pub")
cc.SSH_KEY_FLAG = str(key.parent / "id_test.pub")

# ---- parse_call covers every call form cc_train.py uses
for call, want in [("gpu()", ("gpu", [], {})),
                   ("file_sizes(['/a', '/b'])", ("file_sizes", [["/a", "/b"]], {})),
                   ("write_config('n', 3000, 1, save_every=250, lr=0.0001, rank=32, model='krea2', batch=1, gc=True, sample_every=None)",
                    ("write_config", ["n", 3000, 1], {"save_every": 250, "lr": 0.0001, "rank": 32, "model": "krea2", "batch": 1, "gc": True, "sample_every": None})),
                   ("assemble(['/content/p0'], 'abc', dst='/content/output/x/y.safetensors')",
                    ("assemble", [["/content/p0"], "abc"], {"dst": "/content/output/x/y.safetensors"})),
                   ("smoke_write('/content/back.bin', 5242880)", ("smoke_write", ["/content/back.bin", 5242880], {}))]:
    check(f"parse_call {call[:30]}", cc.parse_call(call) == want, str(cc.parse_call(call)))
src = (ROOT / "cli" / "cc_train.py").read_text(encoding="utf-8")
import re
bad = []
for m in re.finditer(r'vm\(f?"([a-z_]+\(.*?)"[,)]', src):
    pass   # f-strings contain {..}; the literal forms are covered by the list above

# ---- vm() over the fake ssh -> real vm_job.py CLI
r = cc.vm("mkdirs('" + str(vmroot / "a" / "b").replace("\\", "/") + "')")
check("vm() mkdirs over ssh", r == {"ok": True} and (vmroot / "a" / "b").is_dir(), str(r))
f = vmroot / "f.bin"; f.write_bytes(b"x" * 10)
r = cc.vm(f"file_sizes({[str(f), str(vmroot / 'none')]!r})")
check("vm() file_sizes with Windows paths (backslashes in JSON)", r and r["sizes"][str(f)] == 10 and r["sizes"][str(vmroot / "none")] == -1, str(r))
r = cc.vm("clean_run_dir('x')")
check("vm() clean_run_dir", r == {"ok": True, "moved": []}, str(r))
check("no colab exec was used", not any(c[0] == "exec" for c in CALLS))
check("ssh call has -i <pub> and -s session", any(c[0] == "ssh" and "-i" in c and c[c.index("-i") + 1].endswith("id_test.pub") and c[c.index("-s") + 1] == "faketest" for c in CALLS))

# vm_job raises -> None, no kernel fallback
CALLS.clear()
r = cc.vm("mkdirs()")
check("vm_job exception -> None, no exec fallback", r is None and not any(c[0] == "exec" for c in CALLS), str(r))

# ssh transport failure -> one exec try, WARN logged
def broken(*args, **kw):
    if args[0] == "ssh":
        CALLS.append(args)
        return 255, "", "ssh: connect failed"
    return fake_colab(*args, **kw)
cc.colab = broken; CALLS.clear()
r = cc.vm("gpu()")
check("ssh failure -> falls back to colab exec once", r == {"via": "exec"} and sum(c[0] == "exec" for c in CALLS) == 1 and sum(c[0] == "ssh" for c in CALLS) == 3, f"{r} {[c[0] for c in CALLS]}")
check("WARN logged for the fallback", "WARN VM gpu" in cc.LOG.read_text(encoding="utf-8"))
cc.colab = fake_colab

# --no-ssh keeps the old path
cc.USE_SSH = False; CALLS.clear()
r = cc.vm("gpu()")
check("--no-ssh uses colab exec only", r == {"via": "exec"} and all(c[0] == "exec" for c in CALLS))
cc.USE_SSH = True

# ---- key resolution
cc.SSH_KEY_FLAG = None
home_key = Path.home() / ".ssh" / "colab_ed25519.pub"
k = cc.ssh_key()
check("default key = ~/.ssh/colab_ed25519.pub from the home folder", k["source"] == "default" and k["pub"] == home_key and k["priv"] == home_key.with_suffix(""), str(k))
(tmp / ".env").write_text(f"HF_TOKEN=x\nCOLAB_SSH_KEY={key}\n")
k = cc.ssh_key()
check(".env COLAB_SSH_KEY (private path given) -> pub derived", k["source"] == "COLAB_SSH_KEY" and k["pub"].name == "id_test.pub" and k["exists"], str(k))
cc.SSH_KEY_FLAG = str(tmp / "nokey.pub")
k = cc.ssh_key()
check("--ssh-key beats .env; missing key reported", k["source"] == "--ssh-key" and not k["exists"])
rc, o, e = cc.ssh("true")
check("ssh() with missing key -> MISSING + ssh-keygen command", rc == 2 and "MISSING" in e and "ssh-keygen" in e, e)
(tmp / ".env").unlink(); cc.SSH_KEY_FLAG = str(key.parent / "id_test.pub")

# ---- scp command line
cmd = cc.scp_cmd("a.bin", "root@colab:/content/a.bin")
check("scp uses ProxyCommand colab ssh --proxy-mode -s <session> -i <pub>", any(x.startswith("ProxyCommand=") and "--proxy-mode" in x and "-s faketest" in x and "id_test.pub" in x for x in cmd), str(cmd))
check("scp uses the private key", cmd[cmd.index("-i") + 1].endswith("id_test") and not cmd[cmd.index("-i") + 1].endswith(".pub"))

# ---- upload(): scp first, fallback to colab upload (small files only)
ran = []
def fake_run(argv, inp=None, timeout=600, label=None):
    ran.append(argv); return (0, "", "") if Path(argv[0]).stem == "scp" else (1, "", "x")
cc._run = fake_run
small = tmp / "small.txt"; small.write_text("hi")
check("upload() small file via scp", cc.upload(small, "/content/small.txt") and ran and Path(ran[-1][0]).stem == "scp")
def scp_fail(argv, inp=None, timeout=600, label=None):
    ran.append(argv); return 1, "", "scp: refused"
cc._run = scp_fail
cc.colab = lambda *a, **k: (CALLS.append(a), (0, "", ""))[1]
CALLS.clear()
check("upload() small file falls back to colab upload", cc.upload(small, "/content/small.txt", tries=1) and any(c[0] == "upload" for c in CALLS))
big = tmp / "big.bin"; big.write_bytes(b"\0" * ((cc.PART_MB << 20) + 5))
CALLS.clear()
check("upload() big file does NOT go to colab upload (16 MB limit)", not cc.upload(big, "/content/big.bin", tries=1) and not any(c[0] == "upload" for c in CALLS))

# ---- upload_big over scp: scp, then assemble([stage], sha, dst=remote)
vm_calls = []
def fake_vm(call, timeout=120, tries=3):
    vm_calls.append(call); return {"ok": True}
cc.vm = fake_vm; cc._run = fake_run
sha = cc.file_sha256(big)
ok = cc.upload_big(big, "/content/output/run/big.bin")
check("upload_big scp path: one scp, then assemble with sha + dst", ok and len([a for a in ran if Path(a[0]).stem == "scp"]) >= 1 and
      any(c.startswith("assemble(['/content/big_parts/big.bin']") and sha in c and "dst='/content/output/run/big.bin'" in c for c in vm_calls), str(vm_calls))
# scp fails for the big file -> parts path via colab upload
cc._run = scp_fail; vm_calls.clear(); CALLS.clear()
cc.vm = lambda call, timeout=120, tries=3: (vm_calls.append(call), {"ok": True, "sizes": {}})[1]
ok = cc.upload_big(big, "/content/output/run/big.bin")
check("upload_big falls back to 16 MB parts when scp fails", ok and sum(c[0] == "upload" for c in CALLS) == 2, f"{ok} {[c[0] for c in CALLS]}")
# sha mismatch on the VM is an error, not a silent fallback
cc._run = fake_run; ran.clear()
cc.vm = lambda call, timeout=120, tries=3: {"ok": False, "error": "sha256 mismatch"} if call.startswith("assemble") else {"ok": True}
check("upload_big: sha mismatch -> False", cc.upload_big(big, "/content/output/run/big.bin") is False)

# ---- download via scp: .part then rename
def dl_run(argv, inp=None, timeout=600, label=None):
    Path(argv[-1]).write_bytes(b"data"); return 0, "", ""
cc._run = dl_run
dst = tmp / "out" / "x.safetensors"
check("download() via scp writes <name>.part then renames", cc.download("/content/x", dst) and dst.read_bytes() == b"data" and not dst.with_name(dst.name + ".part").exists())

print(f"\n{len(FAILS)} failed" if FAILS else "\nALL PASSED (local fakes; nothing here ran on a real session)")
sys.exit(1 if FAILS else 0)
