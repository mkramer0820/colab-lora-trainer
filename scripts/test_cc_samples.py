"""Local fakes test for C6 batched sample download: vm_job.pack_files + cc.train.fetch_samples / sync. No colab. Run: python scripts/test_cc_samples.py"""
import io, contextlib, json, os, shutil, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cli"))
import vm_job as v
from cc import common as C, colab as co, train as tr

FAILS = []


def ok(c, m, info=""):
    print(("PASS " if c else "FAIL ") + m)
    if not c:
        FAILS.append(m)


tmp = Path(tempfile.mkdtemp(prefix="lt_samples_test_")); vmroot = (tmp / "vm").as_posix()
os.makedirs(vmroot + "/output/run/samples")
for i in range(8):
    Path(f"{vmroot}/output/run/samples/s__000000250_{i}.jpg").write_bytes(b"img%d" % i)
C.NAME = "run"; C.LOCAL_OUT = tmp / "out" / "run"; C.LOCAL_OUT.mkdir(parents=True); C.LOG = tmp / "log.txt"
VM_CALLS, SCP, DL = [], [], []


def fake_vm(call, timeout=120, tries=3):
    VM_CALLS.append(call)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        eval("v." + call.replace("/content", vmroot))
    return json.loads([l for l in buf.getvalue().splitlines() if l.startswith("@@JSON ")][-1][7:])


def fake_scp(remote, local, tries=3):
    SCP.append(remote); shutil.copyfile(remote.replace("/content", vmroot), local); return True


co.vm, co.scp_get = fake_vm, fake_scp
co._use_scp = lambda: True
def fake_dl(remote, local):
    DL.append(remote); Path(local).parent.mkdir(parents=True, exist_ok=True); Path(local).write_bytes(b"single"); return True
co.download = fake_dl

rels = [f"samples/s__000000250_{i}.jpg" for i in range(8)]
files = {r: 5 for r in rels}
seen = dict(files)                     # sizes steady since the last poll -> eligible
n = tr.sync(files, seen)
ok(n == 8 and len(SCP) == 1 and not DL, "8 new samples arrive through ONE tar and ONE scp (no per-file download)")
ok(all((C.LOCAL_OUT / r).read_bytes() == b"img%d" % i for i, r in enumerate(rels)), "contents and samples/ layout preserved")

# one sample only: plain download; a missing file on the VM falls back per file
shutil.rmtree(C.LOCAL_OUT / "samples"); SCP.clear(); DL.clear()
ok(tr.fetch_samples(rels[:1]) == 1 and DL and not SCP, "a single sample uses the normal download")
SCP.clear(); DL.clear(); os.remove(f"{vmroot}/output/run/samples/s__000000250_3.jpg")
shutil.rmtree(C.LOCAL_OUT / "samples", ignore_errors=True)
n = tr.fetch_samples(rels)
ok(n == 7 and len(SCP) == 1, "a file missing on the VM is reported and skipped; the rest still come in one tar", f"n={n}")

# pack fails -> per-file fallback
shutil.rmtree(C.LOCAL_OUT / "samples", ignore_errors=True); SCP.clear(); DL.clear()
co.vm = lambda call, timeout=120, tries=3: None
n = tr.fetch_samples(rels[:3])
ok(n == 3 and len(DL) == 3, "pack failure -> one download per file, nothing lost")

# path traversal in the archive is ignored
import tarfile
co.vm = lambda call, timeout=120, tries=3: {"ok": True, "missing": []}
def evil_scp(remote, local, tries=3):
    with tarfile.open(local, "w") as t:
        f = tmp / "x.txt"; f.write_text("evil"); t.add(f, arcname="../evil.txt"); t.add(f, arcname="samples/ok.jpg")
    return True
co.scp_get = evil_scp
shutil.rmtree(C.LOCAL_OUT / "samples", ignore_errors=True); DL.clear()
tr.fetch_samples(["samples/ok.jpg", "samples/other.jpg"])
ok(not (tmp / "out" / "evil.txt").exists() and (C.LOCAL_OUT / "samples" / "ok.jpg").exists(), "archive members outside the run folder are never written")

print("\nALL PASSED (local fakes; real ssh/scp UNVERIFIED)" if not FAILS else "\nFAILED: " + "; ".join(FAILS))
sys.exit(1 if FAILS else 0)
