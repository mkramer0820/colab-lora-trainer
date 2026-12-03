"""Storage plan (C8): where the VM writes a run and where a resume/eval reads it from. Locations are plain strings; see base.py.

    plan = make_plan(write=[...], read=[...], drive=False, hub_repo="user/repo", order=[...], pc_copy="full")
    plan.write / plan.read: lists of Location; plan.hf_write() = the HF location the VM uploads to (or None); plan.adapter(loc)

Rules: an empty `write` uploads to hf://<hub_repo> when hub_repo is set (HF_RUNS_REPO), else nowhere. An empty `read` is
[hf://<hub_repo>, drive (only with drive=True), local]. `drive=True` (--drive) adds the Drive fallback to both lists. Drive is never
used unless asked for. Unknown or not-yet-built locations are errors that name the location (never ignored).
"""
import re
from dataclasses import dataclass, field
from .base import Location, StoreError, Adapter
from .hf_repo import HfRepo
from .drive_mount import DriveMount
from .local import Local

ADAPTERS = {"hf_repo": HfRepo, "drive_mount": DriveMount, "local": Local}   # adding a backend = one file + one line here
NOT_BUILT = ("hf://buckets/", "s3://", "gs://", "https://", "http://")
PC_COPY = ("none", "light", "full")


def parse(text):
    """'hf://user/repo/sub' -> Location. Raises StoreError naming the location when it is unknown or not built yet."""
    t = (text or "").strip()
    if not t:
        raise StoreError("empty location")
    if t.lower() == "local":
        return Location(t, "local")
    if t.lower() in ("drive", "drive:"):
        return Location(t, "drive_mount")
    if t.startswith("hf://buckets/"):
        raise StoreError(f"{t}: Hugging Face buckets are not built yet (use hf://<user>/<repo>, a private model repo)")
    if t.startswith("hf://"):
        parts = [p for p in t[len("hf://"):].strip("/").split("/") if p]
        if len(parts) < 2 or not all(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", p) for p in parts):
            raise StoreError(f"{t}: expected hf://<user>/<repo>[/sub/path]")
        return Location(t, "hf_repo", repo="/".join(parts[:2]), prefix="/".join(parts[2:]))
    if t.startswith(NOT_BUILT):
        raise StoreError(f"{t}: this location type is not built yet (built: hf://<user>/<repo>, drive, local)")
    if re.match(r"^[A-Za-z][A-Za-z0-9_-]+:", t) and not re.match(r"^[A-Za-z]:[\\/]", t):
        raise StoreError(f"{t}: rclone remotes are not built yet (built: hf://<user>/<repo>, drive, local)")
    raise StoreError(f"{t}: unknown location (built: hf://<user>/<repo>[/path], drive, local)")


@dataclass
class Plan:
    write: list = field(default_factory=list)
    read: list = field(default_factory=list)
    pc_copy: str = "full"
    drive: bool = False
    notes: list = field(default_factory=list)

    def adapter(self, loc):
        return ADAPTERS[loc.kind](loc)

    def hf_write(self):
        return next((l for l in self.write if l.kind == "hf_repo"), None)

    def hf_read(self):
        return [l for l in self.read if l.kind == "hf_repo"]

    def describe(self):
        return (f"write {[l.raw for l in self.write] or 'nothing'} | read {[l.raw for l in self.read]} | "
                f"PC copy {self.pc_copy} | Drive {'on' if self.drive else 'off'}")


def make_plan(write=None, read=None, drive=False, hub_repo="", order=None, pc_copy="full"):
    """Config values -> Plan. Raises StoreError (named location) on a bad entry."""
    if pc_copy not in PC_COPY:
        raise StoreError(f"storage.pc_copy {pc_copy!r}: use one of {', '.join(PC_COPY)}")
    w = [parse(x) for x in (write or [])]
    r = [parse(x) for x in (read or [])]
    drive = bool(drive) or any(l.kind == "drive_mount" for l in w + r)
    notes = []
    hub = hub_repo or ""
    if not w and hub:
        w = [parse(f"hf://{hub}")]
    if not r:   # the legacy `order: [hub, drive, upload]` maps to hf -> drive (only when asked for) -> local
        for item in (order or ["hub", "drive", "upload"]):
            if item == "hub" and hub:
                r.append(parse(f"hf://{hub}"))
            elif item == "drive" and drive:
                r.append(parse("drive"))
            elif item == "upload":
                r.append(parse("local"))
    if drive:
        if not any(l.kind == "drive_mount" for l in w):
            w.append(parse("drive"))
        if not any(l.kind == "drive_mount" for l in r):
            at = next((i for i, l in enumerate(r) if l.kind == "local"), len(r))
            r.insert(at, parse("drive"))
    if len([l for l in w if l.kind == "hf_repo"]) > 1:
        raise StoreError("storage.write: only one hf:// location is supported so far")
    return Plan(w, r, pc_copy, drive, notes)
