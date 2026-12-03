"""Storage locations as plain strings (C8). The string's scheme picks the adapter; the trainer has no per-store code paths.

    hf://<user>/<repo>[/sub/path]     private Hugging Face model repo, files at <sub/path>/<run>/<file>      (built, VM untested)
    drive                             Google Drive mounted on the VM (needs the browser sign-in; optional fallback, off by default)
    local                             the --out folder on this PC (files go to the VM over scp)
    hf://buckets/..., <rclone-remote>:<path>, s3://, gs://, https://      known, NOT BUILT: an error that names the location

Adapter interface (the same in every adapter): kind, describe(), check() -> (ok, text), list(run) -> {file: size} on the PC side,
vm_fetch_call(...) / vm_sync_call(...) -> the vm_job call string that moves files between the VM and the store.
"""
from dataclasses import dataclass


class StoreError(Exception):
    pass


@dataclass(frozen=True)
class Location:
    raw: str
    kind: str          # hf_repo | drive_mount | local
    repo: str = ""     # hf_repo: "<user>/<repo>"
    prefix: str = ""   # hf_repo: folder inside the repo above the run folder ("" = repo root)

    def describe(self):
        return self.raw


class Adapter:
    """Base class: what an adapter offers. Methods an adapter does not support raise StoreError (never silently succeed)."""
    kind = ""

    def __init__(self, loc):
        self.loc = loc

    def describe(self):
        return self.loc.raw

    def check(self):
        return True, "ok"

    def list(self, run):
        raise StoreError(f"{self.loc.raw}: listing is not available for this location type")

    def vm_fetch_call(self, run, fname, size, opt):
        raise StoreError(f"{self.loc.raw}: cannot fetch on the VM")

    def vm_sync_call(self, run, steps):
        raise StoreError(f"{self.loc.raw}: cannot sync from the VM")
