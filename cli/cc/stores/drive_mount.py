"""drive: Google Drive mounted on the VM (`--drive`; needs the browser sign-in). Optional fallback, OFF unless asked for."""
from .base import Adapter


class DriveMount(Adapter):
    kind = "drive_mount"

    def check(self):
        return True, "mounted on the VM at the start of go/eval (browser sign-in)"

    def vm_fetch_call(self, run, fname, size, opt):
        return f"resume_from_drive({run!r}, {fname!r}, {size!r}, opt={opt!r})"
