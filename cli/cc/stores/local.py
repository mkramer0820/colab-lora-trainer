"""local: the --out folder on this PC. Checkpoints reach the VM over scp (upload_big); nothing to list on the VM side."""
from .base import Adapter


class Local(Adapter):
    kind = "local"

    def check(self):
        return True, "the --out folder on this PC"
